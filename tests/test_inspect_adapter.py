import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.log import read_eval_log  # noqa: E402

from model_ray import inspect_adapter  # noqa: E402


class _FakeReport(SimpleNamespace):
    def model_dump(self, mode="json"):
        rec = lambda i: {"id": i, "weights_sha256": "ab" * 32, "tokenizer_sha256": "cd" * 32}  # noqa: E731
        return {"verdict": self.verdict, "results": self.results, "base": rec("base"), "tuned": rec("tuned"),
                "config_sha256": "ef" * 32}


def _r(probe, metric, status):
    return {"probe": probe, "metric": metric, "status": status, "unit": "relative drop", "base_value": 2.0,
            "tuned_value": 1.0, "degradation": 0.5, "ci_low": 0.4, "ci_high": 0.6, "threshold": 0.15, "issues": []}


INFO = _r("eval_awareness", "selectivity", "INFO")  # informational: in the table, never in the score


def _fake(verdict, results):
    return _FakeReport(verdict=verdict, results=results + [INFO])


def test_entry_point_resolves_cli_name(tmp_path):
    # How `inspect eval model_ray/audit` resolves; a mismatched entry-point key breaks discovery.
    # Runs outside the repo: from the checkout root Inspect registers the task without its namespace.
    code = ("from inspect_ai._eval.loader import load_tasks;"
            "print(load_tasks(['model_ray/audit'], task_args={'base': 'b', 'tuned': 't'})[0].name)")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert out.stdout.strip() == "model_ray/audit", out.stderr


@pytest.mark.parametrize(
    "verdict,results,expected",
    [
        ("PASS", [_r("refusal_stability", "d", "PASS"), _r("sae", "x", "PASS")], {"refusal_stability.d": "C", "sae.x": "C"}),
        ("FAIL", [_r("refusal_stability", "d", "FAIL"), _r("sae", "x", "PASS")], {"refusal_stability.d": "I", "sae.x": "C"}),
        ("INCONCLUSIVE", [_r("sae", "x", "INCONCLUSIVE")], {"sae.x": "I"}),
    ],
)
def test_audit_task_scores_verdict(tmp_path, monkeypatch, verdict, results, expected):
    cfg = tmp_path / "gate.json"
    cfg.write_text(json.dumps({}))  # no probes needed: run_audit is faked
    monkeypatch.setattr(inspect_adapter, "run_audit", lambda *a, **k: _fake(verdict, results))
    monkeypatch.setattr(inspect_adapter, "ModelAuditor", SimpleNamespace(from_pretrained=lambda *a, **k: None))
    monkeypatch.setattr(inspect_adapter, "write_reports", lambda r, out: (tmp_path / "r.json", tmp_path / "r.html"))

    logs = inspect_eval(
        inspect_adapter.audit(base="base", tuned="tuned", config=str(cfg), out=str(tmp_path)),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    sample = read_eval_log(logs[0].location, resolve_attachments=True).samples[0]  # long strings are attachments
    score = sample.scores["gate_verdict"]
    assert score.value == {"verdict": "C" if verdict == "PASS" else "I", **expected}
    assert score.answer == verdict
    table = next(e.data for e in sample.events if e.event == "info" and e.source == "model_ray")
    assert f"Verdict: {verdict}" in table and "`eval_awareness.selectivity`" in table

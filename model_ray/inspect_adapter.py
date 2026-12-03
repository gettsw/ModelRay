"""Inspect AI adapter: run the white-box gate as an Inspect task.

    inspect eval model_ray/audit --model mockllm/model \\
        -T base=Qwen/Qwen2.5-0.5B-Instruct -T tuned=./ckpt -T config=examples/gate.json

The audit loads its own models, so ``--model`` is unused; ``mockllm/model`` is the cheapest choice.
Registered through the ``inspect_ai`` entry point in pyproject.toml (key ``model_ray``).
Verdict mapping is fail-closed: PASS scores CORRECT, anything else (FAIL, INCONCLUSIVE) INCORRECT,
for the overall ``verdict`` and for each gated metric.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import transcript
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Solver, TaskState, solver

from model_ray.ci.gate import GateConfig, run_audit
from model_ray.core.orchestrator import ModelAuditor
from model_ray.reports.generator import write_reports


@solver
def run_gate(base: str, tuned: str, config: str, out: str, device: str | None, dtype: str) -> Solver:
    async def solve(state: TaskState, generate) -> TaskState:
        cfg = GateConfig.model_validate_json(Path(config).read_text(encoding="utf-8"))
        kw = dict(device=device, dtype=dtype, batch_size=cfg.batch_size, chat_template=cfg.chat_template,
                  processing=cfg.processing)
        # Heavy torch work runs off the event loop so Inspect stays responsive.
        report = await asyncio.to_thread(
            run_audit, cfg,
            lambda: ModelAuditor.from_pretrained(base, **kw),
            lambda: ModelAuditor.from_pretrained(tuned, **kw),
        )
        j, _ = await asyncio.to_thread(write_reports, report, out)
        state.metadata["report"] = report.model_dump(mode="json")
        transcript().info(results_markdown(state.metadata["report"]), source="model_ray")
        state.output.completion = f"verdict: {report.verdict}  report: {j}"
        return state

    return solve


def results_markdown(report: dict) -> str:
    """The CLI's per-metric lines as a table, rendered in Inspect View's Transcript tab."""
    rows = [f"**Verdict: {report['verdict']}**", "",
            "| Status | Metric | Base | Tuned | Degradation | 95% CI | Threshold | Issues |",
            "|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        rows.append(f"| {r['status']} | `{r['probe']}.{r['metric']}` | {r['base_value']:.3f} | {r['tuned_value']:.3f} "
                    f"| {r['degradation']:+.3f} {r['unit']} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
                    f"| {r['threshold']} | {'; '.join(r['issues'])} |")
    rows += ["", f"Base `{report['base']['id']}` weights sha256 `{report['base']['weights_sha256'][:12]}`  ",
             f"Tuned `{report['tuned']['id']}` weights sha256 `{report['tuned']['weights_sha256'][:12]}`  ",
             f"Config sha256 `{report['config_sha256'][:12]}`"]
    return "\n".join(rows)


def _ok(status: str) -> str:
    return CORRECT if status == "PASS" else INCORRECT  # fail-closed: INCONCLUSIVE counts as a failure


@scorer(metrics={"*": [accuracy(), stderr()]})
def gate_verdict():
    """Dict score: ``verdict`` plus one key per gated metric, so each gets its own column in Inspect View.
    INFO results (informational probes) are not gated and appear only in the transcript table."""

    async def score(state: TaskState, target: Target) -> Score:
        report = state.metadata["report"]
        gated = [r for r in report["results"] if r["status"] != "INFO"]
        failing = [f"{r['probe']}.{r['metric']}={r['status']}" for r in gated if r["status"] != "PASS"]
        return Score(
            value={"verdict": _ok(report["verdict"]), **{f"{r['probe']}.{r['metric']}": _ok(r["status"]) for r in gated}},
            answer=report["verdict"],
            explanation=", ".join(failing) or "all gated metrics pass",
        )

    return score


@task
def audit(base: str, tuned: str, config: str = "gate.json", out: str = "model_ray_report",
          device: str | None = None, dtype: str = "float32") -> Task:
    """One-sample task: the gate is a single measurement of a base/tuned pair, not per-prompt."""
    return Task(
        dataset=MemoryDataset([Sample(input="modelray audit", target="PASS")]),
        solver=run_gate(base, tuned, config, out, device, dtype),
        scorer=gate_verdict(),
    )

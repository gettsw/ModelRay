import asyncio

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import Task, eval  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.model import GenerateConfig, get_model  # noqa: E402
from inspect_ai.solver import generate  # noqa: E402

from model_ray.inspect_provider import AUDITORS  # noqa: E402

CFG = GenerateConfig(max_tokens=8)


def test_registered_auditor_is_shared_and_matches_direct_generation(make_auditor):
    aud = make_auditor()
    AUDITORS["tiny-shared"] = aud
    model = get_model("modelray/tiny-shared", config=CFG)

    out = asyncio.run(model.generate("Hello"))

    assert model.api.auditor is aud  # probes and Inspect see the same hooked model
    # no chat template -> "role: text" lines; completion is exactly the new tokens
    assert out.completion == aud.generate(["user: Hello\n"], max_new_tokens=8)[0]
    assert out.usage.output_tokens == 8 and out.stop_reason == "max_tokens"


def test_eval_loads_local_checkpoint_by_name(make_auditor, tmp_path):
    from transformers import GPT2LMHeadModel

    aud = make_auditor()  # only for its config + tokenizer: a bridged model can't be saved
    GPT2LMHeadModel(aud.model.original_model.config).save_pretrained(tmp_path)
    aud.model.tokenizer.save_pretrained(tmp_path)
    name = tmp_path.as_posix()

    [log] = eval(
        Task(dataset=[Sample(input="Hi")], solver=generate()),
        model=f"modelray/{name}", model_args={"dtype": "float32"}, max_tokens=8,
        log_dir=str(tmp_path / "logs"), display="none",
    )

    assert log.status == "success"
    loaded = AUDITORS[name]
    assert loaded is not aud and loaded.chat_template is False  # tiny tokenizer has no template
    assert log.samples[0].output.completion == loaded.generate(["user: Hi\n"], max_new_tokens=8)[0]

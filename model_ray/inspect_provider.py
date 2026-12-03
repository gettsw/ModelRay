"""Inspect AI model provider: ``--model modelray/<hf-id-or-local-dir>``.

Runs a TransformerBridge in-process through ``ModelAuditor``. Inspect finds it via the
``inspect_ai`` entry point in pyproject.toml, so Inspect itself needs no changes (its
built-in ``transformer_lens`` provider only accepts HookedTransformer, which TL 4 removed).

Loaded auditors live in ``AUDITORS`` under the model name, so Inspect's generation and
ModelRay's activation probes share one hooked model:

    from model_ray.inspect_provider import AUDITORS
    AUDITORS["tuned"] = ModelAuditor(bridge, chat_template=True)   # optional: pre-built
    model = get_model("modelray/tuned")                            # same instance
    AUDITORS["tuned"].cache(prompts, hooks)                        # probes, same weights

Register pre-built models this way rather than passing them in ``model_args``: Inspect's
model memoization serializes ``model_args`` to JSON and drops objects, so two different
in-process models with otherwise equal args would collide on one cached Model.

Model args (``-M key=value``) go to ``ModelAuditor.from_pretrained``: device, dtype,
revision, processing, chat_template (default: on when the tokenizer has one).
"""

from __future__ import annotations

from typing import Any

import anyio
import torch
from inspect_ai.model import ChatMessage, GenerateConfig, ModelAPI, ModelOutput, ModelUsage, modelapi
from inspect_ai.tool import ToolChoice, ToolInfo

from model_ray.core.orchestrator import ModelAuditor

AUDITORS: dict[str, ModelAuditor] = {}
DEFAULT_MAX_TOKENS = 512


@modelapi(name="modelray")
class ModelRayAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)
        if model_name not in AUDITORS:
            aud = ModelAuditor.from_pretrained(model_name, **model_args)
            if "chat_template" not in model_args:
                aud.chat_template = getattr(aud.model.tokenizer, "chat_template", None) is not None
            AUDITORS[model_name] = aud
        self.auditor = AUDITORS[model_name]

    def max_connections(self) -> int:
        return 1  # one in-process model: generate calls run one at a time

    async def generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> ModelOutput:
        # off the event loop, so other samples' scorers/solvers keep running
        return await anyio.to_thread.run_sync(self._generate, input, config)

    @torch.no_grad()
    def _generate(self, input: list[ChatMessage], config: GenerateConfig) -> ModelOutput:
        aud, model = self.auditor, self.auditor.model
        for m in input:
            if not isinstance(m.content, str) and any(c.type not in ("text", "reasoning") for c in m.content):
                raise NotImplementedError("modelray provider supports text content only")
        if aud.chat_template:
            text = model.tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.text} for m in input], tokenize=False, add_generation_prompt=True
            )
        else:
            text = "".join(f"{m.role}: {m.text}\n" for m in input)
        toks = model.to_tokens(text, prepend_bos=not aud.chat_template)

        max_new = config.max_tokens or DEFAULT_MAX_TOKENS
        sample = bool(config.temperature)  # None / 0 -> greedy
        if sample and config.seed is not None:
            torch.manual_seed(config.seed)
        out = model.generate(
            toks, max_new_tokens=max_new, do_sample=sample, temperature=config.temperature if sample else 1.0,
            top_p=config.top_p, top_k=config.top_k, stop_strings=config.stop_seqs, verbose=False,
        )
        # crop by tokens, not by string length: decode(encode(prompt)) != prompt for many tokenizers
        new = out[0, toks.shape[1] :]
        eos = model.tokenizer.eos_token_id
        stopped = len(new) < max_new or (eos is not None and bool((new == eos).any()))
        output = ModelOutput.from_content(
            self.model_name,
            model.tokenizer.decode(new, skip_special_tokens=True),
            stop_reason="stop" if stopped else "max_tokens",
        )
        output.usage = ModelUsage(input_tokens=toks.shape[1], output_tokens=len(new), total_tokens=toks.shape[1] + len(new))
        return output

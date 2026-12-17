"""Local causal-LM generation with an optionally attached, verified LoRA adapter.

One base model is loaded once; the baseline uses ``disable_adapter()`` so both
systems share byte-identical base weights. Greedy decoding keeps runs repeatable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from .prompts import inference_prompt


class TextGenerator(Protocol):
    """What the pipeline needs; real and fake generators both satisfy it."""

    def generate(self, question: str, evidence: str, *, use_adapter: bool) -> Generation: ...


@dataclass(frozen=True)
class Generation:
    text: str
    new_tokens: int
    seconds: float


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device) -> torch.dtype:
    # bf16 on CUDA; fp32 on MPS/CPU where half precision is slower or unstable for training.
    return torch.bfloat16 if device.type == "cuda" else torch.float32


class LocalGenerator:
    def __init__(
        self,
        model_name: str,
        revision: str | None,
        *,
        adapter_path: Path | None,
        max_prompt_tokens: int,
        max_new_tokens: int,
        offline: bool = False,
    ) -> None:
        self.device = pick_device()
        common = {"trust_remote_code": False, "local_files_only": offline}
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_name, revision=revision, **common
        )
        model: Any = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            dtype=pick_dtype(self.device),
            use_safetensors=True,
            **common,
        )
        self.has_adapter = adapter_path is not None
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
        self.model = model.to(self.device).eval()
        self.max_prompt_tokens, self.max_new_tokens = max_prompt_tokens, max_new_tokens

    @torch.inference_mode()
    def generate(self, question: str, evidence: str, *, use_adapter: bool) -> Generation:
        if use_adapter and not self.has_adapter:
            raise RuntimeError("adapter requested but none loaded")
        prompt = inference_prompt(self.tokenizer, question, evidence)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        n_prompt = int(enc["input_ids"].shape[1])
        if n_prompt > self.max_prompt_tokens:
            raise ValueError(f"prompt is {n_prompt} tokens > limit {self.max_prompt_tokens}")
        start = time.perf_counter()
        kwargs = {
            **enc,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if self.has_adapter and not use_adapter:
            with self.model.disable_adapter():
                out = self.model.generate(**kwargs)
        else:
            out = self.model.generate(**kwargs)
        if self.device.type == "mps":
            torch.mps.synchronize()
        seconds = time.perf_counter() - start
        new = out[0][n_prompt:]
        text = str(self.tokenizer.decode(new, skip_special_tokens=True)).strip()
        return Generation(text=text, new_tokens=int(new.shape[0]), seconds=seconds)

"""Real LoRA / DoRA training with the practices that matter at small scale:
completion-only loss, deterministic seeding, held-out validation loss, early
stopping with best-checkpoint restore, cosine schedule + warmup, gradient
clipping, explicit length errors (never silent truncation) and a signed
provenance manifest.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from .config import Settings
from .data import load_training_all
from .generation import pick_device, pick_dtype
from .prompts import inference_prompt, training_text
from .provenance import write_manifest
from .schemas import TrainingExample
from .security import sha256_bytes


def split_examples(
    examples: list[TrainingExample], val_fraction: float, seed: int
) -> tuple[list[TrainingExample], list[TrainingExample]]:
    """Deterministic split keyed on (seed, id) so it survives reordering."""

    if val_fraction <= 0 or len(examples) < 10:
        return examples, []
    ranked = sorted(examples, key=lambda e: sha256_bytes(f"{seed}:{e.id}".encode()))
    n_val = max(1, round(len(ranked) * val_fraction))
    return ranked[n_val:], ranked[:n_val]


def encode(tok: PreTrainedTokenizerBase, ex: TrainingExample, max_len: int) -> dict[str, list[int]]:
    full = tok(training_text(tok, ex), add_special_tokens=False)["input_ids"]
    prompt = tok(inference_prompt(tok, ex.question, ex.context), add_special_tokens=False)[
        "input_ids"
    ]
    if len(full) > max_len:
        raise ValueError(
            f"{ex.id}: {len(full)} tokens > MAX_SEQUENCE_LENGTH={max_len}; shorten or raise the limit"
        )
    if full[: len(prompt)] != prompt:
        raise ValueError(
            f"{ex.id}: prompt is not a prefix of the training text (template mismatch)"
        )
    labels = [-100] * len(prompt) + full[len(prompt) :]
    return {"input_ids": full, "labels": labels}


def _collate(pad_id: int) -> Any:
    def fn(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), pad_id)
        lab = torch.full((len(batch), width), -100)
        att = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n], lab[i, :n], att[i, :n] = (
                torch.tensor(b["input_ids"]),
                torch.tensor(b["labels"]),
                1,
            )
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    return fn


@torch.no_grad()
def _val_loss(model: torch.nn.Module, loader: DataLoader[Any], device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        n = int((batch["labels"][:, 1:] != -100).sum())
        total += float(model(**batch).loss) * n
        count += n
    return total / max(count, 1)


def train_adapter(
    settings: Settings, *, seed: int | None = None, out_dir: Path | None = None
) -> dict[str, Any]:
    seed = settings.random_seed if seed is None else seed
    out = settings.resolve(out_dir or settings.adapter_path)
    set_seed(seed)
    torch.use_deterministic_algorithms(
        False
    )  # MPS lacks some deterministic kernels; seeds still fixed
    device = pick_device()

    common = {
        "trust_remote_code": False,
        "local_files_only": settings.offline,
    }
    tok = AutoTokenizer.from_pretrained(
        settings.base_model, revision=settings.base_model_revision, **common
    )
    model: Any = AutoModelForCausalLM.from_pretrained(
        settings.base_model,
        revision=settings.base_model_revision,
        dtype=pick_dtype(device),
        use_safetensors=True,
        **common,
    )
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=settings.target_modules,
        use_dora=settings.use_dora,
        use_rslora=settings.use_rslora,
    )
    model = get_peft_model(model, cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    examples, blob = load_training_all(settings)
    train_ex, val_ex = split_examples(examples, settings.val_fraction, seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc_train = [encode(tok, e, settings.max_sequence_length) for e in train_ex]
    enc_val = [encode(tok, e, settings.max_sequence_length) for e in val_ex]
    gen = torch.Generator().manual_seed(seed)
    train_dl: DataLoader[Any] = DataLoader(
        enc_train,  # type: ignore[arg-type]
        batch_size=settings.batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=_collate(pad),
    )
    val_dl: DataLoader[Any] | None = (
        DataLoader(enc_val, batch_size=settings.batch_size, collate_fn=_collate(pad))  # type: ignore[arg-type]
        if enc_val
        else None
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    steps = max(1, (len(train_dl) * settings.train_epochs) // settings.grad_accum_steps)
    sched = get_cosine_schedule_with_warmup(opt, int(steps * settings.warmup_ratio), steps)

    history: list[dict[str, float]] = []
    best, best_state, bad = float("inf"), None, 0
    t0 = time.perf_counter()
    for epoch in range(1, settings.train_epochs + 1):
        model.train()
        random.seed(seed + epoch)
        run, ntok = 0.0, 0
        for i, batch in enumerate(train_dl, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            n = int((batch["labels"][:, 1:] != -100).sum())
            loss = model(**batch).loss
            (loss / settings.grad_accum_steps).backward()
            run, ntok = run + float(loss.detach()) * n, ntok + n
            if i % settings.grad_accum_steps == 0 or i == len(train_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        row = {"epoch": epoch, "train_loss": run / max(ntok, 1), "lr": sched.get_last_lr()[0]}
        if val_dl:
            row["val_loss"] = _val_loss(model, val_dl, device)
            if row["val_loss"] < best - 1e-4:
                best, bad = row["val_loss"], 0
                best_state = copy.deepcopy(
                    {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}
                )
                row["best"] = 1.0
            else:
                bad += 1
        history.append(row)
        if val_dl and bad >= settings.early_stopping_patience:
            break
    if best_state is not None:
        set_peft_model_state_dict(model, best_state)

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    seconds = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "training_sha256": sha256_bytes(blob),
        "seed": seed,
        "device": device.type,
        "lora": {
            "rank": settings.lora_rank,
            "alpha": settings.lora_alpha,
            "dropout": settings.lora_dropout,
            "targets": settings.target_modules,
            "dora": settings.use_dora,
            "rslora": settings.use_rslora,
        },
        "hyper": {
            "epochs_planned": settings.train_epochs,
            "epochs_run": len(history),
            "lr": settings.learning_rate,
            "batch_size": settings.batch_size,
            "grad_accum": settings.grad_accum_steps,
            "warmup_ratio": settings.warmup_ratio,
            "max_grad_norm": settings.max_grad_norm,
            "max_sequence_length": settings.max_sequence_length,
        },
        "data": {"train": len(train_ex), "val": len(val_ex)},
        "params": {
            "trainable": trainable,
            "total": total,
            "trainable_pct": round(100 * trainable / total, 4),
        },
        "best_val_loss": None if best == float("inf") else best,
        "history": history,
        "train_seconds": round(seconds, 2),
    }
    write_manifest(out, summary)
    (out / "history.jsonl").write_text("\n".join(json.dumps(h) for h in history) + "\n")
    return summary

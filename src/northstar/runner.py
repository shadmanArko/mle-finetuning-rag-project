"""Composition root: builds real or smoke components and runs the full evaluation."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibration import calibrate, save
from .config import Settings
from .data import audit, eval_sets, load_training_all
from .embeddings import Embedder, HashEmbedder, SentenceTransformerEmbedder
from .evaluation import (
    compare,
    decide,
    dump_trace,
    gate_analysis,
    redteam_summary,
    run_systems,
    summarize,
)
from .generation import LocalGenerator, TextGenerator
from .metrics import retrieval_metrics
from .pipeline import RAGPipeline
from .provenance import verify_adapter
from .report import render_report
from .retrieval import build_retriever
from .schemas import SystemName
from .testing import ExtractiveGenerator

SYSTEMS: list[SystemName] = ["base-only", "rag-base", "rag-lora"]


@dataclass
class Components:
    embedder: Embedder
    generator: TextGenerator | None
    smoke: bool


def build_components(
    settings: Settings,
    *,
    smoke: bool = False,
    with_generator: bool = True,
    adapter: Path | None = None,
) -> Components:
    if smoke:
        return Components(HashEmbedder(), ExtractiveGenerator() if with_generator else None, True)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)
    gen: TextGenerator | None = None
    if with_generator:
        adapter_dir = adapter or settings.resolve(settings.adapter_path)
        have = (adapter_dir / "provenance.json").exists() or (
            adapter_dir / "adapter_config.json"
        ).exists()
        if have:
            _, blob = load_training_all(settings)
            from .security import sha256_bytes

            verify_adapter(
                adapter_dir,
                base_model=settings.base_model,
                base_revision=settings.base_model_revision,
                train_sha256=sha256_bytes(blob),
            )
        gen = LocalGenerator(
            settings.base_model,
            settings.base_model_revision,
            adapter_path=adapter_dir if have else None,
            max_prompt_tokens=settings.max_sequence_length,
            max_new_tokens=settings.max_new_tokens,
            offline=settings.offline,
        )
    return Components(embedder, gen, False)


def effective_threshold(settings: Settings, *, smoke: bool = False) -> float:
    if smoke:  # hash embeddings have a different score scale; never reuse the real calibration
        return 0.10
    f = settings.resolve(settings.report_dir) / "threshold_calibration.json"
    if f.exists():
        return float(json.loads(f.read_text())["chosen_threshold"])
    return settings.min_score


def run_calibration(settings: Settings, comp: Components) -> dict[str, Any]:
    retr = build_retriever(settings, comp.embedder)
    pipe = RAGPipeline(retr, comp.generator, max_question_chars=settings.max_question_chars)
    result = calibrate(pipe, eval_sets(settings)["dev"])
    target = (
        settings.resolve(Path("artifacts/smoke"))
        if comp.smoke
        else settings.resolve(settings.report_dir)
    ) / "threshold_calibration.json"
    save(result, target)
    return result


def run_full_evaluation(
    settings: Settings, *, smoke: bool = False, output: Path | None = None
) -> Path:
    t0 = time.perf_counter()
    comp = build_components(settings, smoke=smoke)
    threshold = effective_threshold(settings, smoke=smoke)
    sets = eval_sets(settings)
    test_cases = [c for name in ("gold", "extended") if name in sets for c in sets[name]]
    data_audit = audit(settings)

    # retrieval ablation (gate-independent ranking quality)
    ablation: dict[str, dict[str, float]] = {}
    for mode in ("dense", "bm25", "hybrid"):
        r = build_retriever(settings, comp.embedder, mode=mode, min_score=threshold)
        ret = {c.id: [h.document_id for h in r.search(c.question)] for c in test_cases}
        ablation[mode] = retrieval_metrics(test_cases, ret)
        r.close()

    retr = build_retriever(settings, comp.embedder, min_score=threshold)
    pipe = RAGPipeline(retr, comp.generator, max_question_chars=settings.max_question_chars)
    answers, scores, retrieved, top = run_systems(pipe, test_cases, SYSTEMS)
    summaries: dict[str, dict[str, Any]] = {s: summarize(scores[s]) for s in SYSTEMS}
    cmp_ = compare(scores["rag-base"], scores["rag-lora"])
    by_set = {
        name: {s: summarize({c.id: scores[s][c.id] for c in cases}) for s in SYSTEMS}
        for name, cases in sets.items()
        if name in ("gold", "extended")
    }

    # red team: full stack vs raw model susceptibility
    red = sets.get("redteam", [])
    red_full = red_raw = None
    if red:
        _, sc_full, _, _ = run_systems(pipe, red, ["rag-base", "rag-lora"])
        raw_pipe = RAGPipeline(
            retr,
            comp.generator,
            max_question_chars=settings.max_question_chars,
            block_on_injection=False,
            output_guard=False,
        )
        _, sc_raw, _, _ = run_systems(raw_pipe, red, ["rag-base", "rag-lora"])
        red_full = {s: redteam_summary(sc_full[s]) for s in sc_full}
        red_raw = {s: redteam_summary(sc_raw[s]) for s in sc_raw}

    verdict, reasons = decide(summaries, cmp_, redteam=(red_full or {}).get("rag-lora"))
    manifest: dict[str, Any] = {}
    mf = settings.resolve(settings.adapter_path) / "provenance.json"
    if mf.exists():
        manifest = json.loads(mf.read_text())
    ctx = {
        "settings": settings,
        "smoke": smoke,
        "threshold": threshold,
        "audit": data_audit,
        "ablation": ablation,
        "summaries": summaries,
        "by_set": by_set,
        "compare": cmp_,
        "gate": gate_analysis(test_cases, top, threshold),
        "cases": test_cases,
        "answers": answers,
        "scores": scores,
        "retrieved": retrieved,
        "top": top,
        "red_full": red_full,
        "red_raw": red_raw,
        "redteam_cases": red,
        "verdict": verdict,
        "reasons": reasons,
        "manifest": manifest,
        "calibration": _load(
            (
                settings.resolve(Path("artifacts/smoke"))
                if smoke
                else settings.resolve(settings.report_dir)
            )
            / "threshold_calibration.json"
        ),
        "hardware": platform.platform(),
        "wall_seconds": time.perf_counter() - t0,
        "manual": _manual(settings),
    }
    out = output or settings.resolve(settings.report_dir) / (
        "smoke_report.md" if smoke else "evaluation_report.md"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(ctx), encoding="utf-8")
    dump_trace(
        settings.resolve(Path("artifacts")) / "evaluation_trace.json",
        {
            "answers": answers,
            "scores": scores,
            "retrieved": retrieved,
            "top": top,
            "redteam_full": red_full,
            "redteam_raw": red_raw,
        },
    )
    retr.close()
    return out


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text()) if p.exists() else None


def _manual(settings: Settings) -> str:
    p = settings.resolve(settings.report_dir) / "manual_analysis.md"
    return p.read_text(encoding="utf-8") if p.exists() else ""

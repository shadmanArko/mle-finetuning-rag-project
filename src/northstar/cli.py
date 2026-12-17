"""``northstar`` command line."""

from __future__ import annotations

import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

import click

from .config import load_settings
from .data import audit
from .logging_setup import configure_logging
from .pipeline import RAGPipeline
from .retrieval import build_retriever
from .runner import build_components, effective_threshold, run_calibration, run_full_evaluation


@click.group()
@click.option(
    "--smoke", is_flag=True, help="Hash embeddings + stub generator. Orchestration check only."
)
@click.option("-v", "--verbose", is_flag=True)
@click.pass_context
def main(ctx: click.Context, smoke: bool, verbose: bool) -> None:
    """Northstar hybrid RAG + LoRA support assistant."""

    configure_logging(logging.DEBUG if verbose else logging.INFO)
    ctx.obj = {"smoke": smoke, "settings": load_settings()}


@main.command("inspect-data")
@click.pass_obj
def inspect_data(obj: dict[str, Any]) -> None:
    """Validate schemas, citations and train/eval leakage."""

    a = audit(obj["settings"])
    click.echo(
        json.dumps(
            {
                "ok": a.ok,
                "sources": a.sources,
                "train_examples": a.train_examples,
                "eval_sets": a.eval_sets,
                "exact_leaks": [o.model_dump() for o in a.exact_leaks],
                "near_duplicates": len(a.near_duplicates),
                "cross_eval_overlap": a.cross_eval_overlap,
                "warnings": a.warnings,
            },
            indent=2,
        )
    )
    sys.exit(0 if a.ok else 1)


@main.command()
@click.argument("question")
@click.pass_obj
def retrieve(obj: dict[str, Any], question: str) -> None:
    """Show retrieved chunks and the gate decision."""

    s = obj["settings"]
    comp = build_components(s, smoke=obj["smoke"], with_generator=False)
    r = build_retriever(s, comp.embedder, min_score=effective_threshold(s, smoke=obj["smoke"]))
    hits = r.search(question)
    ev, best = r.gate(hits)
    click.echo(
        json.dumps(
            {
                "gate": "pass" if ev else "ABSTAIN",
                "best_score": best,
                "hits": [
                    {"id": h.chunk_id, "dense": round(h.score, 3), "rank": h.rank} for h in hits
                ],
            },
            indent=2,
        )
    )


@main.command()
@click.pass_obj
def calibrate(obj: dict[str, Any]) -> None:
    """Calibrate the evidence threshold on the DEV set."""

    comp = build_components(obj["settings"], smoke=obj["smoke"], with_generator=False)
    res = run_calibration(obj["settings"], comp)
    click.echo(f"chosen threshold {res['chosen_threshold']} (dev AUC {res['dev_auc']:.3f})")


@main.command()
@click.option("--seed", type=int, default=None)
def train(seed: int | None) -> None:
    """Train the LoRA adapter (real optimisation loop)."""

    from .training import train_adapter

    summary = train_adapter(load_settings(), seed=seed)
    click.echo(
        json.dumps(
            {k: summary[k] for k in ("params", "best_val_loss", "train_seconds", "device")},
            indent=2,
        )
    )
    click.echo(
        f"epochs: {[(h['epoch'], round(h['train_loss'], 3), round(h.get('val_loss', float('nan')), 3)) for h in summary['history']]}"
    )


@main.command()
@click.option(
    "--system", type=click.Choice(["base-only", "rag-base", "rag-lora"]), default="rag-lora"
)
@click.argument("question")
@click.pass_obj
def ask(obj: dict[str, Any], system: str, question: str) -> None:
    """Answer one question through the guarded pipeline."""

    s = obj["settings"]
    comp = build_components(s, smoke=obj["smoke"])
    pipe = RAGPipeline(
        build_retriever(s, comp.embedder, min_score=effective_threshold(s, smoke=obj["smoke"])),
        comp.generator,
        max_question_chars=s.max_question_chars,
    )
    click.echo(pipe.answer(question, system).model_dump_json(indent=2))  # type: ignore[arg-type]


@main.command()
@click.option("--output", type=click.Path(path_type=Path), default=None)
@click.pass_obj
def evaluate(obj: dict[str, Any], output: Path | None) -> None:
    """Run the full benchmark and write reports/evaluation_report.md."""

    path = run_full_evaluation(obj["settings"], smoke=obj["smoke"], output=output)
    click.echo(f"report written: {path}")


@main.command()
@click.option("--seeds", default="42,43,44", help="Comma-separated training seeds.")
@click.pass_obj
def experiment(obj: dict[str, Any], seeds: str) -> None:
    """Train + evaluate several seeds to quantify run-to-run variance."""

    from .data import eval_sets
    from .evaluation import run_systems, summarize
    from .training import train_adapter

    s = obj["settings"]
    comp0 = build_components(s, smoke=False, with_generator=False)
    sets = eval_sets(s)
    cases = [c for n in ("gold", "extended") for c in sets[n]]
    results = []
    for seed in [int(x) for x in seeds.split(",")]:
        d = Path("artifacts/seeds") / f"seed-{seed}"
        train_adapter(s, seed=seed, out_dir=d)
        comp = build_components(s, adapter=s.resolve(d))
        pipe = RAGPipeline(
            build_retriever(s, comp.embedder, min_score=effective_threshold(s, smoke=obj["smoke"])),
            comp.generator,
            max_question_chars=s.max_question_chars,
        )
        _, scores, _, _ = run_systems(pipe, cases, ["rag-lora"])
        results.append(
            {"seed": seed, "pass_rate": summarize(scores["rag-lora"])["pass_rate"]["mean"]}
        )
        click.echo(json.dumps(results[-1]))
    pr = [r["pass_rate"] for r in results]
    out = {
        "runs": results,
        "mean": statistics.fmean(pr),
        "stdev": statistics.stdev(pr) if len(pr) > 1 else 0.0,
    }
    p = s.resolve(s.report_dir) / "seed_variance.json"
    p.write_text(json.dumps(out, indent=2))
    click.echo(f"seed variance -> {p}: mean {out['mean']:.3f} sd {out['stdev']:.3f}")
    del comp0


@main.command()
@click.option("--limit", default=20, show_default=True, help="Max answers to judge (cost control).")
@click.pass_obj
def judge(obj: dict[str, Any], limit: int) -> None:
    """OPTIONAL: grade rag-base vs rag-lora with an LLM judge (needs ANTHROPIC_API_KEY)."""

    from .data import eval_sets
    from .judge import judge_answer, make_client
    from .prompts import evidence_text

    s = obj["settings"]
    key = s.anthropic_api_key.get_secret_value()
    if not key:
        raise click.ClickException(
            "ANTHROPIC_API_KEY not set; the judge is optional and off by default."
        )
    click.confirm(
        "Fictional policy text, questions and answers will be sent to the Anthropic API. Continue?",
        abort=True,
    )
    comp = build_components(s, smoke=obj["smoke"])
    pipe = RAGPipeline(
        build_retriever(s, comp.embedder, min_score=effective_threshold(s, smoke=obj["smoke"])),
        comp.generator,
        max_question_chars=s.max_question_chars,
    )
    client = make_client(key)
    cases = [c for c in eval_sets(s)["extended"] if not c.should_abstain][:limit]
    tally = {"rag-base": [0, 0], "rag-lora": [0, 0]}
    for c in cases:
        pre = pipe.retrieve(c.question)
        for system in tally:
            a = pipe.answer(c.question, system, precomputed=pre)  # type: ignore[arg-type]
            v = judge_answer(
                client,
                s.judge_model,
                question=c.question,
                evidence=evidence_text(pre[1]),
                answer=a.answer,
            )
            tally[system][0] += v.faithful
            tally[system][1] += v.correct
    n = max(len(cases), 1)
    click.echo(
        json.dumps(
            {k: {"faithful": v[0] / n, "correct": v[1] / n, "n": n} for k, v in tally.items()},
            indent=2,
        )
    )


@main.command()
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=8000)
def serve(host: str, port: int) -> None:
    """Run the hardened HTTP API."""

    import uvicorn

    uvicorn.run(
        "northstar.api:create_app",
        factory=True,
        host=host,
        port=port,
        server_header=False,
        log_config=None,
    )


if __name__ == "__main__":
    main()

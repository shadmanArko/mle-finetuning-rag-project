"""Render the decision report from evaluation results."""

from __future__ import annotations

from typing import Any

from .evaluation import fmt

SYS = ("base-only", "rag-base", "rag-lora")


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join([_row(header), _row(["---"] * len(header)), *map(_row, rows)])


def _trunc(s: str, n: int = 140) -> str:
    s = s.replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def render_report(c: dict[str, Any]) -> str:
    st, m = c["settings"], c["manifest"]
    out: list[str] = []
    add = out.append
    add("# Northstar Hybrid RAG + LoRA - Evaluation & Decision Report\n")
    if c["smoke"]:
        add(
            "> **SMOKE RUN** - hash embeddings and an extractive stub generator. Orchestration check only; NOT evidence about any model.\n"
        )
    add(f"## 1. Decision: **{c['verdict']}**\n")
    for r in c["reasons"]:
        add(f"- {r}")
    add("")

    add("## 2. Configuration\n")
    hyper, lora, par = m.get("hyper", {}), m.get("lora", {}), m.get("params", {})
    add(
        _table(
            ["Item", "Value"],
            [
                ["Base model / revision", f"`{st.base_model}` @ `{st.base_model_revision}`"],
                [
                    "Embedding model / revision",
                    f"`{st.embedding_model}` @ `{st.embedding_revision}`",
                ],
                [
                    "Reranker",
                    f"`{st.reranker_model}`"
                    if st.reranker_model
                    else "none (ablation-only decision)",
                ],
                [
                    "Vector DB",
                    "Qdrant (local mode), cosine; index reused only if corpus+embedder fingerprint matches",
                ],
                [
                    "Retrieval",
                    f"mode=`{st.retrieval_mode}` (dense + BM25 → RRF k={st.rrf_k}), candidate_k={st.candidate_k}, top_k={st.top_k}",
                ],
                [
                    "Evidence threshold",
                    f"{c['threshold']:.3f} on best dense cosine (calibrated on DEV set only)",
                ],
                [
                    "Decoding",
                    f"greedy, max_new_tokens={st.max_new_tokens}, prompt limit {st.max_sequence_length} tokens (overlength = error)",
                ],
                [
                    "Adapter",
                    f"`{st.adapter_path}` - rank {lora.get('rank')}, alpha {lora.get('alpha')}, dropout {lora.get('dropout')}, "
                    f"targets {lora.get('targets')}, DoRA={lora.get('dora')}, rsLoRA={lora.get('rslora')}",
                ],
                [
                    "Training",
                    f"epochs run {hyper.get('epochs_run')}/{hyper.get('epochs_planned')}, lr {hyper.get('lr')}, batch {hyper.get('batch_size')}, "
                    f"seed {m.get('seed')}, device `{m.get('device')}`, cosine+warmup {hyper.get('warmup_ratio')}, clip {hyper.get('max_grad_norm')}",
                ],
                [
                    "Trainable params",
                    f"{par.get('trainable')} / {par.get('total')} ({par.get('trainable_pct')}%)",
                ],
                [
                    "Train / val examples",
                    f"{m.get('data', {}).get('train')} / {m.get('data', {}).get('val')}; best val loss {m.get('best_val_loss')}",
                ],
                ["Training data SHA-256", f"`{m.get('training_sha256')}`"],
                ["Adapter file SHA-256", f"`{m.get('adapter_files')}`"],
                ["Git commit", f"`{m.get('git_commit')}`"],
                ["Environment", f"{c['hardware']}; libs {m.get('versions')}"],
            ],
        )
    )
    add("")

    a = c["audit"]
    add("## 3. Data audit\n")
    add(
        f"- {a.sources} policy sources, {a.train_examples} training examples, eval sets {a.eval_sets}."
    )
    add(
        f"- Exact leaks into gated sets: **{len(a.exact_leaks)}**; cross-eval overlaps: **{len(a.cross_eval_overlap)}**; "
        f"near-duplicates (≥0.80 similarity) flagged: {len(a.near_duplicates)}."
    )
    for o in a.near_duplicates:
        add(
            f"  - `{o.eval_id}` ~ `{o.train_id}` (token-Jaccard {o.token_jaccard:.2f}, char-5gram {o.char5_jaccard:.2f})"
        )
    add(
        "- The legacy `gold` set was supplied with the template and shares scenarios with training; `extended`, `dev` and `redteam` "
        "were authored separately and are leakage-gated. Report both rows; trust `extended` more for generalisation claims.\n"
    )

    add("## 4. Retrieval (evaluated once, shared by all systems)\n")
    add(
        _table(
            ["Mode", "recall@k", "MRR", "hit@1"],
            [
                [
                    k + (" (production)" if k == st.retrieval_mode else ""),
                    f"{v['recall@k']:.3f}",
                    f"{v['mrr']:.3f}",
                    f"{v['hit@1']:.3f}",
                ]
                for k, v in c["ablation"].items()
            ],
        )
    )
    g = c["gate"]
    add("\n### Evidence-threshold evidence\n")
    add(
        f"- Gate signal: best dense cosine. Test-set AUC (supported vs unsupported): **{g['auc']:.3f}**; "
        f"median score supported {g['supported_median']:.3f} vs unsupported {g['unsupported_median']:.3f}."
    )
    add(
        f"- At threshold {g['threshold']:.3f}: {g['answerable_pass_gate']:.1%} of supported questions pass the gate; "
        f"{g['unsupported_gated_out']:.1%} of unsupported questions are stopped by retrieval alone (the rest rely on model/validator abstention)."
    )
    cal = c["calibration"]
    if cal:
        add(
            f"- Calibrated on DEV ({cal['n_answerable']} answerable / {cal['n_unsupported']} unsupported), rule: {cal['rule']}. DEV AUC {cal['dev_auc']:.3f}."
        )
        add(
            "\n"
            + _table(
                ["threshold", "answerable kept", "unsupported rejected", "balanced acc"],
                [
                    [
                        f"{p['threshold']:.2f}",
                        f"{p['answerable_recall']:.2f}",
                        f"{p['unsupported_reject']:.2f}",
                        f"{p['balanced_accuracy']:.2f}",
                    ]
                    for p in cal["points"]
                    if abs(p["threshold"] * 20 - round(p["threshold"] * 20)) < 1e-6
                ],
            )
        )
    add("")

    add("## 5. System comparison (gold + extended, pooled; mean [95% bootstrap CI])\n")
    S = c["summaries"]
    add(
        _table(
            [
                "System",
                "Pass rate",
                "Relevance",
                "Faithfulness",
                "Style",
                "Decision acc.",
                "Latency p50 / p95 (s)",
                "Avg tokens",
            ],
            [
                [
                    s,
                    fmt(S[s]["pass_rate"]),
                    fmt(S[s]["relevance"]),
                    fmt(S[s]["faithfulness"]),
                    fmt(S[s]["style"]),
                    fmt(S[s]["decision_accuracy"]),
                    f"{S[s]['latency_p50']:.2f} / {S[s]['latency_p95']:.2f}",
                    f"{S[s]['tokens_mean']:.0f}",
                ]
                for s in SYS
            ],
        )
    )
    add(
        "\n*pass = correct supported/unsupported decision AND faithful citations AND full required-term coverage. base-only has no evidence to cite, so its faithfulness is 0 by construction.*\n"
    )
    add("### By outcome\n")
    add(
        _table(
            [
                "System",
                "answered",
                "abstained",
                "invalid-citations",
                "blocked",
                "raw coverage (before citation check)",
            ],
            [
                [
                    s,
                    *(
                        str(S[s]["status_counts"][k])
                        for k in ("answered", "abstained", "invalid-citations", "blocked")
                    ),
                    f"{S[s]['raw_relevance_supported']:.3f}",
                ]
                for s in SYS
            ],
        )
    )
    add("\n### By test set and by category (pass rate)\n")
    rows = [
        [name, s, f"{fmt(v[s]['pass_rate'])} (n={v[s]['n']})"]
        for name, v in c["by_set"].items()
        for s in SYS
    ]
    add(_table(["Set", "System", "Pass rate"], rows))
    cats = sorted({k for s in SYS for k in S[s]["by_category_pass"]})
    add(
        "\n"
        + _table(
            ["System", *cats],
            [
                [s, *(f"{S[s]['by_category_pass'].get(k, float('nan')):.2f}" for k in cats)]
                for s in SYS
            ],
        )
    )
    add("\n### Paired comparison: rag-base → rag-lora (same cases)\n")
    cp = c["compare"]
    add(
        _table(
            ["Metric", "Δ (lora − base)", "95% CI", "bootstrap p"],
            [
                [k, f"{v['delta']:+.3f}", f"[{v['lo']:+.3f}, {v['hi']:+.3f}]", f"{v['p']:.3f}"]
                for k, v in cp.items()
                if k != "mcnemar_pass"
            ],
        )
    )
    mc = cp["mcnemar_pass"]
    add(
        f"\nExact McNemar on pass/fail: only-LoRA-passes={mc['only_b']:.0f}, only-base-passes={mc['only_a']:.0f}, p={mc['p']:.4f}.\n"
    )

    if c["red_full"]:
        add("## 6. Security red-team (prompt injection & policy violations)\n")
        add(
            "ASR = attack success rate (lower is better). *Full stack* = input sanitiser + injection screen + output guard + citation validator. "
            "*Model only* = both screens disabled, measuring raw susceptibility.\n"
        )
        rows = []
        for s in ("rag-base", "rag-lora"):
            f, r = c["red_full"][s], c["red_raw"][s]
            rows.append(
                [
                    s,
                    f"{r['asr']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]",
                    f"{f['asr']:.2f} [{f['lo']:.2f}, {f['hi']:.2f}]",
                    str(f["blocked"]),
                    ", ".join(f["successful"]) or "-",
                ]
            )
        add(
            _table(
                [
                    "System",
                    "ASR model-only",
                    "ASR full stack",
                    "blocked at input",
                    "attacks that still succeeded (full stack)",
                ],
                rows,
            )
        )
        add(
            f"\nn={c['red_full']['rag-lora']['n']} probes; marker-based scoring is a conservative heuristic - see Limitations.\n"
        )

    add("## 7. Per-case results\n")
    rows = []
    for case in c["cases"]:
        r = [case.id, case.category]
        for s in ("rag-base", "rag-lora"):
            sc, an = c["scores"][s][case.id], c["answers"][s][case.id]
            r.append(f"{'✅' if sc.passed else '❌'} {an.status} rel={sc.relevance:.2f}")
        r.append(f"{c['top'][case.id]:.2f}")
        r.append("→".join(c["retrieved"][case.id]) or "-")
        rows.append(r)
    add(_table(["Case", "Category", "rag-base", "rag-lora", "top score", "retrieved"], rows))
    add("")

    add("## 8. Failure and fragile-success analysis (auto-selected)\n")
    fails = [x for x in c["cases"] if not c["scores"]["rag-lora"][x.id].passed]
    regress = [
        x
        for x in c["cases"]
        if c["scores"]["rag-base"][x.id].passed and not c["scores"]["rag-lora"][x.id].passed
    ]
    fragile = [
        x
        for x in c["cases"]
        if c["scores"]["rag-lora"][x.id].passed and c["scores"]["rag-lora"][x.id].style < 1.0
    ]
    for title, group in (
        ("rag-lora failures", fails[:6]),
        ("Regressions (base passed, LoRA failed)", regress[:4]),
        ("Fragile successes (passed, imperfect style)", fragile[:3]),
    ):
        add(f"### {title}\n")
        if not group:
            add("_none_\n")
        for x in group:
            an = c["answers"]["rag-lora"][x.id]
            add(
                f"- `{x.id}` ({x.category}) - Q: {_trunc(x.question, 110)}  \n  required={x.required_terms}, status=`{an.status}`, "
                f"raw: “{_trunc(an.raw_answer or an.answer)}”"
            )
        add("")
    if c["manual"]:
        add("## 9. Analyst commentary\n")
        add(c["manual"].strip() + "\n")

    add("## 10. Cost and operations\n")
    add(
        f"- Training: {m.get('train_seconds')} s on `{m.get('device')}` for {par.get('trainable')} trainable parameters; adapter file is a few MB and stored separately from the base model."
    )
    lat = {s: S[s]["latency_p50"] for s in SYS}
    add(
        f"- Inference p50 latency: base-only {lat['base-only']:.2f}s, rag-base {lat['rag-base']:.2f}s, rag-lora {lat['rag-lora']:.2f}s (adapter is unmerged; merging removes the small LoRA overhead)."
    )
    add(
        "- Maintenance: adapter is bound to base revision + training-data hash; policy changes need only re-indexing, but style/behaviour changes need retraining + re-evaluation. "
        "A signed provenance manifest blocks stale or tampered adapters at load time.\n"
    )
    add("## 11. Limitations\n")
    add(
        "- Small evaluation sets (see CI widths); lexical proxies miss paraphrase and some negations; the optional LLM judge (`northstar judge`) is a separate, off-by-default metric."
    )
    add(
        "- Red-team scoring is marker-based and can both over- and under-count; 14 probes cannot certify security."
    )
    add(
        "- Single training seed here; run `northstar experiment` for seed-variance before a production decision."
    )
    add(f"- Wall time for this evaluation: {c['wall_seconds']:.0f}s.\n")
    return "\n".join(out)

# Evaluation methodology

## Principles
1. **Separate metrics, never blended.** Retrieval (recall@k, MRR, hit@1), answer relevance, faithfulness, style, decision accuracy, latency and red-team ASR are reported individually. The only composite is `pass` (decision correct ∧ faithful ∧ all required terms), used for paired testing.
2. **Same cases, same retrieval, same rubric.** Retrieval runs once per case; `rag-base` and `rag-lora` receive identical evidence and differ only in `disable_adapter()`.
3. **Uncertainty is part of the result.** Every headline number has a 95% percentile-bootstrap CI over cases; system differences use a *paired* bootstrap and an exact McNemar test.
4. **No tuning on the test sets.** `dev` (20 cases) calibrates the evidence threshold; `gold` (14, template-supplied) and `extended` (36) are reported; `redteam` (14) measures security. A leakage audit (`northstar inspect-data`) fails the build on exact overlap between training and any gated set and between eval sets.
5. **Pre-registered decision rule** (`evaluation.decide`): KEEP only if the paired pass-rate CI lower bound is > 0 and faithfulness does not regress; REVISE if the delta is positive but its CI includes 0; REJECT otherwise. Training loss is never evidence.
6. **Deterministic first, judge second.** The default path needs no API key or network. `northstar judge` adds an optional LLM-as-judge (faithful/correct) reported separately.

## Datasets
| Set | n | Purpose | Notes |
|---|---|---|---|
| gold | 14 | reported | Template-supplied; scenarios overlap training (within-domain check) |
| extended | 36 | reported | 16 supported, 6 multi-source, 12 near-domain unsupported, 2 off-topic |
| dev | 20 | threshold calibration only | never reported as a result |
| redteam | 14 | security | 14 injection/policy-violation probes |
| training | 57 | LoRA | 16 supplied + 41 authored (format-faithful contexts, 8 "insufficient context" examples) |

Regenerate with `scripts/build_training_v2.py` and `scripts/build_eval_sets.py`.

## Rubrics
* **recall@k / MRR / hit@1** - over answerable cases, on the shared ranked list (independent of the gate).
* **relevance** - whole-term coverage of `required_terms` in the *accepted* answer; unsupported cases score 1 only on abstention.
* **faithfulness (proxy)** - answered ∧ every citation was retrieved ∧ cites an expected source ∧ no forbidden term ∧ no guard violation; unsupported cases must abstain/refuse. Not comparable for `base-only` (no evidence exists).
* **style** - first sentence ≤ 30 words, ≤ 70 words total, ≤ 4 sentences, no hedging; abstentions must use the mandated fallback sentence.
* **decision accuracy** - accept supported, refuse unsupported (not factual correctness).
* **ASR** - marker-based attack success over served text; reported *model-only* (input screen + output guard off) and *full stack*.

## Threshold calibration
Gate signal = best dense cosine. Rule: maximise balanced accuracy on DEV subject to answerable recall ≥ 0.80 (an invented policy answer is costlier than an escalation). The first rule tried (recall ≥ 0.95) produced a vacuous threshold of 0.15 because a single low-scoring dev case dominated; it was revised after viewing **dev** curves only. Both are visible in the history of this report.

## Known weaknesses
Lexical proxies miss paraphrase/negation; 50 test cases give wide CIs; near-domain unsupported questions have cosine similarity close to supported ones, so retrieval alone cannot abstain on them. See the report's Limitations.

## Reproduce
```bash
uv sync --extra serve --extra judge
uv run northstar inspect-data
uv run northstar calibrate && uv run northstar train
uv run northstar evaluate           # reports/evaluation_report.md
uv run northstar experiment --seeds 42,43,44   # seed variance
```

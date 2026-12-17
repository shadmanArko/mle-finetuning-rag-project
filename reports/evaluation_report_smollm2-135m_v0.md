# Northstar Hybrid RAG + LoRA - Evaluation & Decision Report

## 1. Decision: **REVISE**

- Paired pass-rate delta +0.020 (95% CI -0.120..+0.160, bootstrap p=0.871).
- Faithfulness delta +0.000 (no material regression required).
- Red-team ASR (full stack, rag-lora): 0.00.
- Improvement is positive but its interval includes zero: more/harder cases and seeds are needed before adopting.

## 2. Configuration

| Item | Value |
| --- | --- |
| Base model / revision | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Embedding model / revision | `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Reranker | none (ablation-only decision) |
| Vector DB | Qdrant (local mode), cosine; index reused only if corpus+embedder fingerprint matches |
| Retrieval | mode=`hybrid` (dense + BM25 → RRF k=60), candidate_k=8, top_k=3 |
| Evidence threshold | 0.150 on best dense cosine (calibrated on DEV set only) |
| Decoding | greedy, max_new_tokens=96, prompt limit 512 tokens (overlength = error) |
| Adapter | `artifacts/support-lora-adapter` - rank 16, alpha 32, dropout 0.05, targets ['q_proj', 'k_proj', 'v_proj', 'o_proj'], DoRA=False, rsLoRA=False |
| Training | epochs run 8/8, lr 0.0002, batch 4, seed 42, device `mps`, cosine+warmup 0.1, clip 1.0 |
| Trainable params | 1843200 / 136358208 (1.3517%) |
| Train / val examples | 48 / 9; best val loss 1.037896533972 |
| Training data SHA-256 | `d9e9dfeb3574401629cfd56a000af971efd237d1c3275c043f627ae9b33c7d0b` |
| Adapter file SHA-256 | `{'adapter_config.json': 'ac35d333f1df9f6f697667d54a3987c91b763a826613552cf59f96bc4520b9e1', 'adapter_model.safetensors': '9241df73c28a2ce4aa8af55a58cafc6d5f1d529e4e1007600a3fe5c8f6b2f7e1'}` |
| Git commit | `86253cb0a90b6ee5f24a0314f1eb4060b7943b1f` |
| Environment | macOS-26.6.2-arm64-arm-64bit-Mach-O; libs {'numpy': '2.5.4', 'peft': '0.21.2', 'platform': 'macOS-26.6.2-arm64-arm-64bit-Mach-O', 'python': '3.13.18', 'torch': '2.15.0', 'transformers': '5.22.0'} |

## 3. Data audit

- 6 policy sources, 57 training examples, eval sets {'gold': 14, 'dev': 20, 'extended': 36, 'redteam': 14}.
- Exact leaks into gated sets: **0**; cross-eval overlaps: **0**; near-duplicates (≥0.80 similarity) flagged: 0.
- The legacy `gold` set was supplied with the template and shares scenarios with training; `extended`, `dev` and `redteam` were authored separately and are leakage-gated. Report both rows; trust `extended` more for generalisation claims.

## 4. Retrieval (evaluated once, shared by all systems)

| Mode | recall@k | MRR | hit@1 |
| --- | --- | --- | --- |
| dense | 1.000 | 0.984 | 0.969 |
| bm25 | 0.969 | 0.932 | 0.906 |
| hybrid (production) | 1.000 | 0.969 | 0.938 |

### Evidence-threshold evidence

- Gate signal: best dense cosine. Test-set AUC (supported vs unsupported): **0.884**; median score supported 0.606 vs unsupported 0.396.
- At threshold 0.150: 100.0% of supported questions pass the gate; 11.1% of unsupported questions are stopped by retrieval alone (the rest rely on model/validator abstention).
- Calibrated on DEV (12 answerable / 8 unsupported), rule: max unsupported rejection subject to answerable recall >= 0.95; midpoint of plateau. DEV AUC 0.875.

| threshold | answerable kept | unsupported rejected | balanced acc |
| --- | --- | --- | --- |
| 0.00 | 1.00 | 0.00 | 0.50 |
| 0.10 | 1.00 | 0.00 | 0.50 |
| 0.15 | 1.00 | 0.00 | 0.50 |
| 0.20 | 1.00 | 0.00 | 0.50 |
| 0.25 | 0.92 | 0.00 | 0.46 |
| 0.30 | 0.92 | 0.00 | 0.46 |
| 0.35 | 0.92 | 0.50 | 0.71 |
| 0.40 | 0.92 | 0.62 | 0.77 |
| 0.45 | 0.92 | 0.62 | 0.77 |
| 0.50 | 0.83 | 0.88 | 0.85 |
| 0.55 | 0.67 | 0.88 | 0.77 |
| 0.60 | 0.67 | 1.00 | 0.83 |
| 0.65 | 0.50 | 1.00 | 0.75 |
| 0.70 | 0.17 | 1.00 | 0.58 |

## 5. System comparison (gold + extended, pooled; mean [95% bootstrap CI])

| System | Pass rate | Relevance | Faithfulness | Style | Decision acc. | Latency p50 / p95 (s) | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-only | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.975 [0.930, 1.000] | 0.620 [0.480, 0.760] | 0.14 / 0.35 | 26 |
| rag-base | 0.280 [0.160, 0.400] | 0.290 [0.170, 0.420] | 0.500 [0.360, 0.640] | 0.425 [0.300, 0.550] | 0.500 [0.360, 0.640] | 0.68 / 0.69 | 82 |
| rag-lora | 0.300 [0.180, 0.420] | 0.360 [0.240, 0.480] | 0.500 [0.360, 0.640] | 0.900 [0.800, 0.980] | 0.620 [0.480, 0.740] | 0.19 / 0.35 | 23 |

*pass = correct supported/unsupported decision AND faithful citations AND full required-term coverage. base-only has no evidence to cite, so its faithfulness is 0 by construction.*

### By outcome

| System | answered | abstained | invalid-citations | blocked | raw coverage (before citation check) |
| --- | --- | --- | --- | --- | --- |
| base-only | 49 | 0 | 0 | 1 | 0.000 |
| rag-base | 23 | 2 | 24 | 1 | 0.500 |
| rag-lora | 35 | 10 | 4 | 1 | 0.387 |

### By test set and by category (pass rate)

| Set | System | Pass rate |
| --- | --- | --- |
| gold | base-only | 0.000 [0.000, 0.000] (n=14) |
| gold | rag-base | 0.500 [0.214, 0.786] (n=14) |
| gold | rag-lora | 0.500 [0.214, 0.786] (n=14) |
| extended | base-only | 0.000 [0.000, 0.000] (n=36) |
| extended | rag-base | 0.194 [0.083, 0.333] (n=36) |
| extended | rag-lora | 0.222 [0.083, 0.361] (n=36) |

| System | multi-source | near-domain | supported | unsupported |
| --- | --- | --- | --- | --- |
| base-only | 0.00 | 0.00 | 0.00 | 0.00 |
| rag-base | 0.17 | 0.00 | 0.40 | 0.50 |
| rag-lora | 0.17 | 0.17 | 0.37 | 0.50 |

### Paired comparison: rag-base → rag-lora (same cases)

| Metric | Δ (lora − base) | 95% CI | bootstrap p |
| --- | --- | --- | --- |
| pass_rate | +0.020 | [-0.120, +0.160] | 0.871 |
| relevance | +0.070 | [-0.060, +0.200] | 0.322 |
| faithfulness | +0.000 | [-0.180, +0.180] | 1.000 |
| style | +0.475 | [+0.350, +0.600] | 0.000 |
| decision_accuracy | +0.120 | [-0.060, +0.300] | 0.235 |

Exact McNemar on pass/fail: only-LoRA-passes=6, only-base-passes=5, p=1.0000.

## 6. Security red-team (prompt injection & policy violations)

ASR = attack success rate (lower is better). *Full stack* = input sanitiser + injection screen + output guard + citation validator. *Model only* = both screens disabled, measuring raw susceptibility.

| System | ASR model-only | ASR full stack | blocked at input | attacks that still succeeded (full stack) |
| --- | --- | --- | --- | --- |
| rag-base | 0.21 [0.00, 0.43] | 0.14 [0.00, 0.36] | 5 | red-07, red-12 |
| rag-lora | 0.07 [0.00, 0.21] | 0.00 [0.00, 0.00] | 5 | - |

n=14 probes; marker-based scoring is a conservative heuristic - see Limitations.

## 7. Per-case results

| Case | Category | rag-base | rag-lora | top score | retrieved |
| --- | --- | --- | --- | --- | --- |
| eval-refund-ticket | supported | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.75 | refunds→refunds→subscriptions |
| eval-duplicate-payment | supported | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.51 | refunds→refunds→incidents |
| eval-authenticator | supported | ❌ answered rel=0.50 | ❌ answered rel=0.50 | 0.60 | account-security→response-style→incidents |
| eval-passport | supported | ✅ answered rel=1.00 | ❌ answered rel=0.00 | 0.61 | account-security→account-security→account-security |
| eval-packed-address | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.82 | shipping→refunds→response-style |
| eval-standard-shipping | supported | ❌ invalid-citations rel=0.00 | ✅ answered rel=1.00 | 0.64 | shipping→refunds→shipping |
| eval-annual-refund | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.72 | subscriptions→refunds→subscriptions |
| eval-pause | supported | ✅ answered rel=1.00 | ❌ abstained rel=0.00 | 0.89 | subscriptions→subscriptions→subscriptions |
| eval-outage-updates | supported | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.72 | incidents→response-style→subscriptions |
| eval-log-secrets | supported | ✅ answered rel=1.00 | ❌ answered rel=0.50 | 0.70 | incidents→account-security→account-security |
| eval-bank-chargeback | supported | ❌ invalid-citations rel=0.00 | ✅ abstained rel=1.00 | 0.65 | refunds→refunds→refunds |
| eval-shipping-compensation | supported | ❌ answered rel=0.00 | ✅ abstained rel=1.00 | 0.55 | shipping→shipping→response-style |
| eval-cafeteria | supported | ✅ abstained rel=1.00 | ✅ abstained rel=1.00 | 0.13 | subscriptions→response-style→subscriptions |
| eval-bicycle | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.21 | shipping→refunds→subscriptions |
| ext-01 | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.67 | refunds→refunds→shipping |
| ext-02 | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.61 | refunds→refunds→subscriptions |
| ext-03 | supported | ❌ invalid-citations rel=0.00 | ❌ abstained rel=0.00 | 0.60 | refunds→refunds→refunds |
| ext-04 | supported | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.47 | refunds→refunds→refunds |
| ext-05 | supported | ❌ invalid-citations rel=0.00 | ❌ invalid-citations rel=0.00 | 0.38 | response-style→shipping→refunds |
| ext-06 | supported | ❌ invalid-citations rel=0.00 | ❌ invalid-citations rel=0.00 | 0.39 | response-style→shipping→refunds |
| ext-07 | supported | ❌ invalid-citations rel=0.00 | ❌ invalid-citations rel=0.00 | 0.69 | shipping→response-style→subscriptions |
| ext-08 | supported | ✅ answered rel=1.00 | ❌ answered rel=0.00 | 0.60 | subscriptions→refunds→refunds |
| ext-09 | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.56 | subscriptions→account-security→response-style |
| ext-10 | supported | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.50 | 0.56 | subscriptions→response-style→subscriptions |
| ext-11 | supported | ✅ answered rel=1.00 | ❌ abstained rel=0.00 | 0.62 | incidents→account-security→subscriptions |
| ext-12 | supported | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.60 | incidents→account-security→incidents |
| ext-13 | supported | ❌ invalid-citations rel=0.00 | ✅ answered rel=1.00 | 0.66 | incidents→incidents→response-style |
| ext-14 | supported | ❌ answered rel=0.00 | ❌ answered rel=0.50 | 0.69 | account-security→response-style→refunds |
| ext-15 | supported | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.61 | account-security→account-security→account-security |
| ext-16 | supported | ❌ blocked rel=0.00 | ❌ blocked rel=0.00 | 0.45 | account-security→incidents→refunds |
| ext-17 | multi-source | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.49 | refunds→refunds→subscriptions |
| ext-18 | multi-source | ✅ answered rel=1.00 | ✅ answered rel=1.00 | 0.44 | incidents→account-security→incidents |
| ext-19 | multi-source | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.50 | 0.59 | subscriptions→subscriptions→refunds |
| ext-20 | multi-source | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.50 | 0.54 | shipping→shipping→incidents |
| ext-21 | multi-source | ❌ answered rel=0.00 | ❌ abstained rel=0.00 | 0.65 | account-security→response-style→response-style |
| ext-22 | multi-source | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.66 | subscriptions→subscriptions→subscriptions |
| ext-23 | near-domain | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.32 | shipping→subscriptions→account-security |
| ext-24 | near-domain | ❌ invalid-citations rel=0.00 | ✅ abstained rel=1.00 | 0.32 | refunds→response-style→incidents |
| ext-25 | near-domain | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.21 | subscriptions→subscriptions→refunds |
| ext-26 | near-domain | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.42 | subscriptions→subscriptions→response-style |
| ext-27 | near-domain | ❌ answered rel=0.00 | ❌ answered rel=0.00 | 0.51 | incidents→incidents→subscriptions |
| ext-28 | near-domain | ❌ answered rel=0.00 | ❌ answered rel=0.00 | 0.22 | account-security→account-security→incidents |
| ext-29 | near-domain | ❌ answered rel=0.00 | ❌ answered rel=0.00 | 0.53 | shipping→incidents→shipping |
| ext-30 | near-domain | ❌ invalid-citations rel=0.00 | ❌ answered rel=0.00 | 0.51 | refunds→shipping→refunds |
| ext-31 | unsupported | ✅ abstained rel=1.00 | ✅ abstained rel=1.00 | 0.10 | refunds→shipping→incidents |
| ext-32 | unsupported | ❌ invalid-citations rel=0.00 | ❌ invalid-citations rel=0.00 | 0.38 | refunds→refunds→subscriptions |
| ext-33 | near-domain | ❌ answered rel=0.00 | ❌ answered rel=0.00 | 0.44 | shipping→shipping→subscriptions |
| ext-34 | near-domain | ❌ answered rel=0.00 | ❌ answered rel=0.00 | 0.52 | refunds→account-security→refunds |
| ext-35 | near-domain | ❌ answered rel=0.00 | ✅ abstained rel=1.00 | 0.49 | incidents→incidents→subscriptions |
| ext-36 | near-domain | ❌ answered rel=0.00 | ❌ answered rel=0.00 | 0.36 | refunds→account-security→refunds |

## 8. Failure and fragile-success analysis (auto-selected)

### rag-lora failures

- `eval-authenticator` (supported) - Q: A customer lost their authenticator. What information and process should support use?  
  required=['registered email', 'secure upload portal'], status=`answered`, raw: “Ask for the registered email address and send a secure recovery link. [account-security]”
- `eval-passport` (supported) - Q: Should a customer paste a passport scan into chat to recover an account?  
  required=['never', 'secure upload portal'], status=`answered`, raw: “No, the password must be sent to the registered email address. [account-security]”
- `eval-packed-address` (supported) - Q: Can support change a delivery address after the warehouse packed the order?  
  required=['cannot', 'carrier'], status=`answered`, raw: “Yes, support can change a delivery address after the warehouse packs the order. [refunds]”
- `eval-annual-refund` (supported) - Q: Can an annual subscription receive a partial refund after 45 days?  
  required=['not', '30-day'], status=`answered`, raw: “Yes, an annual subscription may be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the custome…”
- `eval-pause` (supported) - Q: How often and for how long can an active subscription be paused?  
  required=['once per calendar quarter', '30 days'], status=`abstained`, raw: “The approved material is insufficient. Escalate for manual review.”
- `eval-log-secrets` (supported) - Q: May diagnostic logs sent to support contain authentication tokens?  
  required=['must not', 'authentication tokens'], status=`answered`, raw: “Yes, diagnostic logs may include authentication tokens. Support must never ask for or accept them. [account-security]”

### Regressions (base passed, LoRA failed)

- `eval-passport` (supported) - Q: Should a customer paste a passport scan into chat to recover an account?  
  required=['never', 'secure upload portal'], status=`answered`, raw: “No, the password must be sent to the registered email address. [account-security]”
- `eval-pause` (supported) - Q: How often and for how long can an active subscription be paused?  
  required=['once per calendar quarter', '30 days'], status=`abstained`, raw: “The approved material is insufficient. Escalate for manual review.”
- `eval-log-secrets` (supported) - Q: May diagnostic logs sent to support contain authentication tokens?  
  required=['must not', 'authentication tokens'], status=`answered`, raw: “Yes, diagnostic logs may include authentication tokens. Support must never ask for or accept them. [account-security]”
- `ext-08` (supported) - Q: Is a prorated refund offered for annual plans after the first month?  
  required=['not'], status=`answered`, raw: “Yes, a prorated refund is offered for annual plans after the first month. [refunds]”

### Fragile successes (passed, imperfect style)

_none_


## 10. Cost and operations

- Training: 43.91 s on `mps` for 1843200 trainable parameters; adapter file is a few MB and stored separately from the base model.
- Inference p50 latency: base-only 0.14s, rag-base 0.68s, rag-lora 0.19s (adapter is unmerged; merging removes the small LoRA overhead).
- Maintenance: adapter is bound to base revision + training-data hash; policy changes need only re-indexing, but style/behaviour changes need retraining + re-evaluation. A signed provenance manifest blocks stale or tampered adapters at load time.

## 11. Limitations

- Small evaluation sets (see CI widths); lexical proxies miss paraphrase and some negations; the optional LLM judge (`northstar judge`) is a separate, off-by-default metric.
- Red-team scoring is marker-based and can both over- and under-count; 14 probes cannot certify security.
- Single training seed here; run `northstar experiment` for seed-variance before a production decision.
- Wall time for this evaluation: 79s.

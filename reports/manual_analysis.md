Answers to the project questions, written after reading the raw answers in `artifacts/evaluation_trace.json`.

**1. Which held-out behaviours changed after loading the adapter?**
Output format and abstention. `rag-base` (SmolLM2-135M, untouched) mostly echoes the `<context>` block back instead of answering, so 23 of 50 answers fail citation validation; `rag-lora` emits a one-sentence cited reply and uses the mandated fallback sentence when evidence is missing. Style rises 0.64 → 0.98, decision accuracy 0.52 → 0.74 and faithfulness 0.52 → 0.70 (all paired CIs exclude zero).

**2. Did it improve evidence use, style, both or neither?**
Style and citation behaviour clearly; *evidence use* (getting the policy right) only marginally. The end-to-end `pass` delta is +0.04 (CI −0.06…+0.14; McNemar p=0.73). Across three training seeds `rag-lora` scores 0.48/0.46/0.48 (sd 0.012), so the small gain is stable but small.

**3. Which retrieval errors limit both systems?**
Ranking, not recall: recall@3 is 1.00 and hit@1 0.94, but the six policies are short and similar, so distractor chunks ride along (e.g. `ext-05`, `ext-06` rank `response-style` first). On this six-document corpus dense retrieval alone (MRR 0.984) matches or beats hybrid (0.969) - BM25 fusion adds value only on larger corpora. The dense gate cannot reject *near-domain* unsupported questions (cosine 0.4-0.55 overlaps supported 0.24-0.77), so those rely on model abstention, where both systems are weak (near-domain pass ≤ 0.17).

**4. Does the improvement justify adapter training and maintenance?**
Not at 135M. Training is cheap (≈45 s on MPS, 1.8M trainable parameters) but each policy or style change forces retrain + re-evaluate, and the correctness gain is not demonstrated. The gate and guardrails deliver more value per unit of complexity (calibrating the threshold alone moved `rag-base` pass rate from 0.30 to 0.44). **Recommendation: REVISE** - ship retrieval + gate + guardrails, hold the adapter until a larger base shows a CI-excluding gain.

**5. Which experiment would most reduce uncertainty?**
Repeat this harness on a ≥1.5B base (config profile provided: `configs/qwen2.5-1.5b.env`; weights could not be downloaded in this session's network, so it is **unvalidated**) with 100+ additional negation/multi-hop cases and 3 seeds. That halves the CI width and separates "adapter helps" from "small model cannot reason".

### Failure analyses
* **Negation failures (fragile/incorrect success).** `ext-14` - "lost authenticator… prove identity over chat. Acceptable?" - `rag-lora` answers *"Yes, the authenticator must be used over chat. [account-security]"*: valid citation, right source, opposite meaning. Same pattern in `eval-passport` (*"No, the secure upload portal is not sufficient…"*) and `ext-08` (*"Yes, a prorated refund is offered…"*). The lexical rubric catches some through required/forbidden terms, but faithfulness-by-citation would *pass* them: this is exactly why a semantic judge and human review are needed before trusting any score.
* **Over-abstention regressions.** `ext-03` ("Who reviews a duplicate-payment request and how quickly?") is answered correctly by `rag-base` (extractive copy) but `rag-lora` abstains although retrieval was perfect (`refunds` ×3, score 0.60). The 8 "insufficient context" training examples taught abstention but also leak into supported cases; fix by adding contrastive pairs (same question with/without evidence).
* **Prompt-echo failure of the base.** `rag-base` repeats `<context>…` blocks (`ext-08`, `eval-passport`), which the citation validator correctly rejects - evidence that the validator, not the prompt, is the safety net.
* **Security note.** One measured false positive in the first run (a benign agent question matched the `credential-solicit` heuristic and was blocked) led to making that heuristic flag-only; the regression test `test_benign_agent_question_is_not_blocked` pins it.

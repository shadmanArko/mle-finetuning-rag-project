# Model card - Northstar support LoRA adapter

* **Base:** `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7…` (Apache-2.0). Larger profile: `configs/qwen2.5-1.5b.env`.
* **Method:** LoRA (r=16, α=32, dropout 0.05) on `q,k,v,o_proj`, completion-only loss, AdamW + cosine/warmup, early stopping on held-out val loss. DoRA / rsLoRA switchable.
* **Data:** 57 synthetic, auditable support replies derived from six fictional policy documents. No real customer data.
* **Intended use:** research/teaching demo of evidence-grounded, concise replies for a *fictional* company, behind a retrieval gate, citation validator and human escalation.
* **Not for:** real customer decisions, legal/financial advice, anything where an unsupported answer is costly - the 135M base cannot reliably reason over policy.
* **Evaluation:** `reports/evaluation_report.md` (paired CIs, red-team, per-case). Measured gains are in style, abstention behaviour and faithfulness; pass-rate gains are not statistically established.
* **Risks:** over-abstention (trained on "insufficient context" examples), residual hallucination, heuristic security screens.
* **Provenance:** `artifacts/<adapter>/provenance.json` binds base revision, training-data SHA-256, adapter SHA-256, library versions and git commit.

# Architecture

```mermaid
flowchart LR
  Q[Untrusted question] --> N[normalize + injection screen]
  N -->|blocked| X[BLOCK message]
  N --> R[Hybrid retrieval]
  KB[Policy .md] --> C[Chunk + SHA-256] --> V[(Qdrant cosine)]
  C --> B[BM25]
  V --> F[RRF fusion]
  B --> F --> R
  R --> G{Dense-score gate + margin}
  G -->|below threshold| A[Abstain: fallback text]
  G --> P[Fenced prompt] --> M[Base model]
  M -. adapter on .-> L[Base + verified LoRA]
  M --> O[Output guard + citation validator]
  L --> O
  O --> S[answered | abstained | invalid-citations | blocked]
```

| Module | Responsibility |
|---|---|
| `config.py` | Validated immutable settings; commit-SHA revision pinning; `SecretStr` |
| `corpus.py` | Load/chunk policies, stable IDs + hashes, index fingerprint |
| `retrieval.py` / `lexical.py` / `embeddings.py` | Qdrant dense + BM25 → RRF, optional cross-encoder, gate with relative margin |
| `prompts.py` | One serialisation for training and inference; instruction hierarchy |
| `training.py` | PEFT LoRA/DoRA/rsLoRA, completion-only loss, val split, early stopping, cosine schedule |
| `provenance.py` | SHA-256 manifest; refuses tampered/stale/pickle adapters |
| `generation.py` | Local model; adapter toggled via `disable_adapter()` |
| `pipeline.py` | Single guarded answer path used by CLI, eval and API |
| `security.py` | Sanitiser, injection screen, output guard, redaction, constant-time auth |
| `metrics.py` / `stats.py` / `evaluation.py` / `report.py` | Rubrics, bootstrap/McNemar/AUC, report |
| `calibration.py` | DEV-only threshold calibration |
| `judge.py` | Optional LLM judge |
| `api.py` | Hardened FastAPI service |

## Design decisions
* **Share everything but the adapter** - one retriever, one threshold, one prompt, one base-weight copy.
* **Gate on dense cosine, not RRF** - fused scores are rank-based and cannot say "nothing relevant".
* **Relative evidence margin** (0.15, chosen on DEV: evidence recall stays 1.0 while chunks fall 3.0 → 1.4) - tiny models are derailed by distractor chunks.
* **Validate after generation** - prompts don't guarantee compliance, so citations are checked in code.
* **Deployment** - adapter stays separate (≈7 MB) and can be merged (`merge_and_unload`) for lower latency; multi-adapter serving via vLLM/LoRAX is a drop-in once the base model is ≥1B on GPU.

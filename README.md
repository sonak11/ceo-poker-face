# CEO Poker Face

Detecting when corporate confidence doesn't match company performance.

The model reads earnings-call transcripts alongside financial fundamentals and predicts **language-to-fundamentals divergence** — not stock prices. Four classes:

| Class | Meaning |
|---|---|
| `aligned_pos` | Positive language, supported by fundamentals |
| `bluff` | Positive language, **not** supported by fundamentals |
| `sandbag` | Cautious language despite improving fundamentals |
| `neutral` | Ordinary, consistent communication |

"Bluff probability" is an analytical divergence score, not an accusation of deception.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py          # data -> features -> 4 models -> eval -> payload
python src/dashboard.py         # renders outputs/poker_table.html
```

## Architecture

```
transcripts ─► language_features.py ──► tone, uncertainty, defensiveness,
                                        evasiveness, specificity, fwd optimism,
                                        Q&A-vs-prepared gap, QoQ deltas
transcripts ─► TextEmbedder ─────────► 48-d dense embeddings
                                        (TF-IDF→SVD here; drop-in FinBERT swap)
fundamentals ► financial_features.py ─► growth, surprise, guidance, margins,
                                        FCF, estimate revisions, trajectory deltas
        └──────────────┬───────────────┘
                 models.py: 4-class divergence classifier
                 (class-weighted, Platt-calibrated on a time-respecting val set)
```

## Evaluation design (the part that matters)

Random splits are banned. Two leakage channels get closed:

1. **Temporal leakage** — train on quarters 0–9, calibrate on 10–11, test on 12–15. The model never sees the future.
2. **Speaker leakage** — 20% of companies are held out entirely (`test_unseen`). A CEO's persistent optimism style is a memorizable fingerprint; this split proves the model learned *divergence*, not *voices*.

## Results (synthetic corpus, 960 calls / 60 companies / 16 quarters)

| Model | Future macro-F1 | Future bluff AUC | Unseen-co macro-F1 | Unseen-co bluff AUC |
|---|---|---|---|---|
| LogReg · financials only | 0.190 | 0.776 | 0.236 | 0.695 |
| LogReg · language only | 0.482 | 0.966 | 0.517 | 0.973 |
| Embeddings · linear probe | 0.802 | 0.962 | 0.799 | 0.990 |
| **XGBoost · fused** | **0.839** | **0.971** | **0.889** | **0.995** |

The financial-only baseline failing is the point: divergence is invisible to numbers alone and invisible to language alone — it lives in the interaction.

- **SHAP (bluff class):** low `specificity`, high `tone_prepared`, negative `guidance_change` and `eps_surprise` dominate — i.e., "sounds great, won't quantify it, numbers rolling over."
- **Calibration:** Platt scaling on the held-out validation quarters; ECE reported per split in `outputs/metrics.json`.
- **Backtest:** ranking test-period calls by bluff probability, the top quintile averages **−5.6%** forward 63-day return; low-minus-high spread **+8.0%** (methodology demo — on real data, control for sector, beta, and costs first).

## Data honesty

The corpus is synthetic with latent ground-truth regimes, so labels exist and the pipeline is fully reproducible. `src/ingest_real.py` documents the exact real-data path (EDGAR XBRL fundamentals, transcript sources, Q&A parsing) and — critically — the **weak-labeling strategy** real data requires, since no ground-truth "bluff" labels exist in the wild. The interview-honest framing: this repo proves the methodology; the labeling problem is the real research frontier.

## Dashboard

`outputs/poker_table.html` — every number on it is real model output: bluff dial, confidence/evasiveness meters, five fundamentals dealt as playing cards (red suits = metrics contradicting the story), the most evasive Q&A exchange, 16-quarter tone sparkline, SHAP "tells," baseline table, and the backtest.

## Resume bullet

> Developed a multimodal ML pipeline combining earnings-call language, financial fundamentals, and analyst expectations to identify management-to-performance divergence; implemented text embeddings, gradient-boosted fusion models, time-aware and unseen-company backtesting, SHAP explanations, and probability calibration.

"""End-to-end pipeline. Run:  python run_pipeline.py"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.data_gen import generate, REGIMES
from src.language_features import (build_language_frame, TextEmbedder,
                                   LANG_COLS, DELTA_COLS, answer_evasiveness)
from src.financial_features import build_financial_frame, FIN_COLS
from src.splits import make_splits
from src.models import build_models
from src.evaluate import evaluate_split, shap_top_features, backtest_bluff_signal

OUT = "outputs"


def main():
    print("1/6  generating corpus...")
    df = generate(n_companies=60, n_quarters=16, seed=7)
    print(f"     {len(df)} calls, label mix: {dict(df.regime.value_counts())}")

    print("2/6  features...")
    lang = build_language_frame(df)
    fin = build_financial_frame(df)
    idx, unseen_tickers = make_splits(df)
    print(f"     splits: " + ", ".join(f"{k}={len(v)}" for k, v in idx.items()))

    # Embeddings: fit ONLY on train rows
    emb_model = TextEmbedder(dim=48).fit(df.loc[idx["train"]])
    emb = emb_model.transform(df)

    X_all = pd.concat([lang, fin, emb], axis=1)
    y_all = df["regime"]
    classes = sorted(y_all.unique())
    bluff_idx = classes.index("bluff")
    lang_cols = LANG_COLS + DELTA_COLS
    emb_cols = list(emb.columns)

    print("3/6  training models...")
    zoo = build_models(len(classes), lang_cols, FIN_COLS, emb_cols)
    results = {}
    fitted = {}
    for name, (model, cols) in zoo.items():
        model.fit(X_all.loc[idx["train"], cols], y_all.loc[idx["train"]],
                  X_all.loc[idx["val"], cols], y_all.loc[idx["val"]])
        fitted[name] = (model, cols)
        results[name] = {
            split: evaluate_split(model, X_all.loc[idx[split], cols],
                                  y_all.loc[idx[split]], classes, bluff_idx)
            for split in ["test_future", "test_unseen"]
        }
        r = results[name]
        print(f"     {name:18s} future macroF1={r['test_future']['macro_f1']:.3f} "
              f"bluffAUC={r['test_future']['bluff_auc']:.3f} | "
              f"unseen macroF1={r['test_unseen']['macro_f1']:.3f} "
              f"bluffAUC={r['test_unseen']['bluff_auc']:.3f}")

    print("4/6  SHAP on fused model...")
    fused, fused_cols = fitted["xgb_fused"]
    Xtf = X_all.loc[idx["test_future"], fused_cols]
    # ensure bluff class column index for shap helper
    shap_df = shap_top_features(fused, Xtf, k=12)
    shap_df.to_json(f"{OUT}/shap_top_features.json", orient="records", indent=2)
    print(shap_df.head(8).to_string(index=False))

    print("5/6  backtest...")
    proba_tf = fused.predict_proba(Xtf)
    bluff_p_tf = proba_tf[:, bluff_idx]
    bt = backtest_bluff_signal(df.loc[idx["test_future"]], bluff_p_tf)
    bt.to_json(f"{OUT}/backtest_quintiles.json", orient="records", indent=2)
    print(bt.to_string(index=False))
    print(f"     low-bluff minus high-bluff fwd-return spread: "
          f"{bt.attrs['low_minus_high_spread']:+.3%}")

    print("6/6  exporting dashboard payload...")
    payload = export_dashboard_payload(df, X_all, idx, fused, fused_cols,
                                       classes, bluff_idx, lang, results, shap_df, bt)
    with open(f"{OUT}/dashboard_payload.json", "w") as f:
        json.dump(payload, f, indent=2)
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump({"results": results, "unseen_tickers": unseen_tickers}, f, indent=2)
    print("done. see outputs/")


def export_dashboard_payload(df, X_all, idx, fused, fused_cols, classes,
                             bluff_idx, lang, results, shap_df, bt):
    """Score every test_future call; package the most suspicious one for the UI."""
    test = df.loc[idx["test_future"]].copy()
    proba = fused.predict_proba(X_all.loc[idx["test_future"], fused_cols])
    test["bluff_p"] = proba[:, bluff_idx]
    test["pred"] = np.array(classes)[proba.argmax(1)]
    star = test.sort_values("bluff_p", ascending=False).iloc[0]
    i = star.name

    qa_scored = [{"q": q, "a": a, "evasiveness": round(answer_evasiveness(a), 3)}
                 for q, a in star.qa_pairs]
    most_susp = max(qa_scored, key=lambda x: x["evasiveness"])

    hist = df[df.ticker == star.ticker].sort_values("quarter")
    tone_series = build_tone_series(hist)

    fin_cards = [
        ("Revenue growth", f"{star.rev_growth:+.1%}", star.rev_growth),
        ("EPS surprise", f"{star.eps_surprise:+.1%}", star.eps_surprise),
        ("Guidance change", f"{star.guidance_change:+.1%}", star.guidance_change),
        ("FCF growth", f"{star.fcf_growth:+.1%}", star.fcf_growth),
        ("Estimate revisions", f"{star.est_revision:+.1%}", star.est_revision),
    ]
    return {
        "call": {
            "ticker": star.ticker, "sector": star.sector, "period": star.period,
            "true_regime": star.regime, "pred": star.pred,
            "bluff_probability": round(float(star.bluff_p), 3),
            "class_probs": {c: round(float(p), 3) for c, p in
                            zip(classes, fused.predict_proba(
                                X_all.loc[[i], fused_cols])[0])},
            "confidence": round(float(lang.loc[i, "tone"]), 3),
            "evasiveness": round(float(lang.loc[i, "evasiveness"]), 3),
            "tone_delta": round(float(lang.loc[i, "tone_delta"]), 3),
            "financial_cards": fin_cards,
            "most_suspicious": most_susp,
            "qa": qa_scored,
            "tone_series": tone_series,
        },
        "leaderboard": [
            {"ticker": r.ticker, "period": r.period, "bluff_p": round(float(r.bluff_p), 3),
             "pred": r.pred, "true": r.regime}
            for r in test.sort_values("bluff_p", ascending=False).head(8).itertuples()
        ],
        "model_comparison": {
            name: {"future_macro_f1": res["test_future"]["macro_f1"],
                   "future_bluff_auc": res["test_future"]["bluff_auc"],
                   "unseen_macro_f1": res["test_unseen"]["macro_f1"],
                   "unseen_bluff_auc": res["test_unseen"]["bluff_auc"],
                   "ece_bluff": res["test_future"]["ece_bluff"]}
            for name, res in results.items()
        },
        "shap_top": shap_df.to_dict(orient="records"),
        "backtest": {"quintiles": bt.to_dict(orient="records"),
                     "low_minus_high_spread": bt.attrs["low_minus_high_spread"]},
    }


def build_tone_series(hist):
    from src.language_features import call_features
    return [{"period": r.period,
             "tone": round(call_features(r.prepared_remarks, r.qa_pairs)["tone"], 3)}
            for r in hist.itertuples()]


if __name__ == "__main__":
    main()

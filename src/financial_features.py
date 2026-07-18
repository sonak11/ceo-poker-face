"""Financial-surprise model features: structured fundamentals + trajectory deltas."""
from __future__ import annotations

import pandas as pd

RAW_COLS = ["rev_growth", "eps_surprise", "margin_delta", "fcf_growth",
            "guidance_change", "est_revision"]
FIN_COLS = RAW_COLS + ["rev_growth_delta", "fcf_growth_delta", "fund_score"]


def build_financial_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["ticker", "quarter"] + RAW_COLS].sort_values(["ticker", "quarter"]).copy()
    out["rev_growth_delta"] = out.groupby("ticker")["rev_growth"].diff().fillna(0.0)
    out["fcf_growth_delta"] = out.groupby("ticker")["fcf_growth"].diff().fillna(0.0)
    # Simple composite "how good were the numbers" score (z-free, bounded weights)
    out["fund_score"] = (
        1.5 * out["eps_surprise"] + 1.0 * out["rev_growth_delta"]
        + 1.2 * out["guidance_change"] + 1.0 * out["est_revision"]
        + 0.8 * out["margin_delta"]
    )
    return out.loc[df.index, FIN_COLS]

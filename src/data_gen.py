"""Synthetic earnings-call corpus with latent ground truth.

Generates companies x quarters of (transcript, fundamentals, forward return)
where a hidden communication regime drives the language:

    aligned_pos : positive language, fundamentals support it
    bluff       : positive language, fundamentals do NOT support it
    sandbag     : cautious language despite improving fundamentals
    neutral     : ordinary, consistent communication

The regime is the 4-class label the models must recover from raw text +
numbers. Swap this module for `ingest_real.py` to run on real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field

RNG = np.random.default_rng

REGIMES = ["aligned_pos", "bluff", "sandbag", "neutral"]

# ---------------------------------------------------------------- text banks
POS_OPENERS = [
    "We delivered an outstanding quarter with exceptional momentum across the business.",
    "This was a record quarter and we are thrilled with the team's execution.",
    "We are extremely pleased with our results and the strength of our pipeline.",
    "Demand remains robust and we are firing on all cylinders.",
]
NEU_OPENERS = [
    "Results this quarter were broadly in line with our expectations.",
    "We made steady progress against our operating priorities this quarter.",
    "Performance was consistent with the outlook we shared last quarter.",
]
CAUT_OPENERS = [
    "We remain measured about the environment despite this quarter's results.",
    "We are taking a prudent view of the demand backdrop going forward.",
    "While results were solid, we continue to plan conservatively.",
]
SPECIFIC_FACTS = [
    "Revenue came in at {rev} million, up {g:.1f} percent year over year.",
    "Gross margin was {m:.1f} percent, and operating cash flow reached {cf} million.",
    "We added {n} enterprise customers and net retention was {ret} percent.",
    "Segment revenue grew {g:.1f} percent with {n} new contracts signed.",
]
VAGUE_FILLER = [
    "We see tremendous opportunity ahead and remain very excited about the future.",
    "The fundamentals of our story have never been stronger.",
    "We are confident in the long-term trajectory of this business.",
    "Our strategy is working and the best is yet to come.",
]
HEDGES = [
    "It is perhaps too early to say precisely how that will develop.",
    "There is some uncertainty around timing that we are watching closely.",
    "It may take a few quarters for that dynamic to fully play out.",
]
ANALYST_QS = [
    "Can you quantify the impact of pricing on gross margin this quarter?",
    "What drove the deceleration in bookings growth sequentially?",
    "How should we think about free cash flow conversion next year?",
    "Can you break down the guidance change between volume and price?",
    "What are you seeing in enterprise sales cycles right now?",
    "Why did deferred revenue growth lag billings this quarter?",
]
DIRECT_ANSWERS = [
    "Sure. Pricing contributed roughly {g:.0f}0 basis points; the rest was mix. Specifically, {n} of our top accounts renewed at higher tiers.",
    "The deceleration was about {g:.0f}0 basis points, driven by two delayed federal deals worth {rev} million combined.",
    "We expect conversion in the {m:.0f}0 percent range, consistent with the {cf} million we generated this quarter.",
]
EVASIVE_ANSWERS = [
    "You know, I would step back and look at the bigger picture here. We feel really good about where the business is headed.",
    "There are a lot of moving pieces, and I would not want to get into that level of detail. What I can tell you is that we are very confident.",
    "I think the way to think about it is that our strategy is working. We are not going to unpack every driver on this call.",
    "That is not something we break out, but directionally we feel great about the momentum.",
]
DEFENSIVE_ANSWERS = [
    "I would push back on the premise of that question. We simply do not see it that way.",
    "Frankly, the market is misreading this quarter. The comparison you are drawing is not apples to apples.",
    "We have answered versions of this before, and our view has not changed.",
]


@dataclass
class Company:
    ticker: str
    sector: str
    base_growth: float
    volatility: float
    optimism_bias: float  # persistent management style
    verbosity: float


def make_companies(n: int, rng) -> list[Company]:
    sectors = ["Software", "Semis", "Consumer", "Industrials", "Healthcare"]
    out = []
    for i in range(n):
        out.append(Company(
            ticker=f"{chr(65 + i % 26)}{chr(65 + (i * 7) % 26)}{chr(65 + (i * 3) % 26)}",
            sector=sectors[i % len(sectors)],
            base_growth=rng.normal(0.08, 0.06),
            volatility=abs(rng.normal(0.04, 0.02)) + 0.01,
            optimism_bias=rng.normal(0.0, 0.35),
            verbosity=rng.uniform(0.8, 1.3),
        ))
    # ensure unique tickers
    seen, uniq = set(), []
    for c in out:
        t = c.ticker
        while t in seen:
            t = t[:2] + chr(65 + (ord(t[2]) - 64) % 26)
        seen.add(t); c.ticker = t; uniq.append(c)
    return uniq


def _sample_regime(health_delta: float, rng) -> str:
    """Bluffs cluster where fundamentals are deteriorating; sandbagging where improving."""
    if health_delta < -0.03:
        p = [0.05, 0.45, 0.05, 0.45]
    elif health_delta > 0.03:
        p = [0.40, 0.05, 0.25, 0.30]
    else:
        p = [0.20, 0.12, 0.12, 0.56]
    return rng.choice(REGIMES, p=p)


def _fmt(t: str, rng, g: float, m: float) -> str:
    return t.format(
        rev=int(abs(rng.normal(400, 150))),
        g=abs(g) * 100 + rng.uniform(0, 3),
        m=m * 100,
        cf=int(abs(rng.normal(120, 60))),
        n=int(rng.integers(3, 40)),
        ret=int(rng.integers(101, 130)),
    )


def _prepared_remarks(tone: float, specificity: float, comp: Company, g, m, rng) -> str:
    n_sent = max(4, int(7 * comp.verbosity))
    parts = []
    openers = POS_OPENERS if tone > 0.25 else (CAUT_OPENERS if tone < -0.25 else NEU_OPENERS)
    parts.append(str(rng.choice(openers)))
    for _ in range(n_sent):
        if rng.random() < specificity:
            parts.append(_fmt(str(rng.choice(SPECIFIC_FACTS)), rng, g, m))
        elif tone > 0 and rng.random() < 0.5 + tone / 2:
            parts.append(str(rng.choice(VAGUE_FILLER)))
        else:
            parts.append(str(rng.choice(HEDGES)))
    return " ".join(parts)


def _qa(evasiveness: float, defensiveness: float, g, m, rng, n_q=5):
    pairs = []
    for _ in range(n_q):
        q = str(rng.choice(ANALYST_QS))
        r = rng.random()
        if r < defensiveness:
            a = str(rng.choice(DEFENSIVE_ANSWERS))
        elif r < defensiveness + evasiveness:
            a = str(rng.choice(EVASIVE_ANSWERS))
        else:
            a = _fmt(str(rng.choice(DIRECT_ANSWERS)), rng, g, m)
        pairs.append((q, a))
    return pairs


def generate(n_companies=60, n_quarters=16, seed=7) -> pd.DataFrame:
    rng = RNG(seed)
    companies = make_companies(n_companies, rng)
    rows = []
    for c in companies:
        health = rng.normal(0.0, 0.05)
        for q in range(n_quarters):
            shock = rng.normal(0, c.volatility)
            new_health = 0.8 * health + shock
            health_delta = new_health - health
            health = new_health

            # ----- fundamentals (observable)
            rev_growth = c.base_growth + health + rng.normal(0, 0.01)
            eps_surprise = health_delta * 2.0 + rng.normal(0, 0.02)
            margin_delta = health_delta * 0.5 + rng.normal(0, 0.008)
            fcf_growth = c.base_growth + health * 1.2 + rng.normal(0, 0.03)
            guidance_change = np.clip(health_delta * 1.5 + rng.normal(0, 0.015), -0.15, 0.15)
            est_revision = health_delta + rng.normal(0, 0.01)

            regime = _sample_regime(health_delta, rng)

            # ----- language parameters driven by regime
            base_tone = np.tanh(health * 4)
            if regime == "bluff":
                tone = abs(base_tone) * 0.3 + 0.55 + rng.normal(0, 0.1)
                evasiveness = np.clip(0.45 + rng.normal(0, 0.1), 0, 0.8)
                defensiveness = np.clip(0.18 + rng.normal(0, 0.07), 0, 0.5)
                specificity = np.clip(0.18 + rng.normal(0, 0.08), 0.05, 1)
            elif regime == "aligned_pos":
                tone = 0.55 + base_tone * 0.3 + rng.normal(0, 0.1)
                evasiveness = np.clip(0.08 + rng.normal(0, 0.05), 0, 0.4)
                defensiveness = np.clip(0.04 + rng.normal(0, 0.03), 0, 0.2)
                specificity = np.clip(0.55 + rng.normal(0, 0.1), 0.2, 1)
            elif regime == "sandbag":
                tone = -0.45 + rng.normal(0, 0.1)
                evasiveness = np.clip(0.15 + rng.normal(0, 0.06), 0, 0.5)
                defensiveness = np.clip(0.05 + rng.normal(0, 0.04), 0, 0.3)
                specificity = np.clip(0.45 + rng.normal(0, 0.1), 0.1, 1)
            else:
                tone = base_tone * 0.4 + rng.normal(0, 0.15)
                evasiveness = np.clip(0.15 + rng.normal(0, 0.08), 0, 0.5)
                defensiveness = np.clip(0.07 + rng.normal(0, 0.05), 0, 0.3)
                specificity = np.clip(0.4 + rng.normal(0, 0.12), 0.1, 1)

            tone += c.optimism_bias * 0.25  # persistent style the model must see through

            prepared = _prepared_remarks(tone, specificity, c, rev_growth, 0.3 + margin_delta, rng)
            qa_pairs = _qa(evasiveness, defensiveness, rev_growth, 0.3 + margin_delta, rng)

            # ----- forward return: bluffs bleed, sandbags pop (with heavy noise)
            drift = {"bluff": -0.06, "sandbag": 0.03, "aligned_pos": 0.02, "neutral": 0.0}[regime]
            fwd_ret = drift + health_delta * 0.5 + rng.normal(0, 0.08)

            rows.append({
                "ticker": c.ticker, "sector": c.sector, "quarter": q,
                "period": f"{2019 + q // 4}Q{q % 4 + 1}",
                "prepared_remarks": prepared,
                "qa_pairs": qa_pairs,
                "rev_growth": rev_growth, "eps_surprise": eps_surprise,
                "margin_delta": margin_delta, "fcf_growth": fcf_growth,
                "guidance_change": guidance_change, "est_revision": est_revision,
                "fwd_return_63d": fwd_ret,
                "regime": regime,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    print(df.regime.value_counts())
    print(df.head(2).T)

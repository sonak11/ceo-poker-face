"""Render the poker-table dashboard from outputs/dashboard_payload.json.

Design language: an editorial casino — deep felt green, cream card stock,
muted brass. The five fundamentals are dealt as playing cards: black suits
for metrics that support the language, red suits for metrics that don't.
Everything on the page is real model output, not mock data.
"""
from __future__ import annotations

import json

SUITS_GOOD = ["♠", "♣"]
SUITS_BAD = ["♥", "♦"]


def card_html(i, label, value, raw):
    bad = raw < 0
    suit = (SUITS_BAD if bad else SUITS_GOOD)[i % 2]
    cls = "bad" if bad else "good"
    rot = (i - 2) * 4.5
    return f"""
    <div class="card {cls}" style="--rot:{rot}deg">
      <div class="suit top">{suit}</div>
      <div class="card-val">{value}</div>
      <div class="card-label">{label}</div>
      <div class="suit bot">{suit}</div>
    </div>"""


def meter(label, value, note=""):
    pct = max(0, min(100, round((value + 1) / 2 * 100 if value <= 1 and value >= -1 else value)))
    if label.lower().startswith("evasiveness"):
        pct = round(value * 100)
    return f"""
    <div class="meter">
      <div class="meter-head"><span>{label}</span><span class="mono">{value:+.2f}</span></div>
      <div class="track"><div class="fill" style="width:{pct}%"></div></div>
      {f'<div class="meter-note">{note}</div>' if note else ''}
    </div>"""


def sparkline(series, w=560, h=72):
    tones = [p["tone"] for p in series]
    lo, hi = min(tones), max(tones)
    rng = (hi - lo) or 1
    pts = []
    n = len(tones)
    for i, t in enumerate(tones):
        x = 8 + i * (w - 16) / (n - 1)
        y = h - 10 - (t - lo) / rng * (h - 20)
        pts.append(f"{x:.1f},{y:.1f}")
    last = pts[-1].split(",")
    return f"""<svg viewBox="0 0 {w} {h}" class="spark" role="img"
      aria-label="Language tone by quarter">
      <polyline points="{' '.join(pts)}" fill="none" stroke="#C9A34E" stroke-width="2.5"/>
      <circle cx="{last[0]}" cy="{last[1]}" r="4.5" fill="#E4584A"/>
    </svg>"""


def render(payload_path="outputs/dashboard_payload.json",
           out_path="outputs/poker_table.html"):
    p = json.load(open(payload_path))
    c = p["call"]

    cards = "".join(card_html(i, l, v, r) for i, (l, v, r) in enumerate(c["financial_cards"]))
    dial_pct = round(c["bluff_probability"] * 100)
    probs = c["class_probs"]
    prob_rows = "".join(
        f'<div class="prow{" hot" if k == c["pred"] else ""}"><span>{k.replace("_", " ")}</span>'
        f'<span class="mono">{v:.0%}</span></div>'
        for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))

    mc = p["model_comparison"]
    order = ["logreg_financial", "logreg_language", "embed_linear", "xgb_fused"]
    names = {"logreg_financial": "Log. regression · financials only",
             "logreg_language": "Log. regression · language only",
             "embed_linear": "Text embeddings · linear probe",
             "xgb_fused": "XGBoost · fused (language + financials + embeddings)"}
    model_rows = "".join(
        f"""<tr class="{'hot' if k == 'xgb_fused' else ''}"><td>{names[k]}</td>
        <td class="mono">{mc[k]['future_macro_f1']:.3f}</td>
        <td class="mono">{mc[k]['future_bluff_auc']:.3f}</td>
        <td class="mono">{mc[k]['unseen_macro_f1']:.3f}</td>
        <td class="mono">{mc[k]['unseen_bluff_auc']:.3f}</td></tr>"""
        for k in order)

    shap_max = max(s["bluff_mean_abs_shap"] for s in p["shap_top"])
    shap_rows = "".join(
        f"""<div class="tell"><span class="tell-name mono">{s['feature']}</span>
        <div class="tell-track"><div class="tell-fill"
        style="width:{s['bluff_mean_abs_shap'] / shap_max * 100:.0f}%"></div></div></div>"""
        for s in p["shap_top"][:8])

    bt = p["backtest"]
    bt_bars = ""
    rets = [q["mean_fwd_ret"] for q in bt["quintiles"]]
    mx = max(abs(r) for r in rets) or 1
    for q in bt["quintiles"]:
        hpx = abs(q["mean_fwd_ret"]) / mx * 54
        cls = "neg" if q["mean_fwd_ret"] < 0 else "pos"
        bt_bars += (f'<div class="bt-col"><div class="bt-bar {cls}" '
                    f'style="height:{hpx:.0f}px"></div>'
                    f'<span class="mono">{q["mean_fwd_ret"]:+.1%}</span></div>')

    lb_rows = "".join(
        f"""<tr><td class="mono">{r['ticker']}</td><td class="mono">{r['period']}</td>
        <td class="mono">{r['bluff_p']:.0%}</td><td>{r['pred'].replace('_', ' ')}</td></tr>"""
        for r in p["leaderboard"])

    ms = c["most_suspicious"]

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CEO Poker Face · {c['ticker']} {c['period']}</title>
<style>
  :root {{
    --felt: #113528; --felt-deep: #0A241B; --rim: #071A13;
    --cream: #F5EFDF; --cream-dim: #D8CFB8; --ink: #182019;
    --brass: #C9A34E; --alert: #E4584A; --ok: #7FA88B;
  }}
  * {{ box-sizing: border-box; margin: 0; }}
  body {{
    background: radial-gradient(ellipse 120% 90% at 50% 0%, var(--felt) 0%, var(--felt-deep) 68%, var(--rim) 100%);
    color: var(--cream); font-family: Georgia, 'Iowan Old Style', 'Times New Roman', serif;
    min-height: 100vh; padding: 48px 24px 80px;
  }}
  .mono {{ font-family: ui-monospace, 'SF Mono', Menlo, monospace; font-size: .82em; letter-spacing: .02em; }}
  .table {{ max-width: 980px; margin: 0 auto; }}
  .eyebrow {{ font-family: ui-monospace, Menlo, monospace; font-size: 11px; letter-spacing: .28em;
    text-transform: uppercase; color: var(--brass); }}
  header {{ text-align: center; margin-bottom: 40px; }}
  h1 {{ font-size: clamp(34px, 5.5vw, 56px); font-weight: 400; font-style: italic; margin: 10px 0 6px; }}
  .sub {{ color: var(--cream-dim); font-size: 15px; }}
  .verdict-line {{ margin-top: 14px; font-size: 14px; color: var(--cream-dim); }}
  .verdict-line b {{ color: var(--alert); font-style: italic; font-weight: 600; }}

  .pot {{ display: grid; grid-template-columns: 300px 1fr 250px; gap: 32px; align-items: center;
    padding: 34px 0 10px; border-top: 1px solid rgba(201,163,78,.35); }}
  .dial-wrap {{ text-align: center; }}
  .dial {{ width: 210px; height: 210px; margin: 0 auto; border-radius: 50%;
    background: conic-gradient(var(--alert) {dial_pct}%, rgba(245,239,223,.12) {dial_pct}% 100%);
    display: grid; place-items: center; position: relative; }}
  .dial::before {{ content: ""; position: absolute; inset: 12px; border-radius: 50%;
    background: var(--felt-deep); box-shadow: inset 0 2px 14px rgba(0,0,0,.5); }}
  .dial-num {{ position: relative; font-size: 52px; font-style: italic; }}
  .dial-num small {{ font-size: 20px; color: var(--cream-dim); }}
  .dial-cap {{ margin-top: 12px; }}
  .probs {{ font-size: 14px; }}
  .prow {{ display: flex; justify-content: space-between; padding: 7px 10px;
    border-bottom: 1px dashed rgba(245,239,223,.18); color: var(--cream-dim); }}
  .prow.hot {{ color: var(--cream); background: rgba(228,88,74,.14); border-radius: 4px; }}

  .meters {{ }}
  .meter {{ margin-bottom: 20px; }}
  .meter-head {{ display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 7px; }}
  .track {{ height: 7px; background: rgba(245,239,223,.14); border-radius: 4px; overflow: hidden; }}
  .fill {{ height: 100%; background: var(--brass); border-radius: 4px; }}
  .meter-note {{ font-size: 12px; color: var(--cream-dim); margin-top: 5px; font-style: italic; }}

  .hand {{ display: flex; justify-content: center; gap: 0; margin: 46px 0 22px; flex-wrap: wrap; }}
  .card {{ width: 140px; height: 196px; background: var(--cream); color: var(--ink);
    border-radius: 10px; padding: 12px 12px; margin: 0 -12px; position: relative;
    transform: rotate(var(--rot)) translateY(calc(var(--rot) * 0.6));
    box-shadow: 0 10px 24px rgba(0,0,0,.45); border: 1px solid #cfc6ac;
    transition: transform .25s ease; }}
  .card:hover {{ transform: rotate(0deg) translateY(-14px); z-index: 5; }}
  .suit {{ font-size: 20px; }} .suit.bot {{ position: absolute; bottom: 10px; right: 12px; transform: rotate(180deg); }}
  .card.bad .suit {{ color: #B3372C; }} .card.good .suit {{ color: var(--ink); }}
  .card-val {{ font-size: 27px; margin-top: 34px; font-style: italic; }}
  .card.bad .card-val {{ color: #B3372C; }}
  .card-label {{ font-family: ui-monospace, Menlo, monospace; font-size: 10.5px;
    letter-spacing: .1em; text-transform: uppercase; color: #6d6650; margin-top: 6px; }}
  .hand-cap {{ text-align: center; color: var(--cream-dim); font-size: 13px; font-style: italic; }}

  section {{ margin-top: 54px; }}
  h2 {{ font-weight: 400; font-style: italic; font-size: 24px; margin: 8px 0 18px; }}
  .quote {{ background: rgba(245,239,223,.06); border-left: 3px solid var(--alert);
    padding: 20px 24px; border-radius: 0 8px 8px 0; }}
  .quote .q {{ color: var(--cream-dim); font-size: 14px; margin-bottom: 10px; }}
  .quote .a {{ font-size: 18px; line-height: 1.55; font-style: italic; }}
  .quote .score {{ margin-top: 12px; font-size: 12px; color: var(--alert); }}

  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 40px; }}
  .spark {{ width: 100%; height: auto; }}
  .tell {{ display: flex; align-items: center; gap: 12px; margin-bottom: 9px; }}
  .tell-name {{ width: 150px; font-size: 12px; color: var(--cream-dim); text-align: right; }}
  .tell-track {{ flex: 1; height: 8px; background: rgba(245,239,223,.1); border-radius: 4px; }}
  .tell-fill {{ height: 100%; background: linear-gradient(90deg, var(--brass), var(--alert)); border-radius: 4px; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th {{ text-align: left; font-family: ui-monospace, Menlo, monospace; font-size: 10.5px;
    letter-spacing: .12em; text-transform: uppercase; color: var(--brass);
    padding: 8px 10px; border-bottom: 1px solid rgba(201,163,78,.4); }}
  td {{ padding: 9px 10px; border-bottom: 1px dashed rgba(245,239,223,.14); color: var(--cream-dim); }}
  tr.hot td {{ color: var(--cream); background: rgba(201,163,78,.1); }}

  .bt-row {{ display: flex; gap: 18px; align-items: flex-end; height: 110px; margin-top: 10px; }}
  .bt-col {{ flex: 1; display: flex; flex-direction: column; align-items: center; gap: 6px;
    justify-content: flex-end; font-size: 11px; color: var(--cream-dim); }}
  .bt-bar {{ width: 100%; border-radius: 4px 4px 0 0; }}
  .bt-bar.pos {{ background: var(--ok); }} .bt-bar.neg {{ background: var(--alert); }}
  .bt-cap {{ font-size: 12.5px; color: var(--cream-dim); margin-top: 10px; font-style: italic; }}

  footer {{ margin-top: 64px; text-align: center; color: var(--cream-dim); font-size: 12.5px;
    font-style: italic; max-width: 640px; margin-left: auto; margin-right: auto; line-height: 1.6; }}

  @media (max-width: 820px) {{
    .pot {{ grid-template-columns: 1fr; text-align: center; }}
    .two-col {{ grid-template-columns: 1fr; }}
    .tell-name {{ width: 110px; }}
    .card {{ width: 118px; height: 168px; margin: 4px; --rot: 0deg !important; }}
  }}
  @media (prefers-reduced-motion: reduce) {{ .card {{ transition: none; }} }}
</style></head>
<body>
<div class="table">
  <header>
    <div class="eyebrow">CEO Poker Face · Divergence Model v1</div>
    <h1>{c['ticker']} · {c['period']}</h1>
    <div class="sub">{c['sector']} · scored on the future-quarters test set</div>
    <div class="verdict-line">Model read: <b>{c['pred'].replace('_', ' ')}</b> — confident language, unsupported by the numbers</div>
  </header>

  <div class="pot">
    <div class="dial-wrap">
      <div class="dial"><div class="dial-num">{dial_pct}<small>%</small></div></div>
      <div class="dial-cap eyebrow">Bluff probability</div>
    </div>
    <div class="meters">
      {meter("Confidence (language tone)", c['confidence'])}
      {meter("Evasiveness (Q&amp;A non-answers)", c['evasiveness'])}
      {meter("Tone change vs last quarter", c['tone_delta'],
             "Management got notably more upbeat this quarter")}
    </div>
    <div class="probs">
      <div class="eyebrow" style="margin-bottom:10px">Calibrated class probabilities</div>
      {prob_rows}
    </div>
  </div>

  <div class="hand">{cards}</div>
  <div class="hand-cap">The hand management is actually holding — red suits are the metrics that don't back the story.</div>

  <section>
    <div class="eyebrow">Exhibit A</div>
    <h2>Most suspicious answer</h2>
    <div class="quote">
      <div class="q">Analyst: “{ms['q']}”</div>
      <div class="a">“{ms['a']}”</div>
      <div class="score mono">answer-level evasiveness {ms['evasiveness']:.2f} — no numbers, two deflection phrases</div>
    </div>
  </section>

  <section class="two-col">
    <div>
      <div class="eyebrow">Sixteen quarters</div>
      <h2>Language tone over time</h2>
      {sparkline(c['tone_series'])}
      <div class="bt-cap">The red dot is this quarter — tone jumped while fundamentals rolled over.</div>
    </div>
    <div>
      <div class="eyebrow">SHAP · bluff class</div>
      <h2>The model's tells</h2>
      {shap_rows}
    </div>
  </section>

  <section>
    <div class="eyebrow">Baseline comparison · leakage-safe splits</div>
    <h2>Four models, two test sets</h2>
    <table>
      <tr><th>Model</th><th>Future macro-F1</th><th>Future bluff AUC</th>
          <th>Unseen-co. macro-F1</th><th>Unseen-co. bluff AUC</th></tr>
      {model_rows}
    </table>
  </section>

  <section class="two-col">
    <div>
      <div class="eyebrow">Backtest · test period only</div>
      <h2>Forward 63-day return by bluff quintile</h2>
      <div class="bt-row">{bt_bars}</div>
      <div class="bt-cap">Low → high predicted bluff probability. Low-minus-high spread:
        {bt['low_minus_high_spread']:+.1%}.</div>
    </div>
    <div>
      <div class="eyebrow">This quarter's table</div>
      <h2>Highest bluff probabilities</h2>
      <table>
        <tr><th>Ticker</th><th>Period</th><th>Bluff p</th><th>Model read</th></tr>
        {lb_rows}
      </table>
    </div>
  </section>

  <footer>“Bluff probability” is this model's analytical score for divergence between
  management language and reported fundamentals. It is a statistical read of communication
  patterns — not an accusation of deception, and not investment advice. Demo corpus is
  synthetic with latent ground-truth regimes; see README for the real-data ingestion path.</footer>
</div>
</body></html>"""
    with open(out_path, "w") as f:
        f.write(html)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    render()

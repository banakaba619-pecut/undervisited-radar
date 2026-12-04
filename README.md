# Undervisited Radar — Rank the Next Roblox Breakout

Python 3.13, stdlib only. One file, `main.py`, reads `/input/<id>.in` and
writes `/output/<id>.out` with `{"ranked": [...]}` (max 10 eligible game
ids, likeliest first; empty list is a valid answer).

## Run

```sh
python3 -P -s main.py            # discovers the case id from /input/*.in
python3 -P -s main.py p01        # or answer one case id explicitly
```

No network, no state between cases, deterministic (two runs byte-identical),
well under the 2 s / case cap (~30 ms on the practice snapshots).

## Model — gate + hand-tuned composite over live days only

The single most important correction: every growth feature is computed over
**live days** (`daily_visits > 0`) only. A slope over the 14 calendar days is
dominated by fake jumps of 2–4-day-old games (0 → 1,000 looks like slope
~1.5); over live days the same games have no measurable trend.

**Gate** (a game must pass all of these to be ranked):
`0.10 <= slope_live <= 0.31`, `R² > 0.6`, `fav_rate > 0.05`, `age < 60 d`,
residual SD `< 0.5`, at least 3 live days. The 0.31 cap (not 0.30) is set
by the brief's own example: ex1's g114 has slope 0.3094 and is the expected
answer, so a 0.30 cap fails the smoke test; 0.31 changes no practice score.

**Composite score** inside the gate:
`4·min(max(slope,0),0.25) + 1.5·max(0,R²−0.5) + 0.16·ln(1+m_live)
+ 0.7·[fav>0.06] + 0.5·[sess≥15] − 1.0·[age≥60] − 1.0·[resid>0.5]`,
sorted desc, tie-break slope desc, then id asc.

**Empty-week detector**: write `[]` only when all three agree — median
slope over all eligible games `< −0.012`, gate count `< 5`, fraction with
slope `> 0.08` `< 0.15` (and at least 20 eligible games, so tiny snapshots
are never emptied). An empty list scores 1 on a no-breakout week and 0
otherwise, so this is worth 10 hidden points when it fires correctly.

**Filler path** (disabled since v1.1, `fillers_enabled: false` in
`weights.json` — it cost score in-sample and under LOSO-refit weights;
only 1 of 6 filler picks broke out). The code stays as a strict path
that can be re-enabled: very young launches (1–2 live days, level ≥
300/day, fav > 0.05, session ≥ 12), flat-but-loved games (`w2w1`
0.8–1.25, fav > 0.07, session ≥ 15), and near-gate games (slope 0.05–0.08,
R² > 0.7). Never: age ≥ 60, resid > 0.5, spike ratio > 10, spike decay
< 0.5, need ratio > 50, falling games, or games with no live data.

All thresholds and weights live in `weights.json` (text data file);
`main.py` carries identical built-in defaults and runs alone if it is absent.

## Backtest (12 practice snapshots + ex1, exact scorer formula)

| case | breakouts | picks | score |
|------|-----------|-------|-------|
| ex1  | 1 | 1 | 1.000 |
| p01  | 2 | 1 | 0.000 |
| p02  | 2 | 5 | 0.339 |
| p03  | 3 | 4 | 0.637 |
| p04  | 5 | 9 | 0.458 |
| p05  | 4 | 7 | 0.412 |
| p06  | 7 | 10 | 0.327 |
| p07  | 15 | 10 | 0.624 |
| p08  | 14 | 10 | 0.684 |
| p09  | 16 | 10 | 0.617 |
| p10  | 0 | 0 | 1.000 |
| p11  | 0 | 0 | 1.000 |
| p12  | 0 | 0 | 1.000 |

Mean over p01–p12: **0.592**; passes 11/12 @0.2, 9/12 @0.4, 7/12 @0.6
(above the design target of 0.526 / 10/12 @0.2). Worst case time 0.07 s;
two runs byte-identical on all 13 cases. v1.1 changes (independent
verification, evidence-backed): filler path **disabled**
(`fillers_enabled: false` — in-sample OFF 0.549 vs ON 0.544, and OFF won
+0.018 under LOSO-refit weights; only 1 of 6 filler picks broke out) and
`gate_slope_lo` 0.08 → **0.10** (in-sample 0.580 alone; LOSO-refit chose
0.10 in 11/12 folds). Combined: 0.592 / 11/9/7 vs v1's 0.544 / 10/7/6.

Honest caveat: 68 breakouts in 12 snapshots is a small sample — the hidden
estimate is ~53/100 with a wide interval (~35–70), and the empty-week
detector rests on 3 examples. See the design doc for the full audit trail.

# Kickoff round3

Generated 2026-11-08 01:06 by research.round. Data `data/round3.csv` (2,412,805 rows); earlier datasets: round2.

## Insurance submission

**DO NOT SUBMIT the champion yet: public pnl -440,447 <= 0. No baseline is positive: wait for wave 1.**

## Baselines (ledger tag `round3-baseline`)

| strategy | dataset | pnl | train_pnl | hold_pnl | chunk_wins | fills | breach_penalty | inv_q997 | runtime_s | error |
|---|---|---|---|---|---|---|---|---|---|---|
| best_strategy | round3 | -440447.0 | -343637.32 | -96809.68 | 1 | 24631 | 0.0 | 100 | 65.7 |  |
| best_strategy | round2 | -165957.0 | -143909.06 | -22047.94 | 3 | 24257 | 0.0 | 100 | 58.8 |  |
| mm | round3 | -49389.0 | -37924.03 | -11464.97 | 1 | 23416 | 0.0 | 29 | 14.1 |  |
| mm | round2 | -16797.0 | -13520.01 | -3276.99 | 3 | 22355 | 0.0 | 22 | 11.6 |  |
| trend_follower | round3 | -195.0 | -298.0 | 103.0 | 2 | 635 | 0.0 | 1 | 11.1 |  |
| trend_follower | round2 | -391.0 | -180.0 | -211.0 | 4 | 1303 | 0.0 | 1 | 9.1 |  |

## Reports

- Quick look (analyze_tape): `logs/round/round3/analyze_tape.log`
- Data card: `research/reports/round3.md`
- Signals 100 ms: `research/reports/round3_signals_h100ms.md`
- Signals 1 s: `research/reports/round3_signals_h1000ms.md`
- Taker scan: `research/reports/round3_taker_scan.md`
- Market-making edge: `research/reports/round3_mm_edge.md`

## Steps

| step | status | seconds |
|---|---|---|
| baseline_best_strategy | ok | 68 |
| baseline_mm | ok | 16 |
| baseline_trend_follower | ok | 13 |
| check_champion | ok | 15 |
| analyze_tape | ok | 31 |
| features | ok | 23 |
| profile | ok | 9 |
| signals_h100ms | ok | 35 |
| signals_h1000ms | ok | 31 |
| taker_scan | ok | 23 |
| mm_edge | ok | 3 |

## Next

1. Read the data card and the quick look: momentum or reversion, spread regime, which signals are stable.
2. Start research wave 1 (Workflow tool, `scriptPath: research/workflows/research_wave.js`), args:
   `{"data": "data/round3.csv", "prior": ["data/round2.csv"], "champion": "submission/best_strategy.py", "wave": 1, "workers": 2}`
3. Confirm the top taker-scan configs in the real simulator (commands in the taker-scan report).

"""mm_r4_ins (home, R4 insurance): mm_r3_gru3 with every learned table refitted on round4 + mirror first 75 % (research.retrain, GRU seed 2): round4 1,060,473 / mirror 1,045,062; holdout 211,755 / 209,103 (mm_r3_gru3 unrefitted: 1,027,483 / 1,036,706; holdout 189,536 / 203,350).

exp_r4_auto: mm_r3_gru3 with the learned tables (ridge,mlp,mq,slow,seq) refitted by research/retrain.py on round4.csv + mirror (first 75 %).

mm_r3_gru3 (home, R3 upload candidate): mm_r3_gru2 (gate_thr 14) + rt_ms 150, fq_k_sp2 1.5 and a 50 ms hysteresis after passive flips (hy_only 1, hy_ms 50, hy_k 0.2; exp_r3_hyst): round3 653,327 / mirror 639,714 / round2 447,310; holdout 157,925 / 158,799 / 112,106 (gru2 638,024 / 625,673 / 447,035; holdout 157,152 / 158,439 / 112,310).

mm_r3_gru2 (home, R3 upload candidate): mm_r3_gru (leaderboard 976,148) with gate_thr 14 (from 11): round3 638,024 / mirror 625,673 / round2 447,035; holdout 157,152 / 158,439 / 112,310 (gru 634,519 / 624,778 / 437,941; holdout 156,075 / 157,441 / 109,156); gate 17 / 22 on the same plateau / lower.

mm_r3_gru (home, R3 upload candidate): mm_r3_msq + the streaming GRU taker predictor (seq_on 1): round3 634,519 / mirror 624,778 / round2 437,941; holdout 156,075 / 157,441 / 109,156 (msq 571,085 / 595,553 / 439,016; holdout 144,549 / 143,063 / 109,960); check PASS 6.7 min.

mm_r3_msqs (home, R3): mm_r3_msq + the streaming GRU taker predictor from exp_r3_seq (seq_on; 0 = mm_r3_msq).

mm_r3_msq (home, R3 upload candidate): mm_r3_ms (leaderboard 925,809) with the 500 ms MLP feeding the passive quote signal
(mq_h 500): round3 571,085 / mirror 595,553 / round2 439,016; holdout 144,549 / 143,063 / 109,960 (ms 143,885 / 142,614 / 107,749).

exp_r3_msq (home, R3): mm_r3_ms + a 500 / 1000 ms MLP option for the quote signal (mq_h, from exp_r3_mlpq; mq_h 0 = mm_r3_ms).

mm_r3_ms (home, R3 upload candidate): mm_r3_mlp2 (leaderboard 864,770) + the MLP in the passive quote signal (mq_on 1, mq_b 0.5,
fq_k 0.1) + a learned 5 s direction pull on top of the 30 s gate (slw_on 1, slw_h 5, slw_thr 2).
round3 573,111 / mirror 589,261 / round2 428,199; holdout 143,885 / 142,614 / 107,749 (mlp2 138,223 / 137,230 / 108,183).

exp_r3_seq (home): mm_r3_mlp2 with seq_on 1 = the taker MLP replaced by a GRU (13-dim event token -> 16 hidden,
state carried over every market event) + the same 22 hand features into a 38-64-32-1 head (research/diag/seq_r3.py,
lite tokens, T 128 training windows, run streaming). seq_on 0 = identical to mm_r3_mlp2.

mm_r3_mlp2 (home, R3 candidate): mm_r3_mlp with the g3 passive thresholds (fq_k_sp2 2.0, fq_k_sp3 1.5, rt_ms 130, gate_thr 11) and
pred_blend 0.7: round3 540,341 / mirror 560,237 / round2 427,786; holdout 138,223 / 137,230 / 108,183 (mm_r3_mlp 135,145 /
130,359 / 107,581): better on the honest holdout, -9k on the full round3.

mm_r3_mlp (home, R3 upload candidate): mm_r3_g2 with the taker ridge replaced by an MLP (22-32-16-1 ReLU on the same 22 features,
200 ms target, trained on round3 + mirror first 75 %), pred_blend 0.85, MLP evaluated when |ridge| >= 0.3.
Subagent: round3 549,721 / mirror 556,404 / round2 426,333; holdout 135,145 / 130,359 (g2 117,658 / 117,867).

mm_r3_g2 (home, R3 upload candidate): mm_r3_pms + passive filters retuned for R3 (rt_ms 100, fq_k_sp2 1.5, gate_thr 10, qs_k 0.6)
+ taker ridge refitted for a 200 ms target on round3 + mirror (first 75 %, rfit 19) at pred_blend 0.7.
round3 478,572 / mirror 477,772 / round2 426,845; holdout 117,658 / 117,867 (mm_r3_pms 104,902 / 105,585), 8/8 chunks.

mm_r3_pms (home, R3 upload candidate): mm_r3_ins + a ridge predictor refitted on round 3 (first 75 %, 150 ms target, lean
22 features) driving the IOC taker (pms_on 1, pred_blend 0.5, pred_scale 1.0; passive quotes keep fair_sig).
Subagent pms: round3 413,750 / mirror 411,861 (base 339,285), holdout 104,902 / 105,585 (base 87,007), 4/4 chunks.

mm_r3_ins (home, R3 insurance): our R2 final (mm_r2_final, R2 leaderboard 974,031) with the round-2 ridge switched off (pred_on 0).
round3 339,285 / round3_mirror 339,285 (holdout 87,007, 7/8 chunks); with the R2 ridge 338,970 / 342,176 but holdout
80,507 / 79,129; without the R2 passive filters 273-279k.

mm_r2_final (home, R2 last upload): mm_r2_rth (leaderboard 970,101) + passive refinements only, taker unchanged
(pred_blend 0.5): qs_k 0.3, fq_k_sp2 0.75, fq_k_sp3 0.15, hk_k 0.6. round2 434,477 / mirror 432,324 in the subagent grid
(+3.7k / +3.0k over mm_r2_rth).

mm_r2_rth2 (home, R2 leaderboard candidate): mm_r2_rth with qs_k 0.3 and fq_k_sp3 0.3.

round2 + round2_mirror 863,925 vs 860,077 for mm_r2_rth (leaderboard 970,101); both tapes up (+0.8k..+2.3k), i.e. a
small refinement: the 200-lot flip quote from a 0.3-tick lean (was 0.45), and at a spread >= 3 the lean threshold 0.3
(spread 2 keeps 0.7).

mm_r2_rth (home, R2 leaderboard candidate): mm_r2_rts + a stricter quote over a hole behind the touch.

hk_gap 3 / hk_k 0.8: when the next market level behind our side's touch is >= 3 ticks away, the touch quote needs
F_hat >= 0.8 ticks inside it (fq_k 0.05 otherwise): a sweep that takes the level runs through the hole (fills where the
sweep went deeper mark out -1.5 ticks/lot). round2 + round2_mirror 860,077 vs 840,149 for mm_r2_rts (both tapes ~+10k);
hk_gap 2 858,284. mm_r2_rts: fq_k_sp2 0.7, rt_ms 20, qs_k 0.45 (leaderboard 957,133).

exp_r2_rt (home, R2): mm_r2_zd + no passive quote on a touch that just retreated (+ qs_k / qs_weak as exp_r2_qsw).

round2 anatomy: market fills at a level the touch RETREATED onto mark out -0.57 / -0.42 ticks (0-50 / 50-200 ms), at a
fresh level made by an improving insert +0.64. rt_ms: after the bid touch falls (ask touch rises) the side's passive
quote is pulled for rt_ms; 0 = off (identical to mm_r2_zd).

mm_r2_zd (home, R2 leaderboard candidate): mm_r2_pred (gate 8 / 30 s) + zero-delay take (the flip IOC goes out in the
same callback as the cancel of our blocking passive quote; a guard IOC trims any |I| > 100 at once) + zero-delay
requote toward the market (zd_quote 2), quote_size 200. Subagent A. round2 local: see progress.md (2026-11-07 22:55).
Leaderboard: mm_r2_pred 797,904.

exp_r2_new_a: mm_r2_pred2 + zero-delay take (zd_take). Base = mm_r2_pred2 (home, R2 candidate): mm_r2_pred with gate_window 20 s, gate_thr 10 (fq_take_k 0.2): robust across regimes:
round2 378,507 (+6.5k), round1 480,854 (+39k), sample_v2 267,440 vs mm_r2_pred. Leaderboard: mm_r2_fq2 740,067, mm_r2_pred 797,904.

mm_r2_pred (home, R2 candidate): exp_r2_pred baked with pred_on 1, pred_mode 1 (the prediction drives only the
IOC taker test; passive quotes keep fair_sig), pred_blend 0.5 (taker signal = 0.5 ridge + 0.5 fair_sig), pred_scale 1.0,
fq_take_k 0.2, pred_model 0 (ridge fitted on the first 75 % of round2). round2 371,961 (hold 106,650, 8/8),
mirror 369,664, round1 441,626, sample_v2 265,868.

exp_r2_pred (home, R2): mm_r2_fq2 with a better F_hat - mid predictor fed to the fair taker/quoter.

research/diag/oracle_fair.py: with the REAL 150 ms move instead of fair_sig the same strategy makes 935k, so the
predictor is the bottleneck. research/diag/pred_r2.py fits a ridge (no winsorizing: the edge is in the tails) on
fair_sig at taus 20/50/70/150/300 ms, its decayed insert count, touch queues/imbalance, trade flow, last trade and
the book-hole offset, target = robust mid (spread <= 3) at t+5ms+150ms minus the current mid (ticks, the unit _fq
adds to the mid). Holdout (last 25 % of round2) corr 0.417 vs fair_sig 0.392; mean move in the top 1/3/6 % of
|pred| 3.45/2.15/1.47 ticks vs 2.91/1.86/1.31 for |fair_sig|.
  * pred_on: 1 = _fq uses pred_scale * prediction instead of fair_sig. 0 = identical to mm_r2_fq2.
  * pred_model: 0 = ridge fitted on the first 75 % of round2 (honest holdout), 1 = fitted on 100 %,
    2 = the same features with a 100 ms target (first 75 %).
  * pred_blend: the signal used is pred_blend * prediction + (1 - pred_blend) * fair_sig (1 = the prediction only).
  * pred_mode: 0 = the prediction drives both the IOC taker test and the passive quotes, 1 = taker test only
    (quotes keep fair_sig), 2 = quotes only (the taker keeps fair_sig).
Features use only market flow (our own IOC trades are skipped) and market orders at the touch.

mm_r2_fq2 (home, R2 candidate): mm_r2_fq with tau 70 ms, fq_take 200 (one IOC can reverse a full position),
fq_take_k 0.2, gate_thr 8. round2 349,077 (8/8, chunk_min +15.8k).

mm_r2_fq (home, R2 candidate): exp_r2_fq baked with the subagent's best cell: aggressive hidden-fair IOC taker (100 lots
whenever F_hat is beyond the opposite touch by 0.25 ticks, re-entry on every book update) + touch quotes only on the side F favours,
fair over 20 levels, mid at any spread, 30 s gate thr 6. round2 341,105 (8/8 chunks, chunk_min +14.6k), round1 377k, sample_v2 253k, check PASS 1.3 min.

exp_r2_fq (home, R2): exp_r2_fair turned into a FAIR-CENTRIC quoter.

The generator centres new limit orders and IOC limit prices on a hidden fair price F, and the visible mid lags it.
Instead of joining the touch and only pulling the side the signal is against, quote around the estimate
F_hat = mid + fq_scale * fair_sig (mid = the last normal mid, spread <= 3, so book holes do not move it):
  * fq_k: desired bid = floor(F_hat - fq_k), ask = ceil(F_hat + fq_k). Passive quotes are clamped to at most fq_inside
    ticks inside the market touch (never crossing it); a side whose price would be more than fq_max_behind ticks
    behind the market touch is not quoted. fq_k 0 = off (identical to exp_r2_fair under the same params).
  * fq_take / fq_slip / fq_take_cooldown_ms: when the desired bid reaches the market ask (F_hat far above), the
    passive bid is pulled (its room frees once CANCELED arrives) and an IOC buy at ask + fq_slip for up to fq_take
    lots goes out, at most once per cooldown, within the invariant; mirror for the ask. 0 = never cross (the quote
    stays clamped inside the spread).
  * fq_tol: keep a resting quote whose desired price is within fq_tol ticks (a cancel costs the ~700-lot queue).
  * fq_take_k: > 0 = the crossing test uses this half-width instead of fq_k (decouples the taker threshold).
  * fair_mid_any: 1 = the pre-insert mid is updated at any two-sided spread (lead's fix, strategies/exp_r2_taker.py);
    with fair_levels 20 the online signal matches the offline one. 0 = only while the spread is <= 3 (as exp_r2_fair).
  * fq_level: 1 = use (time-decayed mean of insert price - side offset) - mid instead of fair_sig, i.e. the
    devs are not measured against the mid at their own insert time (the mid catching up does not double count).

exp_r2_fair (home, R2): mm_r2_gate + the hidden-fair filter (radys findings s.11).

The generator places new limit orders around a hidden fair price, so every new market limit order is a noisy look at
it: dev = price - side offset - mid before the insert (offsets ~ -1.2 bids / +1.2 asks on round2, estimated online).
sig = time-decayed mean of dev (fair_tau_ms) over new inserts, found as market order ids above the highest id seen
in the first fair_levels price levels of each side (a new limit order is the last order of its level).
research/diag/fair_fills.py: our maker fills with the signal against us (buy with sig < 0, sell with sig > 0) lose
-305k at 1 s on the plain maker, those with it on our side win +106k.
  * fair_thr: pull the bid while sig < -fair_thr, the ask while sig > +fair_thr. 0 = off (identical to mm_r2_gate).

mm_r2_gate (home, R2 candidate): exp_r2_ladder with gate_thr 4, gate_max_spread 3, park_size 0, gate_rungs 1 baked in.
round2 86,333 (8/8 chunks, chunk_min +95, holdout 44,739). A passive trend follower: the against-trend side is pulled
while the robust 30 s mid drift is beyond 4 ticks, so inventory rides the minute-scale drift.

exp_r2_ladder (home, R2): exp_ladder_home (mm_park + standing rungs) + the round-2 trend gate.

Why (round2 anatomy, research/diag/queue_age.py): market orders live ~0.3 s, so an order parked at a
level >= 1 s before that level becomes the touch is at the very FRONT of the queue 84 % of the time
(2 s: 97 %). The front-of-queue oracle on round2 is worth ~+150k for the gate maker (84k -> 232k).
  * gate_thr / gate_window_us / gate_max_spread: drift = mid change over gate_window_us, sampled only
    while the spread is <= gate_max_spread (round2 has transient one-sided gaps of 10-80 ticks that are
    63 % of the mid variance; they must not trip the gate). |drift| >= gate_thr pulls the against-trend
    side (bid when falling, ask when rising). gate_thr 0 = off (identical to exp_ladder_home).
  * gate_rungs: 1 = the gate also cancels that side's rungs and parked stubs.

exp_ladder (H11): mm_park + standing "ladder" rungs behind the touch that are never moved.

  * ladder_size / ladder_depth / ladder_reserve: per side keep one ladder_size-lot order at each of
    touch-1 .. touch-ladder_depth (mirrored on the ask), placed once and then left alone while inside the
    window, so when the price arrives they are already at the front of the new touch queue (queue position
    is the edge: 0 lots ahead +0.21 $/lot, 500+ ahead loses). Rungs deeper than the window, or better than
    the touch, are cancelled. Rungs count in OUT_k; ladder_reserve 1 = touch quote first, rungs from what is
    left; 0 = rungs first, the touch quote takes the rest. ladder_size 0 = off (identical to mm_park).
    The invariant gate in _send is untouched.

mm_park (radys): exp_full_capacity + parked 20-lot stubs (park_size 20, park_depth 1, park_max 3) baked in.
round1 local pnl 452,651 vs champion 425,708.

exp_shrink (radys): exp_queue + park a stub instead of cancelling when the market improves past us.

  * park_size / park_depth / park_max: when the touch quote must move to a better price, the old order is
    shrunk with modify_order to park_size lots (keeps its queue priority, simulator reduces in place)
    instead of being cancelled; the freed room goes to the new touch quote. A parked stub is cancelled
    once it is more than park_depth ticks behind the market touch, or when the side has more than
    park_max stubs (oldest first). round1: fills with 0 lots ahead earn +0.21 $/lot, every cancel
    sends us to the back of a ~900-lot queue. park_size 0 = off.

Built from exp_queue (radys): exp_flow_pull + thin-level pull.

  * thin_pull: pull a side when the MARKET quantity at its touch (our own orders excluded) is below
    thin_pull lots, and quote it again only once it is back above thin_pull * thin_rejoin (hysteresis).
    round1 fill analysis: our fills on levels with < 100 market lots have 1 s edge -0.12..-0.49 $/lot
    (the level is about to be depleted and the price moves through us), > 1000 lots +0.32. 0 = off.

Built from exp_flow_pull (radys): exp_layers + pull after big aggressive trades.

  * flow_pull_qty / flow_pull_us: when one book update carries >= flow_pull_qty lots of
    buyer-initiated volume (book_side 'ask'), pull our ask for flow_pull_us (and the bid after
    seller-initiated volume). round1: mid moves +0.52 tick in the aggressor's direction within 1 s
    after p90+ trades, so the side the flow hits next is adversely selected. 0 = off.

Built from exp_layers (radys): exp_imb_pull + a second resting level per side.

  * layer_size / layer_offset: besides the touch quote, keep up to layer_size lots per side
    layer_offset ticks behind it (bid - offset / ask + offset). Big sweeps that reach it revert
    (sample_v2: -0.13 tick after big trades), so the deeper fill is cheaper. The invariant is
    unchanged: both levels count in OUT_k; the touch quote is served first. 0 = off.

Built from exp_imb_pull (radys): Honza's mm.py + adverse-selection pull filter.

Change vs mm.py (both off by default = identical to mm.py):
  * imb_pull: when L1 imbalance (qb - qa)/(qb + qa) < -imb_pull, pull the bid (price about to
    fall through it); when > +imb_pull, pull the ask. sample_v2: L1 imbalance corr with the
    100 ms forward mid is +0.35, so the side we pull is the one about to be run over.
  * inv_stop: stop quoting the side that would grow |I| once |I| >= inv_stop.

Original mm.py docstring:
Parametric two-sided market maker whose position limit is enforced by construction.

Quotes one passive LIMIT order per side at (or one tick inside) the market touch, shifted
by an inventory skew and an optional L1-imbalance alpha. Every tunable lives in
`MarketMaker.PARAMS` (the team runner overrides it by subclassing); `__init__` reads it
only through `self.PARAMS[...]`.

HARD INVARIANT (why the 10,000/s penalty cannot happen)
-------------------------------------------------------
Let M = max_position (clamped to <= 100, the exchange limit), I = our inventory, and for
side k let OUT_k be the sum of `remaining` over every order of ours on that side that is
not yet known to be dead: in flight to the exchange, resting, or resting with a cancel in
flight (a cancel can lose the race against a fill, so it counts until CANCELED arrives).
With s_buy = +1 and s_sell = -1 we keep, at every moment our code can observe,

    (B)  I + OUT_buy  <= M        and        (S)  -I + OUT_sell <= M.

Proof by induction over the only events that change I or OUT:
  * `_send` (the only place an order is created) refuses any q with s*I + OUT_k + q > M,
    so a new order keeps (B)/(S).
  * Buy fill of f: I += f, OUT_buy -= f, so (B) is unchanged and -I + OUT_sell drops by f.
    Sell fill symmetric. The simulator reports each fill synchronously, after updating its
    own inventory and before anything else can happen, so our I equals the exchange's I.
  * CANCELED, REJECTED, MODIFIED and IOC residuals only lower OUT_k.
  * A market cancel never touches our orders, and an order's remaining quantity never grows.
`remaining` here is an upper bound on what the exchange can still fill, so every fill that
can ever happen is already counted in OUT. Since OUT_k >= 0, (B) and (S) give
-M <= I <= M at all times: |I| <= M <= 100, hence zero breach penalty, even if every
outstanding order fills.
The reject rule |I + s(R + q)| > 1000 can never fire either: R + q <= OUT_k (+q), so
s*I + R + q <= M <= 100, and s*I >= -M, so the value lies in [-100, 100].
"""

from bisect import bisect_left, bisect_right
from collections import deque
from math import exp, floor, log1p

import numpy as np

# Ridge predictor of (robust mid at t+5ms+150ms) - mid now, folded to raw-feature weights: (c0, weights in PRED_NAMES order).
PRED_NAMES = ('fs20', 'fs50', 'fs70', 'fs150', 'fs300', 'fs70_x_lw', 'fs70_cube', 'sgnflow100_x_absfs', 'fs70_x_spread',
              'spread', 'imb1', 'cnt_imb1', 'lq_b', 'lq_a', 'ltr_sign', 'ltr_lsz', 'ltp_dev', 'hole', 'flow_ev10',
              'flow_ms100', 'flow_ms1000', 'dt_tr_log')
PRED_MODELS = (
    # fitted on the first 75 % of round2 (time), holdout corr 0.417
    (-0.1640373, (0.1537846, 1.5590139, -1.9111093, 0.5027856, -0.1723518, 0.1470229, 0.0134986, 0.2770717, 0.014809,
                  0.0323918, -0.1716682, 0.006399, 0.0677491, -0.0504011, -0.106348, 0.0074704, 0.0968138, -0.2549203,
                  0.0004209, 0.0001058, -1.2e-06, 0.0018721)),
    # fitted on 100 % of round2
    (-0.156208, (0.2649571, 1.9563702, -2.2357974, 0.6931888, -0.2452375, 0.0289781, 0.0098034, 0.2456548, 0.0117925,
                 0.0415263, -0.1733876, 0.0089595, 0.0649292, -0.0500369, -0.0969171, 0.0070827, 0.0767696, -0.3871174,
                 0.0004106, 7.41e-05, 6.9e-06, 0.0021099)),
    # H = 100 ms instead of 150, fitted on the first 75 % of round2, holdout corr 0.421
    (-0.1376293, (0.1241886, 1.0000457, -0.8574578, 0.1962215, -0.0459786, -0.0031503, 0.0115308, 0.2154807, 0.0168906,
                  0.0406975, -0.1544921, -0.0163024, 0.0655148, -0.0529128, -0.0901387, 0.0057237, 0.0798153, -0.2998945,
                  0.0003081, 5.95e-05, -3e-06, 0.001068)),
    # exp_r3_pms (research/diag/pred_ms_r3.py): lean ridge, H = 150 ms, fitted on the first 75 % of round3, holdout corr 0.456
    (-0.062417, (0.2775507, -1.5860022, 4.0092883, -1.1545062, 0.4269749, -0.5366721, 0.001776, 0.0732531, 0.0104478,
                 0.0365482, -0.1613575, 0.1527298, 0.0518662, -0.0493269, -0.054811, 0.0044655, 0.1031784, -0.4176847,
                 0.0003904, 0.0003088, -1.74e-05, -0.0021945)),
    # same, H = 500 ms, holdout corr 0.450
    (0.0014319, (0.4915197, -3.4882645, 5.7144612, -3.4437006, 1.7689845, 0.0203486, 0.0034531, 0.2038764, 0.0073592,
                 0.0532544, -0.2642959, 0.4456907, 0.0198291, -0.0235174, -0.07914, 0.022941, 0.1142459, -0.548584,
                 0.0006258, 0.0006661, -5.49e-05, -0.0171894)),
    # rfit 5 (parity_r3_75); params rfit=5
    (-0.0624031, (0.277322, -1.5824591, 4.0031018, -1.1521293, 0.4264759, -0.5362993, 0.0017923, 0.0731271, 0.0104396, 0.0367361, -0.1611373, 0.1525277, 0.0518743, -0.0493497, -0.0542882, 0.004415, 0.1031497, -0.4180602, 0.0003906, 0.0003078, -1.76e-05, -0.0022234)),
    # rfit 6 (r3_100); params rfit=6
    (-0.0312048, (0.2524195, -1.3480718, 3.3785846, -0.861668, 0.3252749, -0.4616473, 0.0039907, 0.0887642, 0.0104336, 0.0330804, -0.1469838, 0.1544691, 0.0474075, -0.0491369, -0.0678913, 0.0067726, 0.1081369, -0.4207363, 0.0003946, 0.0002871, -1.46e-05, -0.0018087)),
    # rfit 7 (r3m_75); params rfit=7
    (0.0057834, (0.2815741, -1.5935843, 3.9275782, -1.1594923, 0.4303528, -0.510283, 0.005897, 0.0708377, 0.0107017, -0.0030404, -0.1612667, 0.1574112, 0.049974, -0.050176, -0.0588904, 0.005253, 0.1088707, -0.4565042, 0.0003878, 0.0003099, -1.47e-05, -0.0002002)),
    # rfit 8 (r3m_100); params rfit=8
    (0.0054826, (0.2466326, -1.2869831, 3.2095648, -0.8381711, 0.3205404, -0.433942, 0.0090329, 0.0897958, 0.0105591, -0.0036631, -0.1470923, 0.1603695, 0.0478484, -0.0478539, -0.0724708, 0.0077466, 0.1125127, -0.4387961, 0.0003906, 0.0002869, -1.14e-05, -0.0002533)),
    # rfit 9 (r3r2_75); params rfit=9
    (-0.0713038, (0.2382439, -0.5503573, 2.2009459, -0.6307873, 0.2446267, -0.3812074, 0.0104099, 0.1187834, 0.0122256, 0.0135575, -0.1686974, 0.1091626, 0.0579816, -0.049788, -0.0780315, 0.0067838, 0.1084385, -0.3902581, 0.0003895, 0.0002508, -8.2e-06, -0.0010775)),
    # rfit 10 (r3r2_100); params rfit=10
    (-0.0648742, (0.2105307, -0.1880777, 1.8586417, -0.4405044, 0.1869755, -0.4230065, 0.0032603, 0.1277431, 0.0134098, 0.0247087, -0.1629833, 0.1038543, 0.0551304, -0.0499972, -0.08014, 0.0072563, 0.098058, -0.3955948, 0.0003957, 0.000219, -6e-06, -0.0005508)),
    # rfit 11 (h100); params rfit=11
    (-0.0535764, (0.1986696, -1.1499214, 3.5870151, -0.8245487, 0.2840145, -0.6206259, 0.0026813, 0.0370241, 0.0109065, 0.0338854, -0.1289682, 0.0896141, 0.048413, -0.0468462, -0.0542142, 0.0021219, 0.0965979, -0.4151024, 0.0003238, 0.0002183, -1.65e-05, -0.0013505)),
    # rfit 12 (h200); params rfit=12
    (-0.0827942, (0.3240314, -1.8918189, 4.2843136, -1.4612609, 0.5873722, -0.4526961, 0.0015868, 0.1012547, 0.0097485, 0.044972, -0.166947, 0.2014094, 0.0470965, -0.0439305, -0.0558036, 0.0069273, 0.109682, -0.4199382, 0.0004335, 0.0003967, -1.95e-05, -0.0010397)),
    # rfit 13 (a30); params rfit=13
    (-0.0622792, (0.2243555, -1.1074354, 3.3663358, -0.8674549, 0.3337896, -0.5294242, 0.0018603, 0.0728563, 0.0105099, 0.0367516, -0.1610352, 0.1528795, 0.0518183, -0.0493092, -0.0542123, 0.0044774, 0.1029307, -0.4178398, 0.0003941, 0.0003062, -1.79e-05, -0.0022288)),
    # rfit 14 (a3); params rfit=14
    (-0.0624589, (0.3015645, -1.7992775, 4.2923061, -1.2817882, 0.4686366, -0.5389994, 0.0017672, 0.0732306, 0.0104078, 0.0367303, -0.1611726, 0.1523779, 0.0518954, -0.049364, -0.054311, 0.0043852, 0.1032468, -0.4181489, 0.000389, 0.0003085, -1.74e-05, -0.0022209)),
    # rfit 15 (h250); params rfit=15
    (-0.07794, (0.3595536, -2.2248901, 4.6752248, -1.821058, 0.7794161, -0.3920195, 0.0019532, 0.1302642, 0.008737, 0.0422214, -0.170975, 0.2523107, 0.0404407, -0.0357294, -0.0664491, 0.0117513, 0.1115327, -0.4640593, 0.0004835, 0.0004559, -2.33e-05, -0.0042474)),
    # rfit 16 (h300); params rfit=16
    (-0.0724841, (0.3900014, -2.5147352, 4.8607743, -2.1605277, 0.9738315, -0.2807812, 0.0026442, 0.1481326, 0.0081509, 0.0536237, -0.1987224, 0.303423, 0.0365457, -0.0342982, -0.066235, 0.014328, 0.1113762, -0.4866288, 0.0005272, 0.0005067, -2.73e-05, -0.0055818)),
    # rfit 17 (h400); params rfit=17
    (-0.0282405, (0.466667, -3.2114534, 5.4724355, -2.8877678, 1.3836155, -0.1034287, 0.003558, 0.180911, 0.0075644, 0.0506587, -0.2457532, 0.3890844, 0.0306282, -0.0309191, -0.0744028, 0.0204671, 0.111792, -0.5352834, 0.0005708, 0.0005952, -4e-05, -0.0130527)),
    # rfit 18 (h200_r3r2_75); params rfit=18
    (-0.0973287, (0.2980089, -0.8502869, 2.4510317, -0.906685, 0.37287, -0.2955706, 0.0099235, 0.1505303, 0.0114378, 0.0158284, -0.1828066, 0.154566, 0.0555681, -0.044164, -0.0873357, 0.010265, 0.1145985, -0.3912, 0.0004421, 0.0003158, -8.7e-06, -0.0008097)),
    # rfit 19 (auto: h200 on round4 + mirror, first 75 %, research/retrain.py); params rfit=19
    (0.0, (0.4391014, -1.7195359, 3.922156, -2.2004199, 1.5018903, -0.3131962, 0.0088583, 0.0533107, -0.0117911, 0.0, -0.151299, 0.1926082, 0.0417247, -0.0417247, -0.032648, -0.0081436, 0.1781465, -0.2981396, 0.0004944, 0.0004517, -5.49e-05, 0.0)),
)
# exp_r3_mlp: 22-32-16-1 ReLU MLP on the same 22 features, target = 200 ms (robust mid at t+5ms+200ms - mid now), fitted on the
# first 75 % of round3 + mirror (research/diag/mlp_r3.py); holdout corr 0.49 vs 0.463 for the ridge. Inputs clipped at +-8 sd.
MLP_MEAN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, -0.0, 1.257423, 0.0, 0.0, 5.846345, 5.846663, 0.0, 5e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 3.98748]
MLP_SCALE = [1.124389, 0.990516, 0.944776, 0.844764, 0.756599, 2.576755, 18.120184, 0.790505, 15.923768, 0.695558, 0.651213, 0.540523, 1.677436, 1.677418, 0.999993, 4.403104, 1.087599, 0.310604, 132.394562, 334.616058, 1066.178833, 1.340722]
MLP_LAYERS = [
    ([[-0.089962, 0.071676, 0.088856, 0.011464, 0.188966, 0.267389, 0.314488, 0.086875, 0.133872, -0.054612, 0.129885, -0.037057, 0.085819, -0.009956, 0.320303, -0.217636, -0.039207, -0.43886, -0.059913, -0.100801, -0.059342, -0.343111, -0.029467, 0.004529, -0.048367, -0.20405, 0.111709, 0.199453, -0.125659, 0.226796, 0.216135, -0.118335], [-0.102902, 0.24559, -0.000929, -0.064679, -0.15012, -0.065132, -0.109088, -0.261142, -0.083204, 0.150888, -0.274254, -0.123232, 0.141765, -0.088469, 0.388418, -0.045825, -0.013092, -0.041389, 0.175862, -0.331834, -0.090137, -0.102053, 0.173239, -0.030476, -0.222402, 0.073855, -0.135047, 0.048498, -0.257753, -0.048489, 0.17491, -0.184788], [0.036004, 0.085467, -0.019277, 0.076447, -0.14399, 0.011547, 0.014398, -0.1834, -0.001407, -0.09308, 0.028406, 0.20059, -0.129351, 0.105731, 0.235186, 0.008208, 0.098029, -0.139835, 0.152386, 0.040211, 0.030399, 0.027189, 0.239553, 0.076118, 0.049421, 0.218143, -0.024327, 0.199249, -0.099198, -0.202867, -0.219193, -0.031398], [0.101172, 0.089781, -0.126779, 0.118935, -0.257823, 0.152781, -0.131412, 0.104399, 0.181096, 0.051238, 0.178275, 0.01551, -0.282567, -0.188408, -0.41647, 0.039664, 0.026291, 0.119126, 0.129507, 0.04179, 0.094929, -0.164789, 0.167672, 0.191705, 0.133311, 0.181784, -0.016413, 0.141997, 0.089007, 0.169191, -0.158809, 0.138646], [0.270521, 0.025846, 0.133787, -0.325331, 0.041973, -0.473318, -0.257824, 0.465915, -0.240773, -0.194882, -0.161834, -0.392572, 0.005472, -0.110639, -0.477257, -0.402242, -0.107429, -0.052575, 0.097933, 0.642674, -0.360747, 0.016253, 0.297683, 0.054407, 0.242243, -0.341264, 0.292866, 0.078587, -0.153993, -0.094364, -0.411528, 0.492584], [0.034649, -0.048402, 0.023962, 0.256311, -0.102866, -0.253661, -0.343926, 0.078197, -0.266941, 0.073406, -0.129997, 0.227176, 0.220091, -0.110719, 0.014614, 0.041224, -0.167173, 0.263146, 0.06885, -0.254481, 0.06685, -0.021455, 0.213877, -0.096814, 0.00395, -0.121895, -0.045083, 0.250277, 0.014816, -0.198848, -0.178523, -0.230652], [-0.061836, -0.22961, 0.207836, -0.22327, 0.320167, -0.099177, -0.09362, -0.175668, -0.316686, -0.447099, -0.058628, -0.584306, -0.335734, -0.187834, 0.357512, 0.024207, 0.540562, 0.231203, -0.358895, -0.292817, 0.145168, -0.006968, -0.214811, 0.297062, 0.234121, 0.16562, 0.420118, -0.15642, -0.043569, 0.458055, -0.003936, -0.02091], [-0.580289, -0.066732, 0.008257, 0.364866, 0.177612, 0.14222, 0.176611, 0.033115, -0.070205, 0.052028, 0.079636, -0.071416, 0.072362, -0.265633, -0.075685, -0.108429, 0.126501, -0.01213, 0.154202, 0.085309, 0.035911, 0.169567, 0.059427, 0.149624, 0.155532, 0.102662, -0.046413, -0.028972, 0.051631, -0.190055, 0.025966, -0.223394], [-0.232644, -0.2492, 0.464198, 0.297613, -0.100646, -0.371575, 0.02403, 0.438682, -0.301287, -0.322173, 0.044206, -0.53591, -0.038958, 0.328356, -0.444613, -0.203425, -0.271056, 0.155262, -0.402131, -0.413294, 0.099844, -0.434435, 0.110854, 0.12439, -0.122376, -0.083581, 0.096685, 0.096898, -0.397924, -0.061673, 0.275281, 0.640593], [-0.091171, -0.636743, 0.291846, -0.158396, -0.245109, 0.251333, 0.03289, -0.049968, 0.000199, 0.051313, -0.249775, -0.194953, 0.105525, -0.356097, -0.011955, 0.046214, -0.261826, 0.129925, -0.191846, -0.006944, -0.007104, 0.101131, -0.156719, -0.213236, 0.053204, 0.173509, 0.155346, 0.239906, -0.537444, 0.401803, -0.181451, -0.136187], [0.036905, -0.017074, -0.023679, -0.069212, -0.205748, 0.120716, 0.327626, -0.16731, -0.078223, -0.027409, 0.027684, -0.088541, 0.013484, 0.06151, -0.005702, 0.232783, -0.075434, 0.018523, -0.038155, 0.122852, -0.061139, 0.233475, 0.141579, 0.094716, 0.11365, 0.193274, -0.027804, 0.216412, -0.055063, 0.191127, 0.065462, -0.081518], [-0.045967, 0.03241, 0.212961, -0.030368, -0.219951, -0.286899, 0.417356, 0.218492, -0.010065, -0.007133, 0.008096, -0.325341, -0.041446, 0.161771, 0.242152, -0.248244, -0.380046, 0.243826, -0.251115, -0.069183, 0.11758, -0.31726, -0.175384, 0.565426, -0.078215, -0.216322, 0.191506, -0.031085, -0.052599, -0.130409, -0.053986, 0.131113], [0.114936, -0.119373, -0.158327, -0.034657, -0.154365, -0.069426, 0.060829, 0.021474, 0.293874, -0.203273, -0.017543, -0.141167, 0.174378, 0.460189, -0.104291, 0.182113, 0.126097, -0.168164, 0.249372, 0.018838, 0.040596, 0.113785, 0.009048, 0.313659, -0.019012, 0.063026, -0.026789, 0.06529, 0.126471, 0.254981, 0.035797, -0.015364], [0.34822, 0.056826, 0.086546, 0.072823, -0.050809, 0.171125, -0.029502, 0.217394, 0.047927, -0.045105, -0.126559, -0.039124, 0.210689, 0.363804, 0.090129, 0.099882, 0.209276, -0.271456, 0.464499, 0.163066, -0.033996, -0.120732, -0.271241, 0.032251, 0.030683, -0.114168, -0.259815, -0.132626, 0.029837, 0.217245, -0.014315, -0.002332], [0.282858, 0.301311, -0.118654, 0.054043, -0.427624, 0.289172, 0.164763, 0.031301, 0.299044, -0.195009, -0.327757, 0.03553, -0.210786, -0.048647, 0.036709, 0.27148, 0.160869, 0.15773, -0.196113, 0.076104, -0.293057, -0.231811, -0.012122, -0.36513, -0.489261, -0.035809, 0.160297, 0.002431, 0.071263, -0.018617, 0.032206, -0.233878], [0.005362, 0.003389, 0.086681, 0.239501, 0.055698, -0.315279, 0.185012, -0.077927, -0.205588, -0.048187, -0.200643, 0.067489, 0.298011, -0.226308, 0.044141, 0.029703, -0.148786, 0.085515, -0.218057, -0.305268, 0.200579, 0.118367, -0.199794, 0.033181, 0.053708, -0.100213, -0.225993, 0.052164, 0.14472, -0.057044, 0.126971, 0.035645], [-0.304622, -0.471118, 0.437666, -0.507329, 0.439246, -0.228926, 0.249459, 0.070846, 0.167477, 0.094623, 0.0066, 0.516924, 0.293368, 0.043234, 0.14712, -0.392171, -0.385753, -0.141776, 0.576312, 0.006367, -0.437061, 0.024283, 0.23431, 0.443216, -0.353457, 0.014877, -0.213233, -0.159259, -0.08601, -0.507555, -0.101624, 0.357582], [-0.072117, -0.31592, -0.237855, 0.088514, -0.028887, 0.226691, -0.233849, 0.472939, 0.009225, 0.102906, -0.115077, 0.005045, 0.089407, -0.370425, -0.53479, -0.173432, 0.006755, 0.250737, 0.161426, 0.249139, 0.074915, -0.11766, 0.490973, 0.106767, 0.038639, 0.027074, -0.134749, -0.045342, -0.013957, 0.04639, 0.470051, 0.041734], [0.123325, -0.041342, 0.014534, 0.284976, 0.159482, 0.013985, -0.052853, 0.199273, -0.039528, 0.011156, -0.084459, 0.034244, 0.039698, -0.046772, 0.019402, -0.098618, 0.00073, -0.102615, -0.075834, -0.070243, 0.039888, 0.047009, 0.033793, -0.15691, 0.044974, -0.051207, 0.018089, -0.00485, 0.165962, -0.02533, -0.003002, 0.121324], [0.240993, 0.148178, 0.159328, -0.137395, 0.201965, -0.36697, -0.115851, 0.139567, -0.24091, 0.163309, -0.387723, -0.090127, -0.126576, 0.136945, -0.055233, -0.001586, -0.198145, -0.211304, -0.06359, -0.450822, 0.460753, 0.168758, 0.052183, 0.319074, 0.702598, 0.086526, -0.014461, 0.040407, -0.267732, 0.021437, -0.121594, 0.101632], [-0.382984, 0.1649, 0.299605, 0.203085, -0.197667, 0.057709, -0.035022, -0.210921, 0.116261, 0.09742, 0.002051, 0.192115, -0.096023, 0.494463, -0.033445, 0.042531, 0.055574, 0.345467, -0.293271, -0.201078, 0.148855, -0.049946, -0.220067, -0.015709, -0.116926, -0.306297, -0.197636, 0.006148, 0.039292, 0.031164, 0.312956, -0.164906], [0.032163, 0.03067, 0.090235, -0.112208, -0.068562, -0.010277, 0.065168, -0.035514, -0.1565, 0.790293, 0.101466, 0.578844, -0.551932, -0.050626, -0.032238, -0.161629, -0.464671, -0.164676, 0.094794, -0.129138, -0.000647, 0.075863, -0.049422, -0.109879, -0.014828, -0.062967, 0.641412, -0.049106, 0.034163, -0.010114, -0.054157, 0.083797]], [-0.234445, 0.099795, -0.16079, -0.028827, 0.245438, 0.034169, 0.010354, -0.210037, 0.305644, -0.270991, 0.33408, 0.026519, -0.125302, 0.320126, -0.046415, -0.287816, 0.013544, 0.243424, 0.192331, -0.570373, -0.029512, 0.006022, -0.421865, -0.550891, 0.257785, -0.500393, -0.127368, -0.186365, 0.225873, 0.214236, -0.173442, -0.126699]),
    ([[0.032249, 0.007262, -0.17206, -0.352592, 0.013006, -0.119119, -0.058078, -0.748441, -0.220723, -0.25578, 0.046782, 0.113285, 0.029745, -0.210351, -0.20782, -0.6731], [-0.515443, 0.111253, -0.074504, 0.122065, -0.140235, -0.16076, 0.007417, 0.30784, -0.030634, 0.193386, 0.244787, -0.01925, 0.208215, -0.443021, 0.048415, -0.662306], [-0.179222, 0.124296, -0.343083, 0.128812, 0.163583, -0.178166, 0.131495, -0.040668, 0.21976, -0.062384, 0.031248, 0.11014, -0.128779, -0.543731, 0.349675, 0.101553], [-0.418956, -0.255862, -0.37332, -0.185457, -0.150376, 0.166875, 0.078387, -0.375334, -0.187104, 0.140928, 0.057485, 0.00804, -0.53657, -0.336239, -0.250286, -0.46942], [0.002154, 0.218319, -0.02388, 0.283764, 0.066198, 0.014506, 0.121675, 0.298712, 0.301305, -0.043745, 0.196959, 0.199353, 0.294514, 0.159398, -0.034325, -0.267241], [0.000547, -0.102192, -0.10184, -0.260297, -0.051191, -0.134117, -0.188087, -0.259177, -0.422208, -0.243784, 0.139737, 0.167034, 0.173203, -0.005621, -0.598117, -0.310424], [-0.194063, -0.041759, 0.225849, -0.306623, -0.254616, -0.032812, 0.065806, -0.059998, -0.318154, -0.132099, 0.179734, -0.031484, -0.229978, -0.345665, -0.482797, -0.203005], [-0.022779, -0.145, 0.485038, 0.231342, 0.326467, -0.123439, -0.130482, 0.11303, 0.004314, 0.180631, 0.192351, -0.350127, -0.047395, 0.392827, 0.268205, -0.314509], [0.034101, -0.15812, 0.110582, -0.156833, -0.081929, 0.089591, 0.135485, -0.298212, -0.414635, -0.210785, -0.028527, -0.083653, -0.042215, -0.152065, -0.54544, 0.192197], [0.121017, 0.22674, 0.086862, 0.295928, 0.09461, -0.377363, 0.079382, -0.185051, -0.124164, 0.046249, -0.13618, 0.139017, 0.222171, 0.221649, -0.12626, 0.314871], [0.099214, 0.075325, 0.198777, -0.269691, 0.04041, -0.015861, -0.140383, -0.276143, -0.502873, -0.169512, 0.151561, 0.007609, 0.149566, 0.178903, -0.648063, -0.029569], [-0.087239, -0.111048, -0.109737, -0.09699, 0.069089, -0.063573, 0.194915, -0.618376, -0.024735, -0.404594, -0.233924, 0.051038, -0.17747, -0.011965, -0.232775, 0.298501], [-0.085339, 0.039046, -0.411377, 0.260906, -0.32728, 0.135068, -0.114144, 0.261857, 0.170213, -0.24407, -0.277483, -0.245573, -0.152429, -0.14057, -0.165592, -0.452554], [-0.21403, -0.121609, -0.289261, 0.142095, 0.103835, 0.130284, 0.082723, -0.75683, -0.00943, -0.142139, -0.242905, -0.362525, 0.009534, -0.011698, -0.114883, -0.091231], [0.226984, 0.115472, 0.190149, 0.302865, 0.288014, -0.125444, -0.213425, 0.112155, 0.249586, 0.553002, -0.039604, 0.193076, 0.220772, 0.186632, 0.318595, -0.056211], [0.114901, 0.123616, -0.094221, 0.114483, 0.022981, 0.114173, -0.126092, 0.103871, -0.079825, 0.442085, 0.138538, 0.186344, 0.096293, 0.115787, 0.296768, 0.249033], [0.013895, 0.036567, -0.092247, -0.226785, 0.249313, 0.186673, -0.13469, -0.152576, -0.076694, -0.026374, -0.184652, 0.269736, -0.001729, 0.118811, 0.150371, 0.239675], [0.331999, 0.119468, -0.075342, -0.03664, -0.129685, -0.049557, -0.145402, -0.141327, 0.265893, 0.063087, 0.099778, 0.092569, 0.1927, 0.25979, 0.355968, 0.16648], [-0.292635, -0.048814, -0.09897, -0.144634, -0.183135, 0.076003, 0.085594, -0.227734, -0.040431, 0.030026, -0.225642, -0.14032, -0.219556, -0.274688, 0.139361, -0.329167], [-0.201468, 0.032149, 0.002718, -0.857334, 0.348105, 0.022822, 0.099794, -0.330075, -0.007625, 0.029069, 0.022434, -0.08759, -0.267794, 0.083701, 0.209052, 0.202731], [0.130767, -0.029811, -0.260633, -0.226747, -0.419615, -0.190597, 0.236864, 0.011343, -0.026694, -0.264834, -0.152517, -0.053905, -0.37528, 0.020581, -0.22875, 0.149585], [-0.011227, -0.00895, 0.069119, 0.469982, 0.124413, 0.008546, 0.089136, 0.214863, 0.186889, -0.017404, 0.151284, 0.088948, 0.214438, 0.050971, 0.26229, 0.092581], [-0.000878, -0.02705, 0.076931, 0.028662, 0.378875, 0.012073, -0.550542, 0.215937, 0.216963, 0.070995, -0.053571, -0.11053, 0.31893, 0.199134, 0.000533, -0.031843], [-0.431203, 0.086748, 0.20765, 0.249704, 0.225892, -0.085968, -0.260514, 0.071027, -0.020131, 0.096797, 0.360237, -0.240912, -0.313241, 0.100604, 0.156286, 0.029093], [-0.127261, -0.33493, 0.059178, 0.00259, 0.145823, 0.352954, 0.002821, 0.079307, -0.197514, 0.1505, -0.030392, -0.164905, -0.638865, 0.140678, 0.075548, 0.261611], [0.278962, -0.234888, -0.002485, -0.421954, 0.16642, 0.076936, 0.247175, -0.029571, -0.382948, -0.462765, -0.067853, 0.119798, 0.030897, -0.15027, -0.194625, -0.302183], [-0.112722, -0.134354, -0.071288, 0.138475, -0.292028, 0.087688, -0.059398, 0.009894, 0.183452, -0.037564, 0.29486, -0.103573, -0.185907, -0.211146, -0.20711, -0.221882], [0.244646, -0.016793, -0.375277, 0.100461, -0.11161, -0.19246, 0.175082, 0.004744, 0.185247, -0.023576, 0.170136, 0.140878, 0.090738, -0.064292, -0.028869, 0.217794], [0.215721, 0.057626, -0.104621, -0.222249, 0.180289, 0.019491, -0.037452, -0.530809, -0.300908, -0.213075, 0.204083, -0.006017, 0.043966, 0.095102, 0.184234, 0.160759], [0.062482, 0.057109, 0.127533, -0.230331, -0.093226, 0.164313, -0.033276, 0.419763, 0.115383, -0.208568, -0.143458, 0.341868, 0.140621, -0.024353, 0.243419, -0.038024], [0.367, -0.015241, 0.15114, 0.46193, 0.107623, -0.086542, 0.069133, -0.290564, 0.01306, 0.745471, -0.355838, -0.101514, 0.218096, 0.12986, -0.095527, -0.03079], [0.166667, -0.158874, 0.32757, 0.182931, 0.125651, -0.012773, 0.115027, 0.13591, 0.200343, 0.380473, 0.177946, 0.086432, 0.24283, 0.274347, 0.19671, -0.093317]], [0.020552, 0.463364, 0.152127, -0.183592, -0.44268, 0.20316, 0.186495, 0.045338, 0.350168, 0.039488, 0.012778, -0.039163, -0.051064, -0.140448, 0.004753, -0.355939]),
    ([[-0.791889], [-0.248185], [-0.458888], [0.684866], [-1.056487], [-0.200262], [-0.314857], [0.728128], [0.575355], [0.731124], [0.310544], [-0.549394], [-0.649493], [-0.327337], [0.623176], [-1.108892]], [0.279174]),
]
# exp_r3_slow: slow-direction ridges (research/diag/slow_r3.py): targets rm(t+1s)/rm(t+5s) - rm(t); (mean, scale, w on clipped z, intercept)
SLW_NAMES = ['d1', 'd5', 'd15', 'd30', 'd60', 'fs20', 'fs50', 'fs70', 'fs150', 'fs300', 'fl1', 'fl3', 'fl10', 'spread', 'hole', 'd5_abs', 'd30_abs']
SLW_STD1 = ([0.0, 0.0, 0.0, 0.0, 0.0, 7.562321557048493e-19, -1.1343482335572739e-18, -5.671741167786369e-19, -1.8905803892621232e-19, 1.1343482335572739e-18, 0.0, 0.0, 0.0, 1.2572534685440513, 0.0, 10.639801906763806, 28.799029822078616], [6.72849538126497, 19.8058956257327, 34.925161910299096, 44.72666958616459, 57.636846319296275, 1.1243487056677264, 0.9903909371630099, 0.9446913427593254, 0.8452682282888074, 0.7575381583058208, 1067.5606541222405, 2053.035725905977, 4046.2991308026644, 0.6179080587708422, 0.3127841039679992, 16.705331990766382, 34.22120473597514], [0.6490227662551226, 0.3600762349252582, -0.1832944003136108, -0.09733275171505404, -0.10066480452612983, 0.8482856190320313, -3.2486297440276823, 6.1619984101404714, -3.540934484781457, 3.1035095898512166, -0.6019915249010418, 0.06557241931064624, -0.1855095648918967, -0.002102755891520747, 0.4105229362630337, 0.0003153876484541001, 0.00020715056621090425], 0.0)
SLW_STD5 = ([0.0, 0.0, 0.0, 0.0, 0.0, 7.568942287397852e-19, -1.1353413431096778e-18, -5.676706715548389e-19, -1.892235571849463e-19, 1.1353413431096778e-18, 0.0, 0.0, 0.0, 1.2574354160321035, 0.0, 10.646654416476506, 28.81409587438229], [6.7313766144182345, 19.814344420832445, 34.939862329400235, 44.74491730719747, 57.65822173996363, 1.124692105470714, 0.9907164467252751, 0.9450073668099886, 0.8455601770714993, 0.7578101560190531, 1067.786637740178, 2053.787560401509, 4047.179122347928, 0.6181145992138308, 0.3129209935553393, 16.710984248831306, 34.23237508220454], [2.9421164343350763, 0.7964360421909548, -1.0744230210945729, -0.9234918162695617, -0.8475723430517554, 1.4775048291769728, -4.635873707445536, 9.213729195881914, -4.907517756528247, 6.23467901404692, -2.386919742393157, 0.4346797676233983, -1.5368709559241014, 0.001829056109893383, -0.22349228908983945, -0.0002742367847445596, -0.00018005766511644536], 0.0)
# exp_r3_mlpq: quote-signal MLPs, 22-32-16-1 ReLU, targets 500 / 1000 ms (research/diag/mlpq_r3.py), same features and clip.
MLPQ = {}
MLPQ[500] = ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, -0.0, 1.257441, 0.0, 0.0, 5.84623, 5.846549, 0.0, 5e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 3.987547], [1.124422, 0.990545, 0.944803, 0.844787, 0.75662, 2.57683, 18.120787, 0.790527, 15.924298, 0.695578, 0.651228, 0.54053, 1.677429, 1.677372, 0.999993, 4.403117, 1.087628, 0.310614, 132.397858, 334.626434, 1066.212891, 1.340704], [([[0.046726, -0.070283, 0.041148, -0.121056, 0.039105, 0.323323, 0.294197, 0.053627, 0.087933, 0.485461, 0.09108, 0.010768, 0.086605, 0.020133, 0.033459, -0.19678, -0.051887, -0.327683, -0.091245, 0.059482, -0.026663, -0.468369, -0.145178, -0.091014, -0.119923, 0.013569, -0.033703, -0.074339, -0.111327, 0.308164, 0.131393, -0.01286], [-0.018247, 0.179254, 0.108377, -0.312966, -0.144238, -0.159034, 0.044336, -0.066689, -0.134883, 0.383292, -0.267714, -0.163974, 0.223166, -0.054344, 0.124266, -0.049885, -0.163316, -0.085414, 0.08333, -0.043674, -0.0897, -0.166446, 0.097537, -0.092006, -0.308528, -0.134043, -0.0985, 0.004593, -0.136702, 0.04477, 0.126643, 0.11769], [0.060343, 0.034685, 0.051102, -0.004343, -0.114597, -0.04816, 0.164206, -0.050273, -0.022993, -0.039793, 0.077041, 0.165135, -0.130236, 0.152316, 0.093886, 0.040422, 0.012192, -0.195665, 0.068724, 0.162412, 0.029286, 0.030016, 0.188276, 0.005894, 0.062535, 0.05318, 0.068192, 0.237619, 0.037826, -0.117224, -0.216425, 0.219775], [0.056784, 0.063706, -0.23288, 0.325502, -0.303094, 0.342989, -0.105093, -0.128217, 0.2161, -0.281962, 0.321468, 0.088406, -0.429037, 0.000635, 0.054878, 0.156312, 0.198334, 0.229963, 0.236295, -0.212359, 0.261556, -0.031812, 0.102016, 0.171193, 0.345254, 0.402714, -0.003717, 0.301961, 0.134332, -0.058102, -0.033585, -0.012858], [-0.053472, 0.08487, 0.166099, -0.325135, 0.042199, -0.494835, -0.160986, 0.238469, -0.376027, -0.355049, -0.098431, -0.265254, -0.005909, -0.616651, -0.00694, -0.417258, 0.127451, -0.027628, 0.374165, 0.465594, -0.52367, 0.124393, 0.17643, 0.140068, 0.335121, -0.378651, 0.400159, 0.102075, -0.275253, 0.051326, -0.52399, 0.448393], [0.04383, 0.047423, 0.183752, 0.186189, -0.116421, -0.245354, -0.187333, 0.202777, -0.249675, -0.318201, -0.205374, 0.124098, 0.209447, 0.106466, 0.146861, -0.005395, -0.238684, 0.250551, -0.037352, -0.183619, -0.017429, -0.076869, 0.333949, -0.034592, 0.119412, -0.267705, 0.095111, 0.292149, 0.041204, -0.296508, -0.180482, 0.031922], [-0.04407, -0.073493, 0.030897, 0.210464, 0.123824, 0.074499, -0.013934, -0.026732, -0.253624, 0.505973, -0.00436, -0.777064, -0.286892, -0.201469, 0.010768, 0.166735, 0.624984, 0.49835, 0.424553, 0.003668, -0.665699, -0.147602, -0.224333, 0.12273, 0.370232, 0.258959, -0.191718, 0.003982, 0.057753, 0.502685, -0.114171, -0.115123], [-0.068748, -0.067945, 0.126717, 0.12799, -0.00631, 0.095026, -0.126606, 0.094097, -0.005338, 0.031623, 0.02333, -0.017556, 0.095651, 0.065094, -0.185893, -0.064115, -0.070795, -0.06781, 0.065334, -0.306332, -0.045535, 0.030989, 0.089167, -0.127908, 0.172704, -0.00725, -0.029574, 0.103892, 0.053858, 0.029602, 0.127946, -0.348197], [-0.00636, -0.062375, -0.282531, 0.147843, -0.358343, -0.152506, -0.307282, 0.201657, -0.401413, 0.377585, 0.19533, -0.417243, 0.128938, 0.441617, 0.001544, 0.004125, 0.237706, 0.198203, -0.66402, -0.423367, 0.420114, -0.433128, -0.138937, -0.161427, 0.052746, -0.070181, -0.130435, -0.059375, 0.018565, 0.118558, 0.061307, 0.295071], [-0.001725, -0.403287, 0.208408, 0.047313, -0.128452, 0.158715, 0.091097, -0.574843, -0.16251, -0.298903, -0.222127, -0.214706, 0.027656, -0.088885, -0.651408, -0.046781, -0.441506, 0.280515, -0.038066, 0.030339, 0.07909, -0.068275, -0.115343, -0.426609, 0.307031, 0.04441, -0.134621, 0.386591, -0.334403, 0.385677, 0.047022, 0.010233], [0.083363, 0.014196, -0.118503, -0.158549, -0.275936, 0.036007, 0.168695, -0.05803, -0.084412, 0.016763, -0.074895, 0.004966, 0.04377, 0.053899, 0.066311, 0.342986, -0.03009, 0.018228, 0.098999, 0.129944, -0.168558, 0.127362, -0.250269, -0.059566, 0.101194, -0.009494, -0.051472, 0.291634, -0.246393, 0.114293, -0.009125, 0.068291], [-0.097286, 0.176365, 0.146839, -0.132834, 0.188411, -0.094171, 0.392765, 0.266239, 0.151958, 0.165952, 0.190914, -0.389984, 0.080555, 0.041021, 0.237496, -0.502079, -0.37039, 0.181902, -0.407467, -0.067079, 0.207641, -0.263687, 0.204893, 0.482353, -0.084624, -0.190223, -0.130918, -0.143864, 0.053511, 0.097594, -0.082236, 0.075682], [-0.016879, 0.323432, -0.182702, 0.005552, -0.219787, -0.008781, 0.004571, -0.087638, 0.324135, -0.07908, -0.042053, -0.146782, 0.093997, -0.090584, -0.244659, 0.162149, 0.161379, -0.141971, 0.183166, 0.012815, 0.001334, -0.013777, -0.032322, 0.415655, 0.053596, -0.012791, 0.091039, 0.055558, 0.176856, -0.053558, 0.076861, -0.241239], [0.076282, -0.008022, 0.108856, -0.036803, -0.025875, 0.143641, -0.026587, -0.112541, 0.025854, 0.077376, -0.029039, -0.013879, 0.187862, 0.030281, -0.17116, -0.042914, 0.053773, -0.155706, 0.531015, 0.167942, -0.152778, -0.125183, 0.037548, 0.15689, 0.216465, -0.204053, -0.129169, -0.06824, 0.23032, 0.015629, 0.022928, -0.222082], [-0.134717, 0.119423, 0.009748, -0.202154, -0.031601, 0.381605, 0.410017, -0.221055, 0.062742, 0.178709, -0.132796, 0.058792, -0.222071, -0.086716, -0.183675, 0.113831, 0.134898, 0.124792, 0.107301, 0.23721, -0.128498, -0.086661, -0.045842, -0.097464, -0.283426, -0.238853, 0.0771, -0.011204, -0.074139, 0.181958, 0.017994, 0.189307], [-0.002615, 0.068814, 0.152245, 0.387217, -0.006896, -0.031261, 0.279206, -0.085283, -0.160993, -0.04787, -0.093637, 0.111275, 0.173788, 0.006131, 0.098549, -0.054146, -0.24049, 0.10361, -0.404844, -0.480137, 0.42209, 0.080775, -0.004535, 0.014502, -0.184472, -0.146698, -0.082395, 0.057444, -0.21253, -0.157121, 0.088981, 0.039516], [0.193902, 0.043775, 0.457243, -0.332318, 0.431129, 0.12056, 0.111643, -0.176667, 0.202674, -0.073154, -0.14912, 0.434362, 0.396393, 0.164748, 0.365064, -0.162222, -0.080704, 0.136494, 0.066481, 0.28702, 0.01451, -0.222717, 0.148548, 0.037566, -0.0156, 0.258732, 0.00669, -0.39626, -0.018976, -0.051809, -0.139348, -0.06972], [-0.085148, -0.01064, -0.330562, 0.061945, -0.090622, 0.037454, -0.00437, 0.451453, -0.060044, -0.068937, -0.10815, -0.028768, 0.104916, -0.032837, -0.087458, -0.13677, -0.332158, 0.283849, -0.21746, 0.12286, 0.02463, 0.094012, 0.457237, -0.313342, -0.124047, 0.192418, -0.180637, -0.154261, -0.280198, -0.001562, -0.005561, 0.068909], [0.003288, -0.011157, 0.083008, 0.21288, 0.38949, 0.003184, 0.023515, 0.026219, -0.02147, 0.017094, 0.04904, 0.019519, 0.026988, -0.009773, 0.035622, -0.025586, 0.014561, -0.245233, -0.052759, -0.14415, -0.089255, -0.038812, 0.010373, -0.240546, -0.012976, -0.008921, -0.000704, -0.06154, 0.177034, 0.050122, -0.022034, -0.000263], [0.257348, -0.353959, 0.105577, 0.053881, 0.004454, -0.693114, -0.214876, 0.154533, 0.055779, -0.068189, -0.153909, -0.057551, -0.047738, -0.148359, -0.070534, 0.060537, -0.22444, -0.124562, -0.06612, -0.682951, -0.009443, -0.034987, 0.025266, 0.45936, 0.464008, -0.232687, 0.222798, 0.153073, -0.263571, -0.165113, -0.137804, -0.10479], [-0.701938, 0.409276, 0.378837, -0.19179, -0.159157, 0.004084, -0.23514, -0.039385, 0.106859, 0.1136, -0.149203, 0.061055, 0.056961, 0.668402, -0.077168, -0.134731, -0.184068, 0.176844, -0.180225, -0.094645, 0.165921, 0.188961, -0.138236, -0.14378, 0.058163, -0.029898, -0.740528, -0.143123, -0.162265, -0.349346, 0.290777, 0.078152], [-0.041795, -0.029185, -0.007466, -0.047467, 0.180032, -0.153776, -0.017542, 0.05825, -0.109208, -0.009636, 0.005905, 0.596182, -0.431021, 0.042504, -0.083305, -0.169114, -0.343465, -0.15865, 0.032946, -0.006537, 0.35613, 0.129559, 0.01836, 0.155144, -0.009875, 0.036818, -0.074206, 0.011242, -0.046649, 0.163343, -0.030138, 0.063729]], [-0.445711, -0.312916, 0.02658, -0.21546, 0.123375, 0.113426, -0.028764, 0.130539, 0.370853, -0.181608, 0.329139, -0.138481, -0.323158, 0.255979, 0.13668, -0.096588, -0.02268, 0.240645, 0.233496, -0.343905, -0.111729, 0.069759, -0.344425, -0.097962, -0.55605, 0.103329, 0.315764, -0.31001, 0.014966, 0.281158, -0.212236, -0.012496]), ([[0.32707, 0.196739, 0.167507, 0.177138, 0.120947, -0.039183, 0.173026, -0.279511, -0.472498, 0.038118, 0.3885, 0.169026, 0.203648, -0.018926, 0.444712, 0.433805], [-0.316835, 0.026789, 0.052372, 0.152331, 0.138571, 0.360401, 0.197348, 0.066323, -0.092698, 0.145225, 0.411392, 0.081951, 0.043232, 0.084899, 0.31767, 0.042078], [-0.021481, 0.02808, -0.471527, 0.11871, 0.063415, -0.191772, 0.037611, 0.164537, 0.227075, 0.097513, 0.075234, 0.239797, -0.327381, -0.554826, 0.101539, 0.255342], [-0.078019, -0.018086, -0.136294, -0.281049, -0.361637, -0.123393, 0.100833, -0.391682, -0.336623, -0.091653, 0.092428, 0.012598, -0.554026, 0.188729, -0.377817, -0.077355], [-0.036869, 0.278858, -0.009924, 0.176558, 0.208599, 0.031904, 0.185578, 0.327216, 0.301605, -0.008394, 0.090874, 0.105983, 0.167728, 0.026123, 0.123173, -0.083007], [0.247847, -0.390363, -0.074547, -0.225035, -0.184073, -0.110591, -0.314015, 0.026289, -0.228657, -0.279522, 0.049037, 0.212228, 0.121305, -0.139904, -0.456313, -0.007225], [-0.130652, 0.07673, 0.065021, -0.143774, -0.214663, -0.123672, -0.005458, -0.104838, -0.2411, -0.273383, 0.117748, 0.092342, -0.332343, -0.253886, -0.318681, -0.101854], [-0.08961, 0.057756, 0.041928, 0.119545, 0.068464, -0.132005, -0.146168, -0.133524, 0.024531, 0.191747, 0.162663, -0.111263, -0.644577, 0.065091, -0.039061, -0.496593], [-0.141263, -0.26112, 0.054253, -0.560746, -0.032494, -0.078967, -0.064316, -0.104938, -0.562434, -0.349435, -0.073411, 0.031888, -0.083467, -0.0442, -0.051182, 0.120878], [0.193191, -0.255973, 0.018408, 0.880701, 0.336066, 0.165751, 0.027441, -0.115918, 0.378622, 0.262392, -0.129686, 0.106623, 0.212744, -0.150601, 0.805912, 0.365802], [0.090969, 0.206946, 0.261796, -0.423219, 0.066259, 0.131259, -0.020819, 0.052397, -0.178338, -0.171258, 0.066049, 0.065289, 0.162583, -0.086118, -0.310549, 0.053449], [-0.053247, -0.063315, 0.050376, -0.39466, 0.086858, -0.200668, 0.248913, 0.065811, -0.214231, -0.298657, -0.044444, -0.004158, -0.056758, 0.154601, -0.69074, 0.313708], [-0.187879, 0.022985, -0.160118, 0.444651, -0.542963, 0.109844, -0.576409, 0.028577, 0.038655, -0.075953, -0.052008, -0.294215, -0.046009, -0.192264, -0.073179, -0.63765], [-0.08261, 0.085046, -0.366499, -0.044462, -0.008435, 0.12696, 0.002484, -0.59167, -0.174682, -0.780679, -0.249572, -0.345113, -0.037266, 0.106428, -0.555212, -0.379373], [0.207183, 0.170083, -0.050496, 0.076059, 0.181551, -0.119148, -0.036301, -0.005134, 0.056912, 0.076901, 0.176393, 0.083554, 0.316413, -0.273958, -0.235229, -0.1975], [0.201486, -0.056115, 0.171467, 0.155076, -0.02381, 0.074593, -0.097109, 0.04571, 0.071643, 0.427999, 0.234674, 0.152661, 0.040499, 0.210755, -0.227706, 0.19692], [-0.164169, -0.211617, 0.155825, -0.341786, 0.316197, 0.135655, -0.032904, -0.131762, -0.198623, 0.064986, -0.060951, 0.228016, -0.024909, 0.163242, -0.666375, 0.120125], [0.315172, 0.145899, -0.003727, 0.083122, -0.046754, -0.002887, -0.046507, -0.042386, 0.343091, -0.003922, -0.039618, 0.006314, 0.220972, 0.135908, 0.268153, 0.109555], [-0.200322, -0.12895, -0.076761, -0.032306, -0.421921, -0.140573, 0.154629, -0.351686, -0.221697, 0.035676, -0.435448, -0.195786, -0.107802, -0.166911, 0.061165, -0.404476], [-0.355377, 0.122407, -0.084945, -0.827739, 0.132981, 0.01837, 0.079032, 0.084992, -0.410459, -0.274163, -0.089868, -0.092052, -0.216304, 0.154608, 0.076928, 0.159291], [0.116149, 0.02296, -0.095561, 0.069147, 0.015382, -0.502113, 0.287132, -0.364365, -0.324067, -0.435505, -0.268527, -0.263637, -0.270979, 0.262436, -0.23876, -0.009608], [-0.001077, 0.017951, 0.14405, 0.436041, 0.184164, -0.109113, 0.008642, 0.107939, 0.31287, 0.094694, -0.048924, 0.08314, 0.200211, 0.141879, 0.255333, 0.134957], [0.16825, -0.375908, -0.730111, 0.079182, 0.230666, -0.302576, -0.274343, 0.177149, 0.11784, 0.133233, -0.006977, -0.047954, 0.194586, 0.025137, 0.047121, 0.055607], [-0.245518, -0.238981, 0.279388, 0.026706, -0.207142, -0.023467, -0.177645, 0.03351, -0.090353, -0.073988, -0.005218, -0.094529, -0.035871, -0.075, 0.353605, -0.088637], [0.062248, -0.000545, -0.294897, -0.089576, -0.379056, 0.10471, 0.047582, 0.289601, -0.130252, 0.171408, -0.077738, -0.202673, -0.72205, 0.564953, 0.058429, 0.143743], [0.217699, -0.054062, 0.025348, -0.622171, 0.064239, 0.141935, 0.009163, 0.333353, -0.337735, -0.397098, -0.122028, 0.124841, -0.032356, -0.180456, -0.070708, -0.058796], [-0.325986, 0.07768, 0.058101, 0.156756, -0.040143, -0.156196, -0.248644, -0.258481, 0.240373, 0.118264, 0.267123, -0.012103, -0.245083, 0.083731, -0.532919, -0.432458], [0.338514, 0.004719, -0.057813, 0.148885, -0.423127, -0.021469, 0.075223, 0.043083, 0.203848, 0.039072, 0.188025, 0.185425, 0.168319, 0.277963, 0.061078, 0.116104], [0.224592, -0.123257, 0.056035, 0.065796, 0.150837, -0.027666, -0.025172, 0.092338, -0.314947, -0.867418, 0.249301, -0.062737, 0.03542, 0.199346, -0.020592, 0.17977], [0.023318, -0.241384, 0.111874, -0.048595, -0.05139, 0.102408, -0.147941, 0.417486, 0.23464, 0.139173, 0.161418, 0.174234, 0.192339, -0.040519, 0.031836, -0.049386], [0.169491, 0.062514, 0.143615, 0.442471, 0.043914, 0.259432, 0.026649, -0.347124, -0.009801, 0.426209, -0.50091, 0.017164, 0.336589, -0.142009, -0.320381, 0.117792], [-0.1826, -0.154497, -0.08558, 0.002175, -0.137601, -0.058533, -0.098255, 0.086392, 0.0555, 0.177388, 0.267771, -0.072484, 0.236072, 0.160374, 0.176211, -0.366813]], [-0.008335, 0.230648, 0.261899, -0.080139, -0.19433, 0.408965, 0.244419, -0.051797, 0.203951, 0.175548, 0.088867, 0.192808, 0.033814, -0.37295, -0.146194, -0.240087]), ([[-1.780876], [-0.593797], [-0.662906], [1.287111], [-1.147842], [-0.575447], [-0.694969], [1.137534], [1.222602], [1.244919], [0.678561], [-0.933028], [-1.481327], [-1.425531], [1.466509], [-1.04814]], [0.599795])])
MLPQ[1000] = ([0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 1.233418, -0.0, -0.0, 5.906039, 5.906329, 0.0, -2e-06, 0.0, 0.0, 0.0, 0.0, -0.001637, 4.05786], [1.020024, 0.879398, 0.830559, 0.723165, 0.628344, 2.281009, 12.975401, 0.674001, 10.695116, 0.757238, 0.651143, 0.545656, 1.65171, 1.651716, 0.999999, 4.399457, 1.056413, 0.427436, 127.460831, 323.726532, 938.366638, 1.343881], [([[0.02628, -0.363432, -0.300187, -0.082597, 0.038718, 0.020264, -0.320384, 0.216757, 0.081505, -0.130916, -0.089847, -0.075299, 0.165005, -0.04158, -0.040825, -0.004421, -0.081376, -0.287049, 0.275215, 0.191288, -0.253308, 0.15291, -0.02153, -0.226823, -0.036074, -0.21859, 0.000498, -0.047929, 0.197176, -0.245651, 0.152467, -0.21688], [0.05845, 0.146292, -0.177079, 0.063993, -0.218867, 0.027406, 0.085844, -0.240855, -0.073286, 0.015702, 0.117258, -0.000693, -0.153014, -0.003328, -0.121513, -0.167089, 0.003922, -0.092678, -0.024726, 0.270396, -0.239695, -0.018534, 0.080929, 0.016386, -0.079618, -0.184348, 0.021911, 0.130295, 0.078742, 0.184818, 0.025427, -0.043058], [-0.30063, 0.034765, 0.05708, 0.148024, 0.021363, -0.271922, 0.369315, 0.037669, 0.136034, 0.099037, -0.042406, 0.143921, -0.123686, -0.17832, -0.221682, 0.200641, -0.008565, 0.27138, -0.142181, 0.011812, -0.135575, 0.166644, 0.057843, -0.0359, 0.27496, 0.253812, 0.16198, -0.120128, 0.217159, -0.045631, 0.123004, 0.082698], [-0.32552, 0.354015, 0.131981, 0.138686, 0.219961, 0.196572, 0.172469, -0.242936, -0.218583, 0.31725, -0.095255, -0.150574, 0.081545, -0.111023, -0.082453, 0.063401, 0.060792, 0.306757, 0.090175, -0.314043, 0.023655, 0.247365, 0.008721, 0.27986, 0.26359, -0.014763, 0.269334, 0.103991, -0.141654, -0.155781, -0.474363, 0.160407], [-0.243658, 0.183422, -0.316769, -0.327856, 0.492256, 0.443811, -0.008897, 0.009047, -0.002257, -0.078222, -0.359639, -0.009449, 0.449115, -0.070318, 0.235567, -0.091651, 0.0662, 0.290091, 0.046117, -0.085242, -0.309345, -0.190035, 0.003758, -0.149202, -0.188949, -0.053089, -0.232694, 0.010492, -0.55096, 0.127428, 0.192042, 0.305204], [-0.095277, -0.180898, -0.324454, 0.061605, -0.008912, -0.449429, 0.088346, -0.194214, -0.079898, -0.103524, 0.054892, -0.251713, -0.014354, -0.014501, -0.050379, 0.067322, 0.00466, 0.216744, -0.114633, 0.130761, 0.076533, -0.123817, -0.17226, 0.046684, -0.108438, -0.063985, 0.004123, 0.256789, 0.284225, 0.119876, 0.277011, 0.01993], [-0.095473, -0.315475, 0.463227, -0.244939, -0.023855, -0.181832, 0.024547, 0.111438, -0.09819, -0.279002, -0.551772, 0.297573, -0.161755, 0.142754, -0.195436, 0.31479, -0.026181, 0.285049, -0.257257, -0.019012, -0.030502, -0.203907, 0.148703, 0.258732, 0.290958, 0.405735, -0.19158, 0.256921, 0.31023, -0.075333, 0.16206, 0.503936], [0.00272, 0.043862, 0.144085, -0.148631, -0.054564, 0.015429, 0.160624, -0.038062, 0.131628, 0.150817, -0.116925, 0.028317, -0.138027, -0.152113, -0.128935, 0.125654, 0.149176, -0.071992, 0.098724, -0.120242, 0.165609, -0.015071, -0.00996, 0.100052, -0.07292, -0.185856, 0.224972, -0.208831, 0.043069, 0.15682, 0.126995, -0.03858], [-0.29343, -0.223058, -0.151768, -0.40794, 0.623311, 0.030578, 0.342411, -0.382211, -0.336424, 0.238355, 0.348005, 0.333598, 0.146131, -0.254101, 0.066573, 0.178002, -0.286081, 0.688201, -0.000765, 0.159772, -0.202533, -0.219824, 0.09108, 0.061968, -0.70461, 0.131763, -0.232212, 0.279717, -0.194941, -0.354014, 0.441058, -0.181559], [0.045629, 0.009733, 0.114764, 0.327012, 0.122201, 0.081272, 0.251553, -0.517828, 0.17387, -0.218944, 0.088404, 0.159648, -0.054696, -0.270814, 0.208802, 0.200893, -0.317052, 0.05717, -0.14567, -0.677809, -0.166985, 0.443095, -0.222697, -0.196397, 0.118669, -0.137116, 0.074644, 0.25702, -0.186534, 0.420972, 0.394483, 0.016425], [-0.052515, -0.162131, -0.143092, -0.020105, -0.115492, 0.049815, 0.001105, -0.078825, 0.000356, -0.134416, 0.165267, -0.106918, -0.158789, 0.18022, -0.070934, -0.13067, -0.198709, -0.119138, 0.234674, 0.061093, 0.259348, 0.207043, -0.001345, -0.174668, -0.273214, -0.248124, -0.265936, -0.268493, 0.047131, -0.18379, -0.196665, 0.115494], [-0.01605, -0.044181, -0.032653, -0.166552, -0.172159, 0.069027, 0.196365, -0.21078, -0.315097, 0.073504, 0.237534, 0.098486, 0.135164, -0.26724, 0.231416, -0.052619, 0.281307, 0.229526, 0.283751, 0.169034, 0.176718, -0.134988, 0.236663, 0.102997, 0.173543, 0.073607, -0.017507, 0.366619, 0.188716, 0.067564, 0.28873, 0.324112], [-0.011199, -0.178059, -0.122834, -0.033347, 0.06706, -0.090017, -0.273225, -0.104933, -0.110172, 0.115721, 0.30494, -0.319958, -0.14688, 0.219057, -0.170353, -0.122106, 0.145902, -0.024618, 0.6517, -0.143798, 0.18282, 0.063265, -0.111269, 0.128013, -0.13456, 0.096144, -0.009701, 0.227374, -0.123798, -0.017959, 0.10917, -0.121667], [-0.134427, -0.372124, -0.17819, -0.328052, 0.006634, 0.062286, -0.105225, 0.087762, 0.515324, 0.053265, 0.09412, -0.227193, -0.227417, 0.124036, 0.033106, 0.047096, 0.416823, 0.022654, 0.105586, 0.001457, -0.087033, -0.061514, 0.004436, 0.083336, 0.108088, 0.387937, 0.014007, -0.032625, 0.19962, -0.201453, 0.003172, -0.213997], [-0.00646, -0.087321, 0.010951, -0.500518, 0.148553, 0.085019, 0.36274, -0.059055, 0.080976, 0.284897, 0.271682, -0.154593, -0.043661, -0.243697, -0.202668, -0.123819, 0.095993, 0.053428, -0.098835, 0.174665, -0.103639, -0.167226, -0.143671, 0.045884, 0.003199, -0.07096, -0.037515, -0.424465, 0.094738, 0.225586, -0.000246, 0.143615], [-0.211876, 0.155558, -0.060225, 0.360384, 0.233871, -0.085613, 0.122478, -0.036609, -0.004193, 0.020714, -0.043183, 0.229626, 0.179323, -0.124512, 0.129707, 0.44697, 0.136207, 0.158334, 0.134428, 0.258819, -0.13384, 0.306995, 0.267681, -0.171126, -0.362791, 0.226214, 0.247905, -0.347478, -0.121306, -0.143562, 0.1485, -0.075593], [0.016195, 0.065335, -0.090405, 0.593343, -0.160357, 0.245916, -0.294861, 0.45475, 0.274847, -0.003179, 0.124144, -0.522358, 0.101318, -0.574684, 0.295705, 0.114986, -0.227724, -0.131908, 0.466738, -0.063662, -0.417295, -0.095587, -0.175758, -0.305539, -0.064856, -0.526029, 0.532316, 0.03199, -0.023737, -0.00111, 0.340184, -0.026499], [0.156406, 0.186682, 0.223339, -0.447671, 0.271473, -0.244169, -0.033076, -0.352023, -0.349853, 0.367781, -0.257416, -0.265984, 0.086283, -0.309158, 0.11687, 0.339581, -0.292134, -0.232568, 0.11837, 0.073447, 0.083649, 0.095229, -0.131998, -0.038081, 0.041189, -0.082056, -0.145258, 0.246849, 0.350962, -0.309929, -0.00408, 0.288811], [-0.036384, -0.017552, -0.009032, 0.113676, -0.062519, 0.163813, -0.033, 0.104698, -0.030389, 0.077511, -0.042789, -0.029519, -0.070973, -0.022979, 0.193832, -0.308145, -0.144572, -0.074973, -0.199587, -0.101701, -0.011183, -0.276206, 0.053081, 0.064541, -0.093552, 0.10659, -0.092737, 0.081513, 0.006635, 0.079461, 0.047269, 0.030704], [-0.021999, -0.117211, 0.075734, -0.143001, -0.250168, -0.061696, -0.110454, 0.019545, -0.119176, -0.19909, -0.003257, 0.174502, 0.195423, 0.023776, 0.293199, 0.265261, 0.301452, -0.029184, -0.069606, -0.010445, 0.002943, 0.029006, 0.722559, -0.327656, -0.128888, 0.261586, -0.231636, 0.108865, -0.010676, 0.219569, 0.118775, 0.199565], [0.165229, -0.007146, 0.300859, -0.155253, -0.031882, -0.031798, -0.126467, -0.119002, 0.030983, 0.357428, 0.032603, 0.522197, 0.048694, -0.02594, 0.014005, -0.040425, -0.00238, -0.097633, -0.104104, 0.321051, -0.161289, -0.014594, 0.114032, 0.136863, -0.532133, 0.081785, -0.255012, -0.075671, -0.088848, -0.436953, 0.061618, -0.33933], [0.064095, -0.097559, 0.084855, -0.23899, -0.041873, 0.399672, 0.279778, -0.180052, 0.356163, -0.090146, -0.031446, 0.318742, 0.026262, 0.191605, -0.217917, 0.300327, -0.117108, -0.048977, 0.088357, -0.186315, -0.273792, 0.159073, -0.171125, -0.343617, 0.013256, -0.119513, 0.216895, 0.572569, -0.017171, 0.18691, -0.079317, 0.24992]], [-0.585839, -0.296393, 0.313879, -0.339998, -0.486788, -0.349877, -0.391199, -0.394468, -0.534858, -0.674263, 0.540821, -0.253944, -0.029608, -0.377191, 0.245742, -0.022026, 0.546175, -0.364443, -0.505994, -0.111708, -0.453764, -0.221011, 0.106119, -0.492546, 0.030037, -0.30642, -0.335051, -0.144727, -0.291141, -0.101174, -0.077033, -0.022093]), ([[0.036764, -0.212588, 0.33421, 0.150965, 0.327239, 0.247855, 0.044371, -0.014708, 0.032804, 0.22044, 0.020667, 0.155674, -0.074105, -0.266989, -0.184741, -0.16641], [-0.066874, -0.205631, 0.058292, 0.069414, 0.053751, -0.098852, 0.376369, 0.041605, 0.132577, 0.056221, 0.087704, 0.288081, -0.180692, -0.502556, 0.078443, -0.127009], [0.130702, 0.041429, 0.093183, -0.294784, 0.019126, 0.135138, 0.231576, 0.23535, 0.208976, -0.070235, 0.170349, 0.045112, -0.140339, -0.244974, -0.10764, -0.860864], [-0.374669, -0.292811, -0.271849, 0.136223, -0.376925, 0.003759, -0.037764, -0.526862, -0.119882, -0.068803, -0.11129, 0.132884, -0.054411, -0.134551, 0.434609, -0.059965], [-0.452771, -0.085834, -0.167462, 0.005745, -0.163734, 0.052674, 0.100416, -0.186056, 0.199775, -0.259994, 0.066491, -0.755548, -0.180281, -0.506632, 0.246027, 0.16012], [0.169697, 0.139546, 0.130209, -0.089849, 0.038466, 0.165281, 0.069553, 0.25521, 0.091932, 0.401475, 0.115936, 0.424523, -0.052211, -0.101391, -0.132082, 0.678177], [0.219061, 0.219222, 0.351909, -0.126841, 0.098229, 0.200847, -0.103395, 0.288064, -0.092483, 0.297051, 0.140585, -0.160253, -0.112741, -0.301792, -0.152733, -0.027045], [-0.013269, -0.057563, 0.046583, 0.033437, -0.15017, 0.235841, 0.221814, -0.040013, 0.198485, 0.201846, 0.137033, 0.048061, -0.15325, 0.091519, 0.012713, 0.062032], [-0.030841, 0.043326, -0.091367, -0.210784, -0.227645, 0.03162, 0.355916, 0.025473, -0.049254, 0.238999, 0.118476, 0.034902, 0.034616, -0.724555, 0.253003, 0.057721], [0.218237, -0.537941, -0.056729, 0.030664, 0.073024, 0.082938, -0.308521, 0.196572, -0.448029, 0.288469, -0.013295, -0.621985, -0.134376, -0.841865, 0.067682, 0.316227], [-0.069601, 0.182058, -0.098603, -0.008835, -0.126364, -0.153715, 0.122679, -0.050911, -0.20615, -0.122768, -0.13996, -0.006608, -0.162946, -0.375224, -0.227126, -0.72095], [-0.199034, -0.311205, -0.188406, 0.015625, -0.157938, -0.067654, -0.14799, -0.064001, -0.506469, -0.129391, -0.057507, -0.290307, 0.052254, -0.312923, -0.12971, -0.031783], [-0.108599, -0.430997, -0.036019, 0.047741, 0.075573, -0.054612, 0.161773, 0.093555, 0.061704, 0.071224, 0.083151, -0.272564, 0.032641, 0.276581, 0.399791, 0.110323], [-0.103858, -0.01875, -0.28765, 0.068354, 0.236288, -0.557907, -0.016616, 0.110863, 0.3035, 0.122349, 0.151577, 0.030463, 0.105633, -0.953675, -0.089754, 0.215647], [-0.049331, -0.017039, 0.107893, 0.026788, -0.179851, 0.142361, -0.020642, -0.153094, -0.120289, -0.421441, -0.033311, 0.138253, -0.10228, 0.272307, 0.127256, 0.215484], [-0.115883, 0.1967, -0.011788, 0.059559, -0.043884, 0.046866, -0.016413, -0.014349, -0.281206, 0.269577, 0.111903, 0.094833, -0.139882, 0.105811, -0.223867, 0.110947], [0.08841, -0.235082, -0.10917, -0.043386, -0.094869, 0.030826, -0.17331, 0.191267, -0.124512, -0.509072, -0.013978, -0.472551, -0.046619, -0.069204, -0.005555, 0.025329], [0.124704, -0.274891, 0.37471, 0.09729, -0.122615, 0.270383, 0.033642, 0.284455, 0.122754, 0.26027, -0.05285, 0.467184, 0.000883, -0.012845, 0.078201, 0.197613], [0.045995, -0.182722, -0.075179, 0.080047, -0.149448, 0.356729, -0.047822, -0.13933, -0.136683, -0.440895, 0.184407, -0.226607, 0.102503, 2e-05, 0.183928, 0.453027], [0.063049, 0.065521, -0.018931, 0.159142, 0.21883, 0.08149, -0.062077, 0.118043, 0.24741, -0.465916, -0.192391, -0.701116, -0.173933, 0.281051, -0.265217, 0.095724], [0.054392, -0.060139, 0.198904, 0.056542, 0.13978, -0.496936, 0.145473, -0.114953, 0.055997, 0.284707, -0.072491, 0.116736, -0.066633, -0.882334, -0.044762, 0.218948], [0.033172, -0.045775, -0.086774, -0.099595, 0.127174, -0.282667, 0.238378, -0.249217, -0.030052, 0.257042, 0.207339, 0.285553, 0.003455, 0.111205, -0.186458, 0.154332], [0.015627, -0.014452, -0.008727, 0.116446, 0.151199, 0.093959, -0.562416, 0.064408, -0.216267, 0.179346, 0.20204, -0.436767, -0.151577, -0.092848, -0.038969, 0.138939], [0.164677, -0.052011, -0.489875, -0.17383, -0.16021, -0.111893, 0.065835, -0.083829, 0.2228, 0.349566, 0.107926, 0.18789, -0.165448, -0.323831, 0.182491, -0.45449], [0.162926, 0.321291, 0.051916, -0.143797, -0.04958, 0.206369, 0.049461, -0.00382, 0.279971, -0.077421, 0.134601, -0.116602, 0.018243, 0.258182, 0.092394, -0.143757], [0.041085, 0.209953, -0.254687, -0.138735, 0.033899, -0.183419, -0.400152, -0.068028, 0.030543, 0.50036, -0.167342, -0.200332, -0.214527, -0.304678, -0.068111, -0.136758], [-0.241392, 0.100559, -0.229525, 0.135294, -0.254659, -0.232794, 0.305228, -0.330371, -0.022364, -0.175392, 0.088188, -0.147032, 0.007939, -0.133429, 0.157195, -0.137957], [0.248971, -0.073778, -0.019129, -0.136735, 0.371954, 0.141088, 0.291193, 0.042992, -0.017694, -0.353813, -0.138234, -0.474829, -0.135164, -0.158875, -0.143001, 0.067201], [0.044584, -0.262756, -0.101939, 0.247755, 0.147373, 0.214269, 0.240178, 0.180164, 0.215382, 0.108315, 0.018966, 0.760469, 0.03118, 0.011611, -0.048123, 0.16609], [-0.251322, -0.323019, 0.147069, 0.167467, 0.242037, -0.018986, -0.349595, 0.220131, 0.281066, 0.232048, -0.064186, -0.335505, -0.250834, -0.127645, 0.16123, 0.031918], [0.145292, 0.272564, 0.149639, 0.128554, -0.251594, -0.006316, 0.041444, 0.189865, -0.353045, -0.238899, 0.007344, -0.032442, 0.051707, 0.291039, -0.156524, -0.1002], [0.292529, 0.111147, -0.150659, -0.000599, 0.181839, -0.134804, -0.042586, -0.07375, 0.110309, 0.01023, -0.012953, -0.627039, -0.16528, -0.095937, -0.205564, -0.085954]], [0.141248, 0.263534, 0.079964, 0.266926, -0.035797, -0.418868, 0.040177, 0.103939, 0.140668, -0.456693, -0.007948, 0.215908, -0.239994, -0.089222, 0.367511, -0.489804]), ([[0.589896], [1.24656], [0.795202], [0.84801], [1.374813], [1.569468], [-0.73401], [1.00288], [-1.523917], [-3.0239], [-0.123909], [-1.73551], [0.416893], [2.927867], [1.39967], [2.149822]], [-0.974535])])
# exp_r3_seq: GRU + head weights (research/diag/seq_r3.py export); holdout corr streaming 0.505 vs 0.494 for the MLP.
SEQ_LITE = True
SEQ_TM = [2.773948, -5.5e-05, 5.5e-05, 0.0, 0.053355, 0.053355, -0.0, 0.0, 0.0, 1.225105, 5.993309, 5.99331, 0.0]
SEQ_TSD = [1.082759, 0.122898, 0.122898, 0.093216, 1.493898, 1.493898, 0.652177, 0.203421, 0.162404, 0.580392, 1.641103, 1.641103, 0.64588]
SEQ_XM = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.22782, 0.0, 0.0, 6.001745, 6.001824, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000234, 4.052088]
SEQ_XS = [0.942675, 0.815864, 0.771275, 0.675172, 0.58908, 2.091917, 12.760581, 0.63238, 11.907714, 0.687206, 0.645335, 0.538489, 1.638116, 1.638066, 0.999998, 4.392854, 0.972478, 0.325792, 129.998306, 315.957825, 944.868652, 1.34238]
SEQ_YSC = 1.5540871620178223
SEQ_WI = [[-0.219295, 0.260404, -0.314682, -1.399094, 0.099678, 0.138332, 0.036198, -0.784864, 0.12725, -1.40302, -0.944962, -0.001737, 0.116389, -0.679812, 0.423249, -0.48628, -0.076366, -0.527205, 0.07098, -0.461286, 0.017529, 0.15911, -0.024357, -0.262975, -0.116333, -0.167769, -0.116292, -0.012514, -0.379528, -0.106176, -0.427904, 0.244114, -0.177404, -0.076825, -0.421285, -0.064676, 0.034932, -0.138399, 0.044928, -0.070649, -0.42693, -0.094802, -0.486258, 0.106825, -0.274006, 0.03286, 0.049375, 0.030921], [-0.604673, 0.315531, 0.277215, -0.063876, -0.066364, 0.13809, 0.241885, -0.303585, 0.158457, 0.090967, -1.06548, -0.029984, 0.219248, -0.289207, -0.279514, 0.259131, 0.478798, 0.182095, 0.410329, -0.395592, -0.106148, 0.031623, 0.450111, 0.01884, -1.079215, -0.320765, 0.032395, 0.208146, 0.116147, -0.234689, 0.107197, -0.154828, 0.111572, 0.272299, -0.001751, -0.505187, 0.068897, 0.051064, -0.035552, -0.103396, -0.483023, 0.013925, 0.503017, -0.022003, -0.082667, 0.368089, 0.245804, -0.244194], [0.0861, -0.29854, 0.009209, 0.552819, -0.022375, -0.291284, -0.267623, 0.38358, 0.114447, 0.040328, -0.105965, -0.085327, -0.218355, -0.052349, -0.049188, -0.102339, -0.177629, -0.638837, -0.481396, 0.368002, 0.45603, -0.050814, -0.006582, 0.122493, 0.371587, -0.053762, -0.152347, -0.258031, -0.540481, 0.110783, 0.142717, 0.023083, -0.043275, -0.323426, 0.225051, -0.149144, -0.443451, 0.196054, 0.3296, 0.014934, 0.279014, -0.221465, -0.32501, -0.452941, 0.148259, 0.060363, 0.219178, 0.507589], [-0.309176, -0.068892, 0.14794, 0.111995, 0.097014, -0.311508, -0.195747, 0.076631, -0.188587, -0.055551, -0.305949, -0.036036, -0.110854, -0.240815, 0.043264, 0.365042, 0.170429, -0.303315, 0.061096, 0.177405, 0.68503, -0.28397, 0.109069, 0.147271, -0.229285, -0.15484, -0.089928, 0.505203, -0.448617, -0.309842, -0.149275, -0.09232, -0.157488, 0.086523, 0.195148, 0.164195, -0.111748, 0.03359, -0.180434, -0.121382, -0.145053, 0.049466, -0.209195, -0.196328, -0.130361, 0.465979, -0.142467, 0.176208], [-0.365706, -0.105325, -0.530294, -0.472292, -0.716839, -0.10037, -0.368234, 0.189563, 0.253188, 0.48267, -0.44478, 0.602845, -0.359385, -2.19941, -0.114761, -0.504642, -0.296883, -0.52081, -0.047966, -0.427775, -0.348029, 0.048809, 0.026743, 0.238411, -0.28016, 0.0751, -0.262863, 0.537693, -0.034364, -2.411952, 0.11046, -0.400022, -0.751787, 0.111813, -0.339133, -0.847861, 0.459242, 0.176576, -0.239387, -0.06397, 0.227813, 0.122715, 0.080623, -0.175941, -0.464584, 2.286758, 0.446239, 0.283343], [0.169127, 0.695194, 1.018781, 0.196912, -1.843494, -0.167384, 0.231524, -0.521865, -1.184807, 0.41823, 0.042169, 0.451736, -0.126646, 0.692187, 0.051856, -0.545886, 0.561557, -0.445375, -0.435559, 0.158237, -0.998866, -0.405708, 0.254954, -0.471221, -0.121264, -0.012567, -0.423371, 0.492445, -0.093126, 0.133331, -0.820038, 0.387094, 0.226925, 0.143046, -0.261171, -0.207421, 0.840058, -0.643494, 0.013121, 0.066852, -0.806414, -0.595129, -0.132152, 0.066645, -0.150549, 0.059825, -0.407426, 0.010497], [0.06786, -0.492791, -0.111167, -0.2142, 0.076373, 0.003234, -0.997079, -0.647426, 0.289504, 0.010719, -0.172093, -0.116144, 0.51463, 0.58555, -0.587384, -0.807848, 0.329521, 0.228589, 0.218637, 0.629916, -0.512507, 0.359688, 0.436886, 0.244064, -0.108067, -0.378827, -0.305966, -0.135542, 0.04026, 0.1895, 0.237529, 0.469534, 0.152438, -0.45776, -0.009015, -0.098401, 0.248087, 0.311301, 0.032864, -0.212985, -0.12867, 0.801176, 0.125959, -0.18174, 0.106536, -0.186897, 0.013521, -0.059952], [-0.022322, -0.774783, -0.316461, -0.365005, 0.044861, -0.025597, -0.881066, -0.693475, 0.228069, 0.50741, -0.188402, -0.205265, 0.719516, 0.059125, -0.379749, -0.400885, 0.275318, 0.466427, 0.247737, 0.191022, -0.458491, 0.071606, 0.155414, -0.219563, 0.13032, 0.013039, -0.15928, -0.012957, -0.048935, 0.087651, -0.087374, -0.092011, 0.09048, 0.047335, -0.162664, 0.080837, 0.17045, -0.016378, -0.044063, 0.112756, -0.079957, 0.152831, -0.032404, -0.225671, -0.108421, -0.062246, -0.191576, 0.337263], [0.341204, -0.686089, -0.59324, -0.348408, -0.136965, -0.590656, -0.315982, -0.300608, 0.228473, 0.270544, -0.388503, 0.237196, 0.597782, -0.156584, -0.173495, -0.477248, 0.131049, 0.512996, 0.423643, 0.223451, -0.090299, 0.218632, 0.067269, 0.11977, -0.381813, -0.102834, -0.164803, -0.106483, 0.037213, 0.443684, 0.257604, 0.459005, -0.086305, 0.21731, 0.181183, 0.165806, -0.08733, -0.048988, -0.098235, -0.457848, -0.546685, -0.157669, -0.167305, 0.030441, 0.050011, -0.129536, -0.02137, 0.520744], [0.576126, 0.913471, -0.612261, -0.388911, 0.267574, 0.290903, 0.091091, 0.10053, 0.428132, -0.242152, -1.173965, 0.214698, 0.417036, -0.117996, -0.012726, 0.831622, -0.340358, 0.066123, -0.116012, 0.47938, -0.500555, 0.294522, -0.26522, 0.094006, 0.254631, 0.308081, 0.177087, -0.308146, 0.33275, -0.058565, -0.143294, 0.079303, 0.420093, 0.264738, 0.032514, -0.156144, 0.029573, -0.212006, 0.125646, -0.730759, 0.010767, -0.474471, 0.137038, -0.074969, -0.012993, -0.023217, 0.371951, 0.143502], [0.066491, 0.09043, 0.022723, -0.11717, 0.228717, -0.479695, -0.03478, -0.176999, 0.079914, -0.295604, -0.506832, -0.238213, 0.273337, 0.309354, 0.371482, -0.493634, 0.250001, -0.514764, -0.460298, 0.234365, 0.143145, -0.148383, -0.296817, 0.160319, 0.180109, 0.046479, -0.040601, -0.193598, 0.206648, -0.176461, -0.225922, -0.652612, -0.107809, 0.225124, 0.244631, 0.13067, -0.039464, -0.021646, 0.058738, 0.012367, -0.018046, 0.016267, 0.148323, -0.044764, -0.101264, 0.101046, -0.176749, 0.046211], [-0.007345, 0.333931, -0.237631, -0.362742, -0.224315, 0.280118, 0.235589, 0.366831, 0.328772, 0.26792, -0.317913, -0.462708, 0.110648, 0.162612, 0.167743, -0.52036, 0.072388, 0.244099, -0.384726, -0.199984, -0.14967, -0.234197, -0.044293, 0.067013, 0.074521, -0.045083, -0.076805, -0.062213, -0.210298, -0.207986, 0.218139, -0.07359, -0.157768, 0.087863, -0.099039, -0.084101, -0.166455, 0.108121, -0.023036, 0.060073, -0.00497, -0.043245, -0.106114, 0.081894, 0.126727, 0.068132, -0.049776, 0.424851], [-0.124041, -0.031575, 0.114172, -0.101952, 0.560573, -0.022482, 0.298142, -0.327167, 0.045944, -0.060916, -0.007789, -0.580483, -0.19667, -0.09183, 0.209274, 0.165417, -0.294681, -0.130202, -0.066402, -0.077023, 0.328068, -0.030184, -0.037598, -0.051953, 0.204186, -0.139641, 0.050493, -0.088988, 0.045426, -0.42932, 0.388985, -0.036127, -0.064522, 0.170315, 0.14467, 0.031214, 0.039386, -0.184047, -0.123387, 0.002839, 0.219183, -0.006332, -0.222974, -0.05226, -0.068756, -0.096771, 0.155178, -0.227517]]
SEQ_BI = [0.006962, -0.140654, -0.260373, 0.157768, -0.007662, -0.252596, -0.01353, -0.005657, 0.128088, 0.094034, 0.022931, -0.18041, -0.490834, -0.1132, 0.372071, 0.003371, 0.829312, 0.400984, 1.10647, 1.019924, 0.558895, 0.564493, 0.475753, 0.644465, 0.633001, 0.874207, 0.667455, 0.495153, 0.36465, 0.331287, 1.038154, 0.938817, -0.088622, 0.28659, -0.232162, 0.179112, 0.10493, 0.51849, -0.256573, -0.239214, 0.188459, -0.095933, 0.379818, -0.000663, 0.39827, -0.25156, 0.055048, -0.319801]
SEQ_WH = [[0.222093, -0.269344, 0.162545, -0.295918, -0.020351, 0.702687, -0.104854, 0.526955, 0.212713, -0.143142, -0.072844, 0.72059, -0.055125, 0.02762, -0.563946, -0.502568, 0.908294, -0.431175, 0.275776, 0.285726, 0.267559, -0.006605, 0.651772, 0.186486, -0.127759, 0.149652, 0.240277, 0.70766, 0.779099, -0.181437, 0.497231, 0.369274, 0.994416, -0.227959, -0.240284, 0.285798, 0.002971, 0.611977, 0.374929, -0.188647, 0.565117, -0.205078, -0.304931, 0.037336, 0.049062, -0.465895, 0.591355, 0.213523], [0.299913, 0.459379, -0.128393, 0.112753, -0.169345, -0.252753, 0.0954, -0.388867, 0.190226, -0.096237, -0.011721, 0.362642, 0.348288, -0.043398, -0.085656, 0.592809, -0.197739, -0.549058, -0.014361, 0.313286, -0.187436, -0.018197, 0.470382, -0.039355, 0.504398, 0.141338, 0.306039, -0.183084, 0.928765, 0.217741, 0.831284, -0.035723, 0.21898, 0.078682, 0.126196, 0.02254, 0.285683, -0.153692, -0.091391, -0.280138, -0.09655, -0.387546, 0.489584, 0.576477, 0.175945, -0.119845, 0.098444, -0.268403], [-0.746006, 0.442645, -0.519416, -0.075438, 0.442598, 0.104418, 0.102624, 0.74405, -0.258337, -0.608397, -0.796519, 0.25384, 0.452049, 0.182639, -0.117052, 0.337499, -0.704057, -0.589378, 0.198061, -0.46479, 0.139565, -0.750178, 0.232965, 0.299622, 0.103721, -0.245434, -0.219888, -0.828394, 0.136264, -0.182089, -0.23345, -0.454037, -0.308769, 0.337225, 0.649522, -0.032912, 0.143631, -0.500397, 0.225352, 0.320907, 0.258512, -0.219273, 0.370334, -0.07777, -0.435341, -0.143786, -0.00079, 0.11912], [0.031326, 0.197624, 0.190026, 0.121022, 0.081523, 0.414478, 0.046385, 0.639393, 0.089295, -0.204146, 0.072887, 0.565782, -0.016203, 0.123653, 0.030807, -0.067885, 0.408997, -0.675646, 0.521293, -0.492337, -0.166058, -0.198814, 0.630397, 0.735713, 0.516046, -0.445512, 0.852543, 0.160503, 0.071525, 0.297749, 0.656041, 0.411148, 0.372823, -0.532959, 0.490648, 0.427227, 0.301256, -0.109478, 0.005073, 0.457775, 0.270302, -0.514814, -0.362893, -0.138526, 0.299635, -0.374194, -0.408863, 0.1135], [0.176805, 0.5666, 0.112629, -0.189094, -0.251321, 0.336235, 0.101152, -0.019737, 0.529455, -0.623125, 0.706918, 0.367009, 0.017795, 0.32632, -0.312569, 0.204368, -0.652328, -0.065312, 0.136854, -0.273394, -0.213608, 0.091785, 0.249428, -0.203713, 1.24651, -0.963914, 0.135293, -0.002086, 0.623865, 0.699331, 0.043691, 0.222805, -0.497619, 0.471933, 0.134653, 0.198098, 0.580566, -0.165505, -0.213245, 0.243527, -0.570793, -0.201095, -0.12879, -0.470369, 0.221742, 0.119382, 0.377189, 0.107422], [0.173209, -0.645654, -0.206554, -0.132707, -0.27288, 0.136374, -0.780445, -0.177833, -0.395006, 0.064286, 0.187258, -0.153368, -0.693485, -0.620803, -0.609724, 0.251482, 0.739416, 0.349555, 0.091303, 0.810778, 1.000219, 0.446195, 0.031799, 0.428005, -0.326359, 0.391517, 0.716224, 0.726393, -0.358305, 0.504725, 1.355324, 0.308472, 0.509234, 0.300056, -0.498253, 0.1607, -0.157452, 0.718245, -0.028468, -0.570908, 0.377424, -0.071596, -0.109515, 0.478082, 0.284723, -0.067737, 0.200381, -0.649957], [0.254166, 0.041223, -0.000723, 0.283075, 0.021992, 1.187909, 0.249076, 0.46079, -0.100006, 0.644675, -0.418422, 0.646771, -0.273614, 0.449651, -0.282625, -0.207643, 0.088667, -0.448466, -0.303114, -0.665538, 0.167066, -0.066229, -0.122557, 0.004409, -0.472096, -0.189669, -0.052211, -0.263515, -0.057823, -0.25498, -0.15399, -0.121566, 0.443772, -0.595197, 0.249365, 0.437162, -0.006078, -0.189262, 0.49052, 0.327789, -0.055464, 0.090298, -0.223069, -0.357356, -0.745418, -0.12784, 0.300259, 0.496311], [-0.819423, 0.19263, 0.059894, 0.477476, -0.214092, 0.371717, 1.106952, 0.892573, -0.296071, 0.542779, -0.124009, -0.141179, 0.388045, 0.296825, 0.244868, 0.035984, 0.066559, -0.956716, 0.363056, 0.64792, -0.359361, 0.529036, 0.09097, 0.316553, -0.298005, 0.143801, 0.307828, -0.012666, -0.276174, -0.100362, 0.287539, 0.266526, -0.338944, -0.115053, 0.343482, 0.06223, 0.076746, 0.0487, -0.280111, 1.121406, -0.124006, 0.229089, 0.268716, -0.403446, 0.448741, -0.221566, -0.318289, 0.334713], [0.223865, -0.805232, -0.9584, 0.747065, 0.019696, 1.120365, -0.541744, 0.284784, -0.398893, -0.620264, 0.022404, 0.017665, -0.924411, -0.087951, -0.423722, -0.488943, -0.25178, 0.458501, 0.305783, -0.072206, -0.412374, -0.017519, 0.343695, -0.149714, -0.185586, 0.491159, 0.033923, -0.092359, -0.134261, -0.009885, 0.212479, -0.168976, 0.304961, -0.005606, 0.635121, 0.06146, -0.318916, 0.874408, 0.378729, -0.256344, 0.447912, 0.52563, 0.279024, -0.327478, 0.866338, -0.317095, 0.360169, -0.095287], [-0.232122, -0.511615, -0.222986, 0.464466, 0.18512, -0.121977, 0.476178, -0.258535, -0.010782, 0.722057, -0.119113, -0.232565, 0.198705, -1.021289, 0.579499, 0.232208, 0.204365, -0.362964, 0.275054, 0.350046, 0.595014, 0.665911, -0.263047, -0.51954, -0.524556, 0.207646, 0.172602, 0.243806, -0.756379, -0.36429, 0.364834, -0.201876, -0.309033, 0.238991, 0.085282, -0.340785, -0.765477, -0.049049, -0.087736, -0.299052, 0.13481, 0.722617, 0.578675, 0.124504, -0.041427, 0.163017, -0.382246, -0.65901], [0.265194, -0.585741, -0.000341, 0.113251, 0.835974, -0.510535, 0.091283, 0.491452, 0.046247, 0.323683, 0.258914, 0.299389, -0.607288, 0.052969, 0.089454, 0.041445, 0.340938, 0.868951, 0.314952, 0.485444, 0.634602, 0.064249, 0.03555, -0.087965, 0.305845, 0.665687, 1.08337, 0.978785, 0.107245, -0.322712, 0.913683, 1.499679, 0.034613, 0.037572, -0.527482, -0.058981, -0.038234, 0.306186, -0.003606, -0.401072, 0.022687, 0.049831, 0.322683, 0.277121, -0.571134, -0.244372, -0.146873, -0.402173], [-0.043025, 0.027282, -0.348275, -0.512599, -1.155573, -0.855221, 0.123854, 0.545936, -0.344716, -0.613188, -0.197957, -0.860587, 0.442507, 0.140203, -0.531565, -0.79023, -0.059573, 0.271586, -0.595121, -0.609173, -1.019999, 0.516519, -0.619861, -0.565796, 0.094489, -0.093583, -0.511304, 0.29924, -0.444863, -0.40372, 0.492911, 0.423188, -0.096015, -0.400129, 0.302016, 0.700934, 0.213662, -0.168801, -0.453397, 0.142797, 0.240166, -0.033238, -0.0883, 0.877311, 0.130337, 0.060768, -0.171519, 0.019473], [-0.126067, -0.378684, -0.435127, -0.042335, -0.550443, -1.274744, 0.146994, 0.316674, 0.353369, -0.081473, 0.644732, -0.299437, -0.5938, 0.070622, 0.389447, -0.394614, 1.077972, -0.499063, 0.408595, 0.538511, 0.646125, 0.552335, -0.341927, 0.812433, -0.772584, 0.730381, 0.447587, 0.066231, -0.166935, 0.833861, -0.218496, 0.032448, -0.160558, 0.019705, -0.284396, 0.381449, -0.403344, 0.547149, -0.347804, 0.085544, -0.177934, 0.267246, -0.192815, 0.141429, 0.619614, -0.218946, -0.527127, -0.083265], [0.335414, 0.489094, -0.339765, -0.427601, -0.100569, -0.48789, 0.166437, -0.112717, 0.454166, -0.264651, -0.194239, 0.033324, 0.182897, -0.405844, 0.021199, 0.764091, -0.451032, -0.261789, -0.254389, -0.17582, 0.507874, -0.340154, -0.972386, -0.584158, -0.112082, -0.317744, 0.054363, 0.01462, -0.732786, 0.130746, -0.923874, -0.662985, -0.6312, 0.412835, 0.226634, -0.467252, -0.007188, -0.490998, -0.399854, -0.042111, -0.34751, 0.138, 0.397023, 0.018562, 0.432301, 0.630449, -0.036855, -0.192541], [0.448725, -0.102049, -0.257307, 0.462541, 0.047404, 1.188381, -0.01948, 0.572807, -0.001647, -0.045562, -0.157813, 0.718498, -0.120765, -0.027484, -0.921144, 0.356845, -0.118427, -0.101435, -0.068799, 0.142891, 0.041646, 0.154695, -0.044707, -0.345629, -0.335484, -0.360337, -0.010826, 0.578708, 0.224211, -0.193415, 0.797061, -0.484741, -0.005502, -0.293167, 0.071677, -0.112496, 0.116497, 0.077447, 0.458528, 0.016263, 0.468444, 0.056898, 0.081815, -0.579812, -0.799096, -0.064856, 0.93373, 0.074835], [-0.309862, -0.029394, 0.203367, -0.249428, 0.073723, -0.022546, 0.443966, 0.180229, -0.293907, -0.176878, -0.246315, 0.20336, 0.211421, -0.195036, 0.039635, -0.529835, -0.694755, -0.280407, -0.586946, -0.701548, -0.723672, -0.894752, -0.107474, -0.613168, -0.358651, -0.769695, -0.790394, -0.261173, -0.673371, -0.335718, -0.994594, -0.250415, 0.022036, -0.120847, -0.042307, 0.015523, 0.175941, -0.192354, 0.451761, 0.065201, -0.161609, 0.439531, -0.384664, -0.379356, -0.290221, 0.084192, 0.333579, 0.564864]]
SEQ_BH = [0.255436, -0.319732, 0.097054, -0.170522, -0.0312, -0.017387, -0.064494, 0.074494, 0.022399, 0.130323, 0.133435, 0.116503, -0.181098, 0.017712, 0.067463, 0.114694, 1.159715, 0.02449, 0.936376, 0.614794, 0.838301, 0.768979, 0.788806, 0.969653, 0.423813, 0.65953, 0.484391, 0.703708, 0.21083, 0.318915, 0.887027, 0.85548, 0.14044, 0.228619, -0.006909, -0.149953, -0.082459, 0.068858, -0.436657, -0.066427, -0.094507, 0.088112, 0.310963, -0.244803, 0.194726, -0.16868, -0.235005, -0.391322]
SEQ_HEAD = [
    ([[-0.133017, 0.182333, -0.498142, -0.145939, 0.161126, -0.199255, -0.028828, 0.210436, 0.007961, -0.163033, 0.125512, -0.09406, -0.035226, 0.129113, 0.047425, 0.127967, 0.211144, -0.060146, 0.101353, -0.126379, -0.284801, 0.119548, -0.14136, 0.104374, -0.132223, -0.037941, 0.008963, -0.332239, -0.141446, -0.105205, 0.152369, 0.001554, -0.197793, 0.20867, -0.071398, -0.129119, 0.188677, -0.080464, -0.15918, 0.256886, 0.133523, -0.143241, -0.04381, -0.092483, -0.196919, 0.264258, -0.131635, 0.029483, 0.103645, -0.072907, 0.092943, 0.155168, 0.037794, -0.051878, -0.067755, 0.068581, 0.151085, -0.05201, -0.019474, -0.026257, 0.258655, -0.064906, 0.002068, -0.031716], [0.105702, 0.197759, -0.082047, 0.242822, 0.288724, -0.09502, 0.015607, -0.1847, 0.131855, -0.087746, -0.190862, 0.045139, -0.144106, -0.064026, 0.002718, 0.026173, 0.078633, 0.038439, -0.067698, 0.005999, -0.317489, 0.261183, -0.071941, -0.118097, 0.077578, -0.023993, -0.161007, -0.195749, 0.001304, 0.099112, -0.141269, 0.124424, 0.116037, -0.026937, 0.003232, 0.100918, 0.079156, -0.329492, -0.069922, -0.003893, 0.14508, 0.174129, -0.123185, -0.069047, -0.121232, 0.120623, 0.147189, 0.225813, -0.093275, 0.025093, -0.063496, -0.229857, -0.198606, 0.092534, 0.220549, 0.010082, -0.104578, 0.191426, 0.233089, 0.01887, -0.099417, 0.000206, -0.207767, -0.07646], [0.097164, 0.204633, 0.085959, 0.303514, 0.189385, -0.125555, 0.067634, -0.255631, -0.060968, -0.002817, -0.184196, -0.105042, -0.15295, -0.125124, -0.028395, -0.228692, -0.102512, 0.023273, -0.013963, 0.24006, -0.021973, 0.254687, 0.052729, -0.081664, 0.104913, -0.084866, -0.195797, 0.04579, -0.004854, 0.099681, 0.082214, 0.045776, -0.002768, -0.253692, -0.054489, 0.155911, 0.000565, -0.211486, 0.078656, 0.086363, -0.196424, 0.229482, 0.124637, -0.104, 0.042258, -0.06634, 0.10116, 0.236688, -0.030771, 0.169316, 0.06561, -0.205351, -0.305254, 0.072926, 0.142742, -0.066462, 0.082509, -0.016952, 0.311644, -0.056265, 0.184312, 0.009276, -0.14811, 0.092592], [0.057809, -0.113349, 0.139147, 0.093119, -0.094803, 0.011399, 0.078955, -0.051782, -0.128257, 0.280691, -0.072751, 0.16211, -0.135405, -0.363058, 0.213933, -0.131505, -0.154758, -0.162215, -0.223301, 0.252794, 0.27057, -0.235003, -0.047892, 0.070837, 0.103748, 0.1943, -0.197, 0.019355, 0.153404, -0.226512, 0.042455, -0.3291, 0.177712, -0.220888, 0.165609, -0.009997, -0.010543, 0.171538, 0.137893, -0.109776, -0.299781, 0.089655, 0.032131, -0.242097, 0.054252, 0.07173, -0.154306, -0.094661, 0.177364, -0.129416, 0.145851, -0.065755, -0.247994, 0.246107, 0.09991, -0.036592, 0.017668, 0.017937, 0.266544, -0.062806, 0.000836, 0.258225, -0.00336, 0.176017], [0.169531, -0.095812, 0.222344, 0.375407, -0.248753, 0.076747, 0.19365, -0.199433, 0.133073, -0.290313, -0.261173, -0.090887, 0.113802, 0.478798, -0.069361, -0.241037, -0.142115, 0.27733, 0.073046, 0.212078, 0.405762, -0.335508, -0.008551, 0.032522, 0.045547, -0.338253, -0.078583, 0.296664, 0.187532, -0.65838, 0.183643, 0.205102, 0.314648, 0.207164, 0.112548, 0.016135, -0.185994, 0.482144, 0.210459, 0.156868, -0.470956, -0.187062, -0.142719, -0.387915, -0.068837, 0.101875, 0.090505, -0.107409, -0.195863, -0.082445, 0.134892, 0.118927, 0.194368, 0.31769, -0.283468, -0.400722, 0.288455, 0.306846, 0.34333, -0.289059, 0.217905, -0.33403, 0.196568, 0.293925], [0.001796, -0.241353, 0.127379, 0.217006, 0.081317, 0.26535, -0.062186, 0.132739, -0.006702, 0.068029, 0.014077, 0.11251, -0.06407, 0.163564, -0.157544, 0.16653, 0.24346, -0.208867, -0.015069, -0.157226, 0.020433, -0.031735, 0.216482, 0.064701, -0.05533, 0.101525, 0.161463, 0.374027, 0.066684, 0.162941, -0.038414, 0.059718, 0.246113, -0.022402, 0.001154, 0.281298, 0.283079, -0.052187, 0.054305, -0.198881, 0.031815, 0.125861, -0.120092, 0.011978, -0.030936, -0.053854, 0.006941, 0.011297, 0.302204, -0.177294, 0.082141, -0.078583, -0.150605, -0.155628, -0.096407, 0.055294, -0.368454, 0.07291, -0.156168, 0.140472, -0.055441, 0.360182, 0.085076, -0.112668], [0.009646, 0.239409, -0.607084, 0.076333, -0.276189, -0.167051, 0.185147, 0.149211, 0.131811, 0.222069, -0.372963, 0.061425, -0.273865, 0.646136, 0.014264, -0.041768, -0.172955, -0.244084, 0.369198, -0.071156, -0.209048, 0.021953, 0.199849, 0.092511, 0.113747, -0.109631, 0.011712, -0.315653, 0.72186, 0.404913, -0.031345, -0.111602, 0.272744, 0.401533, -0.061881, -0.03382, -0.084736, -0.165282, 0.151797, -0.316445, -0.124481, 0.221886, -0.140659, -0.257362, 0.24646, -0.239677, 0.002801, 0.144722, -0.110945, -0.070998, 0.236192, -0.180577, -0.165432, 0.507594, -0.316287, -0.020282, -0.116074, -0.266593, 0.110386, -0.499873, -0.021655, -0.013004, -0.073523, 0.141795], [-0.070108, -0.051493, -0.000388, 0.057724, 0.08793, 0.115141, -0.063712, 0.028392, 0.019061, 0.016727, 0.166298, 0.094109, -0.278426, 0.208152, 0.082431, 0.019774, 0.063382, 0.065064, 0.153375, -0.005411, 0.054235, -0.054559, -0.010498, -0.096205, 0.053761, 0.106576, 0.052383, 0.032137, -0.00853, -0.014362, -0.082781, -0.244263, 0.044235, -0.064394, -0.075217, -0.493366, 0.077601, 0.028007, -0.104344, 0.019789, -0.11117, -0.088878, 0.294581, 0.017587, 0.053702, 0.048651, -0.084889, 0.03517, 0.022161, 0.107041, 0.01352, -0.213311, -0.077801, 0.010386, 0.34907, -0.01778, -0.021341, 0.092718, 0.04354, 0.116702, 0.037533, 0.037014, -0.113933, -0.19676], [0.200499, 0.058751, 0.074595, 0.395766, -0.040613, -0.281055, 0.26576, -0.461932, 0.097513, 0.023375, -0.044213, -0.399952, -0.277752, 0.093119, 0.090554, -0.280393, 0.08519, -0.038282, -0.227546, 0.271017, 0.088349, 0.088286, -0.079397, -0.233938, 0.109974, 0.128235, -0.208955, -0.226229, -0.303454, -0.033893, -0.136483, 0.054235, -0.391319, -0.272779, -0.192373, -0.08842, -0.210391, 0.470435, 0.191999, -0.139949, -0.193535, 0.524889, -0.158674, -0.177628, -0.092374, 0.242822, -0.024872, 0.204916, 0.107353, 0.103647, -0.252733, -0.310294, 0.193405, -0.100764, -0.079712, 0.114388, 0.137952, 0.075261, 0.313749, 0.106686, -0.120042, 0.079913, -0.111734, 0.35933], [-0.361118, -0.37278, -0.21409, -0.092654, -0.14428, -0.125403, 0.038694, 0.328516, 0.031994, -0.006973, 0.011158, -0.07543, -0.002002, -0.001411, 0.131334, 0.340153, -0.252106, -0.046836, -0.06863, -0.015112, -0.301294, 0.022263, -0.027476, 0.097022, -0.023915, -0.26993, -0.081034, -0.078454, 0.14436, -0.076022, 0.047294, -0.234029, -0.349439, -4.6e-05, -0.168713, -0.210718, -0.444668, -0.093825, -0.269199, -0.067314, -0.299332, 0.208398, -0.436444, -0.263316, -0.410895, -0.023187, 0.391384, -0.279255, -0.269758, -0.126042, -0.322818, -0.044625, -0.049011, -0.280782, 0.101177, 0.028888, 0.00938, 0.213247, 0.058532, -0.083733, -0.153932, -0.055667, -0.412678, -0.138807], [0.097644, -0.050912, 0.038263, -0.086311, -0.024154, 0.009916, -0.224652, -0.065591, -0.203781, -0.002748, 0.256887, -0.073633, -0.009544, 0.0869, 0.002079, 0.155123, -0.009065, -0.001512, 0.160087, -0.162059, 0.006652, 0.051017, -0.098492, 0.476224, -0.008752, 0.327923, 0.097635, -0.024741, 0.094677, 0.094461, -0.072591, 0.090314, -0.039766, 0.035082, 0.134588, 0.090479, 0.002315, 0.037201, -0.097082, 0.113146, 0.13599, -0.047841, -0.148254, -0.065627, 0.095962, -0.238013, -0.060129, 0.261959, -0.151857, 0.071584, -0.254234, -0.027158, -0.26372, 0.119343, 0.13367, 0.037615, 0.124576, -0.052075, 0.072638, 0.008997, -0.020025, 0.035882, -0.230539, -0.111661], [0.087263, 0.140329, 0.233138, 0.269729, -0.270628, -0.372184, -0.092208, -0.276016, 0.315096, -0.038286, -0.057424, -0.030578, -0.079062, -0.067784, 0.226066, -0.263867, 0.119939, 0.29385, -0.112987, 0.329136, -0.381569, 0.110497, 0.107711, -0.031441, 0.062021, -0.3296, -0.422622, 0.022996, 0.116966, -0.13935, 0.006736, 0.023826, -0.055014, -0.175935, -0.32259, -0.078561, 0.150669, -0.65182, 0.236818, -0.019226, -0.252047, 0.233198, 0.365081, 0.084424, -0.31774, 0.249177, 0.301512, 0.632909, 0.089196, -0.13228, 0.055461, -0.410525, 0.486483, -0.184742, 0.06306, 0.093624, -0.1738, 0.282141, 0.367586, 0.17415, 0.203215, -0.046692, -0.230425, 0.044189], [-0.135115, 0.012567, 0.152506, 0.130879, 0.035849, -0.100951, -0.01407, -0.318316, -0.177228, -0.176853, 0.126333, -0.041233, -0.058191, -0.012332, -0.025619, 0.106974, 0.089413, 0.170237, 0.033689, -0.033086, 0.212712, -0.006893, 0.156791, 0.157016, -0.004792, 0.109348, 0.097498, -0.087089, 0.156983, -0.026682, -0.154756, 0.01123, 0.035937, -0.035352, -0.252054, 0.07511, 0.024633, 0.111266, -0.005993, -0.104322, 0.011161, 0.033846, 0.699789, 0.025859, 0.027845, -0.339893, -0.168953, 0.221207, -0.06138, -0.011011, -0.350693, -0.015964, -0.025744, 0.01905, 0.095601, 0.064687, -0.071605, -0.171005, -0.092488, 0.040663, -0.062049, -0.002539, -0.251201, -0.088798], [-0.187651, 0.12312, 0.001276, 0.101363, 0.019777, 0.04567, 0.01926, -0.142561, 0.132908, -0.208556, 0.194371, -0.004013, -0.07443, 0.102607, -0.126694, -0.033955, 0.257608, 0.211471, -0.201966, -0.058908, -0.037025, 0.0733, 0.049707, 0.139562, 0.04733, -0.217671, 0.048959, -0.063692, 0.039182, -0.033359, -0.153733, 0.046187, 0.263905, -0.065182, 0.062151, 0.077433, 0.003929, -0.10675, 0.171933, -0.174031, -0.047269, -0.113664, -0.103095, -0.11087, 0.03173, 0.003509, -0.290722, -0.06489, 0.077076, 0.116856, 0.139156, 0.141571, 0.033427, 0.170842, -0.100227, 0.022633, 0.055087, -0.021625, -0.093342, 0.061669, -0.076518, 0.190169, 0.135117, 0.110327], [0.109578, -0.101451, 0.119352, 0.110244, -0.0676, -0.093609, -0.110132, -0.149376, -0.202386, -0.019982, 0.082372, 0.025198, 0.124829, -0.120744, 0.550241, -0.132465, 0.241478, -0.09989, 0.05893, 0.23859, -0.088273, -0.05682, 0.30167, 0.116328, 0.318622, -0.150284, -0.012252, 0.172044, -0.486128, 0.103764, -0.2632, 0.074002, -0.628719, -0.408483, -0.09539, 0.00053, 0.213994, 0.08486, 0.078503, 0.130421, -0.267454, 0.128543, -0.292835, 0.015876, -0.334767, 0.202415, -0.065195, 0.009303, 0.019584, -0.033018, -0.015342, -0.049944, 0.159853, 0.005235, 0.29232, -0.176024, 0.131844, -0.262792, -0.117014, 0.25576, -0.077216, 0.24133, 0.064074, -0.143405], [-0.192419, -0.074243, 0.156678, -0.030313, 0.013175, -0.269655, 0.180149, 0.240204, 0.037653, 0.083838, -0.13372, -0.098805, -0.066428, 0.224356, -0.376526, 0.304312, -0.103014, 0.141383, 0.021178, -0.285794, -0.018759, 0.405935, -0.338974, 0.213659, -0.120233, 0.187431, -0.23158, -0.216116, -0.069899, 0.047171, -0.18225, 0.02196, 0.091069, 0.460953, 0.025942, 0.197367, -0.279836, -0.083856, 0.044627, 0.131271, 0.155881, -0.45568, -0.032468, -0.011544, 0.071262, -0.431952, 0.079604, -0.04394, 0.214025, -0.113905, 0.084412, 0.104448, -0.055962, 0.359503, 0.084502, -0.077168, 0.104801, -0.539726, 0.116464, -0.068661, 0.031234, 0.05505, -0.035229, -0.045721], [-0.054779, 0.03146, 0.180761, -0.025194, -0.095179, -0.267422, 0.262378, 0.18073, 0.275577, -0.171475, -0.075538, 0.018045, -0.210283, -0.022666, -0.389079, -0.309115, -0.141979, 0.332011, -0.002281, 0.202004, -0.059816, 0.103713, -0.428444, 0.191804, -0.081473, -0.036319, 0.192148, -0.165718, 0.231016, -0.033488, 0.163258, 0.01152, 0.103678, 0.252965, -0.027337, -0.191493, 0.141985, 0.068345, -0.274701, -0.614751, -0.016036, -0.323236, 0.02046, 0.175807, -0.095267, -0.225948, 0.131919, 0.034674, -0.142684, 0.287071, -0.016697, -0.440665, -0.105664, 0.150667, -0.25401, -0.157535, 0.191675, 0.00181, 0.239403, -0.053441, 0.232461, -0.040056, 0.013216, 0.245665], [0.199767, 0.111281, 0.195215, 0.183258, -0.208272, -0.187343, 0.043996, 0.048671, -0.141528, -0.01337, -0.067109, -0.001486, 0.272726, -0.022056, 0.175608, -0.023371, -0.308064, 0.141774, -0.068056, 0.030096, 0.257988, -0.338062, -0.108796, 0.005123, 0.098413, 0.411201, -0.129041, -0.211293, -0.048565, 0.015467, -0.079579, -0.128681, 0.25975, -0.181445, 0.008212, -0.137528, 0.120009, 0.101268, 0.202148, 0.041507, -0.170804, 0.104627, 0.126495, 0.010662, 0.014716, 0.149774, 0.064611, 0.180827, -0.067404, 0.149215, -0.428656, 0.066167, 0.021179, 0.014515, 0.025715, -0.12376, 0.025981, 0.194539, -0.195052, -0.087635, 0.242041, 0.09081, -0.332113, -0.062397], [-0.052336, -0.033235, 0.005668, -0.044721, -0.035044, 0.031496, 0.038011, 0.072881, 0.093259, -0.032606, -0.092561, -0.023868, 0.005462, 0.231862, -0.068063, -0.021752, 0.07357, -0.026453, -0.047152, 0.072733, 0.034807, -0.007244, -0.134448, -0.143454, -0.085034, -0.00361, 0.040289, 0.000702, 0.102994, 0.11605, 0.04097, 0.074038, 0.093631, 0.155032, -0.070089, 0.197157, -0.035508, -0.219852, -0.076495, 0.116747, -0.138694, -0.187496, 0.050103, 0.037402, 0.103656, -0.0322, -0.053171, -0.046162, 0.100719, 0.037841, -0.041902, 0.005377, -0.002406, -0.114837, -0.000903, -0.016534, -0.092302, 0.081784, 0.04147, -0.220662, -0.019864, -0.103098, 0.021828, 0.107409], [0.16407, 0.304386, 0.16347, -0.167805, 0.022829, -0.07127, -0.105178, 0.006826, 0.211011, 0.053075, -0.306098, -0.121894, -0.270428, 0.28228, -0.598098, -0.173301, -0.286086, 0.004179, 0.034144, 0.083017, 0.024331, 0.010889, 0.010397, -0.391704, 0.438195, 0.038474, 0.346194, -0.260208, 0.693091, -0.349453, 0.164096, 0.201221, 0.132217, 0.057264, -0.28091, -0.314006, -0.379307, 0.1173, -0.249573, -0.374913, 0.059525, -0.142391, 0.197215, -0.212531, 0.132388, -0.119422, 0.203103, 0.062643, -0.144572, 0.38509, 0.002888, 0.075281, -0.122418, -0.483393, 0.198261, 0.031699, -0.436618, 0.007509, 0.25435, -0.591389, 0.260689, -0.053061, -0.037142, 0.035499], [0.189786, -0.03374, 0.204371, -0.005542, -0.150913, -0.178678, -0.128358, 0.089258, 0.215492, 0.142842, -0.200381, -0.060475, 0.36221, -0.121905, 0.038926, 0.059044, 0.224748, 0.120671, -0.462355, -0.12053, -0.169635, 0.105138, 0.00653, -0.005326, -0.010106, -0.343068, 0.159075, 0.116551, -0.257181, 0.428498, -0.141424, 0.049125, 0.014835, -0.171214, -0.07879, 0.133921, 0.007412, -0.118087, 0.357404, 0.042045, 0.128612, 0.029993, -0.151783, 0.148593, -0.017169, -0.070333, -0.031047, 0.046433, 0.343894, 0.044482, 0.057375, -0.089864, 0.0683, -0.2848, 0.11237, 0.355403, -0.310605, -0.157534, -0.115228, 0.239888, -0.061274, 0.154579, -0.009256, 0.033342], [0.092466, 0.192768, 0.268699, 0.095803, 0.12098, 0.153196, -0.05659, 0.027244, -0.359293, -0.119127, 0.055833, 0.2111, 0.016379, 0.160929, -0.199601, 0.006674, -0.256909, -0.438662, -0.06212, -0.142138, 0.042769, -0.023304, -0.264943, -0.064769, -0.431821, -0.113684, 0.404674, 0.159153, -0.035347, 0.008253, -0.09195, -0.070643, 0.113251, -0.164967, 0.022748, -0.208997, 0.246029, -0.000251, 0.419717, -0.119512, 0.020684, 0.281708, 0.094227, 0.278535, -0.089228, 0.134142, -0.002902, 0.050564, -0.062031, -0.088768, -0.038606, -0.092964, -0.148091, -0.169235, -0.035711, -0.114815, 0.065895, -0.066199, 0.117351, 0.038025, 0.095815, -0.149958, -0.155479, 0.071987], [0.055671, -0.002136, 0.155028, -0.108697, 0.186634, 0.032226, 0.170503, 0.134322, 0.206413, 0.343133, 0.050855, 0.182374, -0.077912, 0.245471, -0.218693, -0.068674, 0.145564, 0.195119, 0.063458, -0.154532, -0.036693, -0.07299, 0.058831, 0.189912, -0.45038, -0.113354, -0.573062, -0.113771, 0.088135, -0.043147, 0.023738, 0.349144, 0.39397, 0.313112, 0.139212, -0.043183, -0.040027, 0.077394, -0.264644, 0.092317, -0.295948, -0.179767, -0.416445, -0.169671, 0.110857, -0.214239, -0.048364, 0.103359, 0.177453, 0.043419, -0.202878, -0.34099, -0.208226, -0.065787, -0.206662, -0.739713, 0.231823, -0.300089, 0.275541, 0.229634, -0.0855, 0.194884, -0.069457, 0.096002], [-0.050606, -0.237507, -0.235499, -0.073818, -0.001636, 0.092461, -0.209757, -0.180222, -0.303894, -0.018196, 0.209628, -0.019846, -0.028043, 0.063284, -0.040301, 0.123118, -0.195333, -0.00331, -0.186037, -0.00024, -0.319278, -0.224266, 0.198866, -0.107478, 0.085599, -0.289319, 0.147629, -0.162773, -0.17278, -0.007663, -0.296044, -0.15393, -0.150724, -0.333833, -0.167688, 0.168655, -0.263799, -0.058957, 0.035492, -0.12916, 0.019552, -0.140838, -0.080218, 0.036662, -0.185588, -0.203069, 0.074822, -0.129539, -0.05711, -0.062919, 0.031574, -0.066483, -0.277096, -0.045436, -0.226409, -0.131421, -0.035294, -0.489386, -0.052017, -0.030212, -0.235858, -0.050578, -0.341044, -0.284445], [-0.188233, -0.160754, 0.862788, 0.43674, 0.007904, 0.332144, -0.121502, 0.283765, -0.057187, 0.122246, 0.322856, -0.19728, 0.478829, 0.033768, 0.420375, 0.132988, 0.16881, -0.050036, 0.119509, 0.153117, -0.136838, -0.406228, 0.295111, 0.387427, 0.048986, 0.218763, -0.007627, 0.508914, 0.089729, 0.023171, -0.221302, -0.153661, -0.023645, -0.235142, -0.103279, 0.366883, -0.070827, -0.017195, 0.186108, 0.308635, 0.448052, 0.103763, 0.011004, 0.361863, 0.439892, 0.067612, 0.011717, -0.085385, 0.030998, -0.007371, 0.173512, 0.144622, 0.10381, -0.071147, 0.124095, 0.344802, -0.19323, -0.447996, -0.219341, 0.033713, 0.032044, 0.210405, 0.077299, -0.082412], [-0.01008, -0.414166, -0.343956, -0.031648, 0.244198, 0.215789, -0.33804, 0.205643, 0.11627, 0.475099, 0.342362, 0.590673, 0.115262, 0.022366, 0.289598, 0.314103, 0.2711, -0.173137, -0.457425, -0.199289, 0.300507, 0.031255, 0.322338, 0.256507, 0.220838, 0.044188, -0.307076, 0.01396, 0.079696, 0.031908, -0.556189, -0.149572, 0.917319, 0.111913, 0.365886, 0.146292, 0.066701, -0.234186, -0.35723, -0.271209, -0.116957, 0.188117, 0.052481, -0.050752, 0.061956, -0.088092, -0.129241, 0.022651, 0.679228, -0.079895, 0.007913, -0.281063, -0.516468, 0.385156, 0.433118, -0.579218, -0.547409, 0.01245, -0.064569, 0.130744, -0.433864, 0.390609, -0.074447, -0.393764], [-0.389468, -0.242029, -0.412381, 0.093878, -0.065368, 0.009897, -0.797125, 0.085026, -0.152964, 0.109636, -0.032277, 0.019473, -0.225181, 0.001668, -0.332855, -0.209978, -0.382372, -0.730723, -0.222669, 0.090488, 0.142683, -0.739904, -0.213273, 0.145145, 0.654025, 0.015485, 0.332216, -0.191173, -0.048222, 0.093444, -0.037949, -0.054709, 0.053997, -0.081765, -0.117978, -0.307064, 0.228379, -0.598091, -0.02437, 0.12855, -0.046733, -0.115973, -0.157675, 0.055704, 0.192045, 0.185617, -0.536871, -0.228123, 0.040326, -0.693078, -0.071309, -0.044218, -0.348492, 0.006494, 0.171266, -0.349285, 0.247805, -0.386319, -0.503455, 0.232455, -0.301591, 0.270727, -0.064861, -0.548316], [0.228888, -0.306351, -0.470788, -0.012572, 0.268879, 0.106443, 0.252752, -0.196326, -0.055706, 0.003383, 0.206046, 0.145325, -0.141151, 0.172129, -0.390021, -0.172558, 0.551242, 0.115844, 0.155558, -0.43642, -0.381707, -0.471125, 0.14199, -0.353671, -0.42105, -0.076854, 0.151947, -0.426785, -0.455117, -0.476381, -0.257075, -0.01153, 0.057, -0.224941, 0.180698, -0.338721, 0.055303, -0.200973, 0.133569, -0.133879, -0.227611, -0.574402, -0.327672, -0.118191, 0.079781, -0.264492, -0.067069, 0.165315, 0.044103, -0.174828, -0.137285, 0.151591, -0.434226, -0.204209, -0.467786, -0.517984, 0.004855, 0.102308, -0.129208, 0.191432, -0.325945, 0.09056, 0.207795, -0.053674], [0.065509, 0.199822, 0.397312, 0.22585, 0.369453, 0.792502, 0.04012, -0.131894, 0.210995, 0.731477, -0.063817, 0.238797, 0.295963, 0.297676, 0.01499, 0.100713, 0.178507, -0.054931, -0.136999, -0.244888, 0.205609, 0.203677, 0.547716, 0.604243, 0.111261, 0.165422, -0.164526, 0.574915, 0.201474, 0.088344, 0.077382, 0.062526, 0.393801, 0.31365, 0.376976, 0.173241, 0.696295, 0.093331, 0.162517, 0.486958, 0.151383, 0.371253, -0.056797, 0.486348, 0.375805, 0.338938, 0.079638, 0.110137, 0.211566, -0.108418, -0.111294, 0.039407, -0.303426, 0.030933, 0.076073, -0.129337, 0.070569, 0.085277, -0.038178, -0.157486, 0.212562, 0.090548, -0.114282, 0.34544], [0.23824, 0.259537, 0.846105, 0.226641, 0.682801, 0.556618, 0.146432, 0.609361, 0.086657, 0.415183, 0.257236, 0.660211, 0.429584, -0.058121, 0.128265, 0.088972, 0.087398, -0.13301, -0.282554, -0.179582, 0.591634, -0.051267, 0.390152, -0.269382, 0.124572, -0.091263, 0.191834, 0.369206, -0.040267, 0.137229, -0.137, 0.116042, 0.199966, -0.338405, 0.253221, 0.575028, 0.964033, -0.029411, -0.178228, 0.333661, 0.569647, 0.218224, 0.160039, 0.835986, 0.91054, 0.252012, -0.282588, 0.340326, -0.051062, 0.061539, 0.26455, 0.563148, -0.407352, 0.228639, 0.083215, 0.227402, -0.354187, 0.05484, -0.093008, 0.040926, 0.358617, -0.285767, 0.380987, 0.323459], [0.261567, -0.009004, -0.523573, -0.006557, 0.048059, 0.035039, 0.274516, 0.102579, -0.071417, 0.014103, 0.218483, 0.128544, 0.114244, 0.317435, 0.112382, -0.061093, 0.503265, -0.014622, 0.424656, -0.216355, -0.294541, -0.06108, 0.430613, 0.103576, -0.406355, 0.033364, 0.103042, 0.051285, 0.53133, -0.021249, 0.121203, 0.540286, 0.251121, -0.106636, 0.016516, -0.233102, -0.122937, 0.136751, -0.127862, 0.301481, 0.047027, 0.130466, -0.146381, 0.227394, -0.155855, -0.069809, -0.115135, 0.126043, 0.263979, 0.656047, -0.37739, -0.070449, 0.221705, -0.095829, -0.542518, 0.003137, 0.170888, -0.027781, -0.026233, 0.575216, -0.003145, 0.098989, -0.097675, 0.273963], [0.290503, 0.653454, 0.253852, 0.189026, 0.034197, -0.272464, 0.705832, -0.286256, 0.176819, -0.180197, -0.000962, -0.078871, 0.17001, 0.233938, 0.083724, -0.359344, 0.264252, 0.490625, -0.002976, 0.23654, -0.172903, 0.252526, -0.036316, -0.04873, -0.420245, -0.261961, 0.083134, -0.320956, -0.135398, 0.024378, 0.425509, 0.320419, -0.65387, 0.097298, -0.029915, -0.167752, 0.211497, 0.372999, -0.089754, 0.160901, 0.116084, -0.054764, -0.334883, 0.099015, -0.015453, -0.206736, 0.244505, 0.023321, -0.245605, 0.723492, -0.102363, 0.01167, 0.363239, -0.207094, -0.03183, 0.42507, 0.231878, 0.726942, 0.195697, 0.041157, 0.414281, -0.777298, -0.193712, 0.566573], [-0.188236, 0.199952, -0.07914, -0.283004, -0.82431, 0.108504, 0.241651, 0.069171, 0.018448, -0.443248, -0.251384, -0.324652, 0.001206, 0.019728, -0.29003, -0.454238, -0.360161, 0.001162, 0.472232, -0.22568, -0.055003, 0.320998, -0.671683, 0.138819, 0.101084, -0.320448, 0.233803, 0.021987, -0.251361, 0.112765, 0.211918, -0.059583, -0.488061, 0.078905, -0.35038, -0.285957, -0.222896, 0.168917, -0.100127, 0.166816, -0.047812, 0.060701, -0.208067, -0.041881, 0.095715, -0.058316, 0.167976, -0.15555, -0.19399, 0.206894, 0.308304, -0.240476, 0.324843, -0.142298, -0.037434, 0.118152, -0.434278, 0.046943, -0.106632, 0.016495, -0.170347, -0.072906, 0.051905, 0.000242], [-0.419379, -1.094947, -0.05365, -0.062017, -0.122863, -0.150914, -0.078101, 0.214335, 0.34017, -0.235176, 0.088382, -0.274301, -0.227929, -0.316797, -0.202489, -0.031377, 0.088341, 0.639602, -0.101092, 0.196434, -0.216805, -0.036611, -0.269923, -0.014594, 0.131123, 0.031227, 0.17508, 0.155751, -0.223363, 0.037767, 0.188809, 0.136568, 0.44381, 0.144479, -0.295672, -0.153189, -0.404629, 0.06454, 0.052547, -0.073093, 0.217105, -0.585491, -0.18447, 0.020217, 0.071521, -0.098862, 0.069793, 0.030495, 0.343244, -0.267118, -0.045383, -0.059771, 0.315054, 0.018339, -0.026364, -0.090715, 0.126251, 0.164467, -0.143664, -0.533278, -0.46963, 0.054565, 0.107751, -0.431983], [-0.015122, -0.175883, -0.655336, 0.272564, -0.12892, -0.01524, 0.075665, 0.164425, -0.410449, -0.181063, 0.42557, 0.240889, -0.166932, 0.074725, 0.369829, -0.191671, -0.180475, 0.237952, -0.491799, -0.296155, -0.601116, -0.096181, 0.07492, -0.191967, -0.632763, -0.521332, -0.26594, -0.450383, -0.09365, 0.003979, -0.093722, -0.411169, 0.24628, -0.241859, 0.054514, -0.233368, -0.082212, -0.037525, 0.2175, -0.270628, -0.017625, -0.319591, 0.181405, 0.012211, -0.28038, -0.238752, 0.054515, -0.222961, 0.255221, 0.040271, -0.100425, -0.131508, -0.555447, 0.206624, -0.575493, 0.040184, 0.035899, -0.022656, -0.081211, -0.050979, 0.093305, -0.196372, -0.059684, 0.17795], [0.03713, 0.05628, 0.182885, -0.050348, -0.051943, -0.141846, -0.041444, -0.338108, 0.147914, -0.338231, 0.076893, -0.612693, -0.046568, -0.16805, -0.232361, 0.214997, -0.019657, 0.164936, 0.068956, -0.013545, -0.082709, 0.022533, -0.221411, 0.027657, 0.195551, -0.101274, -0.169462, -0.132357, -0.17335, -0.036073, 0.043516, -0.056488, -0.05417, -0.196827, -0.401336, 0.038243, -0.068971, -0.231817, -0.023315, -0.264855, 0.048627, -0.018178, -0.016572, 0.108595, -0.15956, -0.073214, -0.078889, -0.070341, -0.149071, -0.111218, 0.272961, 0.001065, 0.040408, 0.023013, -0.124189, 0.0903, 0.018146, -0.066418, 0.105024, -0.134726, 0.089899, -0.03365, 0.027693, -0.172807], [0.332341, 0.361755, 0.218938, -0.263395, 0.375427, 0.279016, 0.291818, -0.228965, 0.416249, 0.19776, -0.135733, -0.111988, -0.180672, 0.086627, 0.132418, -0.302656, 0.266369, 0.203209, 0.365773, 0.298508, -0.048551, 0.329877, 0.165846, 0.088517, -0.31391, 0.330035, -0.384584, 0.4971, 0.192446, 0.181014, 0.462604, 0.40841, -0.232092, 0.293404, 0.076835, -0.057963, 0.891007, 0.067477, 0.015898, -0.099717, -0.149951, 0.170613, -0.237967, 0.132655, -0.117148, 0.459777, -0.196918, 0.115211, 0.395726, 0.643011, 0.197257, -0.136425, 0.712923, -0.573454, -0.038346, -0.580408, -0.142381, 0.096437, 0.309391, 0.138847, 0.23666, 0.277389, -0.22654, 0.563771], [0.019132, 0.424309, 0.296405, 0.482938, 0.563618, 0.167137, 0.19165, 0.249451, -0.05789, 0.032784, 0.065619, 0.019971, 0.183907, -0.361282, 0.175142, 0.185741, 0.17305, -0.129533, 0.051204, 0.199548, 0.312232, 0.143613, 0.263766, 0.289598, 0.36947, -0.010166, 0.298242, -0.028093, 0.125627, 0.12332, -0.061682, -0.124082, 0.163555, -0.099336, 0.109675, 0.328841, 0.535589, -0.168151, 0.154933, 0.366285, 0.461944, 0.216217, -0.018907, 0.219676, 0.460877, 0.040144, -0.163056, 0.128173, -0.006572, -0.001768, -0.172026, 0.455979, -0.229026, 0.191425, 0.221716, -0.016157, 0.281475, 0.155353, 0.015109, 0.14798, 0.241305, -0.08577, 0.246276, 0.080677]], [0.130142, -0.376156, -0.193055, -0.35907, -0.421515, -0.30096, -0.086978, -0.225609, -0.291766, 0.125442, 0.019222, 0.242116, -0.410597, 0.129024, -0.184889, -0.205747, -0.00928, -0.052213, -0.178725, -0.327729, -0.172678, -0.402309, -0.229741, -0.301348, -0.414079, -0.336253, -0.049498, -0.246678, -0.062907, -0.312608, -0.190767, 0.066191, -0.226175, -0.412124, 0.171112, -0.299138, -0.032731, -0.065123, -0.252621, -0.451245, -0.444051, -0.128751, 0.0227, -0.360156, -0.181801, -0.081136, -0.058617, -0.27003, -0.092314, -0.225887, 0.023228, -0.460685, -0.654478, -0.398072, -0.229257, -0.040241, -0.14346, -0.145578, -0.152817, 0.250829, -0.358036, -0.005052, -0.011432, -0.420685]),
    ([[-0.001794, -0.127725, 0.020365, 0.117198, 0.047566, -0.297205, -0.135276, 0.045791, -0.333581, -0.062394, -0.156628, -0.236509, -0.017883, -0.08492, 0.01405, -0.19723, 0.025243, -0.10513, 0.123628, 0.116947, -0.411302, -0.141024, -0.1142, 0.028115, -0.178334, -0.002253, 0.104329, -0.009726, -0.186512, -0.052572, -0.048764, 0.15823], [0.368363, -0.142726, 0.434585, 0.55435, -0.122509, -0.094363, -0.029931, 0.645801, -0.20256, 0.225785, -0.000497, -0.049894, 0.084903, -0.225805, 0.033842, 0.383292, 0.093161, -0.483052, 0.199423, 0.087486, -0.746044, 0.316602, -0.202989, 0.026515, -0.033018, 0.272666, 0.290983, -0.080738, -0.022007, -0.314185, -0.126058, 0.102991], [0.091227, 0.112988, 0.317975, -0.156021, 0.221487, 0.110211, 0.271853, 0.339562, 0.293585, 0.103788, 0.279196, 0.141966, 0.059925, -0.237965, 0.051006, -0.023341, 0.272045, 0.315615, 0.335554, 0.159827, -0.19339, 0.072657, 0.343207, 0.537232, 0.333237, 0.062421, -0.021351, 0.16741, 0.235636, 0.485185, 0.187787, -0.028545], [0.068407, 0.140419, 0.136307, 0.018564, -0.221502, 0.094356, -0.109835, 0.01314, -0.443485, 0.17076, 0.077928, 0.197717, 0.049102, 0.141438, 0.054716, 0.135857, -0.194079, 0.249787, 0.089829, -0.385963, -0.743558, 0.211412, -0.180914, -0.219427, -0.563691, -0.053196, 0.220071, -0.052176, -0.022162, 0.003417, -0.00604, 0.27501], [-0.042956, 0.162711, -0.003296, 0.161226, -0.142061, -0.154633, 0.238739, -0.086087, 0.26338, -0.166533, 0.29855, 0.133133, -0.217026, -0.157049, 0.06551, 0.047853, 0.018217, 0.256068, 0.165399, 0.381626, -0.084462, -0.11708, 0.386858, -0.154967, 0.1259, -0.154254, -0.337451, 0.624413, 0.250884, 0.471339, 0.309517, 0.002613], [0.072533, 0.193072, 0.098117, -0.073847, -0.248732, -0.032379, 0.208327, -0.09708, 0.081232, 0.250809, 0.058017, -0.018549, 0.219897, -0.007419, -0.006746, 0.187128, 0.065343, 0.063337, 0.116723, 0.084235, -0.104389, -0.014365, 0.074344, 0.176425, 0.318208, 0.274979, 0.103725, 0.077913, 0.026677, 0.182198, 0.129708, -0.321715], [0.046901, -0.265212, 0.007363, -0.015919, -0.106121, -0.129008, -0.073537, 0.069751, -0.366336, -0.085891, 0.055866, -0.045518, -0.049251, -0.104052, 0.003133, 0.147039, 0.042727, -0.157517, -0.025556, -0.382843, 0.156412, -0.038272, 0.20534, 0.194152, 0.057995, 0.150618, 0.102272, 0.395679, 0.105355, 0.142404, -0.108198, 0.031623], [0.07321, 0.181039, -0.03929, 0.146608, 0.136692, -0.289599, 0.177151, 0.231457, 0.20368, 0.013109, 0.002462, 0.106415, 0.126438, 0.027042, -0.09119, 0.091485, -0.080807, -0.164566, 0.151542, 0.11293, -0.065666, -0.051439, 0.15451, 0.257367, 0.183195, 0.318166, 0.063887, 0.212348, 0.206119, 0.104781, 0.185387, -0.213012], [-0.035572, -0.113958, 0.079576, 0.17814, 0.180773, -0.006488, 0.007985, -0.069112, -0.106904, 0.108313, -0.084556, -0.347051, -0.004298, -0.049722, 0.011792, -0.161084, 0.089507, 0.294042, -0.039813, 0.152365, -0.416456, 0.002343, -0.058115, -0.085568, -0.1778, 0.126803, 0.162321, -0.387753, -0.291446, -0.321646, -0.140956, -0.018905], [-0.115459, 0.020142, -0.427444, -0.116315, -0.29333, 0.196959, 0.204462, 0.053995, 0.210945, -0.316543, 0.064364, 0.070791, 0.058653, 0.019584, -0.058757, 0.166487, 0.028598, 0.240657, 0.065179, 0.078075, 0.138544, -0.042571, 0.028287, -0.097064, 0.02964, 0.096441, -0.032679, -0.127076, 0.150354, -0.038232, 0.021717, -0.502299], [0.003512, 0.16816, 0.195227, -0.010312, 0.23945, -0.166495, -0.032324, -0.436447, 0.204384, -0.161414, -0.165894, 0.048758, -0.109644, -0.140025, -0.070505, -0.145944, -0.017347, 0.067567, 0.04593, 0.156092, -0.007006, -0.086874, -0.135181, -0.275218, 0.088624, -0.290417, -0.067059, 0.092131, 0.152214, -0.111529, -0.105817, 0.175775], [-0.302369, -0.078894, -0.173133, 0.054412, 0.020057, 0.096676, 0.040381, -0.255728, 0.158065, -0.343526, -0.01731, 0.042057, -0.015478, -0.148513, -0.138578, -0.010204, -0.086288, 0.031396, -0.015798, 0.024096, -0.014778, -0.245807, 0.011283, -0.154303, -0.039097, 0.140099, -0.130013, -0.075553, 0.121742, -0.02766, 0.174735, -0.125455], [-0.022746, 0.200583, 0.254205, -0.276343, -0.085697, -0.076815, 0.130941, -0.043452, 0.229553, 0.287203, 0.007418, 0.067838, -0.060375, 0.108164, -0.130987, -0.543483, 0.176501, -0.168103, -0.447281, -0.06286, -0.284127, -0.086101, -0.055971, 0.060923, 0.061191, -0.424675, -0.073751, -0.049226, 0.230076, -0.095421, -0.002725, 0.094877], [-0.036137, 0.064893, -0.22922, -0.248907, -0.166736, -0.097094, -0.257911, -0.056915, -0.140156, -0.034583, 0.108562, -0.073989, 0.038608, -0.487965, -0.078278, -0.145414, -0.044937, -0.175951, 0.154164, -0.126681, 0.007624, 0.056633, -0.326165, 0.149133, -0.292537, -0.09024, 0.154783, -0.35079, 0.032429, -0.178737, 0.084725, -0.311952], [-0.101527, 0.118844, 0.254409, 0.122825, 0.041479, 0.10236, 0.238737, 0.012299, 0.302882, 0.079163, 0.070021, 0.094533, 0.03116, 0.18824, 0.03542, -0.323253, -0.01259, -0.164819, -0.167075, 0.146932, -0.243584, 0.119191, 0.153256, -0.544466, 0.178558, -0.290355, -0.256276, -0.03944, 0.23694, 0.037068, -0.030326, 0.166653], [0.083967, 0.116041, -0.056445, -0.063861, 0.192876, -0.133025, -0.043163, 0.253154, 0.206245, 0.043692, 0.004511, -0.057881, 0.061599, 0.207762, 0.042502, 0.132412, -0.132396, -0.08099, -0.20804, -0.034587, -0.121248, -0.065673, 0.086401, 0.352102, 0.004387, 0.154039, 0.134118, 0.206195, 0.284567, 0.082357, -0.015186, -0.324392], [0.043264, -0.069592, -0.163742, 0.099856, -0.420523, 0.050969, -0.048175, -0.458481, -0.086585, -0.044607, 0.01818, 0.018795, -0.042473, -0.241201, -0.098867, -0.068424, -0.095633, -0.303958, -0.076396, -0.153848, 0.380363, 0.173379, 0.042248, -0.3694, 0.036472, -0.077158, 0.143065, 0.057879, 0.176215, 0.294848, -0.000126, 0.312192], [0.013674, 0.05023, 0.159398, -0.111881, -0.222783, -0.088147, 0.116008, -0.147326, -0.095042, 0.109202, -0.088132, -0.222516, 0.002132, -0.067549, 0.066088, -0.141176, -0.259908, -0.344188, 0.141446, -0.35485, -0.028846, 0.172504, -0.175484, 0.147161, -0.34558, 0.024779, 0.117611, -0.259009, 0.183416, -0.684291, -0.321691, 0.006509], [-0.218157, -0.165125, 0.028451, 0.002988, -0.219018, 0.100508, -0.028292, 0.118775, -0.097517, 0.009209, 0.272667, -0.003306, 0.16625, -0.413264, -0.11666, 0.032321, 0.261822, -0.002285, 0.184137, 0.10791, -0.074673, 0.24662, -0.17748, 0.084107, -0.23039, -0.181063, 0.15343, 0.469406, -0.032652, -0.343138, -0.105487, -0.289701], [0.100809, -0.132222, 0.102516, 0.054242, 0.209557, 0.079522, 0.202307, -0.054833, 0.103552, 0.017031, 0.143589, -0.112371, 0.118757, 0.074524, 0.081315, -0.04598, 0.149059, 0.192078, 0.037272, 0.329218, -0.151794, 0.05372, 0.188384, -0.076722, 0.266197, -0.051781, 0.15751, -0.552233, -0.157628, 0.145969, -0.220477, 0.215059], [-0.621937, 0.057436, -0.311137, -0.068011, -0.297667, 0.074631, 0.102216, -0.260016, 0.092702, 0.155219, 0.332395, 0.094699, 0.297316, -0.204301, -0.123104, 0.107098, -0.045064, 0.339052, -0.569547, -0.11389, -0.012134, -0.472561, 0.143504, 0.042149, 0.189847, -0.474103, -0.304152, -0.246006, 0.205501, 0.275682, 0.082675, 0.02778], [0.324803, -0.072414, 6.1e-05, 0.338912, 0.139522, 0.313589, -0.075379, 0.13309, -0.020546, 0.231966, -0.11903, 0.138126, 0.147134, 0.079436, 0.30635, 0.422071, -0.016101, 0.423071, 0.064687, 0.102051, 0.082506, 0.273313, 0.153705, 0.342786, -0.219341, 0.118422, 0.121863, 0.339621, -0.121941, 0.107834, -0.099687, 0.301567], [0.171151, 0.104466, -0.044778, -0.466524, -0.08647, 0.268238, 0.163657, -0.364457, -0.016398, -0.000263, 0.047595, -0.11401, -0.207924, -0.051884, -0.028213, 0.242431, -0.006333, 0.001243, -0.4068, 0.229115, 0.375841, -0.344656, 0.175746, -0.184794, 0.22766, -0.085856, -0.016326, -0.176991, 0.113542, -0.25325, -0.093815, -0.004823], [-0.338435, 0.11207, 0.104062, 0.289619, -0.534995, 0.100844, -0.082926, 0.275537, 0.113785, 0.175434, 0.017579, -0.108276, -0.043631, -0.020497, -0.100663, -0.074179, -0.040388, -0.113794, 0.09087, -0.03883, -0.075132, 0.030726, 0.045358, -0.080965, -0.034852, -0.199283, -0.567907, 0.148712, 0.080184, -0.008245, -0.157198, -0.141987], [-0.025958, 0.153183, -0.100236, -0.102816, -0.008464, 0.185151, 0.059557, -0.328231, 0.083769, -0.129656, -0.087929, -0.403358, -0.056528, -0.175939, -0.291669, -0.552377, 0.173105, 0.262257, -0.005431, 0.138576, 0.050477, -0.12365, 0.13571, -0.458859, 0.035057, -0.34584, 0.0584, 0.281608, -0.017574, -0.022319, -0.363123, 0.123803], [-0.080797, -0.0244, 0.109031, 0.006473, -0.170012, -0.059489, 0.195017, -0.428628, 0.0185, -0.199241, -0.053825, 0.049137, 0.197475, 0.066556, -0.234322, 0.001128, 0.077725, 0.044832, -0.194326, 0.254776, 0.078903, -0.377594, -0.157225, -0.02384, 0.073739, 0.092821, -0.651045, 0.212708, 0.219842, 0.07696, 0.167104, 0.02405], [-0.094399, 0.149747, 0.033135, 0.037094, -0.047883, 0.018693, -0.144531, -0.17397, -0.169866, -0.423126, -0.153412, 0.075335, -0.115902, -0.11277, -0.236345, -0.28263, 0.14444, 0.015735, -0.133717, 0.068158, 0.23775, -0.18747, 0.192249, -0.475762, 0.226043, -0.553189, 0.053917, -0.360972, 0.150599, 0.117805, 0.067152, 0.070124], [0.111493, 0.144891, -0.080129, 0.019885, -0.172113, 0.188118, 0.017139, 0.145616, 0.203062, 0.352238, 0.034871, -0.001525, -0.01579, -0.014547, 0.022656, 0.26419, 0.083132, -0.049923, -0.09806, 0.194848, 0.020235, 0.11136, 0.335052, 0.449162, 0.220074, 0.381297, 0.229271, -0.452529, 0.059393, 0.300361, -0.120488, -0.324378], [-0.170301, 0.035018, 0.070498, -0.383202, 0.015778, -0.084118, -0.240586, 0.200867, -0.103985, -0.051909, 0.14083, 0.104944, -0.001632, -0.078548, -0.009253, 0.092102, 0.026487, 0.292017, -0.083451, 0.152812, 0.254017, 0.098392, -0.450157, 0.07723, -0.437152, -0.026069, -0.046149, 0.28015, -0.10449, -0.256632, -0.119575, -0.521919], [0.558581, 0.166399, 0.093881, 0.179133, -0.106827, 0.164353, 0.201437, 0.195368, 0.125317, 0.113516, 0.162952, 0.116066, -0.123997, 0.233382, 0.20235, 0.082082, 0.183473, 0.03818, -0.41037, 0.159541, 0.114962, -0.050605, 0.112357, 0.238567, 0.189139, 0.367511, -0.100118, -0.119394, 0.123688, 0.147252, -0.010205, 0.20103], [-0.005513, -0.202227, 0.143373, 0.180858, 0.283502, -0.279363, 0.218528, 0.092786, 0.022085, 0.120328, -0.217034, 0.01412, 0.034227, -0.511663, 0.146134, 0.015591, 0.110227, -0.011438, -0.081748, 0.216524, -0.122201, -0.0219, 0.047508, 0.037127, -0.144265, 0.203783, -0.007356, 0.048297, 0.136016, -0.150674, -0.12141, -0.145327], [-0.057653, -0.129226, 0.023156, -0.198647, 0.068015, -0.10277, -0.078325, -0.096392, -0.047541, 0.014905, 0.118079, -0.256568, 0.118183, -0.370546, 0.114954, 0.039874, -0.015926, -0.059052, 0.030077, -0.031441, 0.046453, 0.011671, -0.105759, -0.025344, -0.276595, -0.053787, 0.181308, -0.280273, -0.235151, 0.219375, 0.0379, -0.104715], [-0.577905, 0.125715, -0.599328, 0.261114, -0.027814, 0.151436, -0.086404, -0.176607, -0.001676, -0.060095, -0.072983, -0.040594, -0.115977, -0.235864, -0.065579, -0.120966, 0.04217, 0.220031, -0.237051, -0.203823, -0.188488, -0.200227, -0.482068, -0.153127, -0.411525, -0.258097, -0.088949, 0.270378, -0.140681, -0.303601, 0.041639, 0.08074], [-0.08702, 0.121704, -0.109353, 0.297986, -0.138596, -0.287938, -0.075545, 0.088437, 0.213236, 0.195477, 0.132082, 0.118552, 0.136338, -0.080461, 0.030193, -0.235278, -0.070778, 0.11992, 0.048604, -0.067051, -0.316977, 0.218621, -0.164494, 0.215486, -0.188371, 0.291142, 0.20445, 0.19697, 0.112214, 0.082204, 0.212592, -0.256894], [-0.313053, -0.091206, -0.101534, 0.050726, -0.420491, -0.010328, 0.122202, -0.229475, 0.143957, 0.004988, 0.032218, 0.067728, -0.11541, 0.082491, -0.191643, -0.262275, -0.175683, 0.102105, -0.007306, -0.116931, -0.280603, -0.216103, -0.013943, -0.212815, -0.10873, -0.0817, -0.006776, -0.153737, 0.205101, -0.015599, 0.112882, -0.129479], [-0.491279, 0.290103, -0.278441, -0.020838, -0.120501, 0.142419, -0.048553, -0.398837, 0.0374, 0.065403, 0.126503, 0.069884, -0.084979, 0.060348, -0.070505, -0.150636, -0.11608, 0.156064, -0.175252, -0.069807, 0.491942, -0.478197, 0.237875, -0.134918, 0.224876, -0.268929, 0.012428, -0.208893, -0.050104, 0.260208, 0.168433, -0.011059], [0.211547, 0.138051, 0.032269, 0.028783, -0.027558, 0.074585, 0.143265, 0.529846, 0.102686, 0.090628, 0.140883, 0.076061, -0.011833, -0.717897, 0.123816, 0.319438, -0.205116, -0.062846, 0.128106, 0.060231, 0.380978, 0.043749, 0.340078, -0.092591, 0.181061, 0.291603, 0.239608, 0.627437, 0.181791, 0.463145, 0.211003, 0.099066], [0.177791, 0.07737, 0.079467, -0.241171, -0.273362, -0.197483, 0.135522, 0.1475, 0.15638, 0.137883, 0.417013, -0.045821, 0.112873, 0.062821, 0.188608, 0.257713, 0.171597, 0.170364, 0.07574, -0.08311, -0.16884, 0.02157, -0.102488, 0.124091, 0.138445, 0.067453, 0.236968, -0.647892, 0.30747, 0.167994, 0.014217, 0.07301], [0.077913, 0.021516, 0.081127, -0.102947, -0.237449, 0.035643, -0.510934, 0.07239, -0.172583, 0.033738, -0.23383, 0.104403, -0.078269, -0.182179, 0.195971, 0.127585, -0.130317, 0.008027, 0.142153, 0.061739, -0.082829, -0.020462, -0.304073, 0.043062, -0.642806, 0.17227, 0.046904, -0.036247, -0.226809, -0.562885, 0.020234, -0.112555], [-0.090946, 0.107858, 0.269566, 0.678918, 0.106468, 0.064881, 0.105736, -0.036085, 0.131616, 0.236955, -0.029236, -0.021153, 0.253527, 0.159606, 0.115789, -0.172956, 0.098192, 0.067591, 0.287856, -0.017277, -0.334798, 0.341435, -0.007031, -0.197721, -0.028205, 0.066041, 0.124022, -0.059228, -0.09697, 0.363161, -0.09134, 0.136643], [0.428388, 0.095577, -0.025807, -0.497262, -0.623874, -0.405324, 0.080194, -0.282178, 0.045833, -0.022584, -0.124024, 0.067996, -0.17799, 0.134466, 0.212238, -0.119537, -0.150391, -0.068261, -0.237654, 0.097203, 0.05319, -0.237222, 0.173046, -0.390203, 0.311414, -0.522142, 0.013337, -0.003035, 0.179341, 0.095687, -0.026804, 0.301967], [0.126883, -0.092254, 0.022489, -0.218643, 0.098215, -0.011648, 0.035426, 0.247628, 0.238554, -0.336768, 0.063328, -0.223529, -0.078907, -0.011607, 0.255173, 0.216528, 0.059525, -0.076803, 0.08089, 0.129871, 0.100182, 0.031661, 0.089331, -0.05359, 0.316723, -0.232632, 0.011276, -0.111689, 0.106014, 0.175985, -0.084878, -0.076959], [0.104711, -0.109249, 0.035559, -0.43541, -0.054846, 0.022668, -0.295431, -0.276856, -0.311354, 0.012378, -0.464565, 0.008371, 0.08579, -0.403726, 0.087631, 0.032102, -0.165558, -0.431547, -0.125366, -0.105171, 0.055485, -0.008276, -0.226126, -0.149879, -0.216479, 0.13955, -0.269233, -0.713983, -0.007045, 0.085972, -0.026401, -0.017899], [0.346123, 0.005504, 0.058366, -0.406784, 0.1024, 0.071008, 0.019075, -0.23471, 0.051532, -0.172466, 0.095872, 0.153277, -0.354369, 0.084792, 0.089056, -0.057116, -0.036815, 0.085284, 0.025131, 0.154386, 0.161826, -0.280244, 0.133373, -0.419578, 0.201896, -0.195383, -0.209348, -0.315597, 0.122916, 0.088867, 0.156927, 0.249056], [-0.12654, 0.05441, 0.050275, -0.188501, -0.53233, -0.148434, 0.187889, -0.106619, 0.148163, -0.083932, -0.146341, -0.028449, 0.12377, 0.011123, 0.093598, 0.352099, -0.061045, 0.022747, 0.210909, -0.018368, -0.19047, 0.026191, 0.007341, -0.129399, 0.184143, -0.120403, 0.107083, -0.371534, 0.206427, -0.011472, 0.115507, -0.192757], [-0.125315, -0.122064, -0.014957, 0.140544, 0.226714, -0.035728, 0.058132, 0.048867, 0.113142, 0.078417, -0.07343, -0.013318, 0.201788, 0.331538, 0.057251, 0.104715, -0.172329, -0.287696, 0.043432, -0.125292, -0.140983, 0.166215, 0.10551, -0.052648, 0.217286, 0.196123, -0.019101, -0.395798, 0.119871, 0.072642, -0.051487, -0.00317], [0.019264, -0.063728, -0.138435, -0.161164, 0.157698, -0.218713, 0.049677, -0.020634, 0.261512, 0.068812, -0.02512, -0.105864, 0.012197, -0.28499, 0.047218, -0.002913, 0.043418, -0.165061, 0.135282, 0.283046, 0.3699, 0.158533, 0.058677, 0.106501, 0.213003, 0.064963, 0.057789, -0.106186, -0.236916, -0.144424, -0.058937, 0.120452], [0.222658, -0.019988, 0.237058, -0.119065, -0.072526, -0.143345, -0.211265, -0.118918, -0.047414, 0.182511, -0.279987, 0.015561, 0.112951, -0.329484, 0.037234, 0.083041, -0.039704, -0.117941, 0.030832, 0.003324, 0.167877, 0.021569, -0.261635, -0.16604, -0.470636, -0.03791, 0.103115, -0.201336, 0.05697, -0.189105, -0.001211, 0.221682], [-0.006959, 0.308651, -0.12303, -0.565321, -0.120936, 0.229772, -0.08599, -0.26602, 0.028995, -0.044384, -0.096647, 0.199493, -0.050205, -0.02294, 0.105653, -0.197279, 0.028648, -0.202862, -0.268083, 0.029895, 0.113547, -0.088146, -0.009625, -0.08058, -0.031422, 0.204653, 0.156089, -0.137352, 0.110326, -0.010529, 0.243053, 0.061885], [0.190771, -0.167957, 0.118947, 0.207665, 0.082142, -0.073713, -0.195985, 0.187735, 0.012377, -0.012175, -0.018372, -0.198615, 0.030728, -0.327546, 0.086042, 0.057001, 0.160601, 0.040541, 0.136206, 0.189205, -0.042395, 0.139668, -0.014493, 0.288222, -0.164957, 0.145697, -0.042619, -0.453445, 0.031665, 0.032042, -0.062564, 0.124103], [0.025918, -0.082084, 0.073452, -0.263014, -0.062945, 0.224451, -0.138619, 0.026409, -0.055717, 0.214853, -0.163145, 0.017329, 0.007601, -0.155815, -0.201061, -0.138212, -0.074995, -0.099554, -0.22866, -0.440094, -0.008945, -0.044727, -0.36321, -0.081247, -0.60257, 0.07171, 0.092227, -0.14616, 0.054783, -0.310969, 0.247824, -0.071422], [-0.097812, 0.138558, 0.294766, -0.185385, -0.000243, -0.407638, 0.088817, -0.006796, 0.152282, 0.189906, -0.089251, -0.026767, -0.316465, 0.232298, -0.111388, -0.288006, 0.091702, -0.081223, -0.230808, -0.0846, -0.200248, -0.224325, -0.024113, -0.218232, 0.313393, -0.433655, -0.351754, -0.086933, 0.166487, 0.113218, -0.01719, 0.160491], [0.154338, 0.088692, 0.280686, 0.524247, -0.338151, -0.27694, -0.025552, 0.073968, 0.145816, 0.377509, -0.099997, 0.042959, 0.144946, 0.006606, 0.105514, 0.185627, 0.066597, -0.087111, 0.268181, -0.003199, 0.030763, 0.38291, -0.072054, 0.237709, 0.087206, 0.115922, 0.137055, -0.005267, -0.083381, -0.224144, 0.033904, 0.155934], [-0.043374, 0.230611, -0.029246, -0.351474, 0.087579, 0.081082, -0.13969, -0.322187, -0.204235, -0.216328, 0.05555, -0.29288, 0.007195, -0.212314, -0.40508, -0.082262, 0.006981, 0.344317, -0.143065, -0.351855, 0.234528, -0.218585, -0.219554, -0.626754, -0.426136, -0.034639, -0.051277, -0.331976, -0.014855, 0.107459, -0.269576, 0.128228], [0.042988, -0.004472, -0.356039, -0.236879, 0.189135, 0.226427, 0.190543, -0.064004, 0.258145, -0.357826, -0.019, -0.29826, -0.057146, -0.659013, -0.022342, -0.096477, 0.116303, 0.149905, 0.269677, 0.205983, 0.198094, 0.089317, 0.055737, 0.150663, 0.175273, -0.015738, 0.003728, 0.400639, 0.038414, 0.094792, -0.300348, 0.011259], [-0.107999, -0.071489, -0.287148, -0.245745, -0.003219, 0.048053, -0.315313, -0.366612, -0.079323, -0.172497, -0.34219, 0.029148, 0.055614, -0.254388, 0.059234, 0.103888, -0.032985, -0.705356, -0.089565, -0.046924, 0.154469, -0.067301, -0.114184, -0.673885, -0.108344, -0.359697, 0.048938, 0.247469, 0.141078, -0.440485, -0.290832, 0.012396], [-0.253567, -0.075474, 0.129206, 0.323684, 0.060991, -0.320652, 8.2e-05, 0.030821, 0.019175, 0.262229, 0.012589, -0.13421, 0.192804, -0.089163, -0.315341, -0.57992, -0.199247, -0.401745, 0.172829, -0.199615, -0.186548, -0.03284, -0.248673, -0.475883, 0.096316, -0.413286, -0.261272, 0.063154, 0.057248, -0.155483, -0.197218, -0.172731], [-0.078786, -0.296918, -0.220398, -0.061588, 0.010727, -0.040428, 0.077263, -0.091359, -0.025685, 0.104656, -0.200684, 0.311199, 0.187894, 0.164267, -0.081295, 0.125685, -0.337911, -0.178361, 0.180973, -0.560531, 0.10279, -0.086854, 0.28885, -0.024535, 0.069611, 0.1558, 0.25914, -1.288043, 0.087043, 0.013334, -0.065281, 0.015876], [0.223753, 0.093399, 0.149383, 0.005875, -0.049537, -0.087756, -0.058693, 0.064633, 0.127845, 0.065971, -0.18091, -0.216082, 0.09104, -0.3554, 0.030054, 0.081323, -0.011851, 0.176893, 0.161857, 0.072076, -0.157013, 0.271991, 0.108291, 0.068043, 0.447068, 0.15432, 0.096401, -0.141167, -0.180513, 0.220925, 0.063741, 0.017421], [0.033897, 0.072902, 0.006566, -0.047768, -0.434737, -0.008433, -0.030412, -0.004324, 0.020092, -0.173243, -0.117839, 0.030462, -0.174852, 0.140024, -0.167517, 0.123769, -0.034364, 0.048965, 0.136378, 0.038044, 0.229495, 0.139799, 0.070117, -0.780135, -0.082544, -0.479113, -0.123209, -0.050335, 0.083854, -0.201768, 0.085917, 0.250775], [0.285873, -0.111285, 0.168468, -0.069336, -0.101365, -0.010508, 0.04662, 0.150501, 0.1475, 0.122233, 0.012547, -0.074303, -0.00192, -0.335965, 0.056634, -0.125755, -0.012049, 0.030447, -0.064792, 0.043645, -0.17011, 0.212715, 0.498197, 0.126851, 0.189656, -0.002535, 0.193538, -0.126612, 0.033058, 0.420368, -0.057908, -0.042323], [-0.284915, 0.098263, -0.128656, -0.221433, 0.044607, 0.157306, 0.11801, -0.32034, 0.047158, -0.28497, -0.167267, 0.094143, -0.066126, 0.041094, -0.040449, -0.059048, 0.003942, 0.071397, -0.154729, 0.126685, -0.044916, 0.008749, -0.159074, -0.200449, 0.225034, -0.123878, -0.027037, -0.157708, 0.006822, -0.294747, 0.004144, 0.062983], [-0.038641, 0.122816, -0.038978, -0.009375, -0.030304, 0.03153, 0.177121, -0.352425, 0.008906, 0.037814, 0.078722, 0.08541, -0.301986, 0.111105, -0.00905, -0.1394, 0.103801, -0.072152, -0.026887, 0.030378, -0.010173, -0.251034, 0.018064, -0.338022, -0.02037, -0.089764, -0.075454, 0.033314, 0.096345, 0.093829, 0.100866, 0.003533], [0.14148, -0.008222, 0.178742, 0.293847, -0.150803, -0.065388, -0.370224, 0.300425, -0.634931, 0.133969, 0.060784, -0.275606, 0.00045, -0.327902, 0.078953, 0.157706, -0.16367, -0.152892, 0.046957, -0.301986, -0.019145, 0.123769, 0.109623, 0.153088, -0.386708, 0.059118, 0.110732, -0.219561, 0.145799, -0.107289, -0.097335, -0.110786]], [-0.392562, 0.07563, -0.379574, -0.245968, 0.092731, 0.135221, 0.047674, -0.421382, 0.212099, -0.160258, -0.103429, 0.067919, 0.165586, -0.364075, -0.133158, 0.056834, -0.051577, -0.437962, 0.138478, -0.026143, -0.19463, -0.082688, -0.215492, -0.284557, -0.224841, -0.071234, 0.07849, -0.068677, 0.240355, -0.246646, 0.047131, -0.099182]),
    ([[0.197135], [-0.060545], [0.166609], [0.21264], [-0.141957], [-0.074231], [-0.078971], [0.382863], [-0.118449], [0.116052], [-0.076589], [-0.044543], [0.048227], [0.211021], [0.039099], [0.150118], [-0.073375], [-0.167066], [0.10067], [-0.073762], [0.110532], [0.141299], [-0.200621], [0.22051], [-0.222645], [0.143699], [0.12501], [-0.165246], [-0.119787], [-0.206375], [-0.067283], [0.145744]], [0.070569]),
]
PRED_TAUS_US = (20000.0, 50000.0, 70000.0, 150000.0, 300000.0)

from simulator.models import (
    OrderBookSnapshot,
    OrderRequest,
    OrderStatus,
    OrderType,
    PrivateOrderEvent,
    Side,
    Trade,
)
from simulator.strategy import BaseStrategy

# Exchange rules, not tunables: |I| > 100 costs 10,000 per second.
EXCHANGE_MAX_POSITION = 100

_BUY = Side.BUY
_SELL = Side.SELL
_LIMIT = OrderType.LIMIT
_IOC = OrderType.IOC
_ACCEPTED = OrderStatus.ACCEPTED
_PARTIALLY_FILLED = OrderStatus.PARTIALLY_FILLED
_FILLED = OrderStatus.FILLED
_CANCELED = OrderStatus.CANCELED
_MODIFIED = OrderStatus.MODIFIED
_REJECTED = OrderStatus.REJECTED
_NEVER_US = -(1 << 62)


class _Order:
    """Our record of one of our orders; `remaining` bounds what the exchange can still fill."""

    def __init__(self, order_id: str, k: int, sign: int, price: int, quantity: int, ioc: bool, slot: int) -> None:
        self.order_id = order_id
        self.k = k  # 0 = buy side, 1 = sell side
        self.slot = slot  # 0/1 touch quote, 2/3 second level (side = slot & 1)
        self.rung = False  # a standing ladder order
        self.parked = False  # a shrunk stub left behind the touch for its queue priority
        self.sign = sign  # +1 buy, -1 sell
        self.price = price
        self.remaining = quantity
        self.ioc = ioc
        self.accepted = False
        self.cancel_sent = False
        self.active = not ioc  # part of the side's current quote (not cancelling, not an IOC)
        self.zq = False  # cancelled because the quote moved TOWARD the market (zd_quote 2 credits only these)


class MarketMaker(BaseStrategy):
    """Two-sided passive quoting with inventory skew; see the module docstring for the invariant."""

    PARAMS = {
        # Lots per side we try to keep resting at the quote price.
        'quote_size': 200,
        # Hard cap M on inventory + same-side outstanding quantity (clamped to <= 100). Below the
        # exchange's 100 so a stuck inventory costs less to mark out at the end.
        'max_position': 100,
        # Improve the touch by one tick on both sides when the market spread is at least this
        # many ticks; 0 disables (default: join only). Values 1-2 act as 3, so our bid stays
        # strictly below our ask.
        'improve_min_spread': 0,
        # Fair-value shift in ticks per lot of inventory: both quotes move by -round(k * I)
        # (rounded half away from zero, together with the alpha term below).
        'skew_per_lot': 0.0,
        # Fair-value shift in ticks per unit of L1 imbalance (qb - qa) / (qb + qa), market orders only.
        'alpha_imbalance': 0.0,
        # Minimum time between moving a quote towards the market / topping it up, per side.
        # Retreats (our quote more aggressive than desired) are never throttled.
        'min_requote_us': 0,
        # Keep a quote that is at most this many ticks less aggressive than desired (queue priority).
        'requote_tolerance': 0,
        # Top a partly filled quote back up only when it is short by at least this many lots.
        'topup_min': 1,
        # When |I| >= this, send an IOC at the touch towards zero; 0 disables.
        'unwind_threshold': 0,
        # Lots per unwind IOC.
        'unwind_size': 5,
        # Max market orders per side summed into the L1 quantity for the imbalance (ours are skipped).
        'book_scan_orders': 1000,
        # Pull a side when |L1 imbalance| > imb_pull against it; 0 disables.
        'imb_pull': 0.0,
        # Stop quoting the side that grows |I| once |I| >= inv_stop; 0 disables.
        'inv_stop': 0,
        # Spread == 2 and |imbalance| > jump_imb: improve ONLY the favoured side by 1 tick
        # (bid if bid-heavy, ask if ask-heavy), so bid < ask still holds; 0 disables.
        'jump_imb': 0.0,
        # Second level per side: lots and ticks behind the touch quote; layer_size 0 disables.
        'layer_size': 0,
        'layer_offset': 1,
        # Pull the side in the aggressor's way for flow_pull_us after >= flow_pull_qty lots; 0 disables.
        'flow_pull_qty': 0,
        'flow_pull_us': 0,
        # Pull a side while its market touch quantity < thin_pull lots; rejoin above thin_pull * thin_rejoin.
        'thin_pull': 0,
        'thin_rejoin': 1.0,
        # Park a stub of park_size lots instead of cancelling a quote the market moved past; 0 disables.
        'park_size': 0,
        'park_depth': 1,
        'park_max': 3,
        'ladder_size': 0,
        'ladder_depth': 3,
        'ladder_reserve': 1,
        'gate_thr': 14.0,
        'gate_window_us': 30000000,
        'gate_max_spread': 3,
        'gate_rungs': 1,
        'fair_thr': 0.0,
        'fair_tau_ms': 70.0,
        'fair_levels': 20,
        # Fair-centric quoting (see the module docstring); fq_k 0 = off.
        'fq_k': 0.1,
        'fq_scale': 1.0,
        'fq_max_behind': 0,
        'fq_inside': 0,
        'fq_take': 200,
        'fq_slip': 0,
        'fq_take_cooldown_ms': 0.0,
        'fq_tol': 0,
        'fq_level': 0,
        'fq_take_k': 0.2,
        # exp_r3_hyst (all off = base): hysteresis after a flip, direction memory, asymmetric re-entry take
        'hy_ms': 50.0, 'hy_k': 0.2, 'hy_kq': 0.0, 'hp_ms': 0.0, 'ad_k': 0.0, 'hy_only': 1,
        'fair_mid_any': 1,
        'pred_on': 0,
        'pred_scale': 1.0,
        'pred_model': 0,
        'pred_mode': 1,
        'pred_blend': 0.7,
        # exp_r3_pms: 1 = the IOC taker uses the round-3 150 ms ridge (pred_on 1, pred_mode 1, pred_model 3), 2 = the
        # 500 ms one (pred_model 4); blended with fair_sig by pred_blend, scaled by pred_scale. 0 = off (base).
        'pms_on': 1,
        # exp_r3_mq: 1 = passive quotes use mid + mq_b * (MLP/ridge prediction before the fair_sig blend) + (1 - mq_b) * fair_sig. 0 = off.
        'mq_on': 1,
        'mq_b': 0.5,
        # exp_r3_mlpq: horizon (ms) of the MLP behind the quote signal: 0 = the taker's 200 ms MLP, 500 / 1000 = own MLPs (MLPQ below).
        'mq_h': 500,
        # exp_r3_rfit: 0 = champion model 3; else the PRED_MODELS index of a refit variant (5 parity, 6 r3_100, 7 r3m_75, 8 r3m_100,
        # 9 r3r2_75, 10 r3r2_100, 11 h100, 12 h200, 13 alpha x3, 14 alpha /3, 15 h250, 16 h300, 17 h400, 18 h200+r2, 19 h200+mirror).
        'rfit': 19,
        # exp_r3_mlp: mlp_on 1 = the taker prediction is (1 - mlp_mix) * ridge + mlp_mix * MLP (before pred_blend with fair_sig);
        # the MLP runs only when |ridge| >= mlp_gate ticks (runtime). 0 = off (identical to the champion).
        'mlp_on': 1,
        'mlp_mix': 1.0,
        'mlp_gate': 0.3,
        # exp_r3_seq: 1 = the gated MLP output is replaced by the streaming GRU model (see SEQ_*). 0 = off (mm_r3_mlp2).
        'seq_on': 1,
        # share of the GRU model in the gated prediction (1 = GRU only, else blended with the MLP)
        'seq_mix': 1.0,
        # exp_r2_new_a, zero-delay take: the IOC taker counts the room of the favoured-side quote it cancels in the
        # same callback (and of cancels still in flight), so IOC and cancel land together after 5 ms instead of the
        # IOC waiting for CANCELED (>= 10 ms). A race fill of the cancelled quote can push |I| over max_position;
        # the guard then sends an IOC back to the cap at once (penalty ~50 per 5 ms). 0 = off (champion).
        'zd_take': 1,
        'zd_guard_slip': 3,
        # Credit a cancelling quote only when at least this much market quantity is queued ahead of it (a race fill
        # in the 5 ms window then needs a sweep through all of it); 0 = always credit.
        'zd_min_ahead': 0,
        # Zero-delay requote: a passive quote moved to a new price is re-placed in the same callback as the cancel of
        # the old one (crediting the cancelling quantity) instead of after CANCELED: it reaches the new level >= 5 ms
        # earlier, i.e. further forward in its queue. Same over-cap guard. 0 = off.
        'zd_quote': 2,
        'rt_ms': 150.0,
        'ri_ms': 0.0,
        'qa_max': 0,
        'fq_k_sp2': 1.5,
        'of_ms': 0.0,
        'fq_k_sp3': 1.5,
        'hk_gap': 3,
        'hk_k': 0.6,
        'qs_k': 0.6,
        'qs_weak': 100,
        # zd_quote 2: credit only quotes cancelled because the desired price moved toward the market (following an
        # improving touch onto a fresh level), never retreats, whose old quote is the one at risk of a race fill.
        # Guard also pulls the over-cap side's resting quotes (1) or only IOCs the excess (0).
        'zd_guard_pull': 1,
        # Take-and-rest: the taker is a LIMIT at the far touch instead of an IOC; when the touch is thinner than the
        # order, the residual rests at the swept price, alone at the front of a fresh best level inside the spread,
        # and stays while floor(F_t - tr_keep_k) >= its price (asks mirrored). 0 = off.
        'tr_rest': 0,
        'tr_keep_k': 0.0,
        # exp_r3_slow: slw_on 1 = a learned slow-direction ridge ALSO pulls the quote against its predicted move (|pred| >= slw_thr ticks);
        # 2 = it REPLACES the hand gate. slw_h 1 / 5 = the 1 s / 5 s ridge, 6 = their sum. 0 = off (identical to mm_r3_mlp2).
        'slw_on': 1,
        'slw_thr': 2.0,
        'slw_h': 5,
        'slw_every_us': 20000,
    }

    def __init__(self) -> None:
        super().__init__()
        params = self.PARAMS
        self.quote_size = max(0, int(params['quote_size']))
        self.max_pos = max(0, min(int(params['max_position']), EXCHANGE_MAX_POSITION))
        improve_min_spread = int(params['improve_min_spread'])
        self.improve_min_spread = max(3, improve_min_spread) if improve_min_spread > 0 else 1 << 62
        self.skew_per_lot = float(params['skew_per_lot'])
        self.alpha_imbalance = float(params['alpha_imbalance'])
        self.min_requote_us = int(params['min_requote_us'])
        self.requote_tolerance = max(0, int(params['requote_tolerance']))
        self.topup_min = max(1, int(params['topup_min']))
        self.unwind_threshold = int(params['unwind_threshold'])
        self.unwind_size = int(params['unwind_size'])
        self.book_scan_orders = max(1, int(params['book_scan_orders']))
        self.imb_pull = float(params['imb_pull'])
        self.inv_stop = int(params['inv_stop'])
        self.jump_imb = float(params['jump_imb'])
        self.layer_size = max(0, int(params['layer_size']))
        self.layer_offset = max(1, int(params['layer_offset']))
        self.flow_pull_qty = int(params['flow_pull_qty'])
        self.flow_pull_us = int(params['flow_pull_us'])
        self.pull_until = [_NEVER_US, _NEVER_US]  # [bid, ask]
        self.thin_pull = int(params['thin_pull'])
        self.thin_rejoin = float(params['thin_rejoin'])
        self.thin_out = [False, False]  # side currently pulled by the thin-level rule
        self.park_size = max(0, int(params['park_size']))
        self.park_depth = max(0, int(params['park_depth']))
        self.park_max = max(1, int(params['park_max']))
        self.parked: list[list[str]] = [[], []]  # ids of parked stubs per side, oldest first
        self.parked_qty = [0, 0]
        self.ladder_size = max(0, int(params['ladder_size']))
        self.ladder_depth = max(1, int(params['ladder_depth']))
        self.ladder_reserve = int(params['ladder_reserve'])
        self.rungs: list[dict[int, str]] = [{}, {}]  # price -> order id of standing rungs
        self.rung_qty = [0, 0]
        self.gate_thr = float(params['gate_thr'])
        self.gate_window = int(params['gate_window_us'])
        self.gate_max_spread = int(params['gate_max_spread'])
        self.gate_rungs = int(params['gate_rungs'])
        self.slw_on = int(params['slw_on'])
        self.slw_thr = float(params['slw_thr'])
        self.slw_h = int(params['slw_h'])
        self.slw_every = int(params['slw_every_us'])
        self.slw_t: list = []
        self.slw_m: list = []
        self.slw_c: list = []
        self.slw_head = 0
        self.slw_last = -10**12
        self.slw_cf = 0.0
        self.slw_rm2 = 0
        self.slw_pred = 0.0
        self.slw_p_t = -10**12
        self.gate_pts: deque = deque()
        self.gate_last_ts = _NEVER_US
        self.gate_mid2 = 0
        self.fair_thr = float(params['fair_thr'])
        self.fair_tau_us = max(1.0, float(params['fair_tau_ms']) * 1000.0)
        self.fair_levels = max(1, int(params['fair_levels']))
        self.fair_max_id = 0
        self.fair_s = 0.0
        self.fair_w = 0.0
        self.fair_t = 0
        self.fair_sig = 0.0
        self.fair_off = [-1.2, 1.2]  # running mean of (insert price - mid before) for bids / asks
        self.fair_n = [0, 0]
        self.fair_prev_mid2 = 0
        self.fair_ls = 0.0  # time-decayed sum of (insert price - side offset), same weights as fair_s
        self.fq_k = float(params['fq_k'])
        self.fq_on = self.fq_k > 0.0
        self.fq_scale = float(params['fq_scale'])
        self.fq_max_behind = int(params['fq_max_behind'])
        self.fq_inside = max(0, int(params['fq_inside']))
        self.fq_take = max(0, int(params['fq_take']))
        self.fq_slip = max(0, int(params['fq_slip']))
        self.fq_cool_us = int(float(params['fq_take_cooldown_ms']) * 1000.0)
        self.fq_tol = max(0, int(params['fq_tol']))
        self.fq_level = int(params['fq_level'])
        self.fq_take_k = float(params['fq_take_k'])
        self.hy_us = int(float(params['hy_ms']) * 1000.0)
        self.hy_k = float(params['hy_k'])
        self.hy_kq = float(params['hy_kq'])
        self.hp_us = int(float(params['hp_ms']) * 1000.0)
        self.ad_k = float(params['ad_k'])
        self.hy_only = int(params['hy_only'])  # 0 any flip, 1 only after a passive flip, 2 only after a taker flip
        self.hy_side = 0  # last nonzero inventory sign
        self.hy_t = -(1 << 60)  # time of the last sign flip
        self.hy_dir = 0  # sign we flipped to
        self.hy_ioc = False  # the flip was an IOC take
        self.fair_mid_any = int(params['fair_mid_any'])
        self.fq_next_take = [0, 0]  # earliest time of the next IOC take per side
        if int(params.get('pms_on', 0)):
            params = dict(params, pred_on=1, pred_mode=1, pred_model=2 + int(params['pms_on']))
            if int(params.get('rfit', 0)):
                params = dict(params, pred_model=int(params['rfit']))
        self.pred_on = int(params['pred_on'])
        self.pred_scale = float(params['pred_scale'])
        self.pred_mode = int(params['pred_mode'])
        self.mq_on = int(params['mq_on'])
        self.mq_b = float(params['mq_b'])
        self.mq_h = int(params['mq_h'])
        if self.mq_h:
            q = MLPQ[self.mq_h]
            self.mq_mean = np.array(q[0]); self.mq_scale = np.array(q[1]); self.mq_layers = [(np.array(w), np.array(b)) for w, b in q[2]]
        self.pred_raw = 0.0
        self.pred_blend = float(params['pred_blend'])
        self.pred_c0, self.pred_w = PRED_MODELS[int(params['pred_model'])]
        self.mlp_on = int(params['mlp_on'])
        self.mlp_mix = float(params['mlp_mix'])
        self.mlp_gate = float(params['mlp_gate'])
        if self.mlp_on:
            self.mlp_mean = np.array(MLP_MEAN)
            self.mlp_scale = np.array(MLP_SCALE)
            self.mlp_layers = [(np.array(w), np.array(b)) for w, b in MLP_LAYERS]
        self.seq_on = int(params['seq_on'])
        self.seq_mix = float(params['seq_mix'])
        if self.seq_on:
            self.sq_tm = np.array(SEQ_TM); self.sq_tsd = np.array(SEQ_TSD)
            self.sq_xm = np.array(SEQ_XM); self.sq_xs = np.array(SEQ_XS)
            self.sq_head = [(np.array(a), np.array(b)) for a, b in SEQ_HEAD]
            # one matmul per event: [token, h] @ W -> [r|z pre-activations (halved: sigmoid = 0.5 + 0.5 tanh(x/2)),
            # input part of n, hidden part of n]; the token normalisation is folded into W and the bias
            n = self.sq_n = len(SEQ_BH) // 3
            wi = np.array(SEQ_WI); bi = np.array(SEQ_BI); wh = np.array(SEQ_WH); bh = np.array(SEQ_BH)
            nt = len(SEQ_TM)
            wn = wi / self.sq_tsd[:, None]
            off = (self.sq_tm / self.sq_tsd) @ wi
            W = np.zeros((nt + n, 4 * n))
            W[:nt, :2 * n] = 0.5 * wn[:, :2 * n]; W[nt:, :2 * n] = 0.5 * wh[:, :2 * n]
            W[:nt, 2 * n:3 * n] = wn[:, 2 * n:]; W[nt:, 3 * n:] = wh[:, 2 * n:]
            self.sq_w = W
            self.sq_b = np.concatenate((0.5 * (bi[:2 * n] - off[:2 * n] + bh[:2 * n]), bi[2 * n:] - off[2 * n:], bh[2 * n:]))
            self.sq_lo = self.sq_tm - 8.0 * self.sq_tsd; self.sq_hi = self.sq_tm + 8.0 * self.sq_tsd
            self.sq_buf = np.zeros(nt + n)
            self.sq_tv = self.sq_buf[:nt]
            self.sq_h = self.sq_buf[nt:]  # the GRU state lives in the input buffer
            self.sq_t = -1
            self.sq_bb = self.sq_ba = -1
            self.sq_qb = self.sq_qa = 0
            self.sq_ltp = 0
        self.pred_sig = 0.0
        self.pf_s = [0.0] * 5  # decayed sums of insert devs at PRED_TAUS_US
        self.pf_w = [0.0] * 5
        self.pf_sig = [0.0] * 5
        self.pf_t = 0
        self.pf_seen = False
        self.pr_hist: deque = deque()  # signed market flow of the last 10 events
        self.pr_ev10 = 0.0
        self.pr_w100: deque = deque()
        self.pr_s100 = 0.0
        self.pr_w1000: deque = deque()
        self.pr_s1000 = 0.0
        self.pr_ltp = 0
        self.pr_ltv = 0.0
        self.pr_ttr = -1
        self.pr_rm2 = 0
        self.n_takes = 0
        self.zd_take = int(params['zd_take'])
        self.zd_guard_slip = max(0, int(params['zd_guard_slip']))
        self.zd_min_ahead = max(0, int(params['zd_min_ahead']))
        self.last_views = [None, None]
        self.zd_quote = int(params['zd_quote'])
        self.rt_us = int(float(params['rt_ms']) * 1000.0)
        self.qs_k = float(params['qs_k'])
        self.qs_weak = int(params['qs_weak'])
        self.qs_f = 0.0
        self.rt_t = [-10**15, -10**15]
        self.ri_us = int(float(params['ri_ms']) * 1000.0)
        self.ri_t = [-10**15, -10**15]
        self.qa_max = int(params['qa_max'])
        self.fq_k_sp2 = float(params['fq_k_sp2'])
        self.of_us = int(float(params['of_ms']) * 1000.0)
        self.fq_k_sp3 = float(params['fq_k_sp3'])
        self.hk_gap = int(params['hk_gap'])
        self.hk_k = float(params['hk_k'])
        self.hole = [0, 0]
        self.of_t = [-10**15, -10**15]
        self.of_now = 0
        self.zd_guard_pull = int(params['zd_guard_pull'])
        self.tr_rest = int(params['tr_rest'])
        self.tr_keep_k = float(params['tr_keep_k'])
        self.last_bb = 0
        self.last_ba = 0
        self.n_guard = 0

        # Position and order state (index k: 0 = buy, 1 = sell).
        self.inv = 0
        self.cash = 0.0
        self.orders: dict[str, _Order] = {}
        self.out = [0, 0]  # OUT_k: remaining of every not-yet-dead order on the side
        self.act_qty = [0, 0, 0, 0]  # remaining of the side's active quote orders
        self.active: list[list[str]] = [[], [], [], []]  # ids of the side's active quote orders, all at quote_px[k]
        self.quote_px = [0, 0, 0, 0]
        self.last_action_us = [_NEVER_US, _NEVER_US, _NEVER_US, _NEVER_US]
        self.unwind_id: str | None = None

        # Debug counters.
        self.n_orders = 0
        self.n_fills = 0
        self.fill_volume = 0
        self.n_cancels = 0
        self.n_rejects = 0  # order placements rejected by the exchange
        self.n_cancel_rejects = 0  # cancels that lost the race against a fill
        self.n_blocked = 0  # sends refused by the invariant gate
        self.n_unwinds = 0
        self.invariant_breaks = 0  # must stay 0
        self.max_abs_inv = 0

    # ------------------------------------------------------------------ market feed

    def on_order_book_change(self, snapshot: OrderBookSnapshot, trades: list[Trade]) -> None:
        """Recompute the desired bid/ask from the market touch and move our quotes if needed."""
        bids = snapshot.bids
        asks = snapshot.asks
        if self.seq_on:
            self._seq_step(snapshot.timestamp_us, bids, asks, trades)
        if self.pred_on:
            self._pred_flow(snapshot.timestamp_us, trades)
        if not bids or not asks:
            return
        scan = self.book_scan_orders
        need_qty = self.alpha_imbalance != 0.0 or self.imb_pull > 0.0 or self.jump_imb > 0.0 or self.thin_pull > 0 or self.qa_max > 0

        # Market touch and its quantity, skipping our own orders (only market orders count
        # towards the scan limit, so our own fragments can never hide the touch).
        bb = -1
        qb = 0
        n = 0
        for view in bids:
            if view.owner != 'market':
                continue
            if bb < 0:
                bb = view.price
                if not need_qty:
                    break
            elif view.price != bb:
                break
            qb += view.quantity
            n += 1
            if n >= scan:
                break
        if bb < 0:
            return
        ba = -1
        qa = 0
        n = 0
        for view in asks:
            if view.owner != 'market':
                continue
            if ba < 0:
                ba = view.price
                if not need_qty:
                    break
            elif view.price != ba:
                break
            qa += view.quantity
            n += 1
            if n >= scan:
                break
        if ba < 0:
            return
        self.of_now = snapshot.timestamp_us
        if self.hk_gap > 0:
            g = 99
            for view in bids:
                if view.owner == 'market' and view.price < bb:
                    g = bb - view.price
                    break
            self.hole[0] = g
            g = 99
            for view in asks:
                if view.owner == 'market' and view.price > ba:
                    g = view.price - ba
                    break
            self.hole[1] = g
        if self.ri_us > 0:
            if self.last_ba > 0 and ba < self.last_ba:
                self.ri_t[0] = snapshot.timestamp_us  # the ask improved: F likely lower, our bid is at risk
            if 0 < self.last_bb < bb:
                self.ri_t[1] = snapshot.timestamp_us
        if self.rt_us > 0:
            if 0 < bb < self.last_bb:
                self.rt_t[0] = snapshot.timestamp_us
            if self.last_ba > 0 and ba > self.last_ba:
                self.rt_t[1] = snapshot.timestamp_us
        self.last_bb = bb
        self.last_ba = ba
        if self.zd_take:
            self.last_views[0] = bids
            self.last_views[1] = asks
            if self.inv > self.max_pos or self.inv < -self.max_pos:
                self._guard()  # a guard IOC that found too little liquidity: try again

        if self.fair_thr > 0.0 or self.fq_on:
            self._fair_update(snapshot.timestamp_us, bids, asks, bb, ba)
            if self.pred_on:
                self._pred_update(snapshot.timestamp_us, bids, asks, bb, ba)
        if ba - bb >= self.improve_min_spread:
            bid = bb + 1
            ask = ba - 1
        else:
            bid = bb
            ask = ba
        if self.jump_imb > 0.0 and ba - bb == 2 and qb + qa > 0:
            jimb = (qb - qa) / (qb + qa)
            if jimb > self.jump_imb:
                bid = bb + 1
            elif jimb < -self.jump_imb:
                ask = ba - 1
        inv = self.inv
        fair_shift = -self.skew_per_lot * inv
        if need_qty and qb + qa > 0:
            fair_shift += self.alpha_imbalance * (qb - qa) / (qb + qa)
        # Round half away from zero: equal step widths, and the same for long and short.
        shift = floor(fair_shift + 0.5) if fair_shift >= 0.0 else -floor(0.5 - fair_shift)
        if shift:
            bid += shift
            ask += shift
        # Never cross the market (clamping only widens our own spread, so bid < ask holds).
        if bid >= ba:
            bid = ba - 1
        if ask <= bb:
            ask = bb + 1

        now = snapshot.timestamp_us
        if self.unwind_threshold > 0 and self.unwind_id is None and abs(inv) >= self.unwind_threshold:
            self._unwind(bb, ba)
        pull_bid = pull_ask = False
        if self.imb_pull > 0.0 and qb + qa > 0:
            imb = (qb - qa) / (qb + qa)
            pull_bid = imb < -self.imb_pull
            pull_ask = imb > self.imb_pull
        if self.park_size > 0:
            for k, touch, sg in ((0, bb, 1), (1, ba, -1)):
                for order_id in list(self.parked[k]):
                    if (touch - self.orders[order_id].price) * sg > self.park_depth:
                        self._unpark(order_id)
        if self.flow_pull_qty > 0:
            buy_vol = 0
            sell_vol = 0
            for t in trades:
                if t.book_side == 'ask':
                    buy_vol += t.quantity
                else:
                    sell_vol += t.quantity
            if buy_vol >= self.flow_pull_qty:
                self.pull_until[1] = now + self.flow_pull_us
            if sell_vol >= self.flow_pull_qty:
                self.pull_until[0] = now + self.flow_pull_us
            pull_bid = pull_bid or now < self.pull_until[0]
            pull_ask = pull_ask or now < self.pull_until[1]
        if self.thin_pull > 0:
            lo = self.thin_pull
            hi = lo * self.thin_rejoin
            for k, qk in ((0, qb), (1, qa)):
                if self.thin_out[k]:
                    if qk >= hi:
                        self.thin_out[k] = False
                elif qk < lo:
                    self.thin_out[k] = True
            pull_bid = pull_bid or self.thin_out[0]
            pull_ask = pull_ask or self.thin_out[1]
        if self.inv_stop > 0:
            pull_bid = pull_bid or inv >= self.inv_stop
            pull_ask = pull_ask or inv <= -self.inv_stop
        if self.fair_thr > 0.0:
            if self.fair_sig < -self.fair_thr:
                pull_bid = True
            elif self.fair_sig > self.fair_thr:
                pull_ask = True
        if self.slw_on:
            sp = self._slow(now, bb, ba)
            if sp <= -self.slw_thr:
                pull_bid = True
                if self.gate_rungs:
                    self._clear_side(0, 1)
            elif sp >= self.slw_thr:
                pull_ask = True
                if self.gate_rungs:
                    self._clear_side(1, -1)
        if self.gate_thr > 0.0 and self.slw_on != 2:
            drift = self._drift(now, bb, ba)
            if drift <= -self.gate_thr:
                pull_bid = True
                if self.gate_rungs:
                    self._clear_side(0, 1)
            elif drift >= self.gate_thr:
                pull_ask = True
                if self.gate_rungs:
                    self._clear_side(1, -1)
        if self.of_us > 0:
            if now - self.of_t[0] < self.of_us:
                pull_bid = True
            if now - self.of_t[1] < self.of_us:
                pull_ask = True
        if self.qa_max > 0:
            # do not START a quote behind a thick market queue: only sweeps reach its back (markout -0.4..-0.7)
            if not self.active[0] and qb > self.qa_max:
                pull_bid = True
            if not self.active[1] and qa > self.qa_max:
                pull_ask = True
        if self.ri_us > 0:
            if now - self.ri_t[0] < self.ri_us:
                pull_bid = True
            if now - self.ri_t[1] < self.ri_us:
                pull_ask = True
        if self.rt_us > 0:
            if now - self.rt_t[0] < self.rt_us:
                pull_bid = True
            if now - self.rt_t[1] < self.rt_us:
                pull_ask = True
        if self.fq_on:
            bid, ask, pull_bid, pull_ask = self._fq(now, bb, ba, fair_shift, pull_bid, pull_ask)
        lay = self.layer_size
        off = self.layer_offset
        ladder = self.ladder_size > 0
        if ladder and not self.ladder_reserve:
            self._ladder(0, 1, _BUY, bb, ask, pull_bid)
            self._ladder(1, -1, _SELL, ba, bid, pull_ask)
        if pull_bid:
            self._pull(0)
            self._pull(2)
        else:
            qsz = self.quote_size
            if self.qs_k > 0.0 and self.qs_f - bid < self.qs_k:
                qsz = self.qs_weak
            self._quote(0, 1, _BUY, bid, now, qsz)
            if lay:
                self._quote(2, 1, _BUY, bid - off, now, lay)
        if pull_ask:
            self._pull(1)
            self._pull(3)
        else:
            qsz = self.quote_size
            if self.qs_k > 0.0 and ask - self.qs_f < self.qs_k:
                qsz = self.qs_weak
            self._quote(1, -1, _SELL, ask, now, qsz)
            if lay:
                self._quote(3, -1, _SELL, ask + off, now, lay)
        if ladder and self.ladder_reserve:
            self._ladder(0, 1, _BUY, bb, ask, pull_bid)
            self._ladder(1, -1, _SELL, ba, bid, pull_ask)

    def _fair_update(self, now: int, bids, asks, bb: int, ba: int) -> None:
        """Fold a new market limit order (if this row inserted one) into the hidden-fair signal."""
        prev2 = self.fair_prev_mid2
        if self.fair_mid_any or ba - bb <= 3:
            self.fair_prev_mid2 = bb + ba
        if prev2 <= 0:
            return
        found = None
        for k, views in ((0, bids), (1, asks)):
            last_px = -1
            last_view = None
            nlev = 0
            for v in views:
                if v.price != last_px:
                    if last_view is not None and last_view.owner == 'market':
                        oid = int(last_view.order_id)
                        if oid > self.fair_max_id:
                            self.fair_max_id = oid
                            found = (k, last_view.price)
                    nlev += 1
                    if nlev > self.fair_levels:
                        last_view = None
                        break
                    last_px = v.price
                last_view = v
            if last_view is not None and last_view.owner == 'market':
                oid = int(last_view.order_id)
                if oid > self.fair_max_id:
                    self.fair_max_id = oid
                    found = (k, last_view.price)
        if found is None:
            return
        k, px = found
        x = px - prev2 / 2.0
        n = self.fair_n[k] + 1
        self.fair_n[k] = n
        self.fair_off[k] += (x - self.fair_off[k]) / min(n + 50, 20000)
        dev = x - self.fair_off[k]
        if self.pred_on:
            dtp = now - self.pf_t if self.pf_seen else 0
            ps = self.pf_s
            pw = self.pf_w
            pg = self.pf_sig
            for i in range(5):
                ai = exp(-dtp / PRED_TAUS_US[i])
                ps[i] = ps[i] * ai + dev
                pw[i] = pw[i] * ai + 1.0
                pg[i] = ps[i] / pw[i]
            self.pf_t = now
            self.pf_seen = True
        a = exp(-(now - self.fair_t) / self.fair_tau_us)
        self.fair_t = now
        self.fair_s = self.fair_s * a + dev
        self.fair_ls = self.fair_ls * a + (px - self.fair_off[k])
        self.fair_w = self.fair_w * a + 1.0
        self.fair_sig = self.fair_s / self.fair_w

    def _seq_step(self, now: int, bids, asks, trades: list[Trade]) -> None:
        """One GRU step on this event's token (research/diag/seq_r3.tokens, lite columns), from the market-only touch."""
        bb = ba = -1
        qb = qa = 0
        for v in bids:
            if v.owner != 'market':
                continue
            if bb < 0:
                bb = v.price
            elif v.price != bb:
                break
            qb += v.quantity
        for v in asks:
            if v.owner != 'market':
                continue
            if ba < 0:
                ba = v.price
            elif v.price != ba:
                break
            qa += v.quantity
        if bb < 0 or ba < 0 or ba <= bb:  # one-sided: the features carry the last two-sided touch
            if self.sq_bb < 0:
                return
            bb = self.sq_bb; ba = self.sq_ba; qb = self.sq_qb; qa = self.sq_qa
        if self.sq_bb < 0:
            self.sq_bb = bb; self.sq_ba = ba; self.sq_qb = qb; self.sq_qa = qa; self.sq_t = now
        pbb = self.sq_bb; pba = self.sq_ba
        tv = 0
        tc = 0
        for t in trades:
            if t.taker_owner == 'user':
                continue
            tc += 1
            tv += t.quantity if t.book_side == 'ask' else -t.quantity
            self.sq_ltp = t.price
        ltp = self.sq_ltp
        sw = 0.0
        if tc and tv > 0:
            sw = min(max(ltp - pba + 1, 0), 11)
        elif tc and tv < 0:
            sw = -min(max(pbb - ltp + 1, 0), 11)
        pmid = (pbb + pba) * 0.5
        mid = (bb + ba) * 0.5
        db = qb - self.sq_qb if bb == pbb else 0
        da = qa - self.sq_qa if ba == pba else 0
        dt = now - self.sq_t
        tv_ = self.sq_tv
        tv_[:] = (log1p(dt / 100.0), min(max(bb - pbb, -5), 5), min(max(ba - pba, -5), 5), min(max(mid - pmid, -5.0), 5.0),
                        (log1p(db) if db > 0 else -log1p(-db)), (log1p(da) if da > 0 else -log1p(-da)),
                        (log1p(tv) if tv > 0 else -log1p(-tv)), sw, min(max(ltp - pmid, -10.0), 10.0) if tc else 0.0,
                        min(ba - bb, 20), log1p(qb), log1p(qa), (qb - qa) / max(qb + qa, 1))
        np.maximum(tv_, self.sq_lo, out=tv_)
        np.minimum(tv_, self.sq_hi, out=tv_)
        n = self.sq_n
        g = self.sq_buf @ self.sq_w + self.sq_b
        rz = 0.5 + 0.5 * np.tanh(g[:2 * n])
        c = np.tanh(g[2 * n:3 * n] + rz[:n] * g[3 * n:])
        h = self.sq_h
        h[:] = c + rz[n:] * (h - c)
        self.sq_bb = bb; self.sq_ba = ba; self.sq_qb = qb; self.sq_qa = qa; self.sq_t = now

    def _pred_flow(self, now: int, trades: list[Trade]) -> None:
        """Market trade flow windows (our own IOC trades are not market flow), as research.signals.OnlineFeatures."""
        fl = 0.0
        traded = False
        for t in trades:
            if t.taker_owner == 'user':
                continue
            traded = True
            fl += t.quantity if t.book_side == 'ask' else -t.quantity
            self.pr_ltp = t.price
        if traded:
            self.pr_ltv = fl
            self.pr_ttr = now
        self.slw_cf += fl
        h = self.pr_hist
        h.append(fl)
        self.pr_ev10 += fl
        if len(h) > 10:
            self.pr_ev10 -= h.popleft()
        if fl:
            self.pr_w100.append((now, fl))
            self.pr_s100 += fl
            self.pr_w1000.append((now, fl))
            self.pr_s1000 += fl
        w = self.pr_w100
        lim = now - 100000
        while w and w[0][0] <= lim:
            self.pr_s100 -= w.popleft()[1]
        w = self.pr_w1000
        lim = now - 1000000
        while w and w[0][0] <= lim:
            self.pr_s1000 -= w.popleft()[1]

    def _pred_update(self, now: int, bids, asks, bb: int, ba: int) -> None:
        """Evaluate the baked ridge on this event's features (see PRED_NAMES) into pred_sig (ticks)."""
        qb = nb = 0
        for v in bids:
            if v.owner != 'market':
                continue
            if v.price != bb:
                break
            qb += v.quantity
            nb += 1
        qa = na = 0
        for v in asks:
            if v.owner != 'market':
                continue
            if v.price != ba:
                break
            qa += v.quantity
            na += 1
        spread = ba - bb
        mid2 = bb + ba
        if spread <= 3:
            self.pr_rm2 = mid2
        rm2 = self.pr_rm2 if self.pr_rm2 > 0 else mid2
        pg = self.pf_sig
        f70 = pg[2]
        af = f70 if f70 >= 0.0 else -f70
        fw = self.pf_w[2] * exp(-(now - self.pf_t) / 70000.0) if self.pf_seen else 0.0
        s100 = self.pr_s100
        ltv = self.pr_ltv
        ltp = self.pr_ltp
        w = self.pred_w
        p = (self.pred_c0 + w[0] * pg[0] + w[1] * pg[1] + w[2] * f70 + w[3] * pg[3] + w[4] * pg[4]
             + w[5] * f70 * log1p(fw) + w[6] * f70 * af + w[8] * f70 * spread + w[9] * spread
             + w[17] * (mid2 - rm2) * 0.5 + w[18] * self.pr_ev10 + w[19] * s100 + w[20] * self.pr_s1000)
        if s100 > 0.0:
            p += w[7] * af
        elif s100 < 0.0:
            p -= w[7] * af
        if qb + qa > 0:
            p += w[10] * (qb - qa) / (qb + qa) + w[11] * (nb - na) / (nb + na)
        p += w[12] * log1p(qb) + w[13] * log1p(qa)
        if ltv > 0.0:
            p += w[14] + w[15] * log1p(ltv)
        elif ltv < 0.0:
            p -= w[14] + w[15] * log1p(-ltv)
        if ltp > 0:
            p += w[16] * (ltp - mid2 * 0.5)
        p += w[21] * (log1p((now - self.pr_ttr) / 1000.0) if self.pr_ttr >= 0 else 10.0)
        if self.mlp_on and (p >= self.mlp_gate or p <= -self.mlp_gate):
            # same 22 features as the ridge, in PRED_NAMES order
            ltr_sign = 1.0 if ltv > 0.0 else (-1.0 if ltv < 0.0 else 0.0)
            ltr_lsz = ltr_sign * log1p(ltv if ltv > 0.0 else -ltv)
            sg100 = 1.0 if s100 > 0.0 else (-1.0 if s100 < 0.0 else 0.0)
            if qb + qa > 0:
                imb1 = (qb - qa) / (qb + qa)
                cnt1 = (nb - na) / (nb + na)
            else:
                imb1 = cnt1 = 0.0
            h0 = (np.array((pg[0], pg[1], f70, pg[3], pg[4], f70 * log1p(fw), f70 * af, sg100 * af, f70 * spread, spread,
                           imb1, cnt1, log1p(qb), log1p(qa), ltr_sign, ltr_lsz, (ltp - mid2 * 0.5) if ltp > 0 else 0.0,
                           (mid2 - rm2) * 0.5, self.pr_ev10, s100, self.pr_s1000,
                           log1p((now - self.pr_ttr) / 1000.0) if self.pr_ttr >= 0 else 10.0)))
            h = (h0 - self.mlp_mean) / self.mlp_scale
            if self.seq_on and self.seq_mix < 1.0:
                hm0 = np.clip(h, -8.0, 8.0)
                ls = self.mlp_layers
                hm0 = np.maximum(hm0 @ ls[0][0] + ls[0][1], 0.0)
                hm0 = np.maximum(hm0 @ ls[1][0] + ls[1][1], 0.0)
                m0 = float((hm0 @ ls[2][0] + ls[2][1])[0])
            if self.seq_on:
                h = np.clip((h * self.mlp_scale + self.mlp_mean - self.sq_xm) / self.sq_xs, -8.0, 8.0)
                ls = self.sq_head
                h = np.maximum(np.concatenate((h, self.sq_h)) @ ls[0][0] + ls[0][1], 0.0)
                h = np.maximum(h @ ls[1][0] + ls[1][1], 0.0)
                m = float((h @ ls[2][0] + ls[2][1])[0]) * SEQ_YSC
                if self.seq_mix < 1.0:
                    m = self.seq_mix * m + (1.0 - self.seq_mix) * m0
            else:
                h = np.clip(h, -8.0, 8.0)
                ls = self.mlp_layers
                h = np.maximum(h @ ls[0][0] + ls[0][1], 0.0)
                h = np.maximum(h @ ls[1][0] + ls[1][1], 0.0)
                m = float((h @ ls[2][0] + ls[2][1])[0])
            pq = p
            p = (1.0 - self.mlp_mix) * p + self.mlp_mix * m
            if self.mq_h:
                g = np.clip((h0 - self.mq_mean) / self.mq_scale, -8.0, 8.0)
                ls = self.mq_layers
                g = np.maximum(g @ ls[0][0] + ls[0][1], 0.0)
                g = np.maximum(g @ ls[1][0] + ls[1][1], 0.0)
                pq = float((g @ ls[2][0] + ls[2][1])[0])
            self.pred_raw = pq if self.mq_h else p
        else:
            self.pred_raw = p
        if self.pred_blend != 1.0:
            p = self.pred_blend * p + (1.0 - self.pred_blend) * self.fair_sig
        self.pred_sig = p

    def _fq(self, now: int, bb: int, ba: int, fshift: float, pull_bid: bool, pull_ask: bool):
        """Fair-centric prices: quote around F_hat, cross with an IOC when F_hat - k is beyond the far touch."""
        ref2 = self.fair_prev_mid2
        mid = ref2 / 2.0 if ref2 > 0 else (bb + ba) / 2.0
        if self.fq_level:
            sig = self.fair_ls / self.fair_w - mid if self.fair_w > 0.0 else 0.0
        elif self.pred_on and self.pred_mode != 1:
            sig = self.pred_scale * self.pred_sig
        elif self.mq_on:
            sig = self.mq_b * self.pred_raw + (1.0 - self.mq_b) * self.fair_sig
        else:
            sig = self.fair_sig
        f = mid + self.fq_scale * sig + fshift
        self.qs_f = f
        k = self.fq_k
        if self.fq_k_sp2 >= 0.0 and ba - bb >= 2:
            k = self.fq_k_sp2
        if self.fq_k_sp3 >= 0.0 and ba - bb >= 3:
            k = self.fq_k_sp3
        kb = k
        ka = k
        if self.hk_gap > 0:
            # a touch with a hole right behind it: a sweep that takes our level runs far (markout -1.5/lot)
            if self.hole[0] >= self.hk_gap and self.hk_k > kb:
                kb = self.hk_k
            if self.hole[1] >= self.hk_gap and self.hk_k > ka:
                ka = self.hk_k
        hy_on = self.hy_us > 0 or self.hp_us > 0
        if hy_on and self.hy_dir != 0:
            age = now - self.hy_t
            if age < self.hy_us and self.hy_kq > 0.0 and (self.hy_only == 0 or (self.hy_only == 2) == self.hy_ioc):
                if self.hy_dir < 0:
                    kb += self.hy_kq
                else:
                    ka += self.hy_kq
            if age < self.hp_us and self.hy_ioc:
                if self.hy_dir < 0:
                    kb += 100.0
                else:
                    ka += 100.0
        dbid = floor(f - kb)
        dask = -floor(-(f + ka))
        tk = self.fq_take_k
        if tk > 0.0:
            ft = f
            if self.pred_on and self.pred_mode:
                ft = mid + (self.pred_scale * self.pred_sig if self.pred_mode == 1 else self.fq_scale * self.fair_sig) + fshift
            tkb = tks = tk
            if self.hy_dir != 0 and now - self.hy_t < self.hy_us and self.hy_k != 0.0 and (self.hy_only == 0 or (self.hy_only == 2) == self.hy_ioc):
                if self.hy_dir < 0:
                    tkb = tk + self.hy_k
                else:
                    tks = tk + self.hy_k
            if self.ad_k > 0.0:
                if self.inv > 0:
                    tkb = self.ad_k
                elif self.inv < 0:
                    tks = self.ad_k
            take_buy = floor(ft - tkb) >= ba
            take_sell = -floor(-(ft + tks)) <= bb
            if self.tr_rest:
                for px in list(self.rungs[0]):
                    if floor(ft - self.tr_keep_k) < px:
                        self._cancel_rung(0, px)
                for px in list(self.rungs[1]):
                    if -floor(-(ft + self.tr_keep_k)) > px:
                        self._cancel_rung(1, px)
        else:
            take_buy = dbid >= ba
            take_sell = dask <= bb
        ins = self.fq_inside
        cap_b = bb + ins if bb + ins < ba else ba - 1
        cap_a = ba - ins if ba - ins > bb else bb + 1
        bid = dbid if dbid < cap_b else cap_b
        ask = dask if dask > cap_a else cap_a
        tol = self.fq_tol
        mb = self.fq_max_behind
        if tol and not take_buy and not take_sell:
            # Keep a resting quote that is close enough and still valid (queue priority), unless we are crossing.
            if self.active[0]:
                p = self.quote_px[0]
                if -tol <= p - bid <= tol and p <= cap_b and bb - p <= mb:
                    bid = p
            if self.active[1]:
                p = self.quote_px[1]
                if -tol <= p - ask <= tol and p >= cap_a and p - ba <= mb:
                    ask = p
            if bid >= ask:  # never let kept prices cross each other: fall back to the desired (strictly ordered) ones
                bid = dbid if dbid < cap_b else cap_b
                ask = dask if dask > cap_a else cap_a
        if bb - bid > mb:
            pull_bid = True
        if ask - ba > mb:
            pull_ask = True
        take = self.fq_take
        if take > 0:
            if take_buy:
                pull_bid = True  # its room goes to the IOC once CANCELED arrives
                if now >= self.fq_next_take[0]:
                    if self.tr_rest:
                        self._clear_side(0, 1)  # an older residual gives its room to this take
                    cred = self._cxl_credit(0) if self.zd_take else 0
                    q = min(take, self.max_pos - self.inv - self.out[0] + cred)
                    if q > 0 and self._take(0, 1, _BUY, ba + self.fq_slip, q, cred) is not None:
                        self.fq_next_take[0] = now + self.fq_cool_us
                        self.n_takes += 1
            elif take_sell:
                pull_ask = True
                if now >= self.fq_next_take[1]:
                    if self.tr_rest:
                        self._clear_side(1, -1)
                    cred = self._cxl_credit(1) if self.zd_take else 0
                    q = min(take, self.max_pos + self.inv - self.out[1] + cred)
                    if q > 0 and self._take(1, -1, _SELL, bb - self.fq_slip, q, cred) is not None:
                        self.fq_next_take[1] = now + self.fq_cool_us
                        self.n_takes += 1
        return bid, ask, pull_bid, pull_ask

    def _cxl_credit(self, k: int) -> int:
        """Resting quantity on side k that is being cancelled now (active quotes, pulled by the caller) or already."""
        c = 0
        mina = self.zd_min_ahead
        for o in self.orders.values():
            if o.k == k and not o.ioc and (o.active or o.cancel_sent):
                if mina and self._ahead(o) < mina:
                    continue
                c += o.remaining
        return c

    def _ahead(self, o: _Order) -> int:
        """Market quantity queued ahead of our order o in the last snapshot (large if it is not listed)."""
        views = self.last_views[o.k]
        if views is None:
            return 1 << 30
        px = o.price
        oid = o.order_id
        a = 0
        sg = o.sign
        for v in views:
            if (v.price - px) * sg > 0:
                continue
            if v.price != px:
                break
            if v.order_id == oid:
                return a
            if v.owner == 'market':
                a += v.quantity
        return 1 << 30

    def _take(self, k: int, sign: int, side: Side, px: int, q: int, cred: int) -> str | None:
        """The taker's order: an IOC, or with tr_rest a LIMIT whose residual rests as a rung at the swept price."""
        if self.tr_rest and px not in self.rungs[k]:
            oid = self._send(k, sign, side, px, q, False, 4, cred)
            if oid is not None:
                self.rungs[k][px] = oid
            return oid
        return self._send(k, sign, side, px, q, True, k, cred)

    def _cancel_rung(self, k: int, px: int) -> None:
        """Cancel one resting take residual (it stays in OUT until CANCELED arrives)."""
        rungs = self.rungs[k]
        order = self.orders[rungs[px]]
        order.rung = False
        del rungs[px]
        self.rung_qty[k] -= order.remaining
        if not order.cancel_sent:
            order.cancel_sent = True
            self.cancel_order(order.order_id)
            self.n_cancels += 1

    def _cxl_only(self, k: int) -> int:
        """Resting quantity on side k whose cancel is already in flight."""
        c = 0
        only_up = self.zd_quote == 2
        for o in self.orders.values():
            if o.k == k and o.cancel_sent and not o.ioc and (o.zq or not only_up):
                c += o.remaining
        return c

    def _guard(self) -> None:
        """|I| is over the cap after a race fill: IOC the excess (minus reducing IOCs in flight) back at once."""
        inv = self.inv
        if inv > self.max_pos:
            k, sign, side = 1, -1, _SELL
            px = self.last_bb - self.zd_guard_slip
            ex = inv - self.max_pos
        elif inv < -self.max_pos:
            k, sign, side = 0, 1, _BUY
            px = self.last_ba + self.zd_guard_slip
            ex = -inv - self.max_pos
        else:
            return
        if self.zd_guard_pull:
            self._pull(1 - k)
            self._pull(3 - k)
        for o in self.orders.values():
            if o.k == k and o.ioc:
                ex -= o.remaining
        if ex > 0 and px > 0 and self._send(k, sign, side, px, ex, True, k) is not None:
            self.n_guard += 1

    def _slow(self, now: int, bb: int, ba: int) -> float:
        """Slow-direction ridge (ticks): 1 s / 5 s robust-mid move from slow drifts, hidden-fair signals, flow, spread and hole."""
        if ba - bb <= 3:
            self.slw_rm2 = bb + ba
        rm2 = self.slw_rm2
        if rm2 <= 0:
            return 0.0
        ts = self.slw_t
        if now - self.slw_last >= 50000:
            ts.append(now)
            self.slw_m.append(rm2)
            self.slw_c.append(self.slw_cf)
            self.slw_last = now
            head = self.slw_head
            if ts[head] < now - 61000000:
                head = bisect_left(ts, now - 61000000, head)
                self.slw_head = head
                if head > 4000:
                    del ts[:head]
                    del self.slw_m[:head]
                    del self.slw_c[:head]
                    self.slw_head = 0
        if now - self.slw_p_t < self.slw_every:
            return self.slw_pred
        self.slw_p_t = now
        head = self.slw_head
        ms = self.slw_m
        cs = self.slw_c
        x = []
        for w in (1000000, 5000000, 15000000, 30000000, 60000000):
            j = bisect_right(ts, now - w, head) - 1
            x.append((rm2 - ms[j]) * 0.5 if j >= head else 0.0)
        x.extend(self.pf_sig)
        for w in (1000000, 3000000, 10000000):
            j = bisect_right(ts, now - w, head) - 1
            x.append(self.slw_cf - cs[j] if j >= head else self.slw_cf - (cs[head] if cs else 0.0))
        x.append(float(ba - bb if ba - bb < 10 else 10))
        x.append((bb + ba - rm2) * 0.5)
        x.append(abs(x[1]))
        x.append(abs(x[3]))
        xa = np.array(x)
        p = 0.0
        if self.slw_h in (1, 6):
            mn, sc, w, c = SLW_STD1
            p += float(np.clip((xa - mn) / sc, -8.0, 8.0) @ w) + c
        if self.slw_h in (5, 6):
            mn, sc, w, c = SLW_STD5
            p += float(np.clip((xa - mn) / sc, -8.0, 8.0) @ w) + c
        self.slw_pred = p
        return p

    def _drift(self, now: int, bb: int, ba: int) -> float:
        """Mid change (ticks) over the gate window, from samples taken while the spread is normal."""
        pts = self.gate_pts
        horizon = now - self.gate_window
        if ba - bb <= self.gate_max_spread:
            self.gate_mid2 = bb + ba
            if now - self.gate_last_ts >= self.gate_window // 200:
                pts.append((now, bb + ba))
                self.gate_last_ts = now
        while len(pts) > 1 and pts[1][0] <= horizon:
            pts.popleft()
        if not pts or pts[0][0] > horizon + self.gate_window // 10:
            return 0.0  # not enough history yet
        return (self.gate_mid2 - pts[0][1]) / 2.0

    def _clear_side(self, k: int, sign: int) -> None:
        """Cancel the side's rungs and parked stubs (the gate says the price runs through them)."""
        rungs = self.rungs[k]
        orders = self.orders
        for px in list(rungs):
            order = orders[rungs[px]]
            order.rung = False
            del rungs[px]
            self.rung_qty[k] -= order.remaining
            if not order.cancel_sent:
                order.cancel_sent = True
                self.cancel_order(order.order_id)
                self.n_cancels += 1
        for order_id in list(self.parked[k]):
            self._unpark(order_id)

    def _ladder(self, k: int, sign: int, side: Side, touch: int, other_quote: int, pulled: bool) -> None:
        """Cancel rungs outside touch..touch-depth, then fill missing rungs from the free capacity."""
        rungs = self.rungs[k]
        depth = self.ladder_depth
        if rungs:
            orders = self.orders
            for px in list(rungs):
                d = (touch - px) * sign
                if d < 0 or d > depth:
                    order = orders[rungs[px]]
                    order.rung = False
                    del rungs[px]
                    self.rung_qty[k] -= order.remaining
                    if not order.cancel_sent:
                        order.cancel_sent = True
                        self.cancel_order(order.order_id)
                        self.n_cancels += 1
        if pulled:
            return
        for i in range(1, depth + 1):
            px = touch - sign * i
            if px in rungs or px <= 0 or (other_quote - px) * sign <= 0:
                continue
            if self.active[k] and self.quote_px[k] == px:
                continue
            if self.parked[k] and any(self.orders[o].price == px for o in self.parked[k]):
                continue
            free = self.max_pos - sign * self.inv - self.out[k]
            if free <= 0:
                return
            order_id = self._send(k, sign, side, px, min(self.ladder_size, free), False, 4)
            if order_id is not None:
                rungs[px] = order_id

    def _pull(self, k: int) -> None:  # k = slot
        """Cancel the side's active quote (retreats are never throttled)."""
        act = self.active[k]
        if not act:
            return
        orders = self.orders
        for order_id in act:
            order = orders[order_id]
            order.active = False
            order.cancel_sent = True
            self.cancel_order(order_id)
        self.n_cancels += len(act)
        act.clear()
        self.act_qty[k] = 0

    def _quote(self, j: int, sign: int, side: Side, px: int, now: int, size: int) -> None:
        """Keep slot j's active quote at `px` with up to `size` lots, within the invariant (side k = j & 1)."""
        k = j & 1
        act = self.active[j]
        if act and self.quote_px[j] != px:
            behind = (px - self.quote_px[j]) * sign  # > 0: our quote is less aggressive than desired
            if behind > 0:
                if behind <= self.requote_tolerance or now - self.last_action_us[j] < self.min_requote_us:
                    return
            orders = self.orders
            park = self.park_size > 0 and behind > 0 and j < 2
            for order_id in act:
                order = orders[order_id]
                order.active = False
                if park:
                    if order.remaining > self.park_size:
                        self.modify_order(order_id, self.park_size)
                    order.parked = True
                    self.parked[k].append(order_id)
                    self.parked_qty[k] += order.remaining
                else:
                    order.cancel_sent = True
                    if behind > 0:
                        order.zq = True
                    self.cancel_order(order_id)
                    self.n_cancels += 1
            act.clear()
            self.act_qty[j] = 0
            self.last_action_us[j] = now
            if park:
                while len(self.parked[k]) > self.park_max:
                    self._unpark(self.parked[k][0])

        have = self.act_qty[j]
        want = size - have
        if want <= 0 or px <= 0:
            return
        if have > 0 and (want < self.topup_min or now - self.last_action_us[j] < self.min_requote_us):
            return
        cred = self._cxl_only(k) if self.zd_quote else 0
        free = self.max_pos - sign * self.inv - self.out[k] + cred
        if want > free:
            if self.out[k] - cred > self.act_qty[k] + self.act_qty[k + 2] + self.parked_qty[k] + self.rung_qty[k]:
                return  # in-flight cancels/IOCs hold the room; wait for them rather than fragment the quote
            want = free
            if want <= 0:
                return
        if self._send(k, sign, side, px, want, False, j, cred) is not None:
            self.quote_px[j] = px
            self.last_action_us[j] = now

    def _unwind(self, bb: int, ba: int) -> None:
        """Send one IOC at the touch towards zero inventory."""
        inv = self.inv
        if inv > 0:
            k, sign, side, px = 1, -1, _SELL, bb
        else:
            k, sign, side, px = 0, 1, _BUY, ba
        qty = min(self.unwind_size, abs(inv), self.max_pos - sign * inv - self.out[k])
        if qty > 0:
            self.unwind_id = self._send(k, sign, side, px, qty, True, k)
            if self.unwind_id is not None:
                self.n_unwinds += 1

    def _send(self, k: int, sign: int, side: Side, px: int, qty: int, ioc: bool, j: int, credit: int = 0) -> str | None:
        """The only place orders are created: refuse anything that could break the invariant."""
        if qty <= 0 or px <= 0 or sign * self.inv + self.out[k] - credit + qty > self.max_pos:
            self.n_blocked += 1
            return None
        order_id = self.send_order(
            OrderRequest(side=side, price=px, quantity=qty, order_type=_IOC if ioc else _LIMIT)
        )
        self.orders[order_id] = _Order(order_id, k, sign, px, qty, ioc, j)
        self.out[k] += qty
        if j == 4:
            o = self.orders[order_id]
            o.active = False
            o.rung = True
            self.rung_qty[k] += qty
        elif not ioc:
            self.active[j].append(order_id)
            self.act_qty[j] += qty
        self.n_orders += 1
        return order_id

    # ------------------------------------------------------------------ private feed

    def on_private_order_update(self, event: PrivateOrderEvent) -> None:
        """Book fills into inventory/cash and retire dead orders from the outstanding totals."""
        status = event.status
        order = self.orders.get(event.order_id)
        if order is None:
            if status is _REJECTED:
                self.n_cancel_rejects += 1  # cancel of an order that had already filled
            return

        if status is _FILLED or status is _PARTIALLY_FILLED:
            qty = event.filled_quantity
            sign = order.sign
            self.inv += sign * qty
            ns = 1 if self.inv > 0 else (-1 if self.inv < 0 else 0)
            if ns != 0:
                if self.hy_side != 0 and ns != self.hy_side:
                    self.hy_t = self.of_now
                    self.hy_dir = ns
                    self.hy_ioc = order.ioc
                self.hy_side = ns
            self.cash -= sign * qty * event.fill_price
            self.n_fills += 1
            self.fill_volume += qty
            if self.of_us > 0 and not order.ioc:
                self.of_t[order.k] = self.of_now
            self._shrink(order, qty)
            if order.remaining <= 0:
                self._forget(order)
            inv = self.inv
            if inv + self.out[0] > self.max_pos or self.out[1] - inv > self.max_pos:
                self.invariant_breaks += 1
            if abs(inv) > self.max_abs_inv:
                self.max_abs_inv = abs(inv)
            if (self.zd_take or self.zd_quote) and (inv > self.max_pos or inv < -self.max_pos):
                self._guard()
        elif status is _ACCEPTED:
            order.accepted = True
        elif status is _CANCELED:
            self._shrink(order, order.remaining)
            self._forget(order)
        elif status is _MODIFIED:
            drop = order.remaining - event.remaining_quantity
            if drop > 0:
                self._shrink(order, drop)
        elif status is _REJECTED:
            if not order.accepted:
                self.n_rejects += 1  # placement rejected: it never rested
            elif event.remaining_quantity > 0:
                return  # a rejected modify: the order is still resting unchanged
            else:
                self.n_cancel_rejects += 1  # exchange says it is no longer resting
            self._shrink(order, order.remaining)
            self._forget(order)

    def _shrink(self, order: _Order, qty: int) -> None:
        """Lower an order's remaining quantity and the side totals that include it."""
        order.remaining -= qty
        self.out[order.k] -= qty
        if order.active:
            self.act_qty[order.slot] -= qty
        if order.parked:
            self.parked_qty[order.k] -= qty
        if order.rung:
            self.rung_qty[order.k] -= qty

    def _unpark(self, order_id: str) -> None:
        """Cancel a parked stub (it stays counted in OUT until CANCELED arrives)."""
        order = self.orders[order_id]
        order.parked = False
        self.parked[order.k].remove(order_id)
        self.parked_qty[order.k] -= order.remaining
        if not order.cancel_sent:
            order.cancel_sent = True
            self.cancel_order(order_id)
            self.n_cancels += 1

    def _forget(self, order: _Order) -> None:
        """Drop a dead order from the book-keeping."""
        self.orders.pop(order.order_id, None)
        if order.rung:
            order.rung = False
            del self.rungs[order.k][order.price]
            self.rung_qty[order.k] -= order.remaining
        if order.parked:
            order.parked = False
            self.parked[order.k].remove(order.order_id)
            self.parked_qty[order.k] -= order.remaining
        if order.active:
            order.active = False
            self.active[order.slot].remove(order.order_id)
            self.act_qty[order.slot] -= order.remaining
        if order.order_id == self.unwind_id:
            self.unwind_id = None

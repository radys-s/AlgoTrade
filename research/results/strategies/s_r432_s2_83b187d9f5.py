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
SEQ_WI = [[-0.815232, 0.03527, 0.418285, 0.174035, 0.347369, 0.5108, -1.021742, -0.077661, -0.691336, -0.76361, -1.248247, -0.345938, -1.102908, -0.181034, 0.275023, 0.448603, -0.023854, -0.46261, -0.174457, -0.239184, -0.026887, 0.465952, -0.018414, 0.034754, -0.469264, -0.192397, -0.503608, 0.121935, -0.124612, -0.256788, 0.200346, -0.271518, 0.134913, 0.271393, -0.209056, 0.338977, 0.145915, 0.017864, -0.019344, -0.350711, 0.030387, 0.411969, 0.218633, 0.029832, 0.527516, 0.005703, 0.06068, 0.055091], [-0.037835, 0.049721, -0.175833, 0.307597, 0.0937, 0.216225, 0.057453, 0.682076, -0.44434, -0.058787, -0.433671, 0.360653, -0.408365, 0.021231, 0.695222, -0.116828, -0.239914, 0.144357, 0.425225, -0.212017, -0.136739, -0.952318, 0.134001, 0.21812, -0.301848, -0.203294, 0.0176, -0.230544, -0.017805, 0.263703, 0.352632, -0.726321, 0.23046, -0.369775, 0.263446, 0.111324, -0.036327, -0.424974, -0.224832, -0.083807, -0.08566, 0.175232, 0.206676, -0.03819, -0.016825, 0.23884, 0.192005, 0.240295], [-0.156859, 0.325799, 0.838008, 0.118901, -0.008578, -0.511391, -0.227558, 0.404113, 0.147227, 0.347052, -0.072047, -0.105713, 0.755957, 0.119205, 1.046864, 0.054909, -0.198116, 0.047979, -0.313597, 0.157789, 0.938147, 0.133116, 0.295669, -0.312681, 0.104111, -0.284656, -0.108611, 0.350318, 0.125018, -0.089349, -0.327289, 0.267533, -0.228772, 0.897636, -0.632491, 0.094242, -0.276297, 0.31831, 0.414038, -0.098057, 0.071753, 0.075877, 0.568843, 0.15578, -0.167594, -0.294021, -0.031355, 0.054896], [-0.132053, 0.080981, 0.005327, 0.549249, -0.006174, -0.222149, -0.001792, 0.60677, 0.108745, 0.270351, -0.70096, -0.377445, -0.273801, 0.325139, 1.200814, 0.012463, -0.128663, -0.302794, 0.040709, -0.370063, 0.220048, 0.040894, -0.017946, 0.224232, 0.460176, -0.415918, -0.346453, 0.466233, -0.401342, 0.205899, -0.016414, -0.21496, -0.203261, 0.197437, 0.059463, -0.026281, 0.228777, -0.23516, 0.085853, 0.319466, -0.11477, -0.391418, 0.256922, 0.219425, 0.098301, -0.098119, 0.221533, 0.076251], [-1.190959, -0.03652, -0.640405, -0.126878, -0.44161, -0.194308, 0.378721, 0.805893, -0.496159, -0.157366, -0.346331, 0.542551, -0.0798, -0.867853, 0.163749, -0.586614, -0.361964, 0.004528, -0.195679, 0.263039, -0.186046, 0.025682, -0.182846, 0.149416, -0.098835, -0.287865, 0.183152, 0.095468, -0.012619, -0.066113, -1.058129, -1.296828, 1.135932, 0.009339, -0.514204, 0.211082, 0.074315, 0.072837, -0.571498, -0.423975, -0.445147, 0.679716, 0.297846, -0.303722, 0.441532, -0.531016, -0.055654, 0.719303], [-0.40544, -1.084362, 0.35313, -0.148163, -0.623409, -0.005808, 1.057653, -2.47454, -0.191854, -0.453975, -0.1564, -0.073368, 0.572918, -0.934053, 0.663722, 0.841493, 0.132208, -0.639529, 0.168537, -0.18844, 0.51092, 0.375405, -1.325783, -0.139273, -0.147293, -0.052587, 0.180445, -0.325571, 0.037798, -0.234247, -0.954653, 0.294337, -0.099297, 1.203629, -0.088981, 0.322467, 0.103493, -0.26808, -1.67442, 1.814513, 0.172402, -0.112492, 0.19527, -0.435237, 0.032727, 0.086744, 0.228267, -0.150107], [-0.169591, -0.037328, 0.560431, 0.807954, 0.001141, 0.661561, -0.534884, -0.068447, 0.022771, 0.218254, 0.438129, 0.327419, 0.258021, -0.312774, 0.039819, 0.041511, -0.522696, 0.501167, -0.254498, 0.234428, -0.127469, -0.216106, 0.38241, 0.456993, 0.342798, -0.070657, -0.151044, -0.341469, -0.299165, -0.013284, 0.009885, 0.678224, 0.394828, 0.045031, -0.96405, 0.202925, -0.236263, 0.143228, 0.244811, -0.056734, -0.507434, -0.03379, 0.579629, -0.360355, -0.291698, 0.098077, 0.069, -0.311195], [-0.144786, -0.572369, -0.0129, 0.804469, -0.175155, 0.109235, -0.171246, -0.311581, -0.315699, 0.127954, -0.319416, 0.624854, 0.222937, 0.066195, -0.141192, 0.113013, -0.142224, -0.019983, 0.149232, 0.081953, 0.066245, 0.183629, 0.116401, 0.190666, 0.272908, 0.043833, -0.331352, 0.089069, -0.265963, -0.082844, -0.020322, 0.252771, 0.004315, 0.14769, -0.650722, -0.038918, -0.157604, -0.223103, 0.211274, 0.036418, -0.151885, 0.267714, 0.263106, -0.098881, 0.035685, 0.073701, -0.20683, 0.152351], [0.19999, -0.39032, 0.173474, 0.388039, -0.213263, 0.342266, 0.063838, -0.258732, -0.428496, -0.208611, 0.377577, 0.405727, 0.283571, 0.384591, -0.249847, -0.086059, 0.020252, -0.065562, -0.209022, 0.276475, 0.231057, -0.209701, 0.364874, 0.114052, -0.00919, 0.19571, -0.465412, -0.25797, 0.138038, 0.149875, 0.155205, 0.438736, 0.118383, -0.250084, -0.08523, -0.107157, 0.074273, 0.245826, 0.083092, -0.009723, 0.182545, 0.529056, -0.259761, 0.056643, 0.114919, 0.578284, -0.034105, -0.16414], [-0.242016, 0.408168, -0.392842, -0.301244, -0.217718, 0.072666, -0.496889, 0.076702, -0.767324, 0.950774, -0.21185, -0.081945, -0.376342, 0.325194, -0.250839, 0.303272, 0.270629, 0.05691, -0.126829, -0.303923, -0.558157, 0.67295, -0.395911, -0.230757, 0.110853, 0.276198, -0.327719, 0.630118, 0.381117, 0.176521, 0.41136, -0.174824, -0.196555, -0.194223, 0.343646, 0.200053, -0.145788, -0.185741, -0.003601, 0.099976, -0.503308, -0.28622, 0.040865, -0.022437, 0.210922, 0.661777, -0.242488, -0.200644], [-0.2453, 0.311498, -0.219724, -0.195513, 0.317855, -0.07005, -0.119136, -0.373236, -0.243381, 0.233578, -0.171551, -0.130248, -0.236009, -0.449714, 0.864436, -0.001323, 0.100545, -0.182399, 0.081963, -0.01554, 0.169175, 0.168631, -0.072847, -0.360136, 0.23687, 0.337551, -0.327321, -0.3545, -0.143053, -0.080571, -0.076641, -0.068086, 0.01982, -0.087829, -0.088228, -0.015932, 0.191017, 0.147266, -0.013497, 0.248449, 0.010292, -0.118201, -0.033271, 0.001186, -0.15752, 0.11104, -0.167582, -0.087732], [-0.269444, -0.114998, -0.471638, -0.106178, 0.097631, -0.210744, -0.428355, 0.023851, -0.44843, -0.054654, 0.603543, -0.347836, -0.09817, -0.260396, -0.110973, -0.018465, 0.26156, 0.088731, -0.268491, 0.120177, -0.038134, 0.093751, -0.211437, -0.021134, -0.08145, 0.135794, 0.071238, -0.384417, 0.005418, -0.17204, 0.076715, -0.157935, 0.040891, -0.092373, -0.193767, 0.177099, 0.086605, -0.187651, 0.235083, -0.075878, 0.132443, 0.076705, 0.017892, -0.264657, 0.053233, 0.029394, 0.106666, 0.169993], [-0.309168, 0.195427, 0.172317, -0.037786, -0.020704, -0.258499, -0.013436, 0.306139, 0.22904, -0.732308, -0.749446, 0.117232, 0.370188, -0.325417, 0.528838, -0.117318, 0.131012, 0.219048, 0.554691, -0.249083, 0.033265, 0.275061, 0.19152, 0.206838, 0.016075, -0.264339, -0.228239, -0.239384, -0.142495, 0.109511, 0.134469, -0.235525, -0.00276, -0.052722, 0.024657, -0.115442, -0.048641, -0.116601, 0.011586, 0.180091, 0.114343, 0.083592, -0.075853, -0.032953, 0.100629, -0.084654, -0.470068, 0.067922]]
SEQ_BI = [0.176204, 0.21614, 0.069252, 0.409657, 0.526192, 0.204049, -0.048323, -0.029736, -0.336804, 0.026651, -0.196035, 0.355021, 0.296329, 0.424806, 0.411962, -0.004014, 0.532877, 0.679021, 0.360645, 0.633089, 0.861729, 0.571214, 0.940255, 0.868521, 0.725988, 0.896717, 0.318541, 0.376379, 0.679649, 0.848132, 0.264306, 0.855531, 0.062797, 0.198311, 0.212698, 0.061973, 0.056594, -0.303775, 0.134748, -0.386102, -0.221955, -0.083762, -0.428776, 0.097308, -0.389581, 0.29676, 0.400148, 0.137915]
SEQ_WH = [[-0.306515, -0.182737, -0.107366, 0.327535, 0.976507, -0.256434, 0.406367, -0.200458, -0.564938, -1.148182, -0.26565, -0.088633, 0.060427, -0.578517, -0.110397, 0.128586, 0.271276, -0.439362, 0.604749, 0.164114, 0.712148, -0.551463, 0.296248, -0.348536, -0.43992, -0.814002, 0.302905, 0.604968, -0.314647, -0.140465, 0.282131, -0.17205, 0.124935, -0.00696, 0.45748, -0.108294, 0.310544, 0.218707, 0.091826, -0.397328, -0.473168, 0.225572, 0.195573, -0.119646, -0.451961, -0.125681, -0.15426, 0.281663], [-0.567958, -0.347462, 0.586855, -0.642934, -0.092386, 0.466636, -0.202437, 0.242736, 0.39164, -0.375401, -0.313457, 0.277168, 0.311641, -0.403996, 0.935864, -0.04123, -0.209183, 0.007396, -0.424529, -0.152642, -1.163317, -0.116894, 0.032324, -0.101205, 0.106244, -0.559757, 0.267957, 0.476721, 0.068227, -0.649734, 0.049734, -0.35414, -0.142888, 0.503716, 0.146048, -0.229652, 0.547452, -0.209962, 0.190451, 0.170023, 0.461433, 0.516222, 0.083832, -0.725069, 0.183464, -0.635572, 0.092211, 0.352398], [-1.037981, -0.592433, 0.253006, -0.232578, 0.450604, -0.012465, 0.039051, -0.718521, -0.394676, 0.466699, -0.208012, -0.071888, -0.077683, 0.164366, -0.525553, -0.428222, 0.146591, 0.450342, -0.793931, 0.801603, 0.536605, -0.265514, 0.323235, 1.169713, 0.158997, -0.455079, -0.105799, 0.248422, 0.444279, 0.204044, -0.885294, 0.041007, 0.292481, -0.242619, -0.054334, 0.796565, -0.04638, -0.08579, -0.858534, 0.11201, -0.300277, -0.234418, -0.246447, 0.351814, -0.343, 0.326211, 0.31985, -0.039489], [-0.205215, -0.086462, -0.150799, 0.361936, -0.357575, -0.21502, 0.09468, 0.182661, -0.613008, 0.328698, 0.027477, 0.037375, -0.496908, -0.068491, -0.693469, 0.189463, 0.475108, 0.252348, 0.242204, -0.134321, -0.26425, -0.043846, -0.005136, -0.066932, 0.112144, 0.644017, 0.401334, 0.116419, 0.255506, 0.643119, 0.441834, 0.166408, -0.209797, -0.280176, 0.23147, 0.223687, -0.179796, -0.180532, -0.1813, -0.55661, -0.01338, 0.178997, 0.109422, 0.080408, -0.154351, 0.086454, 0.500082, -0.041538], [-0.383643, -0.332369, 0.609439, -0.427337, 0.396453, -0.231074, -0.440347, -0.004505, -0.068889, -0.04352, -0.057672, -0.144044, 0.403191, -1.000365, -0.028271, 0.161058, -0.135369, -0.304407, -0.746693, 0.435308, -0.102056, -0.024138, -0.382667, -0.067272, -0.321173, -0.322772, -0.366719, -0.300795, 0.005569, -0.085535, -0.254006, 0.109653, -0.31173, 0.788069, 0.194235, 0.086844, 0.280732, -0.74032, -0.218541, -0.177099, -0.240156, 0.442635, -0.059546, -0.323656, -0.150646, -0.249719, 0.752918, 0.677637], [0.315754, -0.253731, 0.240063, -0.012947, 0.089262, -0.316342, 0.507026, 0.029833, 0.20767, -0.227064, 0.053004, 0.005793, 0.404598, -0.243416, 0.423705, -0.253899, 0.238333, -0.752442, -0.264592, -1.084626, -0.528156, -0.167209, -0.88362, -0.423374, -1.069476, -0.350516, -0.089266, -0.275167, -0.236143, 0.131281, -0.113736, -0.61657, 0.374753, 0.206217, 0.215108, -1.177904, -0.054201, 0.116454, 0.632468, 0.421152, -0.189473, -0.213093, 0.131189, -0.071568, 0.062582, -0.573838, -0.246948, 0.261905], [0.121536, 0.151897, -0.20509, -0.130751, -0.318741, -0.052583, -0.170657, -0.160874, 0.026903, 0.360716, -0.00774, 0.552431, 0.252197, 0.208334, 0.105982, 0.043506, 0.049817, -0.632264, -1.297649, 0.183835, 0.091538, -0.128804, 0.100863, -1.160358, 0.229428, 0.105327, -0.57205, -0.158661, -0.596985, 0.239411, -0.053522, -0.378057, 0.0928, -0.425698, -0.19794, -0.885894, 0.445421, 0.518064, 0.703801, -0.067181, -0.141727, -0.108843, -0.322323, 0.433924, 0.316598, -0.271847, -0.360528, 0.204855], [0.038164, -0.201457, 0.325666, -1.097794, -0.138283, 0.066526, -0.587286, 0.043615, 0.298496, -0.441097, 0.557384, -0.033809, 0.52016, 0.035409, 0.208704, -0.086148, -0.963565, -0.461704, -0.583957, -0.330311, -0.794984, -0.375789, -0.285809, -0.015854, 0.020716, -0.00497, -0.229487, 0.195633, -0.415647, -0.575775, 0.235056, -0.214409, -0.2277, 0.546729, 0.268682, 0.155773, 0.417687, -0.189083, 0.011011, 0.568081, 0.226146, -0.19055, -0.104703, -0.252478, 0.215123, -0.314675, -0.372148, 0.086554], [0.323387, -0.344655, 0.559441, -0.063172, 0.551153, -0.070174, -0.170137, 0.225931, 0.74201, -0.052154, 0.783225, 0.19528, 0.407513, -0.067796, 0.859338, -0.190236, -0.284786, 0.071361, -0.100019, -0.419115, 0.083603, 0.128347, 0.491036, 0.491014, 0.237298, -0.582312, 0.338942, -0.642045, 0.158406, -0.43393, -0.501726, 0.507846, -0.648062, 0.276168, -0.055386, 0.160885, 0.242536, 0.03396, -0.181088, 0.897347, 0.912674, 0.357753, -0.492014, -0.080755, 0.20466, 0.318229, 0.379258, -0.120534], [-0.120112, -0.062117, 0.201433, 0.053815, 0.353969, 0.004832, -0.507921, 0.012916, 0.686733, -0.261791, -0.199936, -0.125668, 0.062456, -0.432946, 0.870484, 0.379014, 0.189144, -0.052188, 0.372597, -0.327659, -0.874003, -0.734477, 0.009231, -0.327136, 0.222799, 0.192996, -0.115195, -0.637374, 0.562082, 0.091209, 1.02512, -0.059318, 0.019446, 0.28862, -0.165874, 0.067877, 0.026324, -0.097304, -0.096633, 0.428507, 0.325912, 0.394406, 0.394494, -0.010028, -0.402075, -0.516225, 1.201673, 0.442489], [-0.079466, 0.123008, -0.306216, 0.144342, -0.490995, -0.241104, -0.013693, 0.010192, -0.552451, -0.286987, -0.227038, -0.060871, 0.280073, -0.209606, -0.0001, 0.05945, -0.531059, -0.63641, 0.158242, -1.108597, 0.025114, -0.637277, -0.708027, -0.621949, -0.675025, -0.813485, -0.053844, -0.494729, -1.313167, -0.67171, 0.033133, 0.226041, 0.192799, -0.122475, 0.043188, -0.13138, -0.229821, 0.526103, 0.223985, 0.128069, -0.212584, -0.245255, 0.529963, -0.334324, 0.01926, -0.063369, -0.448781, -0.022434], [-0.438198, 0.339471, -0.00138, 0.568115, -1.40892, -0.305102, 0.013609, -0.291789, 0.991215, -0.388399, -0.605866, -0.460368, -0.075782, 0.083243, 0.229231, -0.26499, 0.25237, -0.210402, -0.2965, 0.060657, -0.309756, 0.383785, -0.196809, 0.06537, 0.619425, -0.496811, -0.635737, -1.112401, 0.456295, -0.51471, -0.036956, -0.547177, 0.246158, -0.096003, 0.208952, 0.381026, 0.118454, -0.049231, 0.04686, 0.224706, -0.252242, -0.1849, -0.656328, 0.528093, -0.164605, -0.097448, 0.733282, -0.286796], [0.071616, -0.342772, 0.544796, -0.176256, -0.277241, -0.503419, -0.282408, -0.260428, 0.237213, 0.372027, 0.208845, -0.10156, -0.079476, 0.174883, -0.297136, 0.584119, -0.82454, -0.430993, -0.372953, -0.476873, -1.06259, -0.266429, -0.460169, -0.406393, -0.564771, -0.433378, -0.788078, -0.177941, -0.147697, -0.603249, 0.145773, -0.566513, -0.126375, -0.040382, 0.008704, 0.052014, -0.293049, -0.09485, -0.029197, 0.221147, 0.013381, 0.402115, 0.390462, -0.441363, 0.997021, 0.049759, -0.671709, -0.015149], [-0.243586, 0.312268, -0.347436, 0.567613, 0.380499, 0.249121, 0.074011, -0.083512, -0.826539, 0.253444, 0.280381, -0.433227, -0.29148, 0.740059, -0.705644, 0.117529, 0.444581, 0.299334, 0.503303, 0.265754, 0.113025, 0.252308, 0.283692, 0.521857, -0.13221, 0.493895, -0.215331, 0.182867, 0.040767, -0.138286, 0.595568, 0.669851, 0.012598, -0.48451, -0.090102, 0.480669, -0.093578, -0.481619, -0.378545, -0.426969, -0.249352, 0.042383, -0.163207, -0.122791, -0.012587, 0.867214, -0.188928, -0.397379], [-0.160629, -0.109842, -0.239024, 0.683394, -0.008487, 0.393851, -0.184186, 0.079797, -0.26105, -0.163893, -0.157743, -0.329432, -0.116554, 0.024787, 0.011979, -0.118997, 0.26925, 0.078313, -1.849202, 0.989835, 0.518358, 0.161106, 0.188413, -0.13345, -0.008548, 0.515915, 0.613421, 0.741547, 0.497828, 0.567115, 0.958439, 0.737742, 0.323566, -0.35171, 0.155149, -0.18014, 0.156009, -0.297713, 0.331903, -0.257464, -0.19786, 0.193905, -0.027691, 0.30644, -0.683645, -0.100391, 0.60805, 0.039933], [-0.899861, -0.313642, 0.058261, -0.373503, 0.780418, -0.439774, 0.300061, -0.076838, -0.076088, -0.831765, -0.986136, 0.373338, 0.331802, -1.188089, -0.041341, -0.172216, 0.817015, 0.71077, 0.045238, 0.503747, 0.262544, -0.59695, 0.575264, -0.266113, -0.519236, 0.014585, 0.466227, 0.736279, -0.689998, -0.104807, -0.618988, -0.382857, 0.23946, 0.498885, 0.623129, 0.335284, 0.75602, 0.221389, -0.317536, -0.343073, -0.156449, -0.085342, 0.219524, -0.320044, -0.673564, -0.729914, 0.165325, 0.448234]]
SEQ_BH = [-0.076156, 0.459467, -0.061438, 0.209904, 0.312671, 0.482768, -0.028811, 0.076911, -0.114044, 0.045215, 0.153465, 0.356156, 0.368636, 0.303149, 0.562042, -0.020273, 0.699473, 0.599314, 0.594748, 0.876405, 0.949735, 0.45787, 0.495247, 0.623159, 0.57181, 0.903197, 0.160649, 0.539193, 0.699121, 0.474648, 0.203419, 0.736195, -0.193098, 0.033321, -0.149318, 0.201254, 0.240989, -0.481326, 0.203172, -0.350018, 0.258287, 0.0138, -0.239847, -0.090741, -0.054813, 0.272916, 0.517464, -0.075563]
SEQ_HEAD = [
    ([[0.084324, -0.089966, -0.256652, -0.222612, -0.251671, 0.036632, -0.115453, -0.043942, 0.210356, 0.266769, -0.045646, -0.175219, -0.16535, 0.104666, -0.080083, 0.179042, -0.020482, 0.271871, 0.204557, -0.074599, 0.175593, 0.091433, -0.185694, 0.258792, -0.170497, -0.024567, -0.037553, 0.695853, 0.128212, -0.02691, -0.310347, 0.036435, 0.136301, 0.093774, 0.036194, -0.047126, -0.170689, -0.016995, -0.005265, 0.239834, -0.15604, 0.007945, 0.120281, -0.155618, 0.384779, -0.021622, -0.137162, 0.091283, 0.152021, 0.064175, 0.198911, -0.404542, 0.080454, 0.099422, 0.17339, -0.093457, 0.08898, 0.111346, 0.053454, 0.074745, -0.009725, 0.039726, 0.159521, 0.026503], [-0.193441, 0.081844, 0.001373, 0.105758, -0.289732, 0.018611, -0.263921, 0.034135, -0.035126, -0.133137, 0.166077, 0.176625, -0.09059, 0.149623, -0.083112, 0.162594, 0.235494, 0.109746, -0.144018, 0.291001, -0.071835, 0.049479, -0.119373, 0.182831, 0.000726, 0.069668, 0.097868, 0.032994, 0.341899, -0.010521, -0.326351, -0.014465, -0.217669, -0.107916, -0.075045, -0.114189, -0.071209, -0.182822, -0.01059, 0.33732, -0.025427, -0.107543, 0.129505, -0.002777, -0.091917, -0.041273, 0.006361, 0.123167, -0.007585, 0.005577, -0.086816, 0.002679, -0.023909, -0.028539, 0.283877, -0.006792, -0.09308, -0.032214, -0.105147, 0.002644, -0.227285, -0.182202, -0.075683, 0.0689], [0.068635, -0.029522, 0.032191, 0.04489, -0.082871, 0.011789, -0.176887, 0.003136, 0.124635, -0.004678, 0.178962, 0.114322, -0.025505, 0.181731, -0.064063, -0.050582, 0.28847, 0.018865, -0.042903, 0.150181, -0.221942, 0.213492, 0.115394, -0.041129, -0.106514, 0.105787, -0.15589, 0.073896, 0.248328, -0.007654, -0.152664, -0.251292, -0.09254, 0.02574, -0.076219, 0.06652, -0.023177, 0.030251, -0.024715, 0.232843, -0.072479, -0.005445, 0.176249, 0.040979, -0.094083, -0.005419, 0.103006, 0.138994, -0.096815, 0.048176, 0.028121, 0.109076, 0.162851, -0.150097, 0.09192, 0.059221, -0.267218, -0.263556, -0.091724, 0.176975, -0.143297, -0.230876, 0.074188, -0.14953], [0.233225, 0.192754, 0.391929, 0.114496, 0.218595, -0.10304, 0.058484, 0.123596, -0.129143, -0.002972, 0.04422, 0.223723, 0.103343, 0.267247, -0.051966, 0.104569, 0.001417, 0.051263, -0.274213, 0.133442, 0.071928, 0.0176, -0.026689, -0.137534, 0.015627, 0.014766, 0.032394, -0.030027, -0.202696, -0.002526, 0.333522, -0.077433, -0.102456, -0.256655, -0.207687, 0.191882, 0.064739, 0.068481, 0.118459, -0.222258, -0.26401, -0.150437, 0.109723, 0.009777, -0.185681, -0.25209, 0.135556, -0.154028, -0.179513, -0.065283, -0.197317, -0.039339, -0.007043, -0.028613, -0.166472, 0.047566, -0.111785, -0.299438, 0.207725, 0.381533, 0.067449, -0.172835, -0.210768, -0.313395], [-0.25912, -0.090823, 0.350247, 0.295478, 0.291335, 0.006688, 0.087791, -0.285627, -0.096712, -0.087166, 0.155781, 0.090296, -0.11962, 0.336227, -0.176954, -0.040722, 0.105663, -0.150626, -0.508134, -0.444133, 0.151374, 0.057973, -0.167488, 0.203563, 0.162539, 0.277398, -0.146302, -0.228244, -0.532866, 0.17191, 0.483923, -0.277151, 0.196083, 0.001979, -0.434075, -0.093994, -0.045799, 0.037409, -0.205662, -0.357795, -0.407056, 0.243146, 0.256835, 0.112073, 0.104144, 0.065736, 0.301203, -0.334149, 0.261344, 0.151788, 0.112704, 0.038308, -0.342977, -0.280257, -0.203469, -0.250609, -0.210068, -0.296129, 0.227591, 0.069388, -0.160819, 0.020821, -0.348197, 0.1809], [-0.109829, -0.152981, 0.108768, 0.087683, 0.30342, -0.083861, 0.0437, 0.023312, -0.192589, -0.075967, -0.170634, 0.145186, 0.212992, -0.0342, 0.026092, 0.117983, 0.035111, 0.01835, -0.100445, -0.026674, 0.028824, -0.364504, 0.181085, -0.222753, 0.131299, 0.082069, -0.279244, -0.280104, -0.245268, -0.088302, 0.208305, 0.066997, -0.101309, -0.069671, 0.148055, 0.03966, 0.082227, -0.174011, -0.142121, -0.137152, 0.160097, -0.035801, -0.066481, 0.005134, -0.289541, 0.143864, -0.038128, 0.156376, -0.178058, -0.06306, -0.20474, 0.289277, 0.291396, 0.140868, 0.308619, -0.07403, 0.050725, -0.089195, -0.135729, -0.216972, -0.099778, -0.025225, 0.166566, -0.138622], [-0.303603, 0.138995, 0.039667, 0.079838, -0.371181, 0.140857, -0.159478, 0.408645, -0.233806, 0.250872, -0.178441, 0.1094, 0.281496, 0.095735, 0.183508, 0.021876, 0.326622, -0.042008, -0.183569, -0.078267, -0.085781, 0.020127, -0.09179, 0.088063, -0.298565, 0.13008, -0.091945, 0.177871, 0.420343, -0.301515, 0.32033, -0.045957, -0.137373, 0.146964, -0.554134, 0.000485, 0.136135, -0.0418, -0.3505, 0.243841, 0.056986, 0.055167, -0.088757, -0.127526, 0.011831, -0.134557, 0.243627, 0.152795, -0.160962, 0.089621, -0.120565, 0.130905, 0.104317, -0.145834, 0.143289, 0.311431, -0.344045, 0.070696, 0.033127, 0.046664, -0.018371, 0.323824, -0.242659, -0.113381], [0.106785, 0.032089, -0.150409, -0.085434, -0.018343, 0.087536, 0.113202, -0.056203, 0.133704, -0.048799, -0.2107, -0.140079, 0.028251, 0.064201, 0.010951, 0.082297, 0.047636, 0.064147, 0.114498, 0.018527, -0.268483, 0.033428, 0.005354, -0.046419, 0.103868, -0.048476, 0.040359, -0.052378, -0.06419, -0.055657, 0.007792, -0.123806, 0.06721, 0.073422, 0.074045, -0.000897, 0.025794, -0.02939, -0.023411, -0.056467, 0.0139, 0.173764, -0.105156, -0.009375, 0.211261, -0.013452, 0.035284, 0.165836, 0.054639, 0.079474, -0.298093, 0.106312, -0.149995, 0.123827, -0.058879, -0.010395, -0.094224, -0.121562, -0.399154, -0.034362, 0.133737, -0.228021, -0.294807, 0.000795], [0.159769, 0.124717, -0.067704, 0.392033, 0.016088, 0.505916, 0.07922, -0.120816, 0.01903, 0.237144, 0.376542, -0.063846, -0.070894, 0.172506, -0.479748, 0.278967, 0.102179, 0.116594, 0.119987, 0.052568, -0.227276, 0.14532, 0.172973, 0.280928, 0.120273, 0.100725, 0.085584, -0.036884, -0.279534, 0.19999, 0.232047, -0.04763, -0.3933, -0.113353, 0.167254, -0.237989, 0.073415, 0.060438, 0.229936, 0.000886, -0.324656, 0.18966, 0.112684, -0.101075, 0.179311, -0.366202, -0.144172, -0.205201, -0.417271, 0.243166, 0.040192, 0.066771, -0.031552, -0.011773, 0.115212, -0.402654, -0.168185, -0.307247, -0.304235, 0.207729, -0.190752, 0.101722, 0.277718, 0.29506], [-0.038376, 0.117979, 0.065487, 0.153225, -0.031997, -0.035975, -0.12867, -0.031857, -0.372275, -0.104039, -0.196606, 0.107301, 0.108753, -0.122997, 0.101894, 0.173098, -0.182426, 0.088238, -0.265659, 0.149628, -0.069256, -0.702985, -0.33318, -0.029221, 0.04876, 0.159779, -0.290365, -0.494224, -0.296747, 0.16568, -0.521074, 0.173947, 0.210746, 0.106953, 0.010992, -0.162316, -0.304195, -0.152784, 0.065518, -0.49415, -0.258709, -0.006908, 0.023705, -0.13307, 0.044292, 0.140081, -0.322585, 0.131738, 0.30361, 0.153717, 0.044029, 0.203082, -0.107779, 0.126648, -0.086586, 0.013286, -0.270423, -0.161762, 0.058369, -0.063994, -0.019577, 0.174189, -0.203452, -0.028275], [-0.243441, 0.154003, -0.109362, -0.061972, -0.159874, 0.20631, -0.001841, -0.076033, 0.164575, -0.128805, -0.013214, 0.014431, -0.093303, -0.007305, -0.01194, 0.037288, -0.035142, 0.149637, -0.156137, 0.043883, 0.156548, 0.133203, 0.04193, -0.075374, 0.178423, -0.158586, -0.060226, 0.098981, -0.228864, 0.110431, 0.050827, -0.006947, 0.046098, 0.065795, 0.043821, 0.026729, -0.210983, 0.20747, 0.199262, 0.030974, 0.207199, 0.101512, 0.014153, 0.000565, -0.172443, -0.117423, -0.102816, 0.088949, 0.057842, -0.365574, 0.055698, -0.164503, 0.134275, 0.046049, 0.05383, 0.291265, -0.042655, 0.062675, 0.090935, -0.030091, 0.00189, -0.199774, -0.005775, -0.052194], [-0.137132, -0.047339, 0.070409, 0.253091, 0.166257, 0.07738, -0.671218, -0.099171, 0.08687, -0.063087, 0.489537, 0.0513, 0.281902, 0.21521, -0.247669, 0.465141, 0.113242, 0.300147, 0.115894, 0.635837, -0.103715, 0.020128, 0.046835, 0.120055, -0.186594, 0.075551, 0.302189, -0.285167, 0.306333, -0.015177, -0.41722, -0.281916, -0.470331, -0.226692, 0.082432, 0.033877, -0.276359, 0.209065, 0.062898, 0.642517, -0.246849, -0.064235, 0.334573, -0.353496, -0.356575, 0.273217, -0.159079, -0.005224, -0.317848, 0.279273, 0.104175, -0.059598, -0.195436, -0.247596, -0.122587, -0.152284, -0.210314, -0.447897, 0.007555, 0.00537, 0.103126, -0.221156, 0.102875, 0.20255], [-0.016384, -0.000466, -0.06303, -0.117717, -0.047682, -0.052925, 0.101331, 0.183312, 0.034558, 0.032466, 0.398614, -0.078002, -0.006374, -0.174677, -0.170838, 0.210632, -0.071167, 0.224325, 0.01481, -0.083337, -0.138187, -0.18984, -0.124561, -0.058204, 0.122133, 0.034433, 0.25073, 0.060255, -0.119615, -0.039322, 0.233136, -0.117544, -0.085401, -0.010784, 0.347389, -0.01158, -0.08999, 0.168403, -0.144898, -0.058115, -0.04022, 0.035214, -0.170009, 0.024979, -0.160306, -0.044583, -0.114381, -0.14477, 0.20697, -0.361157, 0.179243, 0.263496, 0.281654, -0.382756, -0.038393, 0.079022, -0.049464, -0.058488, 0.088552, -0.094306, 0.200708, -0.12366, 0.045248, -0.08167], [-0.045902, -0.173766, -0.00564, 0.036379, -0.033083, -0.273879, -0.062846, 0.125433, -0.360069, 0.370521, -0.017757, -0.037917, -0.075986, -0.009439, -0.109821, 0.163507, -0.049469, 0.176503, -0.024129, -0.151478, 0.125087, -0.035033, -0.052552, 0.022708, 0.061538, 0.14281, 0.260049, -0.019357, 0.104822, 0.000565, -0.070011, -0.168988, 0.027006, -0.165127, -0.055683, 0.03755, 0.013091, 0.070942, -0.341682, 0.162353, -0.125167, 0.331165, -0.210273, -0.065044, -0.004621, 0.020295, 0.246048, -0.059638, 0.427786, 0.029174, 0.081112, -0.076273, 0.163303, -0.119491, -0.003783, -0.182195, 0.040848, -0.010889, -0.089548, -0.222448, 0.164503, 0.068377, 0.213141, -0.218068], [0.146705, 0.641196, 0.027584, 0.05193, 0.336577, 0.588603, -0.219441, -0.079574, 0.392092, 0.306003, 0.061389, -0.124136, 0.416085, -0.003796, -0.161811, -0.036832, -0.112515, 0.065326, -0.016406, 0.335376, -0.091489, -0.165016, -0.035109, -0.260409, 0.142371, -0.143287, 0.054471, -0.272375, -0.112283, 0.035067, -0.061073, 0.126099, -0.337989, -0.344974, 0.140237, -0.142945, -0.045183, 0.183597, 0.037621, 0.145242, 0.007169, 0.265459, 0.161021, -0.014591, -0.161332, -0.468871, -0.073429, 0.139286, 0.222841, -0.251137, 0.289307, -0.175466, 0.174552, 0.165694, 0.132948, -0.113664, 0.218252, -0.047622, 0.181856, -0.142125, -0.100315, -0.258772, 0.163533, 0.079628], [-0.034425, -0.235491, 0.044999, -0.036704, -0.247536, -0.089354, -0.184654, 0.202527, -0.064229, 0.336728, -0.274012, 0.147076, -0.453459, -0.342232, -0.252052, 0.049112, 0.189556, -0.151328, -0.425601, 0.217572, 0.334736, -0.076422, 0.401661, 0.040663, -0.287809, 0.182718, -0.143756, 0.152198, 0.272798, -0.244044, 0.108922, -0.079655, 0.56004, 0.290285, -0.04604, 0.05354, -0.159427, 0.301139, -0.193659, 0.004565, 0.200187, 0.116623, -0.157866, 0.166931, -0.233135, 0.080931, 0.191917, -0.06451, 0.094175, -0.248807, 0.152582, -0.224611, -0.144757, -0.03697, -0.182057, 0.215471, -0.200133, 0.319911, 0.212552, -0.168235, -0.041773, 0.129128, 0.025168, -0.015384], [0.055611, -0.341956, -0.144516, 0.248742, -0.15498, -0.372308, 0.031969, -0.213892, 0.06406, 0.216539, -0.090205, 0.044504, -0.398863, 0.242855, -0.071684, 0.271527, -0.238476, 0.064776, 0.015894, -0.018881, -0.037902, -0.264839, -0.037409, 0.214526, -0.120117, 0.269822, 0.324183, 0.01789, 0.187299, -0.415651, 0.124958, 8.1e-05, 0.198575, 0.119125, -0.016308, -0.008436, -0.529325, 0.16334, 0.045918, -0.293622, -0.053547, -0.094384, 0.010494, -0.069937, -0.208693, 0.186529, -0.026766, -0.287926, -0.307742, 0.220962, 0.272749, 0.45539, -0.273143, -0.191566, -0.281564, 0.100574, 0.193762, -0.187664, -0.169661, 0.600955, 0.024834, 0.413401, -0.289346, -0.029069], [0.052604, 0.086156, 0.380711, 0.253699, -0.046006, -0.052451, 0.461652, -0.156138, 0.149905, 0.099776, 0.006486, -0.09645, -0.061117, -0.104648, -0.197848, 0.025762, 0.176931, -0.057247, -0.163984, -0.037589, -0.014759, 0.309085, 0.072004, 0.241557, -0.066076, 0.033834, 0.207094, 0.342374, 0.160765, 0.073891, 0.141164, 0.228765, -0.06767, -0.104922, -0.139865, 0.12318, -0.079772, 0.115088, -0.01059, -0.031495, 0.096498, -0.041706, -0.346712, -0.148924, 0.085413, -0.163292, 0.203198, 0.136846, -0.049039, 0.033665, -0.164275, -0.077995, 0.044966, 0.211177, -0.158892, -0.164566, -0.202264, -0.103793, 0.104595, 0.292742, -0.072758, -0.141975, 0.297909, -0.093601], [-0.061463, -0.202535, 0.031776, 0.000899, 0.112743, -0.044488, -0.058495, -0.069134, 0.012141, 0.168033, -0.106014, -0.239575, -0.086069, 0.087669, 0.16175, -0.341909, 0.021267, -0.024006, -0.0895, 0.054807, -0.084243, -0.144941, -0.059827, 0.044438, -0.155841, 0.008763, -0.080937, 0.001475, -0.138919, 0.205444, 0.109962, -0.034332, 0.025678, 0.091051, 0.084552, -0.206962, -0.081344, 0.079051, -0.147181, 0.130869, 0.092917, 0.072751, -0.219277, -0.042219, 0.135599, 0.311503, 0.008329, -0.013046, -0.17264, 0.056416, -0.011934, 0.053517, 0.025239, 0.013269, -0.007779, -0.086353, 0.028005, -0.084159, -0.192684, 0.048317, 0.207548, -0.032161, 0.095908, 0.073309], [-0.661486, -0.084488, 0.047282, 0.070839, -0.318231, -0.176159, 0.303964, -0.188184, -0.159413, 0.065857, 0.490636, 0.396506, -0.495583, 0.252287, -0.087167, 0.064015, -0.237947, 0.070449, -0.102955, 0.32483, -0.489837, 0.050287, -0.292738, 0.020615, -0.156592, 0.162795, -0.207897, -0.107919, 0.031322, -0.103218, 0.081158, -0.125727, 0.207616, 0.217558, -0.142101, -0.031719, -0.035488, 0.338569, -0.001249, -0.238792, -0.213902, -0.226852, 0.07682, 0.393064, -0.359234, -0.092657, 0.076937, -0.294965, -0.056982, 0.274999, -0.252685, 0.443805, -0.101005, -0.146588, -0.285121, 0.077622, 0.200078, 0.004129, -0.367168, -0.031992, -0.065967, -0.262715, 0.273975, 0.02396], [-0.1214, 0.042962, -0.07473, 0.092201, 0.414158, -0.169044, -0.09755, -0.278827, -0.066569, -0.156595, -0.01039, 0.247783, -0.001948, -0.287383, 0.076712, 0.164843, -0.277831, -0.28328, 0.326583, 0.164916, 0.006785, 0.016572, 0.167424, -0.058567, 0.081909, -0.174835, -0.032477, -0.118444, 0.026259, -0.093473, -0.302206, 0.163793, 0.017404, -0.402766, 0.054706, 0.325094, -0.17315, 0.130487, 0.045377, 0.458558, 0.108113, -0.202915, -0.181611, 0.244067, -0.273612, -0.026434, 0.160159, -0.083483, -0.167727, 0.120356, -0.385408, 0.201875, 0.273447, -0.143747, -0.004849, 0.009235, 0.20334, 0.144707, -0.159269, -0.366947, -0.107481, -0.030834, 0.082578, 0.191883], [0.019273, -0.19845, 0.047164, -0.072334, 0.064062, 0.140096, 0.099522, 0.712978, -0.174663, 0.003704, 0.288456, 0.099436, -0.140902, 0.147031, 0.048527, 0.229005, 0.264092, 0.253048, -0.042205, 0.023794, -0.172641, -0.056211, 0.328652, -0.119842, 0.053117, -0.197022, -0.248053, 0.306413, 0.026932, -0.357363, -0.022645, 0.08926, 0.074088, -0.11432, 0.763379, 0.037473, 0.121771, 0.083529, 0.070441, 0.262912, 0.010959, 0.090392, 0.026037, 0.167176, 0.20677, -0.06378, 0.053187, -0.128361, 0.258039, -0.180474, 0.430939, -0.207633, -0.451479, -0.077434, 0.180806, 0.220048, 0.116948, 0.116572, -0.305713, 0.235605, 0.095527, -0.0891, 0.152756, -0.101978], [-0.153333, 0.390156, -0.378352, 0.313183, -0.13447, 0.30047, -0.001761, 0.203795, 0.057035, 0.245704, -0.192234, 0.016827, 0.034201, 0.02595, -0.53568, -0.030314, 0.025538, 0.540445, 0.607907, 0.28032, 0.052709, 0.283926, 0.049568, 0.295033, -0.038656, 0.52475, 0.236813, -0.154588, 0.153945, -0.312704, -0.026125, -0.332123, 0.134998, 0.466923, 0.21091, 0.041204, -0.206274, 0.119103, 0.046006, 0.028126, -0.190114, -0.215895, 0.363544, -0.074158, 0.04139, 0.183282, -0.156436, -0.379071, 0.056289, 0.343091, -0.061875, 0.324047, -0.251157, -0.447281, -0.4099, -0.362283, 0.174033, -0.075158, 0.081395, 0.441248, -0.426295, -0.408499, 0.613317, 0.515601], [-0.083993, 0.192651, 0.725644, -0.35209, -0.019177, -0.354087, -0.022977, -0.3759, 0.033605, -0.092565, 0.008037, -0.421319, 0.203004, -0.105511, 0.059611, 0.149591, 0.805991, -0.315313, 0.219251, -0.103688, -0.27845, -0.31252, 0.228572, -0.488911, 0.397472, -0.046983, -0.130698, -0.087965, -0.193874, 0.311654, 0.035144, 0.170472, -0.199425, -0.123314, 0.007123, -0.315326, 0.213693, -0.24213, 0.402651, 0.128539, 0.38355, -0.105993, -0.22383, -0.131068, 0.184835, -0.030657, 0.383232, -0.038613, 0.403341, -0.135841, -0.188233, 0.65496, -0.204227, -0.032538, -0.034412, 0.067674, 0.55895, 0.280452, 0.087773, 0.002854, 0.280518, -0.091356, 0.201085, -0.352033], [0.027488, -0.563905, -0.177662, 0.123556, -0.029191, 0.290205, -0.387048, -0.139625, -0.207791, -0.011558, 0.07476, 0.081254, -0.03265, -0.124457, 0.031973, 0.303145, 0.30835, -0.076163, 0.019485, -0.291475, 0.168728, 0.106147, -0.016468, -0.13765, -0.075878, 0.212963, 0.188131, -0.216113, 0.122357, -0.009708, 0.008322, 0.10117, 0.119583, 0.174332, 0.377624, -0.13418, 0.069083, -0.206388, 0.036097, -0.065988, 0.070866, 0.110993, -0.003312, -0.285887, 0.118925, -0.46779, -0.201278, -0.108818, -0.006337, -0.087536, 0.229259, 0.618487, 0.14667, 0.150086, -0.055737, -0.275523, 0.103187, 0.054557, 0.013943, -0.009191, -0.0662, -0.265348, 0.308728, 0.064938], [-0.03896, -0.121982, -0.387283, -0.002633, -0.171029, -0.11071, -0.197302, -0.084962, -0.240724, -0.387845, -0.133446, -0.0446, -0.106481, -0.461777, -0.707123, -0.324062, -0.170953, -0.328244, -0.358769, -0.341568, -0.196523, -0.143331, -0.147543, 0.037111, -0.082783, -0.272967, 0.143186, -0.431929, -0.570681, -0.716612, -0.426416, -0.321076, -0.230542, -0.221652, -0.029479, -0.081374, -0.304817, -0.254169, -0.00308, -0.392257, -0.118911, 0.006739, -0.141244, 0.006776, -0.328601, -0.067232, 0.299701, 0.141008, -0.553353, 0.106125, 0.004855, -0.032052, -0.029681, -0.166817, -0.040777, -0.287906, -0.211715, -0.288116, -0.272349, -0.246315, -0.35766, -0.641143, 0.01777, -0.118333], [-0.335731, -0.328317, 0.473865, -0.225796, -0.262316, -0.267676, -0.088177, -0.138773, 0.318367, -0.683659, -0.24381, -0.388592, -0.014116, -0.33446, 0.382021, -0.100319, 0.161727, -0.429841, -0.400233, -0.2752, 0.058244, -0.345253, -0.032821, -0.777586, -0.102519, -0.032443, 0.010144, -0.239729, -0.229046, 0.357625, 0.035866, 0.388887, -0.210194, -0.572708, -0.180551, 0.346918, 0.013882, -0.373835, -0.045874, 0.04734, 0.041227, 0.1868, -0.169586, -0.079981, 0.246695, -0.124106, 0.332386, -0.106505, 0.484713, -0.357333, -0.034669, 0.652246, 0.214219, 0.166466, -0.170256, -0.186743, 0.600723, 0.126914, 0.063682, -0.285675, 0.139813, 0.129848, 0.176035, -0.100346], [0.037639, 0.042196, -0.058427, -0.122543, 0.025046, 0.41274, 0.200933, 0.297423, -0.062268, 0.376124, 0.0574, -0.069274, 0.097998, 0.304152, 0.149303, 0.276641, -0.120465, 0.440909, 0.61167, -0.2293, 0.487448, -0.08216, 0.256955, 0.31615, 0.249995, 0.194847, 0.160584, 0.438173, -0.175762, -0.042914, 0.106507, 0.032624, 0.255146, 0.440471, 0.414312, -0.208821, 0.32536, 0.097589, -0.317538, 0.234026, 0.331372, 0.173428, -0.035769, 0.230463, 0.079435, 0.345392, 0.035917, 0.108469, 0.108086, 0.244506, 0.1623, -0.038433, -0.046203, -0.28538, 0.304773, 0.212359, 0.14514, 0.250787, -0.146803, 0.437582, 0.062507, 0.299294, 0.579937, 0.134668], [0.129939, 0.115298, 0.016485, 0.367213, 0.091046, 0.335181, -0.07879, -0.02136, 0.12687, 0.435263, 0.105256, 0.022471, 0.25301, 0.524226, 0.284397, 0.46757, 0.017293, 0.55867, 0.253058, 0.380294, -0.138882, 0.48415, 0.012032, 0.035709, -0.069294, 0.216446, -0.057815, 0.635798, 0.506476, 0.263999, -0.195288, 0.338982, 0.141117, -0.079995, 0.206917, -0.154625, 0.185263, 0.7805, -0.233421, -0.042863, 0.118655, -0.375283, 0.561002, 0.157064, 0.192369, 0.079832, -0.192196, 0.300087, 0.102283, 0.061574, 0.055913, 0.062016, 0.103806, 0.013038, 0.178594, 0.156323, 0.041797, 0.117323, 0.462615, 0.702746, 0.367981, -0.155604, -0.079869, 0.135233], [-0.100386, 0.384234, 0.243068, -0.042126, 0.817522, -0.020519, -0.021545, 0.092246, 0.083565, 0.156181, 0.025455, 0.081375, 0.407409, 0.114168, 0.364439, 0.364433, 0.441614, 0.005582, 0.365494, 0.04216, -0.168497, -0.264715, 0.302346, -0.209587, 0.498281, -0.058759, 0.103417, 0.041813, -0.055114, -0.052555, -0.310736, -0.030301, -0.290687, -0.303814, -0.181162, 0.205697, 0.129353, 0.251118, 0.07763, 0.25919, 0.445412, -0.224312, -0.168494, 0.615312, 0.073644, -0.000485, 0.337347, 0.39115, 0.361698, -0.044476, 0.214003, 0.359813, 0.217355, -0.036273, 0.167615, 0.203178, 0.136833, 0.205909, 0.200856, 0.206516, -0.015427, 0.117998, 0.314511, -0.292351], [0.189198, 0.149017, -0.134454, -0.059024, 0.246188, -0.625873, 0.386132, -0.606089, -0.157171, 0.064123, 0.173958, 0.023163, 0.373622, 0.229455, 0.007486, 0.010766, 0.245591, 0.189927, -0.35107, 0.133468, -0.713457, -0.037686, 0.651941, 0.092113, 0.599808, 0.023154, 0.015496, 0.397585, 0.071487, -0.006024, 0.152657, 0.213258, 0.029265, -0.124495, 0.033856, 0.325308, 0.541577, 0.172475, -0.133439, 0.197805, 0.282438, -0.439736, -0.129952, 0.49509, -0.311631, -0.404111, 0.337142, 0.52888, 0.149501, -0.340308, -0.199154, -0.385225, 0.001119, 0.315635, 0.634519, 0.121638, -0.241834, 0.201407, 0.042095, 0.148736, 0.240837, -0.288769, -0.224668, -0.218179], [0.133651, 0.131144, 0.161035, 0.118386, -0.387037, -0.259845, -0.253547, -0.36529, 0.088265, 0.521991, 0.432106, -0.400671, 0.492955, 0.246205, -0.001276, 0.188726, 0.030805, 0.241047, -0.157107, 0.14026, -0.542504, 0.029923, -0.166048, 0.121563, 0.032346, 0.118041, -0.27093, 0.206884, 0.038812, -0.084761, -0.072405, 0.190559, 0.031167, -0.1815, -0.039297, 0.049904, 0.296605, 0.313765, -0.241621, -0.305287, 0.055246, 0.278596, -0.304259, -0.301395, 0.325184, -0.234757, 0.091235, 0.300512, 0.536671, -0.155775, 0.042104, -0.217357, -0.008012, 0.106314, 0.219241, 0.170199, 0.656616, 0.056708, 0.228317, -0.177633, 0.400113, -0.061109, -0.210795, -0.021342], [0.043475, 0.234208, 0.046325, 0.04253, -0.100255, 0.204714, 0.004752, 0.054329, 0.000836, 0.011138, -0.189295, 0.17024, 0.087345, 0.087252, -0.244236, 0.020109, 0.207992, 0.235003, 0.305962, 0.185181, -0.015014, 0.37017, 0.324389, 0.203235, 0.059359, -0.084378, -0.035992, -0.057655, -0.029568, 0.165504, -0.097248, -0.131428, -0.275465, -0.100173, 0.036811, 0.016002, -0.09018, 0.095714, 0.224544, 0.437641, -0.053026, 0.027179, 0.224914, 0.197254, -0.003561, 0.625909, -0.087904, -0.128946, 0.117084, 0.139931, 0.078243, 0.079242, -0.339766, 0.082702, -0.06863, -0.150178, 0.039766, -0.114405, 0.060622, 0.361012, -0.035007, 0.41168, 0.127535, -0.128629], [0.304779, 0.055486, 0.02904, 0.694899, 0.059348, 0.135111, -0.149966, -0.137671, 0.499996, 0.166924, 0.225785, -0.058696, 0.036436, -0.074332, 0.00595, -0.094905, -0.176384, 0.427979, 0.131566, -0.284861, -0.264684, 0.228076, -0.01139, 0.345402, 0.2672, 0.140353, 0.097406, -0.519563, -0.343135, -0.201276, -0.059069, 0.16899, -0.409202, -0.14189, 0.278716, 0.009216, -0.117514, 0.842663, -0.2567, -0.184085, -0.045381, -0.02528, -0.065441, -0.278632, -0.015132, -0.375034, -0.02112, 0.011602, 0.194088, -0.206322, 0.070729, 0.045379, 0.691341, 0.224884, 0.320134, 0.115959, 0.022936, -0.057194, -0.323858, -0.409453, 0.132686, -0.45337, 0.172017, 0.424945], [-0.102862, 0.531343, 0.361503, -0.16652, 0.753552, -0.129115, 0.369634, -0.015597, -0.168324, 0.015277, -0.041482, 0.642836, 0.213671, 0.095287, 0.142034, -0.036412, -0.239365, -0.088874, 0.252281, 0.749392, 0.221853, 0.083608, 1.474594, -0.159507, 0.818378, -0.293327, -0.413876, 0.107271, -0.039499, 0.326863, 0.111512, 0.178541, -0.159327, -0.19393, -0.102191, 0.552724, 0.36298, -0.281505, 0.399146, 0.468837, 0.481815, -0.064228, 0.121756, 1.075181, -0.039613, 0.258385, -0.068395, 0.275251, -0.256786, 0.39459, -0.074077, 0.292013, -0.216948, 0.019375, 0.780846, 0.042086, -0.128174, 0.331276, 0.153972, 0.431702, -0.340019, 0.056848, -0.059309, -0.212059], [0.378303, -0.152893, -0.074741, -0.406223, -0.18425, -0.398261, -0.194906, -0.222125, -0.079938, -0.174251, 0.022996, 0.119615, -0.261985, -0.401746, -0.095965, -0.356267, -0.194183, -0.109045, -0.536401, 0.065503, -0.06213, -0.030959, -0.182151, -0.233114, -0.234804, -0.512303, -0.399745, 0.155879, -0.002426, -0.148745, 0.069496, -7e-05, -0.307896, -0.24429, 0.001387, 0.499794, -0.172948, -0.501523, 0.26973, -0.166676, -0.013244, -0.28845, -0.493894, 0.012196, -0.075318, -0.126291, 0.107365, -0.017074, -0.427709, -0.059533, -0.102257, -0.401122, 0.247126, 0.225352, -0.085268, -0.03495, -0.594632, -0.283947, 0.163714, -0.110789, 0.034725, -0.234887, -0.550416, -0.114393], [0.020015, -0.52857, -0.114413, 0.201523, 0.282021, -0.225446, -0.512399, -0.060145, -0.075078, 0.213204, -0.049822, -0.339506, 0.051843, -0.184212, -0.339148, 0.004642, -0.216823, 0.122593, -0.265633, -0.44496, -0.289582, -0.092931, -0.102841, 0.066544, -0.081701, 0.210106, -0.189692, -0.208488, -0.073503, -0.105755, 0.116983, 0.045208, 0.010721, -0.429575, 0.111279, 0.018947, -0.056297, 0.226764, -0.321273, -0.090438, -0.216239, -0.229144, -0.191758, -0.686413, -0.058146, 0.054701, 0.116695, -0.072895, 0.271082, -0.041771, -0.412561, -0.511632, 0.010226, -0.084566, -0.155642, -0.343795, 0.151847, -0.248305, -0.05862, -0.54944, 0.194312, -0.031768, 0.061269, 0.128592], [-0.370735, -0.051491, 0.024362, -0.00874, -0.43475, 0.194088, -0.009093, 0.107033, 0.554774, -0.24508, -0.033978, -0.061155, -0.369535, 0.050075, -0.106971, -0.165371, 0.74874, -0.235358, 0.779127, 0.446666, 0.63794, 0.286748, -0.339965, -0.088861, -0.423732, -0.037373, 0.806181, -0.337202, 0.094373, 0.365189, -0.36343, -0.401297, -0.275212, -0.192348, 0.278976, -0.743751, -0.346633, -0.107257, 0.255621, 0.124171, -0.095372, 0.398996, 0.090963, -0.323429, -0.031992, -0.037877, -0.054479, -0.282449, 0.358985, -0.040728, 0.20827, 0.082186, -0.024639, -0.148064, -0.436491, -0.305046, 0.082776, -0.367805, -0.509721, 0.256518, -0.082515, 0.051806, 0.653475, 0.166534]], [0.337686, -0.180257, -0.238358, 0.084892, 0.130379, -0.138719, -0.355452, -0.168041, 0.097952, -0.290713, -0.156161, -0.200787, -0.173505, -0.403355, -0.206431, -0.309339, 0.060042, -0.16964, -0.616329, -0.323187, -0.520509, 0.00379, -0.220233, -0.142298, -0.221404, -0.095336, -0.202265, -0.183139, -0.117684, -0.099914, -0.214767, 0.034542, -0.119661, -0.142308, 0.202392, -0.112144, -0.315934, -0.149929, -0.04633, -0.260615, -0.260473, 0.051199, -0.132549, -0.459228, -0.414716, -0.428157, 0.116375, -0.181287, -0.310083, -0.235162, -0.304268, -0.340962, 0.09866, 0.239483, -0.277807, -0.35164, 0.02736, -0.223839, 0.143487, -0.354256, 0.070042, -0.420289, -0.011347, 0.068734]),
    ([[0.145455, -0.143688, -0.130029, 0.087607, -0.083642, -0.305378, 0.006254, -0.282949, -0.120328, -0.022906, -0.017892, -0.06208, -0.599914, 0.122284, -0.100746, -0.075716, 0.088428, -0.52856, -0.376871, -0.037103, -0.262953, 0.025564, -0.264143, 0.186599, -0.011269, 0.020529, 0.051782, 0.046195, -0.152184, 0.183771, -0.122436, 0.223918], [-0.22277, 0.013433, 0.131806, 0.387054, 0.010537, -0.16558, -0.060115, -0.119453, 0.103562, 0.195677, 0.010022, -0.641906, -0.269807, 0.20065, -0.098941, -0.172208, 0.168288, -0.189219, 0.098985, -0.118049, 0.059213, 0.056825, -0.139003, -0.001491, 0.202238, -0.124419, 0.087944, -0.036576, -0.016011, 0.105358, -0.06131, 0.119859], [0.093139, 0.023567, 0.009296, 0.052359, 0.029608, -0.075611, -0.113626, 0.123668, 0.190261, 0.12465, -0.106463, -0.442796, -0.382642, -0.032282, -0.100007, 0.129571, 0.127191, -0.170804, 0.27414, 0.331619, 0.138917, 0.360839, 0.118475, 0.054351, 0.106637, -0.103718, 0.034459, -0.127881, 0.047444, 0.288065, 0.221251, -0.264013], [0.095064, -0.121743, -0.119605, -0.049084, -0.096397, -0.00837, 0.052714, 0.067167, -0.08113, -0.034633, -0.457145, 0.061599, -0.152517, -0.049094, -0.040057, 0.146619, -0.199276, 0.113306, 0.24969, -0.045726, 0.1567, 0.129781, 0.184148, -0.038076, -0.085238, 0.085826, -0.286178, 0.048114, -0.163602, 0.204584, -0.233427, -0.281316], [-0.069888, 0.366743, 0.015923, -0.396503, -0.140736, 0.37337, -0.062982, 0.236178, 0.23369, -0.113875, 0.356866, 0.426018, -0.050051, -0.017275, -0.042227, 0.160583, 0.014665, 0.340251, 0.12434, -0.297134, 0.354114, -0.128011, 0.087626, 0.243266, 0.18881, -0.104533, -0.053361, 0.111779, 0.134017, 0.375172, -0.410117, 0.31053], [0.231225, -0.018096, -0.1497, -0.180915, 0.010331, 0.166439, -0.348199, 0.131688, 0.107532, 0.050573, -0.000687, -0.123736, -0.016966, 0.132288, 0.02704, 0.195468, 0.300407, -0.183675, -0.064745, -0.187796, 0.256122, 0.086221, 0.044176, -0.465668, 0.005486, 0.078595, -0.178864, -0.181312, 0.321913, 0.276755, -0.443373, 0.064761], [-0.324408, 0.126761, 0.068175, 0.156912, -0.016605, -0.093939, 0.06526, 0.212168, 0.215232, 0.0283, 0.138785, 0.177586, -0.367931, 0.044144, -0.064417, -0.20484, -0.162574, -0.143103, 0.140552, 0.004766, 0.289639, 0.062816, 0.187032, 0.327776, 0.023129, 0.359218, 0.010914, 0.071675, -0.574547, -0.400889, 0.045195, -0.093126], [-0.189164, -0.035406, 0.040269, -0.189294, -0.041171, -0.037888, 0.008431, 0.012082, -0.073577, -0.347598, 0.212374, -0.096261, 0.435328, -0.065761, -0.109013, -0.088001, 0.091048, -0.09717, -0.073122, -0.234412, 0.101057, -0.10456, -0.100146, -0.214651, -0.409795, 0.018426, 0.055815, -0.001778, 0.219774, 0.150386, -0.191735, -0.193787], [0.035795, -0.33642, -0.391856, 0.037937, -0.081336, -0.208267, -0.310827, -0.085762, -0.144388, -0.021019, -0.064239, -0.103847, -0.245497, 0.041418, 0.040808, 0.069897, 0.287438, -0.11125, 0.089818, -0.34427, -0.033913, 0.038704, 0.122276, -0.401081, -0.034699, 0.027972, -0.029761, -0.068462, -0.148552, -0.196349, -0.25748, -0.00561], [0.1787, -0.095314, 0.2342, -0.285061, -0.120286, -0.008457, -0.021458, -0.008394, -0.283163, -0.015432, 0.098945, 0.322736, 0.197609, -0.045993, -0.246521, 0.045912, -0.521538, 0.108955, -0.035159, -0.070087, 0.038321, 0.007381, 0.069527, -0.285525, -0.21943, 0.113758, 0.092401, -0.076836, -0.613123, -0.444692, -0.009319, -0.253324], [0.25329, -0.113983, -0.528416, -0.202465, -0.061812, -0.040831, -0.0582, 0.293847, -0.016116, -0.406317, -0.177226, 0.084234, 0.044504, -0.024616, 0.081108, -0.009352, -0.136224, -0.001634, -0.051635, 0.066899, 0.015919, -0.150317, 0.107731, 0.033927, -0.536694, 0.197069, -0.13457, 0.109208, -0.070539, -0.150045, 0.070032, -0.49407], [0.120087, -0.112785, -0.11423, 0.231382, -0.045144, 0.10051, 0.089956, -0.043461, -0.231505, 0.035589, 0.09155, -0.358612, 0.143981, -0.009922, -0.046535, 0.107925, -0.182172, 0.105368, -0.039992, 0.002389, 0.110067, -0.156494, 0.11103, 0.149742, 0.053197, -0.037142, 0.153919, 0.176409, -0.614335, 0.103653, 0.100126, -0.31225], [-0.069269, -0.267332, 0.21528, -0.162408, -0.027861, -0.184973, 0.065587, -0.034686, 0.143246, 0.144702, 0.088888, 0.008747, 0.048232, 0.041627, -0.052584, -0.250786, -0.209219, 0.027708, -0.119754, -0.110327, -0.126579, 0.03191, -0.0935, 0.160804, 0.155139, 0.162329, -0.043341, 0.173125, 0.129319, -0.258083, 0.074304, 0.301328], [0.157492, 0.20047, 0.124637, -0.243889, -0.180663, 0.150021, -0.01956, 0.066545, 0.079827, -0.212355, -0.047582, -0.090423, 0.153685, -0.270726, -0.117101, 0.068983, -0.415677, 0.128815, 0.305142, 0.215641, -0.208897, -0.202682, 0.21584, 0.26103, -0.103213, -0.002736, 0.1655, -0.210323, -0.295023, -0.132024, 0.337961, 0.212727], [-0.064828, 0.019204, -0.116417, -0.203334, -0.148254, 0.203538, -0.03568, 0.063294, 0.129578, -0.22456, -0.062378, 0.089613, 0.204108, 0.045437, -0.118148, 0.057332, 0.070974, 0.074857, -0.0286, -0.012047, 0.083059, 0.133632, 0.226795, -0.109657, -0.009914, -0.148606, 0.060458, 0.070372, 0.215409, -0.774403, -0.103632, -0.002962], [0.166237, 0.063052, -0.125811, -0.070724, -0.211359, 0.01774, -0.072245, -0.021428, -0.054967, -0.194453, -0.339042, 0.226585, -0.035389, 0.142057, 0.071789, 0.202427, -0.310948, 0.061254, 0.141285, 0.007149, -0.331636, -0.437472, 0.140063, 0.107856, -0.339415, 0.133979, 0.022735, -0.104608, 0.350059, -0.144681, -0.190375, -0.17752], [-0.140551, -0.189303, 0.027395, -0.147923, -0.094098, -0.135633, -0.096981, 0.069396, -0.333679, -0.215778, 0.029234, -0.041404, 0.088321, -0.094306, -0.116235, 0.059045, -0.083493, -0.173529, 0.108877, 0.213429, -0.130727, -0.37341, 0.170319, -0.098953, -0.318122, 0.043175, 0.117827, -0.027641, -0.34104, -0.203032, 0.045185, -0.857613], [0.091403, 0.020466, 0.153455, 0.072106, 0.048177, 0.016379, -0.216932, -0.192428, -0.235325, -0.229217, 0.027111, -0.079884, -0.007858, 0.244784, -0.13517, 0.057283, 0.215622, -0.128668, 0.031234, -0.611774, -0.419434, -0.135955, 0.130308, -0.044323, -0.136735, 0.00186, -0.16296, -0.049235, 0.624559, -0.349132, 0.129871, 0.004253], [-0.184948, -0.34972, 0.155373, 0.002557, -0.363983, 0.085292, -0.054487, 0.189384, -0.532696, -0.264295, -0.121311, -0.309683, 0.125017, -0.251737, -0.023662, -0.067051, -0.012669, 0.195598, 0.064627, 0.061235, -0.06803, -0.369392, 0.061631, 0.049399, -0.027606, 0.370677, -0.167141, -0.23054, -0.00163, -0.129465, -0.484696, -0.695239], [0.145863, -0.122424, 0.195147, 0.218291, 0.222848, 0.135166, -0.197963, -0.324742, 0.374261, 0.368783, -0.279885, -0.694903, 0.068093, -0.020037, -0.081591, 0.198969, -0.168626, -0.06746, 0.002731, -0.070135, 0.333759, -0.199382, 0.24529, 0.113276, 0.510268, -0.097352, -0.044078, 0.016477, -0.156642, -0.314588, 0.300661, -0.22636], [0.249687, 0.094488, -0.089189, -0.083374, -0.05195, -0.0454, -0.050405, 0.21039, -0.294367, -0.223449, -0.173081, 0.366679, -0.091707, -0.054087, -0.058079, -0.050732, 0.053966, -0.161441, -0.434205, 0.276388, -0.322219, -0.350736, -0.213387, 0.055436, -0.131464, 0.282792, 0.117452, 0.190676, -0.566567, -0.10123, 0.362585, -0.669945], [0.004526, 0.12185, -0.098895, -0.332027, -0.353647, -0.108765, 0.047139, -0.042067, -0.457327, -0.080812, -0.20522, 0.186978, 0.316775, -0.153032, -0.111657, 0.034084, 0.04823, -0.066234, 0.067455, -0.073625, -0.233208, -0.267932, 0.273065, -0.05246, -0.454547, -0.02351, -0.165018, -0.016705, -0.000931, -0.068774, -0.027764, 0.038949], [0.141566, 0.338378, 0.522479, 0.080551, 0.048887, -0.215224, 0.186773, -0.010943, 0.261653, 0.396069, 0.617982, 0.389404, 0.107178, 0.132568, 0.101802, -0.240009, -0.023611, -0.291376, 0.007512, -0.059752, 0.259522, 0.370484, 0.040741, 0.513569, 0.484328, 0.083572, 0.229176, 0.35007, -0.483563, -0.312662, 0.73299, 0.288938], [0.024863, -0.038418, -0.092053, -0.246424, -0.46322, 0.123499, -0.007871, -0.029674, 0.092596, -0.017647, -0.109643, 0.03904, 0.240127, -0.145849, -0.004102, 0.235991, 0.233257, 0.11163, 0.22353, 0.09182, -0.150798, 0.036535, 0.208442, -0.047815, -0.319425, 0.03771, 0.027497, -0.054507, -0.403817, -0.164581, 0.086172, -0.064938], [-0.139342, 0.131678, 0.154706, 0.066713, -0.159764, 0.019184, -0.102376, -0.318674, 0.140828, 0.117328, 0.164069, -0.064329, 0.064096, -0.146313, -0.067507, -0.203132, -0.209552, -0.108057, -0.092357, -0.155793, 0.042282, 0.073047, -0.106388, 0.187275, -0.067977, 0.135315, -0.090541, -0.018182, -0.309179, -0.418345, 0.080514, 0.245065], [0.043268, 0.06161, -0.319104, -0.130191, 0.112892, 0.105992, -0.175972, 0.148981, 0.190215, -0.1871, 0.081317, -0.062836, -0.019829, -0.116008, -0.067229, 0.105582, -0.23176, 0.167711, 0.06488, 0.173913, -0.159298, -0.199431, 0.070163, 0.02815, -0.019788, 0.012593, 0.09622, -0.098912, -0.128008, 0.152458, 0.217474, -0.085809], [0.198091, -0.596897, -0.033263, -0.088862, 0.016086, 0.155077, -0.230381, 0.050499, 0.000395, -0.034366, -0.263767, -0.257976, -0.174598, -0.225436, -0.171138, -0.184471, 0.063229, -0.111491, 0.014199, -0.444504, -0.215706, -0.213892, -0.309895, -0.37631, -0.344539, 0.158024, 0.034435, -0.065543, 0.043047, 0.134559, -0.023638, -0.147898], [0.050089, 0.075244, -0.307682, 0.095196, -0.064926, -0.037987, 0.094905, 0.346943, 0.214364, 0.335012, 0.023962, -0.540281, 0.407586, 0.168496, -0.045927, 0.201411, 0.325816, 0.127944, -0.007335, -0.230263, 0.045953, 0.32482, 0.150968, 0.055793, 0.465112, 0.116332, -0.112104, 0.081496, -0.052041, 0.042073, -0.035507, 0.442754], [0.213339, 0.107217, -0.657168, -0.116178, 0.024338, -0.2189, -0.109151, 0.294319, 0.16214, 0.4352, -0.157773, 0.035482, 0.040196, -0.171023, -0.232691, 0.325013, 0.201847, 0.027221, -0.107012, -0.245519, 0.010899, 0.01107, 0.284627, -0.576054, 0.21092, 0.216803, 0.054208, 0.012563, -0.229548, 0.016122, -0.267639, 0.22441], [0.045661, -0.400975, 0.269389, 0.256536, -0.222777, -0.105827, -0.212819, 0.175363, 0.112696, 0.121639, 0.024478, 0.063818, -0.04585, 0.151706, 0.019097, -0.229106, -0.024832, -0.090286, -0.015407, -0.351846, 0.04953, -0.009107, -0.185574, -0.210596, 0.073303, 0.10759, 0.007475, 0.059396, 0.040917, -0.182074, -0.07096, -0.272673], [-0.248886, 0.305107, 0.124456, 0.016192, -0.169349, -0.097197, 0.036884, 0.046578, 0.550281, 0.062841, 0.084438, 0.033321, -0.224842, -0.111788, 0.093796, 0.0157, 0.171171, -0.023063, 0.151343, 0.35102, -0.304186, 0.174077, -0.094359, 0.278298, 0.107621, -0.199215, 0.353006, -0.029884, -0.466422, 0.294743, 0.682621, 0.02879], [-0.160587, 0.126678, 0.015941, -0.058436, 0.031587, 0.350309, 0.02272, 0.003349, 0.114793, -0.028354, -0.065546, 0.07247, 0.113481, 0.116634, -0.014458, 0.131997, -0.289726, 0.304687, 0.06115, -0.010702, 0.134357, 0.245079, -0.092176, -0.005109, 0.04866, -0.087653, 0.115988, 0.258706, 0.088383, -0.094712, 0.004784, 0.065882], [0.153302, 0.207988, -0.017662, -0.137226, -0.067898, 0.206977, 0.066102, 0.166265, 0.138241, -0.312359, 0.296459, 0.299907, 0.148607, 0.144536, -0.145633, 0.044434, 0.125357, 0.202302, 0.401749, 0.11238, -0.016795, 0.151667, 0.110276, -0.005921, 0.125849, 0.050892, 0.021901, -0.096263, 0.147457, -0.397698, 0.156917, -0.045091], [0.080495, 0.006814, -0.421599, -0.122875, -0.187732, 0.172368, -0.104439, 0.281623, 0.090453, -0.143003, -0.175534, -0.05185, 0.084136, 0.03588, -0.157179, 0.151143, 0.205516, 0.336479, 0.124296, -0.016945, 0.021959, -0.067572, 0.217216, -0.221462, 0.017522, 0.16217, -0.050662, -0.446795, 0.183486, 0.133981, -0.205067, 0.251087], [0.046264, 0.367885, 0.312054, 0.075448, -0.122761, -0.266513, -0.099736, -0.5483, -0.020385, -0.222381, 0.248408, 0.280711, -0.232439, 0.0049, -0.224105, 0.013957, -0.197953, -0.673286, 0.050511, -0.504448, -0.080768, -0.160945, -0.033873, 0.087007, -0.050694, -0.03527, -0.0332, -0.137944, 0.084469, 0.070455, 0.062042, -0.007398], [-0.326419, -0.232973, -0.05674, 0.156562, -0.060003, 0.011883, -0.034547, -0.187689, -0.039595, 0.120427, -0.154684, -0.034599, -0.198898, 0.165159, -0.174997, -0.066084, 0.144068, -0.033303, -0.302821, -0.097163, -0.032681, 0.289868, -0.097557, 0.170527, 0.031688, -0.178328, 0.011963, 0.063895, -0.3825, -0.006009, 0.017055, -0.05398], [-0.404031, 0.021649, 0.109092, 0.034544, 0.039956, -0.072639, 0.056028, -0.387496, 0.142347, 0.154591, 0.118731, -0.084692, -0.483597, 0.048005, 0.002937, 0.259333, -0.252681, -0.269583, -0.138387, 0.084646, -0.065453, 0.099679, -0.235429, 0.116528, 0.182988, -0.320273, -0.040463, 0.122968, 0.017348, 0.03768, 0.180592, 0.051245], [-0.020266, -0.452423, -0.314027, -0.030466, -0.072082, 0.14438, -0.24724, 0.272511, -0.442378, -0.137954, -0.116174, 0.203231, 0.143332, 0.234445, 0.063733, 0.135949, -0.020476, 0.316762, 0.089958, -0.265392, -0.343143, 0.153065, 0.063505, -0.07675, -0.422883, -0.002485, -0.01568, -0.034627, -0.357344, 0.185605, -0.067973, 0.078236], [0.126769, 0.048486, 0.087208, 0.057625, 0.043473, 0.145936, -0.027155, -0.206547, -0.010943, -0.084878, -0.125475, -0.045044, 0.088665, 0.017822, -0.038398, 0.043135, -0.164653, -0.194082, -0.444674, -0.229021, -0.040509, 0.007916, -0.330118, 0.019642, -0.196369, 0.052089, -0.089563, -0.015817, 0.109819, -0.17682, -0.109266, 0.043611], [0.294358, -0.301418, 0.2274, 0.058333, -0.175438, 0.117651, -0.069174, 0.034339, -0.695581, 0.030018, -0.168083, 0.173647, 0.217075, -0.280848, -0.028035, 0.295343, -0.177995, 0.152449, 0.262397, 0.250414, -0.204564, -0.782655, 0.201417, 0.339214, -0.213254, 0.327541, 0.072101, 0.031401, -0.208965, -0.665313, 0.147851, -0.774435], [-0.331086, 0.192926, 0.191933, -0.399917, 0.088036, -0.51143, -0.092186, -0.261123, 0.183547, 0.094462, 0.094738, -0.099567, -0.066643, -0.016967, -0.11268, -0.531257, -0.049756, 0.120733, -0.207143, 0.021941, 0.070638, 0.109201, 0.049923, 0.163833, 0.030568, 0.113541, 0.063851, 0.184643, -0.004392, -0.255137, 0.09018, 0.1782], [0.18508, 0.038803, -0.0089, 0.052578, -0.036745, -0.127078, 0.003443, 0.038252, -0.033683, 0.021842, -0.132241, -0.122984, -0.360534, -0.066802, -0.216152, -0.058595, -0.086744, -0.200824, -0.088477, 0.06175, 0.169814, 0.056494, -0.032201, -0.271016, -0.226599, -0.172333, 0.076718, 0.055108, -0.324856, -0.094121, -0.292127, -0.307899], [0.044249, -0.034206, 0.221451, -0.155264, -0.016309, 0.108491, 0.063573, 0.258315, 0.016048, 0.16303, -0.225606, -0.305513, -0.100057, 0.220359, 0.023595, 0.116337, -0.102253, 0.121844, 0.139664, 0.161217, -0.087098, -0.334416, 0.236993, 0.064337, -0.040196, 0.100366, -0.038732, 0.038453, -0.225354, -0.09754, 0.103441, 0.191755], [0.166636, 0.2757, 0.404543, 0.197841, 0.200233, -0.021687, 0.096152, -0.052971, 0.407384, 0.116074, 0.47771, 0.310405, 0.248237, 0.088119, 0.017638, 0.126837, -0.11135, -0.377513, -0.26754, 0.063458, -0.000669, 0.067142, 0.289869, 0.324234, 0.158106, -0.030063, 0.15748, 0.084101, 0.077181, -0.146491, 0.534519, 0.230977], [0.16198, 0.125997, -0.102232, -0.135424, -0.076794, 0.017936, 0.15768, 0.206527, 0.14421, 0.00564, 0.032489, -0.236871, -0.100889, -0.007618, 0.017192, 0.155476, 0.027943, -0.093123, 0.00704, -0.176342, 0.06569, 0.099617, -0.138793, -0.124819, 0.241575, -0.045814, -0.044133, 0.086532, 0.083611, 0.32101, 0.125748, -0.308338], [0.252439, -0.096331, -0.185108, -0.142257, -0.008279, 0.236037, -0.162061, 0.343084, -0.119144, -0.156877, -0.026642, 0.086551, 0.086711, 0.063452, 0.011737, 0.386008, 0.187313, 0.203382, 0.017848, -0.112855, -0.130623, -0.063167, -0.055151, -0.324115, -0.119857, 0.036993, 0.155614, -0.256622, 0.354068, 0.181681, -0.271539, -0.084317], [-0.24813, -0.083335, -0.493901, 0.11747, -0.113149, 0.074412, 0.103419, 0.048977, -0.04997, -0.07662, -0.545276, -0.039209, -0.15466, 0.037947, -0.017847, 0.017494, -0.08354, -0.063114, 0.025908, 0.054855, -0.392347, -0.048985, -0.168308, 0.084306, -0.647362, -0.009335, 0.034847, 0.157714, -0.347571, -0.0883, 0.016805, -0.141189], [0.071791, 0.116597, -0.00114, 0.09086, -0.105651, 0.087131, 0.017651, 0.311466, 0.087391, 0.244106, 0.141702, -0.318968, -0.051984, 0.128268, -0.026159, -0.242236, -0.084084, 0.334426, -0.105143, 0.055982, -0.077165, -0.026153, 0.116756, 0.125, 0.23601, 0.36105, 0.0332, 0.055886, 0.29762, 0.08321, 0.128628, 0.173939], [-0.499516, -0.026287, 0.161987, -0.396293, -0.034753, -0.036838, 0.052061, -0.561845, 0.107301, -0.379667, -0.271672, -0.156729, -0.349627, 0.05018, -0.002904, -0.103442, 0.07053, -0.186383, 0.138087, -0.101276, 0.313451, 0.129156, -0.235647, -0.479704, 0.051644, -0.300847, -0.108399, -0.0735, 0.220306, 0.102357, 0.068411, -0.313041], [0.010971, -0.154414, -0.004145, 0.229132, -0.024362, 0.102337, 0.011029, -0.07149, -0.327081, 0.119772, -0.144413, -0.040816, -0.037, -0.218256, -0.199289, 0.145465, 0.042614, 0.123343, -0.069684, -0.219926, -0.151731, -0.123602, 0.110782, 0.144576, 0.128482, -0.001699, -0.307868, -0.063948, -0.502791, -0.025851, 0.10159, -0.439499], [0.156739, -0.14386, 0.229632, 0.096017, 0.027106, 0.007608, 0.076526, 0.159811, -0.027266, -0.037236, -0.038101, -0.323301, -0.064466, 0.053703, -0.062635, -0.189564, -0.115764, -0.15769, 0.1387, 0.072984, -0.262812, -0.129721, -0.384377, -0.206113, -0.064382, -0.099424, 0.07844, 0.04112, 0.453074, 0.211969, 0.032538, -0.178693], [0.167442, -0.083976, 0.046941, 0.12188, 0.180161, -0.045477, -0.061185, 0.137126, -0.102513, 0.123315, 0.092875, -0.164694, -0.539636, -0.330483, 0.063635, -0.122269, -0.23568, -0.285045, 0.01409, 0.070925, 0.089773, -0.131033, 0.004815, -0.04315, 0.361586, -0.013906, -0.000288, -0.208994, -0.213008, 0.485691, 0.060092, -0.116587], [-0.087532, -0.764393, 0.114588, -0.084147, -0.157083, -0.224023, -0.015428, -0.526009, -0.105841, -0.209145, -0.17095, -0.395517, -0.792411, -0.079623, -0.09289, -0.040784, -0.320712, -0.173974, -0.094837, -0.323844, 0.116669, 0.129551, 0.145551, 0.0493, -0.044844, 0.27129, -0.109402, 0.16673, -0.083878, 0.068459, -0.078406, 0.155316], [-0.140717, -0.080794, -0.152488, 0.034065, -0.003034, -0.082413, -0.00941, 0.124033, 0.040317, 0.210889, -0.080623, -0.012504, -0.239944, 0.258507, -0.248552, -0.070483, 0.132265, -0.001163, -0.061582, -0.048219, 0.09934, 0.126612, -0.033319, 0.026383, -0.035333, -0.260314, 0.141981, 0.271808, -0.04263, -0.047932, 0.053505, 0.065235], [0.131458, -0.009389, 0.2829, -0.141394, -0.003196, 0.061317, 0.069727, 0.161913, 0.089749, 0.086128, 0.482998, -0.005099, 0.143617, -0.148881, -0.093753, 0.119894, -0.062094, 0.239175, 0.093984, 0.33632, -0.347149, -0.040987, 0.076181, 0.078785, 0.296223, 0.114441, -0.018669, 0.085716, 0.128029, 0.024895, 0.384295, 0.226944], [-0.172499, 0.201149, -0.12692, -0.077675, -0.054707, 0.030133, -0.08597, -0.074981, 0.034926, -0.063005, -0.011353, 0.026038, 0.341973, 0.080681, 0.048877, -0.03095, 0.041761, 0.129174, 0.096445, -0.106036, -0.03869, 0.056301, 0.03729, -0.230799, -0.108438, -0.120267, 0.058705, -0.046326, 0.141016, -0.307038, -0.008539, 0.102132], [-0.30874, 0.122602, -0.091942, -0.176653, 0.009631, -0.603021, 0.057087, -0.452463, 0.022764, 0.020523, -0.06594, -0.126327, -0.280466, -0.019359, -0.061725, -0.647159, -0.00955, -0.577331, -0.575384, -0.334436, 0.092242, -0.006671, -0.014386, -0.059326, 0.010397, -0.255633, 0.168478, 0.159946, -0.169314, -0.14761, -0.293659, 0.179304], [-0.05648, 0.256097, 0.005619, -0.279361, 0.089077, 0.083604, 0.150143, -0.028329, 0.14546, -0.032026, 0.139692, 0.123017, 0.111064, 0.18893, -0.128602, -0.048442, -0.001699, 0.127085, -0.231055, -0.09628, 0.201077, 0.219859, 0.093969, -0.03029, 0.080372, 0.019794, 0.015788, 0.166242, -0.077091, -0.147739, 0.232772, 0.121656], [0.040967, -0.443767, -0.044812, -0.281446, 0.051656, -0.570508, 0.118104, 0.014941, -0.112852, -0.141594, -0.074989, -0.23247, -0.371309, 0.12868, -0.189521, -0.10382, -0.222813, -0.524961, -0.269858, -0.077428, 0.105552, 0.064122, -0.24844, 0.088348, -0.217617, 0.119115, 0.052155, 0.138689, -0.210779, -0.150424, 0.083426, 0.079081], [-0.001017, 0.154577, -0.378733, 0.264111, -0.121349, 0.196014, 0.007534, -0.069226, 0.294748, 0.30076, -0.013855, -0.411037, 0.46946, 0.167446, -0.039578, 0.079088, 0.446601, 0.020559, 0.143959, -0.102105, 0.293959, 0.504754, 0.094118, 0.185833, 0.405638, 0.075462, 0.090348, 0.082176, -0.312333, -0.237387, 0.082768, 0.354314], [0.073996, -0.126819, -0.01494, 0.183651, 0.0233, -0.609827, -0.131819, -0.667316, 0.013325, -0.028922, -0.019152, -0.269679, -0.267179, -0.035575, 0.107139, -0.116182, 0.054269, -0.019204, -0.289296, -0.125837, -0.010229, 0.060227, 0.132371, 0.017737, 0.030378, 0.185726, 0.053665, 0.172587, 0.041088, 0.064065, 0.007924, 0.072781], [0.099474, -0.030607, -0.15911, -0.04752, 0.011531, -0.051406, -0.156833, 0.363159, -0.081774, -0.19413, -0.193407, 0.103313, 0.096815, 0.082228, -0.098541, 0.407857, 0.036698, 0.091699, 0.222745, -0.278032, 0.09703, 0.194783, -0.069935, -0.180194, -0.122271, 0.158722, -0.024049, 0.099764, 0.040065, -0.101913, -0.02495, 0.054322], [-0.028385, -0.115735, -0.058767, 0.002227, 0.01609, -0.377518, -0.12525, -0.416426, -0.052892, -0.27848, -0.026283, 0.206064, 0.316856, -0.255096, -0.161742, -0.062246, -0.174519, -0.259998, -0.203974, -0.75314, -0.301215, -0.16969, -0.132617, -0.086809, -0.638055, -0.118255, 0.238888, -0.074985, -0.300927, -0.248415, -0.549363, -0.337867], [0.047392, -0.073992, 0.163539, -0.022748, -0.041562, 0.13991, -0.141728, -0.201769, -0.258168, 0.049751, -0.150969, 0.026638, -0.016868, -0.006654, -0.060676, 0.077845, -0.133756, 0.069084, -0.161041, -0.23662, 0.079394, -0.0603, 0.26858, -0.085705, -0.126266, 0.068624, -0.232869, -0.135931, -0.219268, -0.002002, -0.304333, -0.104351]], [0.018322, -0.282731, 0.025362, 0.055073, 0.213703, -0.140983, 0.006292, -0.235134, -0.240989, -0.059192, -0.342397, -0.156846, -0.203134, 0.204008, -0.211511, -0.00092, -0.02549, -0.016016, -0.14921, -0.382569, -0.005741, 0.022687, 0.001789, -0.000141, -0.382978, -0.306147, -0.063984, 0.234251, -0.205727, -0.118944, -0.330138, -0.065145]),
    ([[0.089433], [-0.174941], [-0.173991], [-0.160263], [0.107501], [0.066576], [-0.040841], [0.272119], [-0.174014], [-0.116571], [-0.267749], [-0.150556], [0.456674], [-0.071503], [-0.0363], [0.099045], [-0.139896], [0.176243], [0.198657], [-0.261253], [-0.139801], [-0.128795], [0.149921], [-0.178854], [-0.204346], [0.038892], [-0.044906], [-0.132485], [-0.267691], [0.199724], [-0.140556], [-0.255351]], [0.086613]),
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

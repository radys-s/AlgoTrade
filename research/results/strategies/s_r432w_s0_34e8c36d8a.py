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
SEQ_WI = [[-0.996571, -0.050732, -0.225149, 0.377503, -1.08961, -0.652456, 0.026361, -0.164958, 0.49013, -0.080118, -1.096389, -0.730363, -0.757323, -0.243596, -0.182862, -0.220516, -0.144307, 0.462099, 0.031762, -0.63181, -0.091137, 0.119873, -0.422319, -0.359768, -0.245762, -0.081152, -0.214767, 0.356142, -0.210709, 0.142225, 0.018302, -0.128724, 0.228199, 0.037611, -0.200744, 0.251932, -0.318099, -0.067573, 0.500994, -0.486233, 0.093828, -0.118299, -0.20948, 0.153036, -0.219048, 0.081168, 0.285919, -0.484054], [0.078448, -0.544445, -0.110754, 0.041446, 0.251667, 0.116476, -0.100657, 0.10154, -0.077651, -0.192042, -0.442232, 0.003949, 0.141217, -0.470844, 0.271701, -0.937397, -0.293982, -0.06798, -0.952786, 0.442149, -0.136804, -0.271133, -0.061531, 0.106505, 0.17096, -0.433707, 0.208847, -0.178202, 0.034985, -0.026601, 0.111344, 0.089335, 0.081102, -0.192235, 0.760624, 0.11379, -0.152326, -0.055656, 0.09695, -0.154678, -0.047841, -0.774651, -0.255109, -0.567648, -0.217323, -0.018576, -0.234232, 0.039678], [-0.272318, 0.314547, -0.788027, -0.091335, 0.144217, 0.108012, 0.504309, 0.514139, -0.150355, -0.003047, 0.237778, -0.522025, -0.088334, -0.491061, 0.122796, 0.339661, 0.703063, 0.486315, -0.213324, 0.155681, 0.411935, -0.334864, -0.192875, -0.086882, -0.166494, 0.265349, -0.469006, 0.292349, 0.51693, 0.447148, -0.297238, -0.318242, 0.400462, 0.20278, -0.252612, 0.121148, -0.02982, 0.044372, -0.247665, 0.029148, 0.22455, 0.141436, 0.042786, -0.305021, 0.590457, -0.031467, 0.342285, -0.157808], [-0.137417, -0.19303, -0.642731, 0.347952, -0.223618, 0.455839, 0.28999, -0.283756, -0.127829, 0.00689, -0.01771, -0.212433, 0.190701, -0.498455, 0.216114, -0.054115, -0.131032, 0.141157, -0.347683, 0.102737, 0.319721, 0.386968, -0.625497, -0.125125, 0.173687, -0.394875, -0.303565, 0.130998, 0.111739, 0.243183, -0.229385, 0.154053, 0.097398, 0.388656, 0.206684, -0.18114, 0.175423, -0.127325, 0.096371, 0.11482, -0.044449, -0.145481, 0.242909, -0.319419, 0.244723, 0.314658, -0.280231, 0.077021], [-0.73808, -0.298422, 0.272067, 1.009921, 0.248475, 0.732336, -0.495137, -0.156166, 0.119048, -0.919861, 0.764679, -0.670628, -0.132812, 0.021319, 0.388638, 0.501624, -0.059993, 0.42912, 0.385386, 0.144412, 0.716161, -0.595648, -0.522628, -0.378699, 0.507261, -1.845277, 0.407577, -0.459401, -0.085965, -0.31082, -0.939278, 0.41036, 0.65402, 0.01688, 0.005355, -0.436255, -0.004271, -0.26588, -0.101561, 0.243395, -0.348244, -1.432011, -0.915298, 0.715696, -0.036183, 0.202848, -0.833295, 0.015052], [-0.372943, -0.757567, 0.904273, -0.178714, -0.882379, -1.056446, 0.442436, -0.590858, 0.701229, -0.976733, -0.201617, -0.069047, -0.89901, -0.427421, 1.091001, 0.049804, -0.908625, -1.743703, 1.416189, 0.318647, -0.322895, 0.21394, 0.066075, -0.117396, 0.209324, 0.050323, -0.311622, 0.089864, -0.479911, 0.450822, -0.029448, -0.397042, -0.836345, -1.620775, 0.387036, -0.109322, 0.057964, -0.153423, -0.028584, 0.663342, -0.204674, -0.049958, 0.053706, 0.139225, -0.875042, -0.153835, 0.455748, 0.503612], [-0.080652, -0.250103, -0.213855, 0.014356, -0.374775, -0.143329, 0.213582, 0.439741, -0.983205, 0.586949, -0.244487, 0.238643, -0.025269, -0.463562, -0.092312, -0.001611, 0.365534, -0.17837, 0.013346, -0.100552, -0.11696, -0.056524, -0.195262, -0.259849, 0.093798, 0.20053, 0.23722, 0.472802, -0.602574, 0.417957, -0.147543, 0.162608, 0.066952, -0.137376, -0.040918, -0.202214, 0.017588, 0.503564, -0.48625, 0.124143, 0.165702, 0.240204, 0.20507, -0.249175, -0.224417, -0.536623, -0.511263, 0.175582], [0.399782, 0.028328, -0.211606, 0.302053, -0.357722, -0.080073, 0.150577, 0.266008, -0.370411, -0.016959, -0.476083, -0.092668, -0.094754, -0.675516, -0.003741, -0.519055, 0.412511, -0.197671, 0.261777, -0.142909, -0.083701, 0.121355, -0.125836, -0.138659, -0.176924, 0.366984, 0.057946, -0.02927, 0.133026, -0.026875, -0.302681, -0.101724, 0.398514, -0.030403, -0.325995, 0.05828, -0.130156, 0.115662, 0.137402, 0.121659, -0.15611, -0.009985, -0.00963, -0.347418, -0.00563, -0.139948, -0.066347, 0.166157], [0.475922, 0.373718, -0.092897, 0.535976, -0.318856, 0.183918, -0.062069, 0.247949, -0.799415, 0.087156, -0.320693, 0.025214, 0.122854, -0.739246, 0.068951, -0.229698, -0.144809, -0.205313, 0.140414, -0.363349, 0.330868, -0.069213, -0.092723, -0.07175, 0.159509, 0.373755, 0.341139, 0.330437, -0.364913, 0.020106, -0.794225, 0.2014, 0.229126, -0.31689, -0.258836, -0.234076, -0.2394, -0.04647, 0.005711, 0.030755, 0.001294, 0.202045, 0.021453, -0.431527, -0.158274, 0.302742, 0.203353, 0.107409], [-0.214342, -0.714328, -1.16919, 0.5257, 0.435668, -0.100701, -0.062996, 0.137112, 0.213175, 0.095269, -0.151736, -0.306846, 0.045591, -0.224354, -0.658773, -0.907379, 0.08082, -0.752458, 0.165436, 0.277988, -0.299169, -0.508245, 0.644779, 0.30132, -0.031761, -0.09019, -0.138887, -0.324675, 0.228607, 0.393218, 0.359895, 0.413235, -0.666746, 0.221129, -0.150332, 0.05348, 0.018569, 0.032751, 0.339147, -0.164163, -0.376603, -0.125074, -0.069235, 0.197497, -0.10012, 0.154588, -0.556519, -0.126592], [-0.253227, 0.615763, -0.219487, 0.602133, -0.221481, 0.023422, 0.125191, 0.197948, 0.288312, 0.230616, -0.10915, -0.018608, 0.172945, 0.019444, -0.450314, 0.131739, 0.274486, -0.003969, 0.108511, -0.324771, -0.15602, 0.370243, 0.228391, 0.277676, -0.598034, -0.277944, -0.627753, -0.571122, -0.360901, 0.096835, -0.057422, -0.480776, 0.104411, -0.051328, 0.390324, -0.090801, -0.070672, 0.039487, 0.356491, -0.051047, 0.042725, -0.042279, -0.003633, 0.329221, -0.109831, 0.065414, -0.056504, 0.103013], [0.092732, -0.139576, -0.906994, 0.223894, -0.169863, -0.752757, 0.019521, -0.231138, 0.704596, -0.088278, -0.161207, 0.212813, 0.141906, -0.038893, -0.075855, -0.163109, -0.007208, -0.038721, -0.20422, -0.438859, 0.481194, -0.085653, -0.152138, -0.333685, -0.068679, 0.033523, -0.338108, -0.438358, -0.084289, 0.253763, -0.092267, 0.205028, -0.074695, -0.158449, 0.275436, -0.08671, 0.108963, 0.274135, -0.042524, 0.028875, 0.133066, 0.025062, -0.169488, 0.134972, 0.10324, -0.142346, -0.061986, -0.000334], [-0.22711, 0.217616, 0.629562, 0.819319, 0.16777, -0.270463, 0.187426, -0.210698, -0.447437, -0.149012, -0.157519, -0.07488, 0.000865, -0.031992, 0.119694, 0.281872, 0.257154, 0.659171, 0.085347, -0.329402, -0.576486, 0.401991, 0.251486, 0.112392, 0.091928, -0.046735, -0.129335, 0.080456, 0.214862, -0.034001, -0.116229, -0.61009, -0.039782, -0.146633, -0.102656, -0.171909, -0.154666, -0.106167, 0.101003, -0.028426, -0.035285, 0.011561, 0.223375, -0.117689, 0.12625, -0.083214, -0.072847, -0.225915]]
SEQ_BI = [0.197739, 0.360597, 0.206202, -0.256223, 0.178007, 0.170863, 0.29749, 0.214145, -0.282148, -0.204679, -0.064706, 0.134561, 0.28715, 0.108101, 0.259106, 0.093253, 0.86423, 0.876327, 0.538192, 0.330024, 0.853485, 1.157545, 1.064679, 0.92388, 1.216243, 0.403408, 0.674048, 0.30475, 0.758847, 0.254113, 0.389186, 0.413467, -0.394784, -0.001271, 0.027679, 0.204805, -0.289026, -0.423558, -0.245362, 0.026993, 0.279063, 0.019296, -0.206483, -0.261949, 0.043314, -0.387119, -0.391149, 0.414347]
SEQ_WH = [[-0.085438, -0.650389, 0.180343, -0.009347, 0.313173, -0.141892, -0.155174, 0.150198, 0.525564, -0.242166, -0.128796, 0.394751, 0.571602, 0.146219, 0.205016, 0.413854, -0.577275, -0.144395, -0.2298, 0.444876, -0.378644, -0.566806, 0.212008, 0.409102, -0.747869, -0.204199, -0.460164, 0.119614, -0.089558, 0.004832, -0.387603, -0.23767, 0.934299, -0.338591, -0.160952, -0.375585, 0.654168, 0.574095, -0.412789, 0.240367, 0.415061, -0.249537, 0.227464, -0.018974, 0.539599, -0.359689, 0.269854, -0.652891], [-0.143471, -0.097819, 1.116543, -0.034553, 0.527256, 0.030573, -0.696712, -0.51453, -1.400781, 0.560213, -0.02486, 0.45061, 0.39486, -0.335873, 0.062289, -0.194247, -0.336469, 0.333575, -0.396138, 0.696041, 0.138762, 0.494651, 0.81598, 0.214618, 0.766922, 0.192732, 0.148355, 0.4189, -0.615112, -0.677755, 0.437027, 0.503991, -0.121616, 0.504099, 0.102201, -0.544339, 0.106417, 0.059253, 0.227629, -0.540525, -0.670362, 0.657503, -0.096314, -0.676468, -0.13153, -0.852714, -0.064294, -0.046752], [0.164842, 0.135793, 0.913303, 0.738852, 0.498906, 0.124864, 1.281522, 0.790802, 0.209277, 0.233278, -0.948333, 0.738118, 0.180795, -0.393139, 0.629203, 0.797005, -0.514751, 0.872654, 0.515839, 0.196492, -0.393886, 0.50764, -0.859668, 1.345712, 0.560269, 0.3286, 1.401356, 0.894606, 0.264036, -0.091888, -0.551495, 0.653652, -0.074069, 0.573126, 1.066016, 0.061872, 0.69941, -0.314377, 0.80325, 0.109763, 0.575798, 0.196609, 0.57445, 0.25584, -0.3604, -0.150501, -0.114234, 0.07033], [-0.761003, -0.267738, -0.292874, -0.045907, -0.898463, -0.504525, -0.282138, -0.49275, 0.432997, -0.447429, -0.903671, -0.889316, -0.779182, 0.032258, -0.196848, -0.245576, -0.604536, -0.062683, -0.188368, -0.128567, -0.599629, -0.453805, 0.087485, -0.002288, 0.007472, -0.088756, 0.169323, -0.00505, -0.532362, 1.061633, -0.449321, 0.805374, -0.175487, -0.25107, 0.804054, 1.124579, -0.194448, -0.552902, -0.375799, 0.507428, 0.53697, 0.003462, -0.448596, -0.055235, -0.597685, -0.201161, -0.069148, 0.234905], [0.990484, -0.68572, 0.106921, 0.201242, 0.129177, 0.475332, -0.07801, -0.068061, 0.280727, 0.234824, -0.766483, 0.31205, 0.248129, 0.2868, 0.019913, 0.191804, -0.491383, -0.038685, 0.024317, 0.554636, -0.032103, -1.125417, 0.354006, -0.123445, -0.284055, -0.331185, 0.023124, -0.2149, -0.415791, 0.074772, 0.30939, -0.10903, -0.034156, -0.21181, -0.036552, 0.159468, 0.168044, 0.718449, 0.046521, 0.044911, 0.205745, 0.122067, 0.090006, -0.394396, 0.541766, -0.443338, -0.154004, 0.033074], [0.353159, -0.124041, -0.222101, -0.005937, 0.242604, 0.125296, -0.001975, 0.076595, 0.780774, 0.157427, 0.01567, 0.053465, -0.035359, -0.294333, 0.245743, 0.181356, -0.733674, -0.14323, -0.681612, 0.410961, -0.071311, 0.548942, -1.108217, -1.069515, -0.911975, -0.461614, -1.029302, -0.035173, -0.763553, -0.331826, -0.74854, -0.966645, 0.311603, -0.072806, -0.242476, -0.355541, 0.086716, 0.751273, -0.144565, -0.417059, 0.639417, -0.120067, -0.080378, 0.047316, 0.157849, 0.336343, 0.279955, -0.453924], [-0.656101, -0.438577, 0.286889, -0.273215, -0.219557, -0.499789, 0.684529, -0.045107, -0.460375, 0.135876, -0.224017, 0.843793, -0.363096, -0.509697, -0.59932, -0.390155, -0.390473, -0.009731, 0.236946, 0.431535, -0.675776, -1.047462, -0.484108, 0.086744, 0.298278, 0.155537, 1.045827, -0.017052, -0.290222, -0.071244, -0.872368, -0.442966, -0.515387, 0.184486, -0.537423, -0.145231, -0.239622, -0.254454, 0.802462, 0.203643, -0.342838, -0.135502, -0.068616, -0.056731, -0.468015, -0.212364, -0.158782, -0.059234], [0.261657, 0.494027, 0.00284, 0.430596, -0.105937, -0.373638, -0.368484, 0.185073, 0.481538, -0.006726, 0.617727, -0.297355, 0.001106, 0.004788, 0.533677, 0.100898, -0.49143, 0.518428, 0.151401, -0.424995, -0.570347, -0.863157, -0.037482, 0.018927, 0.784514, 0.506424, 0.040268, 0.651116, 0.247032, -0.072248, 0.436896, 0.026924, -0.069281, 0.04225, -0.148311, 0.137843, 0.424699, -0.32936, -0.954565, 0.466714, 0.693501, 0.161646, 0.491241, 0.245702, -0.074973, 0.589657, 0.108866, 0.119848], [0.354818, 0.574706, 0.056554, 0.241318, -0.78147, -0.044042, 0.947684, 1.011312, 0.912031, -0.103209, -0.227328, -0.541349, -0.447096, 0.569865, 0.205475, -0.073434, 0.319282, 0.545398, -0.670033, -0.284783, 0.471575, 0.572018, 1.311623, 0.505618, 0.463746, 0.099802, -0.010292, 0.050456, -0.085344, 0.189215, 0.290176, 1.348365, 0.494212, -0.593409, -0.300045, 0.632281, -0.217374, -0.369682, -0.424462, 0.167469, 0.686421, -0.356831, 0.274449, 0.028387, 0.068986, 0.690312, -0.177421, 0.128248], [0.651078, -0.632096, -0.229109, 0.218871, 0.113879, 0.2933, -0.255156, -0.39885, -0.31502, 0.385752, -0.024965, 0.62381, 0.359321, -0.724492, -0.145071, 0.221874, 0.112094, -0.453078, 0.119074, -0.307369, -0.107577, 0.460848, 0.242919, -0.284854, 1.086498, -0.352765, 0.31858, 0.347344, -0.050161, 0.129787, -0.248047, -0.082919, -0.321208, 0.522375, 0.523779, -0.131634, -0.203607, 0.259227, 0.1482, -0.521244, -0.453565, 0.48351, 0.373601, 0.296441, -0.198385, 0.13226, 0.497222, 0.059833], [1.047617, -0.310033, -0.851362, 0.357893, 0.604583, 0.901781, 0.39161, 0.151228, -0.912906, 0.568514, 0.432293, 0.765029, 0.25082, 0.504244, 0.541763, 0.22045, 0.102841, -0.611985, 0.855836, 0.187526, -0.283636, -0.738666, 0.368252, 0.386096, -0.178123, -0.612183, 0.553756, 0.491824, 0.478583, -1.411815, 0.779753, -0.039154, 0.516311, -0.046567, -0.561466, -0.020934, -0.254168, -0.228141, -0.162305, 0.382058, -0.106213, 0.235011, 0.213027, 0.02486, -0.300994, -0.315644, 0.325058, -0.776512], [-0.345658, -0.582875, -0.379718, 0.545547, 0.101996, -0.412729, 0.078053, -0.167306, 0.671843, 0.514237, 0.035598, -0.039928, -0.082416, -0.233669, -0.349526, 0.412681, -0.130657, -0.642706, -0.131548, -0.588236, -1.249477, -0.423991, -0.644328, -0.475485, -0.301099, -0.465541, -0.207172, -0.218587, -0.43076, 0.060896, -1.039458, -0.518845, -0.14717, 0.274863, -0.493184, -0.415751, -0.210413, 0.195641, 0.067252, 0.22157, 0.11442, 0.429519, 0.005414, 0.407671, -0.035513, 0.356544, 0.295206, 0.02117], [0.259905, 0.260398, 0.054901, -0.360316, -0.338956, 0.029518, -0.338177, 0.1508, -0.210854, -0.186853, 0.179755, 0.170801, 0.407406, -0.03051, 0.297789, -0.00995, -0.191769, 0.044783, 0.75742, 0.444469, 1.147616, 1.555858, 0.574175, 0.630406, 0.1249, -0.396318, 0.269164, 0.01876, 0.152177, -0.00296, -0.096125, -0.095685, 0.377347, 0.029935, 0.169528, 0.056673, 0.115938, 0.231848, -0.152621, -0.557694, 0.677157, 0.056718, -0.229697, -0.288493, 0.261674, -0.261564, -0.178443, -0.343006], [-0.449454, 0.770207, -0.183752, 0.340342, -0.549312, 0.314159, 0.282835, 0.399394, 0.975053, 1.17258, -0.998964, -0.866118, -0.07283, 0.579695, 0.647573, 0.372456, -0.651397, -0.4016, -0.269024, -1.027499, -0.341637, 0.749971, 0.094566, 0.372722, -1.022626, 0.094642, 0.470425, -0.11211, -0.110974, -0.273487, 0.736407, -0.406304, -0.110184, -0.240859, -0.270243, 0.266473, -0.329134, 0.195695, 0.204497, -0.254233, 0.252597, 0.436791, 0.309956, 0.863375, 0.013633, 0.207359, -0.502385, 0.301556], [-0.165761, -0.503707, -0.389034, -0.034652, -0.111507, 0.106515, -0.389992, -0.266093, 0.126673, 0.287279, 0.032987, 0.292411, -0.006061, -0.126921, 0.473216, 0.051208, -0.422688, -0.940359, -0.436492, -0.267515, 0.029207, -0.411602, -0.589761, -0.800476, -0.493912, -0.285888, -1.240648, 0.07174, -0.142477, -0.333401, -0.702045, 0.03626, 0.177536, 0.066923, 0.35988, 0.101467, -0.347034, 0.236179, -0.379672, 0.371862, 0.290091, -0.103201, 0.581565, 0.400594, -0.249607, 0.132087, 1.05989, 0.028076], [0.576646, 0.441464, -0.632996, -0.270077, -0.549451, -0.020774, 0.993828, 0.64621, 0.284688, -0.227655, 0.010351, -0.300449, 0.118608, -0.188691, 0.240507, 0.072753, 0.244864, -0.059334, -0.034002, -0.553278, 0.392898, -0.459493, 0.094219, 0.421237, 0.342802, 1.355673, 0.095825, -0.102693, 0.442112, 0.499644, 0.642598, 0.326254, -0.328069, 0.636069, -0.314602, -0.324328, -0.641424, -0.569475, -0.505177, -0.396455, 0.036746, -0.182545, -0.123222, 0.102504, 0.204822, 0.251058, 0.355727, 0.683961]]
SEQ_BH = [-0.059123, 0.101643, -0.053437, -0.312325, 0.062963, 0.347669, 0.074815, 0.225743, -0.304561, -0.27922, 0.332775, 0.240334, 0.39741, 0.006237, 0.22069, -0.034139, 0.716478, 0.961517, 0.400741, 0.48903, 0.569917, 0.91462, 0.780805, 0.682522, 1.031035, 0.440611, 0.960954, 0.392011, 0.987252, 0.364332, 0.510189, 0.576079, 0.061894, 0.240536, 0.040118, -0.062193, -0.354798, -0.309043, 0.233183, 0.091622, 0.239423, 0.264537, -0.092467, -0.329795, 0.308423, 0.136897, -0.028347, -0.018656]
SEQ_HEAD = [
    ([[0.085979, -0.375699, 0.278835, 0.002875, 0.295688, -0.335046, 0.237165, -0.015316, 0.02792, -0.248366, 0.268507, 0.022026, -0.074747, 0.082715, -0.277375, -0.061734, -0.032438, -0.011252, 0.140127, 0.264817, -0.051555, -0.401492, -0.006836, 0.355856, 0.025763, -0.29882, 0.053464, -0.004493, -0.066312, -0.093728, -0.02823, 0.043366, -0.167488, -0.231958, -0.125112, 0.097108, -0.198132, -0.108828, 0.018319, 0.091024, 0.23169, 0.08429, -0.08139, 0.039426, 0.134236, 0.147281, 0.017075, -0.297403, -0.027369, -0.124465, 0.286046, -0.17819, -0.18345, 0.018774, 0.031858, 0.16526, -0.158241, -0.195927, -0.060558, 0.210926, 0.239889, -0.072874, -0.143909, 0.052508], [0.058773, -0.103405, 0.169714, -0.099233, -0.052358, -0.249735, 0.112978, 0.006805, 0.115575, -0.200317, 0.213742, -0.00357, 0.140137, -0.056237, -0.139908, 0.000918, 0.000536, 0.110135, 0.098252, -0.038771, -0.029418, 0.014279, 0.092213, -0.106171, -0.187559, -0.06952, -0.128029, -0.034706, -0.124215, -0.038446, -0.010497, -0.128389, 0.035584, -0.210666, 0.092179, -0.202706, -0.324747, 0.121436, 0.010826, 0.052269, 0.091819, 0.034298, 0.152088, -0.1489, -0.045331, -0.03209, 0.123434, -0.13098, 0.126593, 0.027711, 0.29951, 0.371453, -0.12213, -0.123163, 0.312171, -0.006154, 0.011635, -0.137041, -0.038012, 0.279303, -0.080407, 0.024371, -0.107916, -0.003681], [0.169917, 0.000648, 0.082649, -0.059431, -0.097061, -0.278201, 0.16517, 0.006091, 0.114965, -0.146495, 0.215272, -0.17026, 0.148438, -0.000833, 0.001357, -0.002776, -0.1296, 0.155665, 0.105553, 0.053231, 0.103621, -0.015254, 0.099092, -0.202921, -0.200374, 0.025112, -0.208917, -0.007511, -0.007831, -0.117326, -0.136567, -0.135729, 0.081594, 0.003087, -0.058015, -0.309545, -0.072642, 0.029292, 0.000848, -0.196218, 0.208603, -0.08678, 0.09793, 0.034441, -0.10593, -0.037108, 0.040399, -0.013983, 0.018725, -0.139183, -0.006027, 0.259185, -0.133494, -0.165982, 0.084193, -0.242972, 0.005912, 0.143493, -0.078078, 0.044394, -0.166012, 0.014532, -0.108435, -0.116037], [0.012783, 0.024756, -0.429758, -0.016171, -0.318245, 0.265356, -0.195259, 0.06374, -0.035517, 0.047669, -0.129958, 0.039151, 0.159593, 0.073428, -0.007529, 0.060383, 0.300345, -0.265736, 0.28017, -0.310499, 0.200998, 0.140203, 0.075996, -0.151508, 0.404266, 0.103814, 0.022301, -0.245798, 0.156002, 0.131136, -0.209277, -0.020023, 0.240824, -0.063684, 0.080039, 0.051835, 0.195103, -0.102971, -0.043056, -0.106869, -0.123787, -0.242688, -0.269819, -0.097198, 0.13084, -0.074965, -0.281185, 0.158308, -0.06921, 0.080739, -0.164653, -0.163031, -0.208084, -0.006214, 0.04116, 0.07278, 0.215238, 0.035114, 0.296505, -0.13753, -0.279748, 0.188799, 0.203616, -0.000812], [0.071644, 0.248786, -0.421144, 0.011799, 0.29547, 0.123639, 0.106142, -0.045122, 0.255016, 0.06127, -0.169773, 0.099634, 0.229758, 0.518068, 0.095743, -0.174262, -0.180066, 0.010798, 0.433105, 0.099622, 0.313138, 0.137382, 0.002971, -0.003712, -0.006359, -0.000989, -0.23802, -0.255984, -0.12342, -0.348762, -0.534461, -0.013929, 0.056569, -0.159898, 0.052008, 0.095988, 0.095527, 0.50981, 0.012113, 0.105523, -0.366158, -0.329494, -0.045875, 0.104172, -0.048689, -0.208619, -0.007447, 0.090263, -0.070597, 0.026437, -0.327075, -0.329697, -0.291869, 0.087134, -0.485615, -0.033634, -0.212655, 0.113403, -0.132834, -0.117569, -0.541779, 0.215848, 0.053507, 0.103926], [-0.316574, -0.093954, 0.099543, 0.039197, -0.16183, -0.031081, -0.267364, 0.270006, 0.018083, 0.058098, -0.049581, -0.120155, -0.114239, -0.181911, 0.074135, 0.143064, -0.095057, 0.079022, -0.114799, -0.029204, 0.115072, 0.07455, -0.132624, -0.187867, -0.068545, 0.18762, 0.016436, -0.017974, 0.010535, 0.20329, 0.040127, -0.060582, 0.286932, 0.074399, -0.052115, 0.012714, 0.204385, -0.085649, 0.09741, -0.248507, -0.015582, 0.026382, 0.214136, 0.073242, -0.050571, -0.061647, -0.181731, 0.166281, 0.115839, 0.067736, -0.185069, 0.101496, 0.149095, 0.084412, 0.294837, -0.234537, 0.043893, -0.0108, 0.005141, -0.072933, -0.059181, -0.058488, -0.041282, -0.033348], [-0.082962, -0.154776, -0.132916, -0.12681, -0.083483, -0.192617, 0.03748, 0.276966, 0.151436, 0.215424, -0.126734, 0.332059, 0.129092, 0.433738, 0.05283, -0.049888, -0.123519, -0.436963, -0.063555, 0.403513, -0.00443, 0.334659, 0.204542, 0.144908, 0.259387, -0.316663, 0.015048, -0.130151, -0.137761, -0.075958, 0.054326, 0.19068, 0.136107, 0.122269, -0.169983, 0.042611, -0.294296, 0.086012, 0.093117, 0.015917, 0.00332, -0.352508, 0.243454, 0.052122, 0.007567, -0.045787, 0.310006, -0.35212, 0.161527, 0.225268, 0.448762, 0.366197, -0.101398, -0.197852, -0.025268, -0.42983, -0.190081, -0.199833, 0.012238, 0.066053, 0.095312, -0.244859, -0.38312, 0.344176], [0.008795, 0.031977, -0.063465, 0.045883, -0.013953, -0.045093, -0.011126, 0.04653, -0.017032, 0.176942, -0.049445, -0.153161, -0.153133, 0.079381, -0.165441, 0.078521, -0.000314, 0.071496, 0.060685, -0.043427, -0.067606, 0.247113, -0.094936, -0.008342, -0.11964, 0.015478, 0.14194, 0.070421, -0.148523, 0.115467, 0.104705, 0.064828, -0.238771, 0.025438, 0.083515, -0.193311, 0.051263, 0.094647, 0.098949, -0.231109, -0.001332, 0.043723, -0.039353, -0.123752, -0.05376, -0.078552, 0.227486, -0.148294, -0.264954, -0.003382, -0.011314, -0.05833, -0.047967, -0.106159, 0.145677, -0.043915, -0.030149, 0.021807, -0.180693, 0.052026, 0.008008, -0.314806, -0.04127, -0.035737], [-0.113627, -0.20734, 0.099003, -0.65354, 0.04999, -0.135298, 0.102901, -0.128916, 0.234353, -0.275365, -0.080301, 0.294206, 0.273927, -0.163375, -0.072305, -0.065944, 0.07707, -0.181492, 0.156345, -0.158583, 0.078904, 0.031611, -0.053199, -0.341956, -0.262396, 0.038928, -0.340807, -0.304645, -0.445992, -0.044968, -0.143072, -0.212651, -0.391125, -0.04795, 0.27964, -0.182932, 0.328817, 0.098099, 0.485002, -0.056884, 0.181612, 0.052856, 0.136628, -0.355529, -0.373297, -0.187301, 0.137231, 0.354427, 0.158425, -0.058295, -0.140008, -0.163244, -0.052148, -0.191623, -0.078883, 0.267218, 0.199327, 0.176585, 0.161789, 0.173559, -0.294205, -0.33844, 0.303741, -0.134482], [-0.52896, -0.263553, -0.062351, 0.171695, -0.140952, -0.263581, 0.10495, -0.053395, -0.075831, 0.14631, -0.463407, 0.069053, -0.095966, -0.466435, 0.121492, -0.360499, 0.071554, 0.017201, -0.145877, -0.002417, 0.272874, -0.153119, -0.374664, -0.113637, 0.043553, -0.17497, -0.339454, -0.090405, -0.146629, 0.079241, 0.268394, 0.311754, 0.033206, -0.118766, -0.0434, -0.349564, -0.019456, 0.163376, 0.04526, 0.001511, -0.307246, -0.407543, -0.009887, -0.037882, 0.182656, -0.041571, -0.09317, 0.18169, 0.093193, -0.10824, -0.034141, -0.029371, -0.186017, 0.192683, 0.069242, -0.008203, -0.33148, -0.116214, -0.069052, 0.023327, -0.148439, 0.039836, 0.017495, 0.047195], [0.243657, -0.001144, 0.200988, -0.068153, 0.10021, -0.256534, 0.054119, 0.03086, -0.226468, -0.139917, -0.183577, 0.104696, -0.144709, 0.072695, -0.116032, -0.093095, 0.285611, -0.069296, 0.001568, -0.031195, -0.03468, -0.068885, 0.058931, -0.049696, 0.006168, 0.161441, 0.213827, 0.124433, 0.009437, 0.258801, 0.102338, 0.251519, -0.040762, 0.027348, 0.168522, -0.067025, -0.108386, 0.002804, 0.138848, 0.038212, 0.044447, 0.126734, 0.01284, 0.016719, -0.054391, 0.026676, -0.13027, 0.046627, 0.086875, -0.041668, -0.100095, 0.0896, -0.01708, 0.171712, 0.036328, 0.171737, -0.04446, -0.070945, 0.148861, -0.041804, 0.012514, 0.028723, 0.114877, -0.043036], [0.182892, -0.136998, -0.123284, -0.331894, -0.021902, -0.428529, 0.167131, 0.079324, 0.1538, -0.426151, 0.305138, 0.532086, 0.039167, -0.273509, 0.332564, -0.630045, -0.118343, 0.190581, 0.119578, 0.147349, 0.485523, 0.028382, 0.196913, -0.436914, 0.098348, -0.282222, -0.055135, 0.021602, -0.096726, 0.068235, -0.239687, -0.348798, -0.112725, -0.119597, -0.078492, -0.277805, 0.152411, 0.025746, 0.081733, -0.012197, 0.683307, 0.350926, 0.138275, -0.128187, -0.350917, 0.238376, 0.350446, -0.311603, 0.095964, -0.240957, 0.213744, 0.113883, -0.396688, -0.306683, 0.202118, -0.113844, -0.06007, 0.852135, -0.213418, 0.35122, -0.101226, -0.515454, 0.199557, -0.070041], [0.079683, 0.248425, 0.08959, -0.001242, -0.084306, 0.073091, 0.05852, 0.184415, -0.090471, -0.096803, 0.135476, 0.745493, 0.191999, 0.079896, -0.072172, 0.020527, 0.106114, 0.083712, -0.124235, -0.118607, -0.168644, 0.18348, 0.027922, -0.070732, -0.02538, 0.047402, -0.137419, 0.387772, -0.11394, -0.04006, -0.021251, 0.119424, 0.007902, 0.064091, -0.067894, -0.066133, -0.133986, -0.014676, -0.06205, -0.075378, -0.035818, 0.276197, 0.075157, 0.167999, -0.012275, 0.318821, 0.044599, 0.375193, 0.086392, 0.024142, -0.020307, -0.020606, 0.070586, 0.012336, -0.011479, 0.136565, -0.094414, 0.31961, 0.235074, 0.305771, -0.175542, 0.183242, -0.058943, 0.031321], [-0.421158, -0.007315, -0.096058, 0.619257, -0.193885, -0.088224, 0.099607, 0.342128, 0.144787, -0.162542, -0.069893, 0.28469, 0.234769, 0.227977, -0.008993, 0.255654, -0.147602, 0.108438, 0.034221, -0.000626, -0.24649, -0.106621, 0.033594, 0.269262, -0.017932, -0.139486, -0.250477, -0.030809, 0.026091, -0.267475, -0.171086, 0.10004, -0.018046, 0.006555, -0.089434, 0.08742, -0.061668, -0.140173, -0.148117, -0.188312, 0.144383, 0.165677, -0.087158, 0.322378, -0.053917, 0.098284, 0.208418, 0.063015, 0.153323, 0.060455, -0.050459, 0.199557, -0.128845, -0.131686, 0.105299, 0.117257, 0.006938, 0.070895, -0.111235, 0.524175, -0.075967, 0.116351, -0.13778, 0.025595], [0.078394, 0.136011, -0.048184, 0.166915, 0.014358, 0.137932, -0.01798, 0.00262, 0.07316, -0.200739, -0.177537, -0.15023, -0.26651, -0.005208, 0.207899, -0.017143, 0.2931, -0.595981, -0.066976, 0.056872, 0.125724, -0.259404, 0.145577, -0.144187, 0.100796, 0.107882, -0.096298, -0.006012, -0.48035, 0.025442, 0.099757, 0.185104, -0.032845, 0.045043, -0.071899, 0.393916, 0.389006, -0.034938, 0.49539, -0.292298, 0.080831, 0.090437, -0.06409, 0.000776, 0.273727, -0.17909, 0.084685, -0.065837, 0.236471, 0.118521, -0.095857, -0.029578, -0.041388, -0.42639, 0.090939, 0.617251, 0.073609, -0.092961, 0.467426, -0.037707, 0.081728, 0.034731, 0.071517, -0.044358], [-0.186036, -0.009693, 0.198458, 0.169206, 0.189449, -0.17855, 0.239513, 0.044534, 0.023755, -0.240753, -0.284578, -0.206917, 0.174929, 0.179743, 0.032764, 0.220022, -0.244746, 0.023774, -0.08901, 0.021133, 0.124117, -0.397853, -0.261704, 0.128123, -0.166496, -0.061701, 0.270034, 0.090597, -0.348067, -0.078068, 0.022196, 0.031754, -0.162167, -0.045348, 0.337918, 0.123965, -0.442523, -0.232255, -0.335992, 0.035535, -0.095826, -0.116401, 0.132414, -0.152872, -0.106443, -0.234586, -0.040325, 0.04741, -0.086749, -0.126107, 0.049723, 0.594949, 0.054275, 0.254242, 0.033043, 0.001373, 0.320421, 0.024892, 0.152368, -0.527532, 0.27515, 0.29061, 0.208006, -0.176485], [-0.09007, 0.198459, -0.131766, -0.393587, 0.107054, -0.136181, 0.212361, 0.093846, -0.051959, -0.167431, 0.078165, -0.046957, 0.34654, -0.230672, 0.05617, -0.117528, -0.185709, 0.426161, 0.132418, 0.126575, 0.181475, -0.397634, -0.012891, 0.477103, -0.113857, -0.151152, 0.223443, -0.170855, 0.105708, 0.042936, -0.133082, -0.211913, 0.020088, -0.40782, -0.414953, 0.222235, -0.26179, -0.002205, -0.274671, 0.163414, 0.205015, 0.150004, 0.033489, 0.103364, 0.041206, 0.129984, -0.029008, 0.38805, -0.275959, -0.37657, -0.225638, 0.017629, 0.008533, 0.316749, -0.085236, 0.003762, 0.501796, 0.367883, -0.182485, 0.007251, -0.243178, -0.221358, 0.24866, -0.440186], [0.073461, 0.085488, 0.190982, 0.023893, -0.168124, 0.110684, 0.310676, -0.058438, 0.142955, -0.122862, -0.042933, 0.115495, -0.057471, -0.126179, -0.268805, 0.033695, 0.14652, 0.221498, 0.008102, -0.143424, -0.161895, -0.094132, 0.155091, 0.162168, 0.056958, -0.14618, 0.360263, -0.182828, -0.077825, -0.053809, 0.102794, 0.119852, 0.120618, -0.155811, 0.105609, -0.240945, 0.2939, -0.200469, 0.184357, -0.078907, 0.048536, 0.061659, 0.040464, 0.020647, 0.067463, -0.117813, -0.143338, 0.012131, -0.075148, -0.079871, 0.072259, -0.02773, -0.104841, -0.090669, 0.093218, 0.117634, 0.24275, 0.011966, 0.056918, -0.206393, -0.121895, 0.136178, 0.137246, -0.255498], [0.03038, 0.026561, -0.050981, 0.195032, 0.096427, -0.074925, 0.036728, 0.265242, -0.286958, 0.138465, 0.323907, -0.072957, -0.131141, 0.138809, -0.013828, 0.038125, -0.205778, 0.073279, -0.007181, -0.000243, 0.106764, -0.083104, -0.001574, 0.138424, -0.18696, 0.257542, -0.064185, 0.020825, 0.006781, -0.109748, 0.071062, -0.045936, -0.028674, -0.055521, 0.140902, 0.053919, -0.136302, 0.139199, -0.19096, 0.064319, 0.195059, -0.102801, -0.015321, -0.016843, -0.089283, 0.338489, 0.098595, -0.024542, -0.044423, -0.07407, -0.137072, 0.063639, 0.125637, 0.149817, 0.043119, -0.16173, 0.05738, -0.253606, -0.045785, -0.152803, 0.022085, 0.062772, -0.242392, -0.153894], [0.139085, 0.210181, -0.124425, -0.089206, 0.02413, 0.110925, 0.073525, 0.156645, -0.044978, 0.071209, -0.126358, 0.53672, 0.030687, 0.070286, -0.279027, -0.280654, -0.347473, -0.101382, 0.18669, -0.316416, 0.173627, -0.170309, 0.072585, 0.188488, -0.101608, -0.234243, -0.119621, 0.323223, 0.151487, -0.072261, 0.072162, -0.012525, 0.421384, -0.213657, -0.497163, 0.0699, -0.411251, -0.056057, -0.258184, 0.180292, -0.225751, -0.428774, 0.489451, 0.265242, -0.640987, -0.127081, 0.373884, 0.025853, 0.255961, -0.030956, 0.36221, 0.213004, -0.316346, 0.402006, -0.22837, -0.534403, -0.087718, 0.058579, 0.183295, -0.117912, -0.245974, -0.28502, 0.138457, 0.340941], [-0.093949, -0.084005, 0.355886, -0.07075, -0.209152, -0.055653, 0.074906, 0.03612, 0.370066, -0.093372, -0.179018, -0.34972, -0.189151, -0.438377, -0.039082, 0.0741, -0.256179, 0.031952, -0.343575, -0.052053, -0.127837, 0.096438, -0.168641, -0.08585, -0.130393, 0.062553, -0.072797, -0.106369, 0.089248, 0.030058, 0.07272, -0.18785, -0.161652, 0.104748, -0.081424, -0.035296, 0.367896, -0.029319, 0.096432, 0.198483, 0.184488, 0.261315, 0.006221, 0.321343, -0.083254, -0.059175, -0.185353, 0.278599, 0.086045, -0.007458, -0.245063, -0.113333, 0.045149, -0.283835, 0.035672, -0.173734, -0.139826, -0.056224, -0.357485, -0.037769, 0.417969, -0.437402, 0.165973, 0.325289], [0.14616, -0.063875, 0.056623, 0.269798, -0.30281, -0.077752, -0.051402, -0.129954, 0.399271, 0.060134, 0.269479, 0.250435, -0.406914, 0.043019, -0.011488, -0.144762, -0.219241, -0.487594, 0.137816, 0.089961, 0.050339, -0.243399, 0.812266, 0.078563, -0.303463, 0.39674, 0.088578, 0.258902, 0.409033, 0.051162, -0.012941, 0.070123, -0.218943, -0.167326, -0.125192, -0.038533, -0.116332, 0.095955, -0.140124, -0.172095, 0.056594, 0.033679, -0.079919, 0.575313, -0.044248, 0.1558, -0.239784, 0.233715, -0.588807, -0.477379, -0.006175, 0.087364, 0.146596, -0.109659, -0.09422, -0.060774, 0.076131, -0.11966, -0.326003, 0.077636, 0.091083, 0.361602, 0.418805, 0.434128], [0.429618, 0.430328, -0.111235, 0.181304, 0.196389, 0.348879, 0.281934, -0.650054, 0.366722, 0.17652, 0.100058, 0.077225, -0.092298, -0.050377, 0.352575, -0.057149, 0.2643, 0.135168, 0.115188, 0.47785, 0.221163, 0.18009, 0.36143, 0.074488, -0.404471, 0.219693, -0.059061, 0.411951, 0.03202, -0.288637, 0.005918, 0.148816, -0.364695, 0.271873, 0.451178, 0.199214, 0.075676, 0.121074, 0.350289, 0.180211, 0.462053, 0.42037, 0.114284, -0.316746, -0.220862, 0.116417, -0.088584, 0.133677, -0.177026, -0.17916, 0.195176, -0.176611, 0.158456, 0.011103, -0.249286, -0.014698, -0.132502, 0.244057, 0.111029, 0.197092, 0.343631, 0.020549, 0.416639, 0.494739], [0.106804, 0.307407, 0.224681, 0.302617, 0.361287, -0.181298, 0.349998, 0.001968, 0.072529, -0.101997, -0.242608, 0.033103, 0.006949, -0.320445, 0.279726, -0.130728, 0.34691, -0.050806, 0.038407, -0.153766, 0.128725, -0.063602, 0.389924, -0.035685, -0.031857, 0.023662, -0.08466, -0.25672, 0.174955, 0.085041, -0.020529, 0.007463, -0.458654, -0.059378, -0.45611, -0.2974, -0.089983, 0.207567, 0.317396, -0.056531, -0.021274, -0.337082, 0.57095, -0.207699, 0.193073, 0.118294, 0.145778, -0.651996, -0.095719, 0.069689, 0.175801, 0.004732, -0.138296, 0.188595, 0.193482, -0.030859, -0.248326, 0.064711, 0.039822, 0.151038, -0.002094, -0.150924, -0.046757, 0.045983], [0.181597, 0.396025, 0.028815, 0.336191, 0.036832, 0.155828, 0.126025, -0.142925, 0.002515, -0.021529, -0.087029, -0.494678, -0.200597, -0.240745, -0.103157, -0.19946, -0.110915, -0.049109, -0.203918, -0.184578, -0.125558, -0.184833, 0.350595, -0.270323, 0.126041, -0.092312, 0.123404, -0.614096, -0.062495, 0.236008, 0.098823, -0.156901, 0.227446, -0.139219, -0.257442, -0.209426, -0.094567, -0.017532, 0.366787, 0.151559, 0.005051, -0.021165, 0.078428, -0.057183, -0.019914, -0.319515, 0.068883, -0.117196, 0.299943, -0.018327, -0.192448, -0.094191, -0.378443, -0.08676, 0.173777, -0.270152, 0.345789, 0.197809, 0.401141, -0.401719, 0.005491, -0.174282, 0.252531, 0.159482], [-0.091255, -0.563689, -0.149315, 0.134463, -0.317074, -0.139362, -0.256361, -0.048354, -0.132919, 0.093801, 0.18056, -0.33417, -0.099155, 0.141116, -0.16221, 0.199395, -0.091295, -0.008155, -0.228541, -0.091464, 0.258264, 0.077713, -0.149221, -0.505415, 0.141042, -0.124928, -0.062761, -0.091754, -0.011941, -0.213868, -0.194352, -0.089075, 0.121701, -0.081166, -0.046078, -0.157318, -0.037089, -0.05158, -0.432498, -0.27808, -0.052847, 0.071146, 0.042139, 0.029198, 0.140625, -0.004067, -0.202524, 0.244706, -0.388197, -0.1086, -0.39313, 0.156091, -0.114099, -0.022254, -0.006197, -0.010402, -0.123887, -0.252878, -0.039202, 0.068297, -0.10163, 0.073544, -0.120134, 0.120404], [-0.210227, 0.643568, -0.225205, 0.006961, -0.068205, 0.140647, 0.408303, 0.167064, 0.404477, 0.130959, -0.362928, -0.031991, -0.249663, 0.41023, 0.227335, -0.073374, -0.054824, 0.302848, 0.052336, 0.681696, 0.093651, 0.073533, 0.027568, 0.635336, -0.233456, 0.098198, -0.25212, -0.037325, -0.032391, 0.016166, -0.045518, -0.132955, 0.042449, 0.080207, 0.216279, -0.308792, 0.230668, 0.136373, 0.247382, 0.25266, 0.039857, 0.297027, -0.175575, -0.313341, -0.08756, -0.203982, -0.279043, -0.232545, 0.188644, -0.131603, 0.022729, -0.262207, -0.029786, 0.142187, 0.036608, 0.083375, -0.184474, -0.089924, 0.236397, 0.584738, -0.107707, 0.215407, 0.10527, 0.207919], [0.058033, 0.478069, 0.256191, 0.387234, 0.080981, 0.009565, 0.510748, 0.033086, 0.066083, 0.135251, 0.247586, -0.052943, 0.404318, 0.275763, 0.120045, -0.021141, 0.087681, 0.213232, 0.405928, 0.376939, 0.207207, 0.477224, 0.045291, 0.619461, -0.095852, 0.214723, 0.258425, 0.117419, -0.371138, -0.336264, 0.000791, 0.144923, 0.07156, 0.155221, 0.219689, -0.220499, 0.177407, 0.091339, 0.110083, 0.010417, 0.438409, 0.335633, -0.227387, -0.289274, 0.025984, -0.003339, -0.054448, 0.203502, -0.053115, 0.111749, 0.602056, 0.500536, 0.351033, 0.127288, -0.241215, 0.065534, 0.255944, 0.21937, -0.127604, 0.09859, 0.248752, 0.530725, 0.323864, 0.421779], [-0.040744, -0.206342, -0.14895, -0.242219, 0.303872, 0.15242, -0.222802, 0.050175, -0.282818, 0.20703, -0.10608, 0.011686, -0.158686, -0.263468, -0.240003, 0.18466, 0.01857, -0.311839, -0.094822, 0.400341, -0.076116, -0.36658, 0.071056, -0.274943, -0.050491, 0.271342, 0.062565, -0.321486, -0.117898, 0.396513, 0.191686, -0.030871, 0.55711, 0.106942, -0.05891, -0.20924, 0.293832, 0.12119, 0.226255, -0.015504, -0.040041, 0.039067, -0.181062, 0.053913, -0.289128, -0.038808, 0.338273, 0.09418, 0.444284, -0.124015, -0.400841, 0.090024, -0.088969, -0.220382, -0.175447, -0.045182, 0.179337, -0.054494, 0.811306, -0.136644, 0.102435, 0.281032, 0.450703, 0.214177], [-0.232597, -0.644794, -0.027844, -0.110297, -0.210385, -0.100637, -0.491562, 0.246558, 0.0241, 0.094693, 0.12705, -0.356463, -0.55906, 0.292586, -0.022383, 0.015097, -0.034596, 0.054174, -0.305384, 0.367016, -0.238363, -0.403793, -0.482044, 0.230038, 0.006153, -0.050259, -0.096056, -0.181148, -0.075142, 0.16716, -0.10911, -0.231123, 0.602599, -0.058632, 0.116763, -0.111247, 0.082618, -0.479701, 0.080131, -0.129512, -0.282596, 0.032517, -0.34595, 0.229407, 0.010813, -0.25181, -0.247822, -0.020496, 0.064223, 0.040152, -0.520929, 0.06475, -0.14487, -0.24365, 0.105918, -0.028754, -0.036693, -0.385652, 0.516484, -0.391777, 0.2121, -0.161834, -0.148659, -0.212241], [0.188856, -0.475271, 0.226763, 0.016696, 0.099586, -0.039687, -0.11766, -0.034868, 0.134721, -0.402554, -0.00314, -0.323133, 0.292223, 0.233158, -0.404314, -0.417637, 0.050722, 0.292759, 0.323906, -0.532292, 0.270372, 0.112199, -0.08192, -0.066571, -0.013656, -0.968304, -0.263792, 0.281942, 0.296986, -0.411799, -0.436131, 0.288502, -0.024998, -0.418448, 0.700251, 0.197293, -0.621917, -0.122873, -0.918062, -0.703938, -0.031283, 0.520685, 0.435965, 0.345535, -0.088475, 0.460943, -0.051304, 0.085809, 0.07283, -0.273131, -0.373655, -0.113822, 0.067359, -0.170363, -0.624014, 0.037819, -0.522746, 0.281847, -0.208051, -0.014305, -0.126033, -0.093409, -0.613154, -0.204065], [-0.220248, -0.044978, 0.21752, 0.426505, -0.190303, 0.320419, -0.054272, -0.246898, -0.124982, 0.932849, -0.021869, 0.538424, 0.171795, 0.055826, 0.078433, 0.415449, 0.26582, 0.03289, 0.065803, -0.202622, -0.024441, 0.248545, -0.160833, 0.379836, 0.669668, 0.557406, 0.200736, -0.354582, 0.280799, 0.179872, 0.734408, -0.02838, -0.037229, 0.575475, -0.379618, 0.136642, 0.574832, -0.310276, 0.342585, -0.276121, -0.081342, -0.444654, 0.108883, -0.180279, 0.159755, 0.220459, 0.028582, 0.44384, -0.205157, 1.050451, 0.249332, -0.04849, 0.324072, 0.395108, 0.422821, -0.455751, 0.356373, 0.067613, 0.112739, -0.379073, 0.531056, -0.347504, 0.064231, 0.202606], [0.344723, -0.244475, -0.091239, -0.32221, -0.127527, 0.61334, -0.172672, -0.061809, 0.00611, 0.493485, -0.200363, 0.230389, 0.127575, 0.221393, 0.043888, -0.14773, 0.246092, -0.130701, 0.234734, -0.242554, 0.034021, 0.156611, 0.199233, -0.056431, 0.227259, 0.420751, -0.08322, -0.352509, -0.20033, 0.533159, 0.105622, 0.401079, 0.475867, -0.046818, 0.075407, 0.17191, 0.49244, -0.145559, 0.921366, -0.439116, 0.095708, 0.428683, 0.118662, 0.058628, 0.171879, 0.336284, -0.334426, 0.200878, 0.538804, 0.295489, -0.150233, -0.042294, 0.070576, -0.287539, 0.228199, -0.424601, 0.117536, 0.149289, 0.301287, -0.596621, 0.302928, -0.412134, 0.639388, -0.150375], [-0.15892, -0.224657, -0.090778, -0.17569, -0.155948, 0.089274, -0.084099, 0.061095, 0.056449, 0.054089, -0.025894, 0.0319, -0.105248, 0.063862, -0.069779, -0.159299, -0.316914, 0.084139, 0.167158, -0.162908, -0.112687, 0.295669, -0.193794, -0.135664, 0.032289, 0.177616, 0.029854, 0.179022, -0.068814, -0.054928, 0.199003, 0.138328, 0.089153, 0.232016, 0.401138, 0.060402, -0.171343, 0.082115, 0.002982, 0.058479, 0.066693, -0.003226, -0.070131, 0.060337, 0.215201, 0.109392, -0.038106, 0.237536, 0.004406, -0.129904, 0.068673, -0.027643, 0.443477, -0.191255, -0.038485, -0.080699, 0.231763, 0.055988, -0.104844, 0.167122, 0.35382, 0.177236, 0.229652, 0.366452], [0.117702, 0.451693, 0.299699, 0.319025, 0.249773, 0.271877, 0.303014, -0.608772, 0.288108, 0.011395, -0.260453, 0.019875, 0.500455, -0.222213, 0.278962, 0.000156, 0.002079, 0.367722, 0.197783, 0.098596, 0.291636, 0.00555, 0.19102, 0.319951, -0.284539, -0.159772, -0.04557, 0.191788, 0.303365, -0.197546, -0.053459, 0.128478, -0.271397, 0.261925, 0.339862, -0.094165, 0.060119, 0.390628, 0.100636, 0.133653, -0.024934, 0.307791, 0.645869, -0.2563, -0.113946, 0.148768, 0.115554, 0.128961, 0.041613, 0.068072, 0.089229, -0.280418, 0.227936, 0.117581, -0.316046, 0.105819, -0.210849, 0.087506, -0.040465, 0.421371, -0.013896, 0.032058, -0.133186, -0.170765], [0.299181, -0.275207, -0.162905, 0.301466, -0.328803, -0.004211, -0.092366, 0.644178, 0.007786, -0.37951, -0.046121, 0.112739, 0.09756, 0.542754, 0.069201, -0.255987, 0.329417, -0.080931, 0.257585, -0.515809, -0.056686, 0.784563, 0.07053, 0.108625, 0.056626, -0.17666, -0.221301, 0.262911, -0.167317, -0.052697, 0.175054, 0.257545, 0.177889, 0.119714, 0.175649, 0.01752, -0.143339, -0.206036, 0.137871, -0.453449, -0.009426, 0.616638, -0.34098, 0.348142, 0.278491, 0.042032, -0.332136, 0.447223, 0.719067, 0.140958, 0.084677, 0.10845, 0.183979, -0.019878, -0.056878, -0.185481, -0.34785, -0.10954, 0.004801, 0.205104, 0.195441, -0.336843, -0.111559, -0.451296], [0.118525, 0.045672, 0.004957, 0.768593, 0.099214, 0.225281, 0.157054, 0.358756, -0.027538, 0.10901, 0.338041, -0.097064, -0.183328, 0.158512, 0.150752, 0.352535, 0.072255, -0.350722, 0.065485, -0.193464, -0.148349, 0.667548, -0.167367, -0.143527, 0.402131, 0.757175, 0.559118, 0.291404, 0.054222, 0.188569, 0.168031, 0.158271, 0.461887, 0.239302, -0.390912, 0.065782, -0.273347, -0.092986, 0.348854, 0.261216, 0.155168, -0.330619, -0.064491, 0.288748, 0.181787, 0.573662, -0.327993, -0.011269, 0.004967, 0.121595, 0.670721, -0.024218, 0.513843, -0.165813, 0.151107, -0.494351, 0.428985, 0.142432, 0.303168, 0.014732, -0.002668, -0.048932, 0.224708, 0.173254], [0.15369, -0.1524, 0.10022, 0.177308, -0.239675, -0.096672, -0.269703, 0.29251, 0.465746, -0.197453, -0.120256, -0.078364, 0.035001, 0.329769, -0.149984, -0.123212, -0.127798, -0.016461, 0.130217, -0.600946, -0.281116, -0.029348, -0.16491, -0.195351, -0.023526, -0.431317, 0.077699, -0.034117, 0.392655, -0.281444, -0.068887, -0.25173, 0.363113, -0.103565, -0.115307, 0.035325, -0.255985, -0.207973, -0.309559, 0.140412, -0.015153, -0.033561, -0.011977, 0.13505, -0.066478, 0.067916, -0.219045, -0.015407, -0.139715, 0.155274, 0.163039, -0.132925, -0.13798, -0.353972, -0.081875, -0.523114, 0.092665, 0.197598, 0.163922, -0.270473, -0.149378, -0.033375, -0.142186, -0.24522]], [-0.158116, -0.090463, 0.046263, -0.195467, 0.089087, -0.350924, -0.10937, -0.175964, -0.056085, -0.030487, -0.073511, -0.112764, 0.130528, -0.314552, -0.128069, -0.11156, -0.130057, 0.162705, -0.363137, -0.583597, -0.106329, -0.363039, -0.006976, -0.223404, 0.165781, -0.256561, -0.172436, -0.379128, 0.188739, 0.152589, 0.023617, -0.077839, -0.666915, -0.07245, -0.184232, -0.028473, -0.094403, 0.017205, -0.414242, -0.221901, -0.342667, -0.333317, 0.057014, -0.236574, -0.059688, -0.077014, 0.041702, -0.258735, -0.291418, 0.129135, -0.015473, -0.229455, -0.431152, -0.243031, 0.238422, -0.130911, 0.037359, -0.257801, -0.179812, -0.40083, -0.351439, -0.236148, -0.321811, -0.306247]),
    ([[0.03521, 0.095826, -0.096118, -0.274411, -0.358261, 0.178597, 0.044024, 0.219358, -0.035799, -0.087763, -0.117332, -0.067653, -0.064797, -0.030641, -0.138771, 0.105339, 0.082275, -0.034639, 0.142281, -0.193367, -0.183094, -0.186933, -0.004452, 0.223317, 0.221979, 0.068149, -0.312455, 0.030388, -0.357137, -0.061782, -0.33061, 0.075421], [0.376346, -0.290538, 0.217911, 0.204965, -0.112105, -0.011566, 0.325138, -0.185794, 0.331876, 0.362258, 0.332099, 0.077122, -0.057218, 0.092719, -0.155876, 0.111923, 0.090755, 0.309058, -0.096075, 0.334983, 0.15302, 0.177812, -0.030955, 0.395623, 0.425371, 0.017293, -0.151046, 0.098162, 0.016335, -0.013624, 0.03231, 0.303513], [-0.360886, 0.112851, 0.327583, 0.012789, 0.01821, -0.027577, -0.181928, 0.121757, -0.145018, 0.080941, -0.361232, -0.056364, 0.067798, 0.268466, -0.143888, 0.158865, 0.132188, 0.020523, 0.242892, 0.115087, 0.157072, 0.021708, 0.263023, -0.406556, -0.340718, -0.124721, 0.067638, 0.10178, -0.05823, -0.117961, 0.013219, 0.123566], [-0.383911, -0.039273, 0.141149, 0.262294, 0.150437, -0.48974, 0.031564, -0.377494, -0.035836, 0.309641, -0.06799, 0.179629, -0.079896, -0.178808, -0.155047, -0.098457, -0.070301, -0.453348, 0.138874, 0.095968, -0.006978, 0.072717, 0.030209, 0.137403, -0.253776, -0.346731, 0.010979, 0.088597, 0.011069, -0.31518, 0.044925, -0.023506], [-0.065769, -0.112561, -0.040425, -0.142097, -0.052279, 0.148308, -0.062431, 0.025115, -0.00243, -0.380754, -0.187998, 0.030081, -0.088917, 0.020326, -0.045587, 0.202585, 0.099549, -0.055277, -0.039577, 0.028335, -0.229523, -0.354195, -0.008362, -0.025543, 0.015341, -0.090008, -0.151934, 0.092276, -0.104824, 0.034439, -0.084076, 0.278349], [0.15049, 0.120243, 0.205626, -0.157146, 0.151964, 0.050196, -0.048139, 0.02822, -0.024723, -0.214037, 0.155474, -0.083361, 0.038732, 0.164762, -0.294847, -0.324605, -0.035264, 0.217437, 0.365171, 0.129629, 0.159959, -0.019481, 0.26864, -0.087008, 0.030119, -0.022841, 0.195855, 0.245851, -0.204025, -0.058817, 0.069953, 0.122046], [0.010584, -0.006391, 0.131736, -0.159518, 0.142866, 0.045107, 0.042909, 0.091765, 0.113437, 0.193685, 0.094547, -0.081351, 0.069065, 0.186787, -0.302246, 0.087817, 0.171352, 0.243832, 0.082598, 0.199241, 0.262081, 0.19995, -0.004048, -0.084926, 0.105398, 0.033086, -0.198699, 0.078801, 0.320992, 0.208819, 0.01034, 0.066099], [-0.070041, -0.05478, -0.293143, -0.004586, -0.120115, 0.051211, -0.044849, -0.012783, 0.301952, 0.19261, 0.090221, -0.187539, -0.109959, -0.006024, 0.251603, -0.148734, -0.089536, -0.102809, 0.081013, -0.290554, -0.033308, -0.043449, -0.422948, -0.480707, -0.21288, -0.11891, -0.133701, -0.192576, -0.344372, 0.170591, -0.284738, -0.144435], [0.005637, -0.119257, 0.070698, -0.324025, -0.545415, -0.003869, 0.003025, 0.159931, -0.080534, -0.205606, 0.081618, -0.514268, -0.204256, -0.003234, 0.017579, 0.057382, -0.038863, 0.104794, 0.078135, -0.705735, 0.007468, 0.196578, 0.082548, -0.097088, -0.075182, 0.036818, 0.133609, 0.044236, -0.511526, 0.061166, -0.475888, -0.980079], [0.239112, 0.116193, 0.14933, -0.117913, 0.173966, 0.06839, 0.228756, 0.127972, -0.077686, -0.154496, -0.030179, -0.040587, 0.079729, 0.013564, 0.22222, 0.286965, -0.069187, 0.199741, 0.022756, 0.018615, 0.147575, 0.15138, -0.15754, -0.1532, 0.008346, 0.194729, 0.219098, -0.09347, -0.068843, 0.246357, 0.014629, 0.015301], [0.195077, -0.154378, 0.019833, 0.074597, 0.106018, 0.261957, 0.17315, -0.105167, 0.314567, 0.12001, -0.158005, -0.093248, 0.116668, -0.317951, -0.584469, -0.101375, 0.10465, 0.124106, -0.1717, 0.019455, -0.105169, -0.103108, -0.154224, -0.449439, 0.167876, 0.128982, -0.186513, -0.054027, 0.350446, 0.021583, -0.117023, 0.204599], [0.252877, -0.041575, 0.409065, -0.275878, -0.120215, 0.204323, 0.067453, -0.04113, -0.084713, -0.481253, -0.290473, -0.701034, -0.439917, -0.64228, 0.067597, 0.07928, -0.074773, -0.003016, -0.096594, -0.116939, -0.095106, -0.011895, 0.170006, -0.522495, 0.031752, 0.134351, -0.344709, -0.29557, -0.146251, -0.049715, -0.283174, -0.205668], [0.12646, -0.343852, -0.03821, -0.243302, -0.220354, 0.188228, 0.010553, 0.098563, 0.04662, 0.298422, 0.125112, -0.089916, -0.305181, -0.039193, -0.333837, 0.003445, 0.14012, 0.021235, 0.132561, -0.181961, -0.002448, -0.1025, -0.039908, 0.042286, -0.079053, 0.116063, -0.336136, -0.116933, 0.005095, 0.026188, -0.269845, -0.648987], [-0.350658, 0.003059, -0.067758, -0.47126, -0.170041, -0.242826, -0.457249, -0.225036, 0.000601, -0.27459, 0.078726, -0.439379, -0.234374, -0.546152, -0.182148, -0.360738, -0.175234, -0.135584, -0.149999, 0.180069, 0.069428, 0.163837, -0.247963, -0.090689, -0.23937, -0.228361, 0.153437, 0.019425, -0.320778, -0.063226, -0.029485, -0.186043], [-0.081796, 0.188199, -0.169667, 0.013755, 0.081309, -0.141931, 0.214482, -0.168868, 0.12284, 0.122666, -0.045642, 0.09288, 0.176171, 0.142112, -0.269889, 0.105801, 0.223671, 0.070798, 0.056995, 0.062159, 0.030656, -0.001147, 0.394132, 0.258721, 0.136256, -0.085853, -0.130682, 0.276624, 0.18261, 0.070632, 0.227231, 0.070125], [-0.246659, 0.135935, 0.010058, 0.067428, 0.008824, 0.098572, -0.052984, -0.112883, -0.172409, 0.207809, 0.045439, -0.171819, -0.004913, -0.009769, -0.291565, -0.065582, -0.13629, -0.231109, -0.218237, -0.167275, 0.189366, 0.036158, -0.319039, -0.000673, -0.258745, -0.01051, 0.211609, -0.09348, -0.165733, -0.228489, 0.173321, 0.092314], [-0.087055, 0.069665, -0.062678, 0.02171, 0.176024, 0.041706, -0.273194, -0.12023, -0.104996, -0.065973, -0.135881, -0.029568, -0.007229, 0.013919, -0.188587, -0.412915, -0.097082, 0.028417, 0.109479, -0.224098, -0.027328, 0.028304, 0.090538, 0.146769, -0.157914, 0.012085, -0.061462, 0.027864, -0.08216, -0.388657, 0.164455, 0.015096], [-0.047923, -0.012243, 0.072255, -0.048359, -0.265174, 0.197925, -0.078804, 0.026657, -0.244654, -0.383575, -0.156593, 0.49086, 0.055167, -0.13742, -0.389948, 0.132863, 0.085447, 0.030639, 0.184162, -0.256695, 0.127747, 0.097875, -0.009891, -0.351171, -0.203886, -0.082411, -0.27984, 0.006498, -0.172771, 0.053572, -0.078265, -0.620342], [0.16975, -0.331761, 0.014919, -0.166362, 0.390463, 0.14392, 0.043034, 0.160025, 0.17619, 0.343639, 0.237555, 0.204543, -0.367393, -0.05865, -0.438927, 0.023281, 0.144808, 0.114365, 0.189753, -0.054065, -0.011594, 0.017188, 0.198601, 0.19362, 0.317741, -0.061508, -0.079389, 0.106306, -0.163804, 0.054473, 0.124884, -0.348515], [0.194145, -0.125236, -0.504232, -0.07748, -0.418552, -0.121905, 0.109574, 0.148524, 0.421938, -0.109548, -0.259734, 0.402547, -0.425238, 0.444278, -0.092211, 0.015551, -0.007792, 0.177966, 0.096414, 0.142845, -0.169178, -0.171921, -0.126096, -0.204078, 0.600015, -0.194103, -0.232459, 0.304592, -0.098083, 0.610531, -0.068625, -0.037859], [0.209659, 0.014675, -0.241921, -0.152433, -0.33454, 0.195083, -0.014363, 0.183277, -0.263519, 0.128112, -0.144903, -0.145075, 0.064167, -0.143759, 0.201512, 0.101389, 0.220136, 0.14921, 0.12037, -0.135104, -0.183833, -0.361207, 0.207492, 0.06667, -0.072632, -0.021726, -0.090634, 0.006116, 0.178001, 0.161864, -0.069682, 0.19577], [-0.206428, -0.117541, -0.199274, -0.123949, -0.096625, 0.16609, -0.733915, -0.173707, 0.000307, 0.034754, -0.074525, -0.163513, 0.076036, -0.142456, -0.188959, -0.355688, -0.016644, 0.16888, -0.17684, 0.026067, -0.029467, -0.080238, -0.180568, -0.108429, -0.218881, 0.017273, 0.123134, -0.462209, 0.10708, -0.285004, 0.091521, 0.013435], [0.054504, -0.248672, 0.079276, -0.101768, -0.249173, 0.098, 0.107425, 0.049197, 0.518128, -0.281615, -0.041358, -0.57479, -0.227677, 0.115491, 0.227469, 0.062314, -0.283883, 0.033975, -0.050247, -0.111475, -0.252068, 0.125812, 0.018848, 0.193746, 0.375188, -0.084048, -0.035519, 0.084069, -0.130488, 0.048163, -0.476215, -0.487198], [0.015064, -0.042574, 0.147739, -0.142665, 0.226515, -0.308347, 0.120929, 0.087103, 0.110368, -0.017298, -0.469543, 0.049685, -0.063253, 0.361687, -0.346203, 0.170905, -0.042947, 0.282882, 0.253345, 0.087779, 0.113248, 0.314713, 0.039368, -0.173621, 0.340272, 0.006936, 0.050721, 0.087493, 0.233562, 0.325823, 0.03561, -0.146329], [-0.014697, 0.205941, 0.000512, 0.053687, 0.034865, -0.058243, -0.10966, -0.136822, -0.146468, -0.159996, -0.21732, 0.23244, 0.145664, -0.209285, -0.207995, -0.186075, -0.223557, -0.163037, -0.088684, -0.301293, 0.036163, -0.02777, -0.200719, -0.278245, 0.021862, 0.072729, 0.085853, -0.079016, 0.005472, -0.071924, 0.133371, -0.025206], [0.122239, 0.12791, 0.108977, 0.148391, 0.159668, -0.151761, 0.144786, -0.147366, 0.329529, 0.378781, 0.656424, -0.159009, 0.243123, -0.130861, -0.424737, 0.068643, 0.080567, 0.006068, -0.282445, 0.418756, 0.079671, 0.156942, -0.783563, -0.194068, -0.0236, -0.092687, 0.248467, 0.239449, 0.217489, 0.262359, 0.150224, 0.276862], [0.095875, 0.085772, 0.12048, -0.08893, -0.181785, -0.044563, -0.077601, -0.39482, -0.072362, 0.073088, 0.167157, 0.08988, 0.176795, -0.150437, -0.233329, 0.082605, -0.483768, 0.057313, 0.095995, 0.124537, 0.124547, 0.011573, -0.166571, -0.415451, 0.124555, 0.015964, -0.018631, -0.465377, 0.176478, -0.224918, 0.157314, 0.052857], [-0.380334, -0.022129, 0.06001, 0.007695, 0.097152, 0.051998, -0.284448, 0.016645, -0.263515, 0.115508, 0.01758, -0.216712, 0.066321, 0.0369, -0.388026, -0.314161, -0.104853, 0.042152, 0.050204, 0.144218, -0.029967, -0.084, 0.058784, -0.273921, -0.439612, -0.164845, -0.102959, -0.066757, 0.038811, -0.549994, 0.084665, 0.069073], [-0.374805, 0.158641, 0.071655, -0.035721, 0.045007, -0.099992, 0.003041, 0.095269, -0.34745, -0.140316, -0.0236, 0.021722, 0.034376, -0.361875, 0.123121, 0.050994, -0.084269, -0.383642, -0.324538, -0.005999, 0.061194, 0.056691, 0.093199, 0.192369, -0.365752, -0.057479, -0.040695, 0.02503, -0.147296, -0.582801, 0.029434, -0.051858], [0.013272, 0.041507, 0.024938, -0.009056, 0.052468, 0.016238, -0.48244, 0.112422, 0.025675, 0.098915, -0.073069, 0.224566, 0.01667, 0.032334, 0.007291, -0.231348, -0.409447, -0.172684, -0.393423, -0.114224, 0.008552, 0.030193, -0.090456, -0.36527, -0.079178, -0.06483, -0.226101, 0.037631, 0.019345, 0.043443, 0.09775, -0.046947], [0.19858, 0.171792, 0.162937, 0.098507, 0.013637, 0.172264, -0.475634, 0.064631, -0.242721, 0.178991, 0.019977, -0.392511, 0.137615, 0.171997, 0.185799, 0.205134, -0.303209, 0.183866, -0.036657, 0.026171, 0.189902, 0.06551, -0.110231, -0.242074, 0.073186, 0.288022, -0.069588, -0.419407, -0.14267, 0.25101, 0.177773, 0.025863], [0.121085, 0.320613, -0.096121, 0.11374, 0.105377, 0.165686, -0.187219, -0.161565, -0.137802, -0.109333, -0.084555, -0.020309, -0.120113, -0.131489, -0.400495, 0.072326, 0.112585, 0.06087, 0.024527, 0.047178, 0.202105, 0.184272, 0.105768, 0.029063, -0.145871, -0.022694, 0.092731, -0.217683, -0.17302, -0.045924, 0.062163, -0.150727], [-0.270675, -0.153295, 0.077061, -0.097696, 0.11936, -0.276176, -0.015512, -0.009435, -0.218356, 0.072562, -0.340159, 0.307181, -0.000238, -0.655165, 0.020761, -0.081267, -0.05301, -0.372712, 0.041584, 0.224521, -0.145646, -0.052444, 0.097732, -0.433138, -0.330916, -0.073794, 0.024265, -0.151516, -0.013889, -0.821531, 0.070905, 0.1373], [0.166429, 0.062889, 0.123721, 0.045688, 0.149978, 0.198435, -0.139111, 0.105268, 0.190557, -0.096709, 0.097105, -0.170752, 0.074246, 0.17215, -0.242312, -0.046993, 0.045904, 0.260082, 0.050866, -0.021494, -0.076095, -0.073015, 0.282698, 0.103737, -0.030914, 0.163975, 0.12643, 0.082632, 0.11563, 0.110672, 0.179653, -0.137535], [0.191605, 0.072106, -0.359385, -0.043987, -0.35462, -0.138366, 0.150428, 0.118033, -0.72186, -0.181645, -0.295136, -0.097882, -0.222403, -0.123459, 0.112526, -0.153144, 0.033626, 0.028498, -0.08991, -0.24002, -0.244088, 0.069485, 0.148561, -0.350122, -0.16152, -0.14703, -0.13118, 0.202108, -0.52934, -0.10378, 0.038769, -0.076485], [-0.657151, 0.144697, -0.001461, -0.073065, -0.079271, -0.25612, -0.111787, -0.185975, -0.330347, -0.108367, -0.018837, -0.281032, 0.03679, 0.197673, -0.207417, -0.015611, -0.01, -0.393194, -0.293084, 0.078753, -0.020845, -0.012709, -0.008184, -0.136409, -0.47684, -0.090191, 0.053196, -0.197493, -0.070705, -0.189687, 0.105477, 0.071281], [-0.038555, 0.286576, 0.322556, -0.150755, 0.262475, -0.191958, 0.524716, 0.090395, -0.371897, 0.039089, -0.026396, -0.077233, 0.361195, -0.024952, -0.053848, 0.193751, 0.170982, -0.180737, 0.229394, 0.172166, 0.116129, 0.172836, 0.068379, -0.275199, 0.170893, -0.184944, 0.03965, 0.256062, 0.056343, -0.113918, 0.183022, 0.144815], [0.073047, 0.159004, -0.505657, 0.222831, -0.130676, 0.134266, 0.118321, 0.258259, -0.062821, 0.028717, 0.266304, -0.045982, 0.028173, 0.006357, -0.201537, 0.220898, -0.103708, 0.080248, 0.060239, 0.280186, 0.073526, -0.043463, 0.124512, -0.228962, 0.062124, -0.020227, 0.073195, 0.185174, 0.222802, -0.027918, -0.027676, 0.181367], [0.273207, 0.197394, -0.010119, 0.1363, 0.423068, 0.118106, 0.272707, 0.083611, 0.064063, 0.06243, -0.490134, -0.149416, 0.277448, -0.072586, 0.405078, -0.082394, 0.117327, 0.221584, 0.105778, 0.370813, 0.005707, 0.136085, 0.25144, 0.327127, 0.014277, 0.113685, 0.043768, 0.266401, 0.264779, 0.017385, 0.181867, 0.436523], [-0.124829, -0.100418, -0.084188, -0.088823, -0.141966, -0.138055, 0.119528, -0.039837, 0.010773, -0.210437, -0.024159, 0.275164, -0.056311, -0.053507, -0.085403, 0.111784, 0.199582, -0.113615, -0.202567, -0.037418, -0.19223, -0.209986, -0.124327, 0.422223, 0.091869, -0.041979, -0.422389, 0.365177, -0.33302, 0.192514, -0.076798, -0.017717], [0.156891, -0.235323, 0.436744, -0.10204, -0.46916, 0.140881, 0.150918, 0.225633, 0.159242, 0.217027, -0.060837, 0.391219, -0.132583, 0.251268, -0.252671, 0.204744, 0.177913, 0.309164, 0.241653, -0.390772, 0.133971, 0.10812, 0.294453, -0.645303, -0.17922, 0.059981, 0.013447, 0.137006, -0.392455, 0.005302, -0.003798, -0.463613], [-0.070089, -0.235581, -0.079865, 0.054224, -0.529491, -0.168624, -0.275754, 0.014271, -0.185885, -0.427458, -0.29118, -0.220489, -0.354442, -0.041463, -0.571983, -0.501618, -0.294618, 0.184526, -0.198017, -0.695342, 0.005667, 0.106941, 0.00545, -0.227936, -0.185572, -0.326742, -0.051518, -0.790204, -0.187269, 0.060465, -0.410729, -0.588995], [-0.2307, -0.04299, -0.064966, 0.262011, -0.465702, 0.143863, -0.090945, 0.180767, -0.166104, -0.235585, -0.021912, -0.426315, -0.051016, 0.116116, 0.142232, 0.071347, -0.013967, -0.00857, -0.111232, -0.459632, -0.157927, -0.0878, 0.143109, 0.160858, -0.076767, -0.009811, 0.197108, 0.232043, -0.472328, -0.040292, -0.226703, -0.057528], [0.218038, -0.022044, 0.061398, 0.143311, 0.045539, -0.120043, -0.072573, -0.125054, -0.357784, -0.091126, 0.034596, -0.009419, -0.013596, -0.474071, -0.009141, -0.258053, 0.137533, -0.317834, 0.100151, 0.067962, 0.089741, 0.154104, -0.205068, -0.796341, -0.250693, 0.16049, -0.073309, -0.786268, -0.128098, -0.155488, -0.088418, 0.175952], [-0.228346, 0.2966, -0.073859, -0.037899, 0.006463, -0.256176, 0.023109, -0.050367, -0.131149, 0.147698, -0.21492, 0.158632, -0.132732, -0.056922, -0.712762, 0.055497, -0.120465, -0.470883, -0.099291, -0.022804, 0.031006, -0.030831, -0.152205, -0.140025, 0.009372, -0.256545, -0.004338, -0.138483, 0.075651, -0.021617, 0.215463, -0.050269], [-0.473559, 0.098726, 0.008206, 0.055754, 0.007939, -0.089615, -0.384158, -0.093157, -0.135438, 0.020079, -0.193806, -0.141642, -0.002789, -0.139389, -0.350386, -0.402306, -0.260587, 0.004428, -0.010761, -0.110666, 0.017949, -0.050247, 0.008398, -0.018266, -0.097322, 0.045563, -0.143646, -0.062937, 0.156042, -0.265312, -0.04538, 0.136397], [-0.219791, -0.138046, 0.089876, -0.452778, -0.137244, 0.065121, -0.248701, 0.044081, -0.058681, -0.162255, -0.159414, -0.192119, -0.020178, 0.231129, 0.035567, 0.04145, 0.117013, 0.0507, 0.063001, -0.745486, -0.099818, 0.067978, -0.006893, 0.081345, -0.162697, 0.050585, -0.225335, 0.034298, -0.442264, -0.109642, 0.030879, -0.275576], [0.061729, -0.113612, 0.046837, 0.055426, 0.260091, 0.189426, 0.173156, 0.034142, 0.081835, 0.198666, 0.027896, 0.405944, -0.017979, -0.289027, -0.269225, 0.062122, 0.150113, 0.084353, 0.096691, 0.112027, -0.183362, -0.153737, -0.095095, 0.231515, 0.071757, 0.300631, 0.145096, -0.067159, -0.07975, 0.277555, 0.11868, -0.004942], [-0.218921, 0.199921, -0.144696, 0.231136, -0.072487, -0.061843, -0.135789, -0.005247, -0.224829, 0.251922, -0.232325, -0.190965, 0.189722, -0.179284, 0.294974, 0.093428, 0.011158, -0.193599, 0.112064, -0.104522, -0.271766, 0.152245, 0.088787, -0.511467, -0.162462, 0.170027, -0.058449, -0.294836, -0.182745, -0.247519, 0.056783, -0.243135], [-0.190496, 0.068891, 0.180049, 0.06833, 0.160165, 0.079317, 0.178001, -0.199951, -0.119708, 0.092918, -0.487037, -0.352876, 0.077825, -0.052814, -0.165959, -0.030765, 0.086398, 0.015538, -0.20013, 0.043108, 0.074039, 0.155878, -0.123672, 0.25335, -0.041625, 0.00533, 0.14346, -0.042922, 0.182054, 0.041255, 0.127652, -0.023338], [0.477411, 0.063391, 0.393231, 0.251847, 0.178109, 0.222668, 0.430627, 0.009818, 0.043624, 0.110765, -0.48946, 0.101764, 0.086975, -0.201385, 0.117916, 0.232145, 0.200442, 0.224647, 0.137327, 0.357986, 0.213121, 0.117029, 0.080254, 0.4447, 0.413533, 0.161351, 0.287972, -0.031441, 0.291321, 0.164625, 0.151571, 0.36342], [-0.087521, 0.088451, -0.060896, -0.000931, -0.043526, 0.137107, -0.093851, -0.020185, -0.088483, 0.160631, -0.08686, -0.017937, -0.051572, 0.23458, 0.089389, -0.108045, 0.261945, 0.253113, 0.13147, -0.35934, -0.04298, -0.093151, -0.031388, 0.080657, -0.000238, 0.03207, 0.075978, 0.037729, -0.275818, -0.053074, -0.019912, 0.414483], [0.049807, 0.186059, 0.197096, -0.190557, 0.136591, 0.059853, -0.214657, 0.075949, -0.001324, 0.026301, 0.248343, 0.027568, -0.027426, 0.161821, -0.132712, -0.448919, -0.001554, 0.040347, 0.312603, 0.135955, 0.101619, 0.031054, 0.374075, -0.027342, -0.208583, -0.164625, 0.072746, 0.104414, 0.034668, -0.116274, 0.249956, 0.085664], [0.349109, -0.105122, 0.168605, -0.331044, 0.185924, 0.145749, 0.207353, -0.047912, -0.087304, -0.156878, -0.337129, 0.073635, 0.017587, -0.05816, -0.000746, 0.143175, 0.285573, 0.109559, 0.16906, -0.049663, 0.116942, 0.069848, -0.185248, 0.038845, 0.170944, 0.077161, -0.101391, 0.075869, -0.095992, 0.366184, 0.070027, 0.177612], [0.012905, 0.096215, 0.190539, -0.055432, 0.182053, -0.030999, -0.116713, 0.006337, 0.130683, 0.064503, -0.180245, 0.029597, 0.136901, -0.084498, 0.053178, -0.060056, -0.066551, 0.131508, -0.190593, 0.286701, 0.167572, 0.052851, 0.032618, -0.950787, -0.185304, -0.071588, 0.042805, -0.048959, 0.186117, -0.020703, 0.159376, 0.262783], [-0.387234, -0.079175, 0.101501, 0.010542, -0.016128, -0.312243, -0.323962, 0.130377, -0.050454, 0.043625, -0.028638, 0.227875, -0.011964, 0.284598, -0.170061, -0.206655, -0.126098, -0.398468, 0.186175, -0.371816, 0.160186, -0.059044, 0.087985, 0.007335, 0.106421, -0.287811, -0.091234, 0.165997, 0.035361, -0.444382, -0.157786, -0.155098], [-0.5351, 0.141242, 0.063024, 0.041944, -0.096137, -0.404765, -0.013798, -0.139674, -0.03495, 0.020199, 0.149567, 0.139012, 0.239283, 0.157962, 0.056779, 0.128561, -0.087357, -0.125181, 0.105503, 0.094066, -0.102807, 0.019589, -0.277321, -0.34406, -0.138154, -0.223557, 0.0965, -0.21579, 0.1111, 0.112023, 0.08189, 0.132786], [0.207381, -0.297101, 0.05487, -0.359426, 0.052525, 0.146618, 0.200689, 0.006942, 0.211815, 0.04466, -0.179269, -0.159592, -0.292268, -0.21043, -0.348019, -0.115804, 0.040232, 0.153043, -0.059589, -0.253857, -0.196197, -0.039556, 0.132404, 0.34188, 0.104418, 0.093727, -0.002187, -0.074645, -0.058833, -0.05425, -0.429306, -0.551516], [-0.316041, -0.018288, 0.11814, -0.293587, 0.235649, -0.126277, -0.106715, -0.246738, -0.069214, -0.090298, -0.079397, -0.450803, -0.010724, 0.149992, -0.006272, -0.039818, -0.051241, -0.392975, -0.131036, -0.033795, 0.119141, -0.0109, -0.265866, -0.661977, -0.209645, -0.154532, -0.061473, -0.077659, -0.187555, -0.537477, -0.013019, 0.089797], [0.193847, 0.170205, -0.14728, -0.060301, -0.225432, 0.093598, 0.252877, -0.066819, 0.107606, 0.235306, -0.318199, -0.173032, -0.100445, -0.156737, -0.077947, 0.199842, 0.263173, -0.028467, -0.164839, 0.273066, 0.011278, 0.046061, -0.158019, -0.543213, 0.162042, 0.089946, -0.173478, -0.165053, 0.289731, 0.109566, 0.40818, 0.304818], [0.333349, 0.126413, 0.321945, 0.040913, 0.178042, 0.079648, 0.189335, 0.239366, 0.100323, 0.187701, 0.002747, -0.0123, 0.278836, 0.38807, -0.475403, -0.277308, 0.072877, 0.298993, 0.258405, 0.239744, 0.140965, 0.176674, 0.331806, -0.094001, 0.338112, -0.281594, 0.088009, 0.268423, 0.213964, 0.108526, 0.218907, 0.171196], [-0.320896, -0.158934, 0.040628, 0.094017, -0.194484, -0.239388, -0.098297, 0.116043, -0.08662, 0.080597, 0.167538, 0.309461, -0.091825, 0.094544, -0.620679, 0.117001, -0.321669, -0.138017, 0.068602, -0.098009, 0.089227, 0.012825, -0.012616, -0.472166, 0.035432, 0.053493, -0.179399, 0.324251, 0.159161, -0.17235, -0.108183, -0.09947], [0.197785, 0.036618, -0.068037, 0.062247, 0.100256, 0.031412, 0.069549, 0.037495, 0.188013, 0.183616, 0.266498, 0.187712, 0.224603, -0.090641, 0.332601, -0.20558, -0.115542, 0.161082, -0.169623, 0.390376, -0.186133, -0.057114, -0.007076, 0.199277, 0.111272, 0.077772, 0.24629, -0.196713, 0.183433, 0.287416, 0.07515, 0.431151], [0.09617, -0.072964, -0.220804, 0.059443, -0.513583, 0.024921, 0.227198, 0.071472, 0.141974, -0.012999, 0.257802, -0.173271, -0.004948, 0.215017, 0.317943, 0.038783, 0.30982, -0.062268, 0.095083, 0.079329, -0.001419, -0.075809, -0.049773, 0.305469, 0.175686, 0.082316, 0.200782, 0.09481, -0.236195, 0.164961, -0.042511, -0.366075]], [-0.250597, 0.231692, 0.078586, 0.230684, 0.01175, 0.096334, -0.167791, 0.152961, -0.221181, -0.321754, -0.151651, -0.246381, 0.041493, -0.08966, 0.025975, 0.110428, 0.116346, -0.176456, -0.289451, -0.238476, 0.205199, 0.115898, 0.033552, -0.201508, -0.45651, 0.047346, 0.018028, 0.00188, -0.138003, -0.189536, 0.097835, -0.02204]),
    ([[0.276749], [-0.139561], [-0.114026], [-0.112851], [-0.120618], [0.092948], [0.25576], [0.095073], [0.285242], [-0.222614], [-0.318896], [0.171903], [-0.076747], [0.144928], [-0.28787], [0.143705], [0.132099], [0.167865], [0.085244], [-0.349103], [-0.050804], [-0.044961], [0.092762], [0.244759], [0.395591], [0.059282], [-0.087172], [0.101649], [-0.162808], [0.170161], [-0.11834], [-0.095382]], [0.038087]),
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

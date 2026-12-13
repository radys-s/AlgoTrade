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
SEQ_TM = [2.745782, -5.4e-05, 5.4e-05, 0.0, 0.050103, 0.050103, -0.0, 0.0, 0.0, 1.237664, 5.893173, 5.893173, 0.0]
SEQ_TSD = [1.07979, 0.125496, 0.125496, 0.094703, 1.452965, 1.452965, 0.649941, 0.208375, 0.168072, 0.588022, 1.658685, 1.658685, 0.651067]
SEQ_XM = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2432, -0.0, 0.0, 5.88164, 5.881639, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.023517]
SEQ_XS = [1.061412, 0.924298, 0.877535, 0.775314, 0.684658, 2.407208, 14.731594, 0.721419, 12.696027, 0.710327, 0.651765, 0.542971, 1.662607, 1.662607, 0.999997, 4.405632, 1.042989, 0.351861, 129.904099, 329.227386, 997.076355, 1.342303]
SEQ_YSC = 1.668535590171814
SEQ_WI = [[-0.408016, -0.585414, -0.110448, -0.487438, -0.012745, -0.28401, 0.338238, -0.227699, -0.242136, 0.148578, -0.794334, -0.952209, -1.148239, 0.385852, -0.17556, 0.238497, 0.085321, 0.44322, -0.802274, -0.435012, -0.48618, 0.157569, -0.384558, -0.075942, 0.248302, 0.059519, -0.048035, -0.004753, -0.321311, -0.092071, -0.234706, -0.203578, 0.020498, -0.036652, -0.444409, 0.452424, 0.124349, -0.256666, 0.460693, -0.148862, 0.325451, -0.051673, -0.15277, 0.087208, 0.023511, 0.051286, 0.295903, -0.337023], [0.325929, -0.09859, -0.248503, 0.302629, -0.2608, 0.834745, -0.008872, 0.788245, 0.352959, -0.28103, -0.426801, -1.266803, -0.257445, 0.204917, 0.733773, 0.150787, -0.407437, 0.231279, -0.201509, 0.386949, 0.09884, -0.393802, 0.038952, -0.096853, 0.261799, -0.647128, 0.118449, 0.042437, 0.015731, 0.240332, -0.485718, 0.430095, -0.060942, -0.552524, 0.363232, 0.040418, -0.140306, -0.275452, 0.037291, -0.158404, 0.071778, -0.522932, -0.273612, 0.021099, -0.011072, -0.100592, -0.181802, 0.236025], [0.331165, -0.107356, -0.711654, -0.099452, 0.168315, -0.498393, -0.432073, 0.295006, -0.343172, 0.036911, 0.204578, -0.088387, -0.11919, -0.455014, -0.362748, 0.410292, 0.291273, -0.371987, -0.533872, -0.202563, 0.180283, -0.200944, -0.363248, 0.259741, -0.429648, 0.022931, -0.366864, 0.085001, 0.593463, 0.243563, 0.025581, -0.091797, 0.108425, 0.000194, -0.391421, -0.268491, -0.092034, 0.123792, -0.242231, 0.005489, 0.141646, 0.078162, 0.082325, -0.178, 0.353059, 0.081549, 0.311763, -0.316314], [-0.286526, -0.080343, 0.054728, 0.180667, -0.445752, 0.197812, 0.599902, 0.158746, -0.163346, 0.064441, -0.145816, 0.133942, -0.335275, 0.046066, -0.124188, 0.343439, -0.238369, -0.298038, -0.451211, 0.078756, 0.228347, 0.440294, -0.391886, -0.051209, -0.065045, -0.057626, -0.244074, 0.175188, 0.011686, 0.491681, -0.212002, 0.288129, 0.106143, -0.070165, 0.119419, -0.261181, 0.222673, -0.039176, 0.170644, -0.121383, -0.163138, -0.139436, 0.32605, -0.109874, 0.570376, 0.284416, -0.142257, -0.066469], [-0.40797, 0.438289, -0.520957, 0.108426, -0.104792, 0.38548, -0.153328, -0.058037, -0.624528, -1.302072, 0.662055, -0.469413, 0.074713, 0.231259, 0.348538, -0.743264, 0.10436, 0.950044, -0.475428, 0.057788, 0.514365, -0.130679, -0.620363, -0.002451, 0.535736, -2.054306, 0.375039, -0.072535, 0.1174, -0.205476, -0.480126, 0.156518, 0.315099, 0.191498, -0.131501, -0.276984, 0.086735, -0.181489, 0.15446, 0.298023, -0.162185, -1.551636, -0.796131, 0.332023, -0.067538, 0.043797, -0.915344, 0.176355], [-0.095563, -0.057776, 0.179053, -0.4518, -0.954933, -1.154379, 0.167423, 0.17654, -0.172495, -0.613336, -0.338911, -0.143434, -0.974159, -0.238073, 0.538456, -0.844811, -0.623136, -0.688915, 0.196752, 0.559455, -0.21854, 0.110051, 0.296308, -1.762144, 0.432498, -0.103192, -0.148974, 0.169548, -0.523176, -0.075768, 0.083988, -0.190005, -0.010452, -0.977857, 0.098394, 0.047373, -0.110416, -0.097418, 0.643149, 0.761181, -0.170722, 0.018828, -0.058145, -0.213256, -0.792571, -0.038135, 0.440035, 0.652964], [0.035707, -0.079143, 0.365524, -0.012635, 0.426174, 0.341852, 0.119024, 0.109854, -0.576987, 0.264509, -0.119644, 0.36833, -0.054204, -0.031111, -0.004817, 0.017756, 0.346762, -0.136957, 0.450918, 0.027809, -0.225857, -0.008296, -0.419409, -0.07953, 0.087553, -0.536895, 0.237133, 0.345762, -0.43419, 0.246956, -0.112262, 0.3368, -0.063051, -0.453809, -0.209437, -0.203299, 0.184252, 0.403674, -0.179058, -0.005248, 0.161917, -0.141195, 0.273297, -0.128248, -0.287978, -0.520432, -0.054741, 0.100035], [0.088342, 0.280201, 0.119519, 0.400287, 0.001682, 0.387457, -0.017495, -0.187257, -0.351768, -0.008426, -0.327983, 0.126067, -0.062729, -0.560938, 0.232246, -0.190318, 0.325277, 0.031707, 0.382825, -0.049845, -0.013551, 0.061269, -0.029774, 0.034264, -0.251896, 0.020323, 0.268085, -0.086058, -0.038804, -0.055351, -0.334617, -0.047341, 0.20782, -0.112144, -0.513323, 0.106138, -0.189532, -0.001307, 0.274865, 0.106436, -0.045657, -0.135356, -0.013474, -0.184285, 0.108372, -0.110338, -0.256523, 0.22812], [-0.147697, 0.602141, 0.10733, 0.447405, 0.246823, 0.517504, -0.207764, -0.29343, -0.990067, 0.255859, -0.306284, 0.071793, -0.058942, -0.561567, 0.620133, -0.294212, -0.279363, -0.507389, 0.348063, -0.267134, 0.176374, -0.148982, -0.093973, -0.044505, 0.392463, 0.261171, 0.262141, 0.008596, -0.35118, 0.067505, -0.20659, -0.081229, 0.25191, -0.184737, -0.253141, -0.270399, -0.455368, 0.029295, 0.084201, -0.010791, -0.032276, 0.137416, 0.002113, -0.198119, -0.121234, 0.39619, -0.015901, -0.128433], [0.297731, -0.915964, -0.352226, 0.585921, 0.171479, 0.046599, 0.066132, -0.339738, 0.083661, 0.041026, 0.009835, 0.236742, 0.178132, -0.481089, -0.777091, 0.08089, -0.226558, 0.016205, 0.271639, 0.082636, 0.075584, -0.228986, -0.159467, -0.640585, 0.237705, -0.083865, 0.140403, -0.333513, 0.342874, 0.355998, 0.395754, 0.401207, -0.807775, 0.163544, 0.074256, 0.010653, 0.030223, 0.123399, 0.061378, -0.213452, -0.199149, -0.075025, -0.06042, 0.205699, -0.080194, 0.140625, -0.285385, -0.184207], [-0.088643, 0.360215, -0.277466, -0.276346, -0.558812, -0.596423, 0.03937, 0.122807, 0.297608, 0.048394, -0.006634, -0.115695, -0.220633, -0.013688, -0.214766, -0.389406, 0.782446, 0.100523, -0.064874, -0.292177, -0.786369, 0.400855, -0.328862, 0.334819, -0.734867, -0.419223, -0.188976, -0.37818, -0.221768, 0.135801, -0.068619, 0.262507, 0.006299, -0.073787, 0.310791, -0.123138, -0.198717, 0.173263, 0.389448, -0.016882, 0.115054, -0.03822, -0.121763, 0.089455, -0.166817, -0.035267, -0.041793, 0.222571], [-0.012067, 0.061441, -0.928291, -0.139792, -0.401451, -0.308195, -0.538715, -0.188891, 0.336279, 0.032416, -0.104355, -0.166959, 0.216483, -0.028139, 0.216183, -0.170327, -0.259787, -0.264982, -0.277904, -0.384184, 0.231171, -0.022496, -0.342555, 0.121725, -0.503164, 0.148655, -0.173627, -0.180887, -0.239051, 0.289806, -0.232061, 0.134099, -0.167579, -0.178905, 0.173417, -0.087905, 0.138617, 0.234926, -0.209912, 0.005121, 0.025828, 0.003597, -0.18437, 0.114107, 0.085425, -0.160925, 0.045836, 0.031861], [-0.062474, -0.301292, 0.449291, 0.254165, 0.218261, -0.503485, 0.35038, -0.24672, -0.130791, -0.22103, -0.017549, -0.084059, -0.228205, 0.299985, -0.206107, -0.054433, 0.289011, 0.203363, 0.083172, -0.369768, -1.087012, 0.500275, -0.308004, 0.253317, 0.131327, 0.16401, 0.130641, -0.035166, 0.395289, -0.151008, 0.088497, -0.45443, -0.144713, -0.23829, -0.167655, -0.333579, -0.080616, -0.139748, 0.102412, -0.01994, -0.190677, 0.167649, 0.143785, 0.060738, 0.102402, 0.011868, -0.101893, -0.200753]]
SEQ_BI = [0.063895, 0.60359, 0.208456, -0.18828, 0.012348, 0.163803, 0.350625, 0.151843, -0.205947, -0.221086, 0.093702, 0.101655, 0.245435, 0.070762, 0.247832, 0.057788, 0.426974, 0.472061, 0.585854, 0.40725, 0.837041, 0.986343, 0.738429, 0.835665, 1.339084, 0.425133, 0.445904, 0.465909, 0.710287, 0.529526, 0.520311, 0.218151, -0.357031, 0.09241, 0.195861, 0.196252, -0.221353, -0.411905, -0.266584, 0.12721, 0.389463, -0.07781, -0.142197, -0.269994, 0.045126, -0.144215, -0.277019, 0.402885]
SEQ_WH = [[0.076266, 0.128005, 0.174846, 0.022059, 0.336952, 0.01585, -0.110819, 0.556595, 0.97668, -0.140903, -0.036824, 0.242349, -0.003116, 0.438649, 0.122249, 0.100433, 0.708039, -0.506915, -0.223856, 0.083256, -0.116799, -0.594013, 0.168191, 0.380004, -0.678684, -0.047049, -0.652251, 0.134914, 0.439642, -0.56084, -0.303939, -0.817753, 0.698335, -0.402704, 0.257191, -0.391608, 0.541378, 0.568778, -0.569663, 0.085597, 0.372051, -0.187425, 0.268229, 0.270768, 0.284746, -0.270172, 0.238816, -0.166146], [-0.26474, -0.263101, 0.242601, 0.101258, 0.163504, 0.73138, -1.19928, -0.451964, -0.727777, 0.127575, 0.087848, 0.565722, 0.351414, -0.77777, -0.345663, -0.459538, -0.2001, 0.089947, 0.877896, 0.65955, 0.168815, 0.341956, 0.900483, 0.350989, 0.373378, -0.760202, -0.122974, -0.243405, -0.627252, 0.263207, 0.656451, 0.775451, -0.258133, 0.601885, 0.202441, 0.040011, -0.321605, 0.083818, -0.380387, -0.277883, -0.275716, 0.47057, -0.264935, -0.326026, -0.019846, -0.734513, 0.091987, 0.146977], [-0.373271, 0.258748, -0.595863, 0.178098, 0.240105, 0.631063, 0.466016, 0.109682, 0.318008, 0.54966, 0.309263, 1.08311, 0.300123, -0.132002, 0.756158, 0.026134, 0.220135, 0.546875, 0.738219, 0.221633, 0.161334, 0.328816, 0.463641, 0.433623, 0.434503, 0.03145, 0.848224, 0.595311, 0.16234, 0.189524, 0.46453, 0.63737, -0.200324, 0.748646, 0.078504, 0.037942, 0.215796, -0.038268, -0.026632, 0.356123, 0.469303, 0.431006, 0.482832, 0.17266, -0.633411, 0.025278, -0.032881, 0.289276], [-1.015607, -0.216975, 0.175215, -0.048729, -0.43989, -0.390127, -0.166545, -0.792882, -0.663627, -0.199803, -0.786599, -1.078724, -0.53936, -0.115916, -0.279452, -0.270678, 0.290134, 0.035476, 0.255429, -0.118285, -0.061145, -0.310093, 0.328267, 0.117387, 0.547749, -0.212429, 0.415265, -0.327816, -0.6011, 0.989929, -0.10426, 0.401315, -0.390902, -0.532614, 0.265896, 0.712328, -0.357761, -0.603603, 0.167176, 0.392852, 0.340697, 0.145643, -0.498818, 0.024241, -0.429497, 0.012686, -0.039566, -0.120912], [-0.037001, -0.141478, -0.833151, 0.343448, -0.132744, 0.59379, -0.612447, 0.335379, 0.296739, 0.10828, -0.250987, 0.121984, 0.219854, 0.270306, -0.130649, -0.042613, -0.422901, -0.406363, -0.171225, 0.467329, -0.074527, -0.041244, -0.657919, -0.036554, -0.222672, -0.70541, 0.027481, -0.575618, -0.654295, -0.816808, 0.002871, -0.741146, 0.025302, -0.255492, -0.173515, -0.035593, 0.356458, 0.937838, -0.25305, -0.27926, -0.193493, 0.117243, 0.034757, -0.254133, 0.246551, -0.070684, -0.143653, 0.122277], [0.236446, -0.167291, -0.310329, -0.247281, 0.188151, 0.146348, -0.044937, 0.321207, 0.766452, 0.174471, -0.095148, 0.343962, -0.285813, -0.186938, -0.038699, -0.027845, -0.739166, -0.280266, -0.635139, -0.098779, -1.196018, 0.118371, -0.476106, -0.951025, -1.116961, -0.803358, -0.683918, -0.190869, -0.663154, -0.413467, -0.629686, -0.750062, 0.216678, 0.127591, -0.143375, -0.275466, 0.074054, 0.754563, -0.138111, -0.227319, 0.476982, -0.094652, -0.215631, -0.054551, 0.170534, 0.450379, 0.180791, -0.244912], [0.005218, -0.029487, 0.424051, 0.542489, 0.30069, -0.387876, 0.479294, -0.057852, -0.470419, 0.242338, -0.292842, 0.306991, -0.300135, -0.551301, 0.095537, 0.618308, 0.32384, -0.282134, 0.476537, 0.160747, -0.774631, -0.566189, -0.169372, 0.126942, 0.223301, 0.044255, 0.316003, 0.483425, 0.1533, -0.296239, -0.481594, 0.183123, -0.534505, -0.047874, -0.485675, -0.234658, -0.029365, -0.285036, 0.72076, 0.121483, -0.453557, -0.013934, -0.05531, 0.153872, -0.362734, -0.573151, 0.018966, -0.155452], [-0.135896, 0.796538, -0.080532, -0.322726, -0.376343, -0.404794, 0.079694, -0.036355, 0.051482, -0.252497, 0.211612, -0.78109, -0.063145, 0.223722, -0.138007, -0.138664, 0.176629, 0.301331, -0.046209, -0.33507, -0.032995, -0.426229, -0.101449, -0.580649, 0.69395, 0.791167, 0.060266, 0.453578, 0.368021, -0.13595, 0.365796, -0.275549, 0.026229, -0.066483, 0.119081, 0.467358, 0.262525, -0.106647, -0.209298, 0.523403, 0.866741, 0.021991, 0.280118, 0.19766, -0.107491, 0.807134, 0.00368, 0.195736], [0.043751, 0.186756, -0.509399, 0.038338, -0.819668, -0.075591, 0.096546, 0.745644, 0.62915, 0.152871, -0.46636, -0.918343, -0.495289, 0.942704, -0.164997, -0.497718, 0.493957, 0.850283, -0.175206, 0.20937, -0.247193, 0.296629, 0.97273, 0.338148, 0.856694, -0.510572, 0.108434, -0.17962, 0.387879, 0.664724, 0.834278, 0.218904, 0.056123, -0.314619, 0.530148, 0.450668, -0.417614, -0.122333, -0.813662, 0.361101, 0.676625, -0.126849, 0.41995, -0.153576, 0.036651, 0.677643, -0.161981, 0.154627], [0.035682, -0.257589, 0.76653, 0.258888, 0.196716, -0.262631, -0.226834, -0.227434, -0.288441, 0.333112, 0.449562, 0.951694, 0.288525, -1.082209, 0.020065, 0.034991, 0.141202, -0.617016, -0.103532, 0.064221, 0.108266, 0.196922, 0.002487, -0.637083, 0.401355, -0.252697, 0.201241, 0.245457, -0.421502, 0.380742, 0.169487, -0.208133, -0.257639, 0.418408, 0.238689, 0.03646, -0.148956, 0.243724, -0.084515, -0.473028, -0.230726, 0.363709, 0.140727, 0.373085, -0.2823, -0.171181, 0.607673, 0.253804], [0.655792, 0.131774, 0.38562, 0.307248, 0.772364, 0.10844, 0.222425, 0.238725, -0.247463, 0.955757, 0.275293, 0.107343, 0.02823, 0.0052, 0.227069, 0.154742, 0.029777, -0.590043, 0.254156, 0.72338, 0.774371, -0.503014, -0.61085, -0.43417, 0.166414, -0.582533, 0.3431, 0.603738, 0.52778, -0.884812, 0.367725, 0.501936, 0.169032, -0.214139, -0.172806, -0.026806, -0.47159, -0.245581, -0.043539, 0.019291, 0.105921, 0.420671, 0.52902, 0.528648, 0.031505, -0.100271, -0.019304, -0.408519], [-0.115575, -0.324958, 0.85685, 0.222593, 0.538418, -0.423027, -0.127276, -0.045821, 0.452255, 0.485781, 0.028729, 0.241272, -0.097082, 0.195134, 0.267671, 0.31461, -0.184412, -0.148402, -0.015241, -0.417538, -0.037411, -0.981366, -0.756465, -0.631842, -0.784722, -0.487819, -0.062179, -0.048916, -0.353305, -0.555396, -1.124472, 0.028231, -0.085953, 0.000448, -0.287845, -0.276452, -0.134866, 0.221858, -0.240835, 0.192625, -0.201783, 0.558439, 0.164887, 0.484688, -0.130661, 0.312496, 0.468064, -0.128497], [0.092855, 0.133133, -0.504691, -0.049733, -0.329825, 0.335707, -0.227538, 0.119365, 0.498596, -0.400279, 0.031433, 0.167745, 0.30634, 0.392377, 0.12946, -0.022536, 0.383389, -0.069334, 0.342965, 0.363707, 0.135836, 1.289327, 0.059715, 0.734705, 0.257967, -0.628868, 0.168089, -0.041965, 0.249825, -0.437147, 0.175739, -0.566789, 0.357144, 0.435193, 0.131776, 0.097072, 0.194377, 0.206863, -0.5464, -0.470618, -0.008894, -0.117539, -0.32404, -0.493862, 0.172405, -0.2448, -0.345318, -0.446404], [-0.530278, -0.336706, 0.261231, -0.246432, -0.138597, -0.397996, 0.648375, 0.136157, 0.023795, 0.959705, -0.470483, -0.222439, 0.027651, 0.28422, 0.514205, 0.530785, -0.350758, 0.546616, -0.721294, -0.786051, 0.172798, 0.689725, -0.462879, 0.343743, -0.273938, -0.01741, 0.59118, 0.379739, -0.072886, -0.189542, 0.821132, -0.458921, -0.276126, -0.419776, -0.735752, 0.00787, -0.321588, -0.117399, -0.094858, 0.165324, 0.352236, 0.353014, -0.066968, 0.956681, -0.086605, 0.321603, -0.45897, -0.039965], [-0.204577, -0.545789, 0.155505, -0.094634, 0.18308, 0.164817, -0.425414, -0.062073, -0.270045, 0.377994, 0.015169, 0.381656, 0.084883, -0.541772, -0.038757, -0.175167, -0.233436, -0.416642, 0.032999, -0.445259, 0.228824, -0.491243, -0.218854, -0.582896, -0.158402, -0.309524, -0.837833, 0.024097, -0.097743, -0.356639, -0.161474, -0.08981, 0.268904, -0.070674, 0.585091, 0.207618, -0.350728, 0.066115, -0.272468, 0.275632, 0.147501, -0.161756, 0.517678, 0.54247, -0.234112, 0.082436, 0.464394, 0.021149], [0.407553, 0.168739, -0.572329, -0.375748, -0.164553, 0.447707, 0.30852, 0.057713, -0.352659, -0.198309, -0.034185, -0.114272, 0.153828, -0.016556, 0.125593, -0.042734, 0.720564, 0.042535, 0.251497, -0.155494, 0.209191, -0.479972, 0.08234, -0.200557, 0.548082, 1.140816, 0.309113, 0.399059, 0.231585, 0.026314, -0.194268, 0.592825, -0.312718, 0.333548, -0.074971, -0.597704, -0.558323, -0.04642, -0.330881, -0.190973, 0.052679, -0.304097, 0.312455, -0.081522, 0.197318, 0.448291, 0.195048, 1.126577]]
SEQ_BH = [-0.194642, 0.342952, -0.052875, -0.244731, -0.103445, 0.341764, 0.126488, 0.163518, -0.228501, -0.296111, 0.493773, 0.208116, 0.356397, -0.031762, 0.209163, -0.070434, 0.278248, 0.557824, 0.447513, 0.567304, 0.551642, 0.741853, 0.452704, 0.592697, 1.152675, 0.462579, 0.734704, 0.553743, 0.940194, 0.640453, 0.642155, 0.381823, 0.1009, 0.309079, -0.1041, -0.119817, -0.336362, -0.337241, 0.204151, 0.218735, 0.425931, 0.212988, -0.048179, -0.381481, 0.287742, 0.225095, 0.034034, 0.013047]
SEQ_HEAD = [
    ([[0.092036, -0.034087, 0.226, 0.195639, 0.160746, -0.224694, 0.245956, -0.142036, 0.124066, -0.2628, 0.310743, 0.022724, -0.11516, 0.012431, -0.24804, -0.055532, 0.109355, 0.011841, 0.104621, 0.172766, 0.037837, -0.335891, -0.111841, 0.422887, 0.087804, -0.218328, 0.211154, 0.009764, -0.065539, 0.034114, -0.056208, 0.031701, -0.217233, -0.210399, -0.120584, 0.153736, -0.121807, -0.090079, 0.005821, 0.080779, 0.090734, 0.156734, -0.155319, 0.04044, 0.076875, 0.021665, -0.0628, -0.587664, -0.161503, -0.072175, 0.138269, -0.084723, -0.169851, 0.012345, -0.052613, 0.195779, -0.112486, -0.029359, 0.09009, 0.156778, 0.26746, -0.015889, -0.042958, 0.043705], [0.023682, -0.083907, 0.017938, 0.105469, -0.097792, -0.108975, 0.114687, -0.030515, 0.112683, -0.240597, 0.184289, -0.002856, 0.075518, -0.127256, -0.164089, 0.049035, 0.050524, 0.123553, 0.039271, -0.098455, -0.046676, -0.022944, 0.036693, -0.029537, -0.119828, -0.026761, -0.007126, 0.098784, -0.093812, -0.035112, 0.049862, -0.039381, 0.028686, -0.198406, 0.06389, -0.12798, -0.176817, 0.086677, -0.066271, 0.030746, -0.065037, 0.059791, 0.083602, -0.114053, -0.069951, -0.051984, 0.103656, -0.249508, 0.101561, 0.078704, 0.119822, 0.30423, -0.145717, -0.136975, 0.268977, -0.013516, 0.061069, -0.054996, 0.014972, 0.266934, -0.008153, 0.056118, -0.014038, -0.010328], [0.129796, -0.074721, -0.052614, 0.064084, -0.076149, -0.180595, 0.171812, -0.01781, 0.119361, -0.167186, 0.174795, -0.127065, 0.091149, -0.045446, -0.06628, 0.030671, -0.141589, 0.154189, 0.04337, 0.064636, 0.061234, -0.111509, 0.064618, -0.119351, -0.187069, 0.048865, -0.140072, 0.13724, 0.036125, -0.179065, -0.051238, -0.055939, 0.06175, 0.018388, -0.093085, -0.272208, 0.0506, 0.005926, -0.074349, -0.198288, 0.108077, -0.072203, 0.067766, 0.077055, -0.113913, -0.0656, 0.070698, -0.03209, -0.012593, -0.098104, -0.091445, 0.158148, -0.17202, -0.163337, 0.053701, -0.258315, 0.053195, 0.170449, -0.103749, 0.056378, -0.083552, 0.020735, -0.045485, -0.075858], [0.02617, -0.14106, -0.372327, -0.097029, -0.227588, 0.188108, -0.187062, 0.119916, -0.005722, 0.039482, -0.192519, 0.100638, 0.177989, 0.098503, -0.120331, 0.086284, 0.217059, -0.29123, 0.250462, -0.20524, 0.147648, 0.015283, 0.072975, -0.110239, 0.275659, 0.072869, 0.012376, -0.173327, 0.205059, 0.024411, -0.133225, 0.030515, 0.271954, -0.033761, 0.093317, -0.036015, 0.232625, -0.086112, -0.05984, -0.074332, 0.010661, -0.270958, -0.186729, -0.109048, 0.115597, -0.153862, -0.184984, 0.327922, -0.07563, 0.09766, -0.053139, -0.293036, -0.226393, 0.053298, 0.045033, 0.0667, 0.233035, -0.017346, 0.22692, -0.096779, -0.222444, 0.132253, 0.167856, 0.166221], [0.091852, 0.216724, -0.401339, -0.082636, 0.2608, -0.097157, 0.089052, -0.076581, 0.278158, 0.03115, -0.274681, 0.087953, 0.234899, 0.512399, -0.015935, -0.11395, -0.169099, 0.069868, 0.429328, 0.274964, 0.224612, 0.055023, -0.019305, -0.115669, -0.022374, -0.043454, -0.205028, -0.20839, -0.081392, -0.228726, -0.532582, 0.072214, 0.248891, -0.059882, 0.298015, -0.111729, 0.002642, 0.364633, 0.068863, -0.007669, -0.00649, -0.361812, 0.020232, -0.027031, -0.134786, -0.306981, 0.012376, 0.250679, -0.105146, 0.019302, -0.073895, -0.131284, -0.211411, 0.167417, -0.424373, 0.00271, -0.206246, 0.078333, 0.017896, -0.163254, -0.508515, 0.090762, 0.010563, 0.118551], [-0.253717, -0.185393, 0.060189, -0.024909, -0.070552, -0.07949, -0.165017, 0.147931, 0.033045, -0.069387, -0.072568, -0.133434, -0.141377, -0.217199, -0.027775, 0.128908, -0.007608, 0.079408, -0.1017, -0.025109, 0.150795, -0.061078, -0.070415, -0.079519, -0.061941, 0.059322, 0.01666, -0.030257, -0.003383, 0.116159, 0.07324, -0.036227, 0.219102, -0.012133, -0.08573, 0.013178, 0.084327, -0.046754, 0.026188, -0.169752, 0.021111, 0.040269, 0.180863, 0.047931, 0.044031, -0.057464, -0.218211, 0.21458, 0.117067, 0.125509, -0.099812, 0.171889, 0.030336, 0.083104, 0.308152, -0.224183, 0.021609, 0.085507, 0.015121, 0.01431, -0.04857, -0.015337, 0.025942, -0.071053], [-0.23632, 0.069663, -0.274266, -0.421499, -0.013648, -0.112653, 0.009249, -0.027191, -0.068253, 0.147527, 0.22548, 0.27839, 0.124184, 0.342454, 0.175581, 0.206891, -0.155238, -0.240551, -0.02031, 0.252964, -0.049656, 0.494645, 0.158274, 0.435449, -0.05185, -0.308433, -0.098374, 0.218449, -0.144381, -0.057739, -0.052893, -0.008034, 0.100734, -0.054289, -0.206944, -0.140597, -0.216266, 0.082913, 0.163181, 0.143243, -0.315992, -0.189419, 0.130208, 0.090619, -0.0039, -0.194411, 0.301902, -0.366244, 0.147208, 0.082711, 0.190401, 0.316378, -0.253122, -0.166425, -0.111199, -0.267259, -0.297498, -0.413537, -0.035901, 0.044964, 0.130522, -0.162722, -0.249459, 0.289818], [0.042296, -0.104677, -0.132671, 0.094908, 0.077431, -0.051083, 0.083556, 0.123708, 0.020229, 0.114052, -0.004064, -0.029829, 0.008362, 0.008598, -0.065732, 0.02914, 0.056093, 0.08613, -0.005441, -0.04612, -0.083182, 0.291359, -0.075541, -0.031218, -0.204359, 0.103745, -0.005758, 0.092479, -0.049624, 0.055044, 0.238997, 0.078069, -0.104696, 0.074739, 0.044373, -0.110377, -0.006577, 0.001636, 0.074758, -0.174474, -0.007432, 0.062966, 0.012105, -0.013358, -0.062673, -0.032919, 0.301405, 0.079127, -0.094039, 0.097938, 0.028325, -0.183849, -0.06744, -0.104488, 0.14288, -0.038548, -0.300189, -0.09989, -0.233002, -0.112357, 0.040448, -0.304123, -0.125919, -0.070226], [-0.086651, -0.079229, -0.082137, -0.101139, 0.12406, 0.043245, -0.048249, -0.072491, 0.190196, -0.054634, 0.109351, 0.255078, 0.034394, -0.154442, -0.09549, 0.16353, -0.131532, -0.083435, 0.085778, -0.072367, 0.187064, 0.184514, -0.163021, -0.134933, -0.220344, 0.091276, 0.061189, 0.108298, -0.269548, -0.055253, -0.091405, -0.439824, -0.315707, -0.072116, -0.1745, -0.084474, 0.278929, 0.092976, 0.160729, 0.063879, 0.061134, 0.014949, 0.158242, -0.498136, -0.322157, -0.112962, 0.158159, -0.057285, 0.095688, 0.060818, 0.030939, 0.03615, -0.113782, -0.076162, 0.129001, -0.018792, -0.164367, 0.075967, -0.147367, 0.014645, -0.00266, -0.17011, 0.210698, 0.051055], [-0.325351, -0.228485, -0.01689, 0.210181, -0.191292, -0.069956, -0.014241, 0.087791, -0.149201, 0.192642, -0.329919, 0.162605, -0.157241, -0.465233, -0.04584, -0.465746, 0.092075, -0.102758, -0.011488, -0.016851, 0.258802, 0.01537, -0.613894, -0.015016, 0.01892, -0.076478, -0.27206, -0.121428, -0.117595, 0.107523, 0.164644, 0.132196, -0.198778, -0.145936, -0.016298, -0.392733, 0.020316, 0.112337, 0.065518, 0.068273, -0.143608, -0.438333, 0.041513, 0.098032, 0.122657, -0.20904, -0.085252, -0.050258, -0.040243, 0.046267, -0.083695, 0.080841, -0.181689, 0.124188, -0.039929, -0.039827, -0.062796, -0.03884, -0.230532, 0.093024, -0.077075, -0.091644, 0.3217, 0.061039], [0.20803, 0.046191, -0.049144, 0.012267, 0.105379, -0.176319, 0.072162, 0.187649, -0.16066, -0.109188, -0.151238, 0.052825, -0.141007, 0.115622, -0.152876, -0.110181, 0.190869, -0.025643, 0.03354, 0.065243, -0.07073, -0.087912, 0.057649, 0.10945, -0.026817, 0.069728, 0.098459, 0.013794, -0.012695, 0.281311, -0.002971, 0.230153, -0.014356, 0.091367, 0.003445, -0.026355, -0.100611, 0.019307, -0.020669, -0.040811, -0.001984, 0.066797, 0.020158, 0.13064, -0.106041, 0.127808, -0.106927, -0.017126, 0.102916, -0.137501, 0.022514, 0.183169, -0.018564, -0.019287, 0.036483, 0.072802, 0.0789, -0.195824, -0.061929, 0.004651, 0.101965, -0.031993, -0.077329, -0.154375], [0.389793, -0.089785, -0.100406, 0.198247, -0.024385, -0.20793, 0.098031, -0.010721, 0.176894, -0.353901, 0.151835, 0.401419, 0.07731, -0.210214, 0.400527, -0.420964, -0.095447, 0.154464, 0.091482, -0.031367, 0.369901, 0.075115, 0.337849, -0.326748, 0.166161, -0.203253, -0.066337, -0.010314, -0.06661, -0.092678, -0.206259, -0.040488, -0.113084, -0.225277, 0.015106, -0.115525, 0.004704, 0.141044, 0.332909, 0.029012, 0.503032, 0.373432, -0.048557, -0.281105, -0.238878, 0.1527, 0.253473, -0.286447, 0.058405, -0.226901, 0.066224, -0.006222, -0.359252, -0.257191, 0.095313, -0.178003, -0.130062, 0.221939, -0.429812, 0.452513, -0.15213, -0.440394, 0.16884, 0.102139], [0.125567, 0.111865, 0.050044, -0.164953, -0.022126, 0.12702, -0.021652, 0.142957, -0.096773, 0.033347, 0.064849, 0.738965, 0.233893, 0.013869, -0.09243, 0.028455, 0.301492, 0.093455, -0.107413, -0.172448, -0.024688, 0.179374, 0.051235, -0.124293, -0.004005, 0.261205, -0.13769, 0.187529, -0.130331, 0.019859, -0.059713, 0.022595, -0.03285, 0.008413, 0.099272, -0.060573, -0.155033, 0.015871, 0.005498, -0.033399, 0.025758, 0.242267, 0.000182, 0.226588, -0.066418, 0.198316, 0.047505, 0.21827, 0.148064, -0.128946, 0.080706, 0.059947, 0.04904, -0.043343, -0.013734, 0.079632, -0.092028, -0.046765, 0.255792, 0.231965, -0.061728, 0.165463, -0.144967, -0.100203], [-0.298128, -0.002879, -0.12357, 0.163402, -0.164177, -0.043488, -0.059106, 0.140081, 0.127175, 0.002114, 0.030343, 0.381407, -0.054994, 0.202225, -0.012165, 0.166343, 0.094194, 0.062629, 0.010162, 0.008706, -0.171009, 0.033695, 0.013892, 0.006241, -0.011498, 0.12038, -0.07076, -0.095021, 0.026535, -0.160484, -0.100692, -0.139331, -0.005408, -0.062215, 0.032125, -0.05039, -0.031638, -0.076551, -0.088351, -0.137219, 0.123386, 0.033056, -0.09116, 0.43281, -0.141336, 0.02836, 0.143135, -0.083336, 0.133047, 0.04976, -0.173898, 0.074999, -0.06278, -0.13146, 0.083332, 0.039248, -0.130342, 0.205884, 0.320638, 0.228235, -0.122487, 0.253946, -0.107691, -0.018419], [0.078961, -0.012452, 0.087349, 0.198108, 0.198949, 0.068962, 0.020751, 0.137109, 0.026855, -0.135858, 0.007598, -0.215756, -0.097968, 0.044713, 0.031875, -0.195159, 0.168772, -0.461686, -0.045615, 0.041972, 0.124107, -0.058621, -0.013352, -0.170996, 0.181274, 0.073865, -0.275981, -0.004818, -0.5461, 0.098997, 0.141543, -0.03418, -0.108863, 0.004722, -0.03909, 0.29051, 0.315702, 0.056897, 0.455091, -0.312673, 0.0939, -0.059558, -0.155545, 0.115585, 0.1079, 0.080182, 0.08406, 0.020839, 0.327726, 0.16735, -0.115178, 0.056801, -0.049093, -0.355917, 0.01567, 0.545698, 0.136362, -0.230699, 0.228057, 0.11339, 0.004207, -0.089665, 0.105364, -0.299835], [-0.118478, 0.102048, 0.487927, -0.027731, 0.084216, -0.191992, 0.231247, -0.000849, 0.026791, -0.122889, -0.194084, -0.145409, 0.143191, 0.17489, 0.145687, 0.110712, -0.114798, -0.000454, -0.11518, -0.182702, 0.123608, -0.32939, -0.262562, -0.052665, -0.129733, -0.1192, -0.070609, -0.15071, -0.234808, -0.061622, -0.052924, -0.250715, -0.077767, -0.07914, 0.36503, 0.086069, -0.330748, -0.2555, -0.425587, -0.045325, -0.024967, -0.139948, -0.027159, -0.098403, -0.173139, -0.068457, -0.153724, 0.044414, -0.228797, -0.012359, -0.075329, 0.313879, 0.064243, 0.209323, 0.100531, -0.128729, 0.243698, 0.168745, 0.297601, -0.152463, 0.174615, 0.186524, 0.068572, 0.014811], [-0.160165, 0.292632, -0.089028, 0.031209, -0.064582, -0.308882, 0.242714, -0.042629, -0.064803, -0.133631, -0.189975, 0.019089, 0.427322, -0.256962, -0.015924, 0.05554, -0.188526, 0.55343, 0.086904, -0.011135, 0.256417, 0.246801, 0.005681, 0.30909, 0.013408, -0.179915, 0.055855, -0.127872, 0.220056, -0.056184, -0.130146, -0.264577, 0.025063, -0.447431, -0.555919, 0.254591, -0.335488, -0.071479, -0.28241, 0.066651, 0.461921, 0.081505, -0.121117, -0.205524, -0.064814, 0.046576, -0.019788, 0.133445, -0.474236, -0.401674, -0.053887, -0.024648, -0.054658, 0.368151, 0.02391, 0.029172, 0.184514, 0.21323, -0.405475, -0.25704, -0.279294, -0.100964, -0.011543, -0.219496], [0.121514, 0.235307, 0.093841, 0.105583, 0.018125, 0.270683, 0.209206, 0.062792, 0.133474, -0.069941, -0.165152, 0.171006, -0.093584, -0.01164, 0.072425, 0.213795, 0.18961, 0.186391, -0.140208, -0.114116, -0.228502, 0.010367, -0.049237, 0.254201, 0.108666, -0.327575, 0.491633, 0.042965, 0.023595, -0.02365, 0.118383, 0.170967, 0.218882, -0.043804, 0.191083, -0.113905, 0.248163, -0.168821, 0.286356, -0.049131, 0.027481, -0.084174, -0.023351, -0.008708, 0.129282, -0.143386, -0.133518, 0.217605, -0.197911, -0.047437, 0.109561, -0.099198, -0.042314, -0.087645, 0.039843, 0.016744, 0.197712, 0.045415, -0.034303, -0.164452, -0.386016, 0.298481, -0.047069, 0.038743], [-0.00132, 0.017295, -0.093589, 0.27786, -0.050835, -0.192067, 0.008598, -0.040917, -0.152918, 0.138347, 0.264345, -0.103491, -0.210774, 0.091794, 0.012304, -0.011522, -0.04312, 0.152282, -0.045453, 0.040197, 0.058987, -0.037544, -0.225182, 0.075796, -0.064014, -0.052441, -0.050054, -0.017828, 0.1547, -0.154257, 0.073461, -0.179703, -0.025867, -0.044482, 0.123582, 0.032218, 0.036125, 0.070293, -0.130018, 0.04984, 0.122301, -0.144327, 0.070833, -0.023964, -0.063848, 0.187811, 0.179186, 0.036794, 0.012767, -0.082822, -0.079288, 0.072936, 0.092556, 0.062534, -0.00518, -0.078507, -0.023284, -0.080234, -0.004105, 0.000159, -0.024626, 0.040566, -0.016965, -0.067451], [0.092344, 0.275188, -0.048943, -0.471394, 0.054185, 0.045506, 0.143692, 0.226793, 0.040888, 0.04993, -0.206886, 0.156826, -0.017522, 0.132125, -0.100134, -0.240595, -0.210514, -0.028199, 0.171064, -0.19386, 0.088992, -0.197369, 0.164743, 0.170601, -0.133017, -0.108689, -0.016426, 0.252942, -0.029533, -0.388183, 0.02493, 0.030018, 0.34232, -0.113146, -0.289803, 0.033109, -0.213048, -0.00421, -0.270042, 0.020148, -0.41947, -0.357529, 0.467143, 0.220208, -0.473199, -0.119693, 0.297615, 0.095718, 0.051555, -0.093816, 0.263878, 0.201989, -0.24341, 0.308118, -0.220622, -0.660964, -0.17687, 0.021502, -0.030858, -0.144959, -0.158624, -0.222748, -0.042587, 0.237754], [-0.093485, 0.031752, 0.131897, -0.133577, -0.262303, -0.046217, -0.063982, 0.075554, 0.266698, 0.119091, -0.1147, -0.304037, 0.017442, -0.308809, 0.009124, -0.050768, -0.212931, 0.029405, -0.2473, -0.091549, -0.110927, -0.067847, -0.164208, -0.287973, -0.023047, 0.170826, -0.009122, 0.197022, 0.19162, 0.071082, -0.022179, -0.417794, -0.268104, 0.059175, -0.125238, 0.124147, 0.376843, -0.111511, 0.215559, 0.281664, 0.05542, 0.247275, 0.051737, 0.129836, -0.07627, -0.040533, -0.003288, -0.019348, 0.044658, 0.075209, -0.253646, -0.089526, 0.040555, -0.243631, 0.097758, -0.168517, -0.300892, -0.362795, 0.040167, -0.01112, 0.363317, -0.213925, 0.106148, 0.25481], [0.074676, -0.128372, -0.025231, 0.30531, -0.094746, -0.099972, -0.005694, 0.283202, 0.239787, 0.019298, 0.271039, 0.147552, -0.217213, 0.107801, -0.054703, -0.125909, -0.333988, -0.395108, -0.056503, 0.168426, -0.109998, -0.264683, 0.329235, 0.138048, -0.295975, 0.322286, 0.139958, -0.077337, 0.324254, -0.016282, 0.04397, 0.045917, -0.180546, -0.099804, -0.225004, -0.01897, -0.166978, 0.138828, -0.122431, -0.131276, -0.010381, -0.09061, -0.011367, 0.288255, -0.089989, 0.213508, -0.154429, 0.23649, -0.323411, -0.236179, 0.311357, -0.154942, 0.049544, -0.098198, 0.003319, -0.063435, -0.035255, 0.106956, -0.28799, 0.081972, 0.14912, 0.100122, 0.230628, 0.740728], [0.386718, 0.000702, -0.043849, 0.169158, 0.083218, 0.192383, 0.323674, -0.291278, 0.267579, 0.140985, 0.474173, -0.129914, -0.028855, -0.225004, 0.006947, -0.102896, 0.178754, -0.065504, 0.064368, 0.152509, 0.036501, 0.157033, 0.213297, 0.206673, -0.159724, 0.145403, 0.050914, -0.279804, -0.1236, -0.195216, 0.000476, 0.201111, -0.339382, 0.211126, 0.084328, 0.237389, -0.032253, -0.08115, 0.291894, 0.191255, 0.349852, 0.372958, 0.072405, -0.226238, -0.129581, 0.216751, -0.0955, 0.363207, -0.250901, -0.27532, 0.415664, -0.218932, 0.177082, -0.047784, -0.114544, -0.166925, 0.044578, 0.066925, -0.075296, 0.114011, 0.368455, -0.039825, 0.335668, 0.367192], [-0.168796, 0.201866, -0.031375, 0.148378, 0.122381, -0.150639, 0.127013, -0.126918, 0.208546, 0.030193, 0.208338, 0.116357, -0.19735, -0.174052, -0.008242, 0.062688, 0.01847, 0.055757, 0.041216, -0.162664, 0.135608, -0.124123, -0.071314, 0.187771, -0.014626, -0.087865, -0.134386, -0.325217, 0.312632, 0.130723, 0.087512, 0.276978, -0.191043, 0.045619, -0.419551, -0.116234, -0.054612, 0.16457, 0.071729, -0.013552, -0.04957, -0.303357, 0.261161, -0.227348, 0.029344, 0.209062, 0.011558, -0.398643, 0.078093, -0.208169, 0.339443, 0.040396, -0.033549, 0.191748, 0.182634, 0.102231, -0.041967, 0.286299, 0.061309, -0.166155, -0.274364, -0.107754, -0.091959, 0.001483], [0.047589, -0.189132, -0.075173, 0.302115, 0.07211, 0.221226, -0.160648, 0.027891, 0.122437, 0.065024, 0.212999, -0.334236, -0.218452, 0.032043, 0.092322, -0.029782, -0.050965, 0.14265, -0.040491, -0.060538, -0.054783, 0.268448, 0.163897, 0.013819, 0.175122, 0.046446, 0.111304, 0.150971, -0.133179, -0.12387, 0.15294, 0.008801, -0.064555, 0.182362, -0.321567, -0.364639, 0.070512, -0.197761, 0.295882, 0.041043, -0.131414, -0.022744, -0.115334, -0.063795, 0.013134, 0.01177, 0.177538, -0.098627, 0.260679, 0.002061, -0.287152, -0.359525, -0.205885, -0.152408, 0.101367, -0.307485, 0.223073, -0.04136, -0.16958, -0.264724, 0.137544, -0.109298, -0.040508, 0.047313], [-0.108386, -0.246672, -0.150284, 0.125606, 0.006693, -0.148793, -0.074121, 0.153732, -0.06726, 0.109058, -0.093659, -0.170646, -0.164007, 0.191793, -0.114804, 0.161438, 0.086391, 0.012533, -0.330801, 0.145968, 0.089003, 0.037693, -0.112808, -0.323776, 0.005769, -0.063361, -0.05515, 0.01111, 0.112409, -0.34551, -0.214718, 0.033095, 0.235056, -0.050872, 0.118512, -0.025833, -0.160472, -0.060638, -0.47984, -0.325713, -0.185982, 0.096188, -0.157376, -0.043285, 0.281649, -0.235673, -0.066297, 0.058713, -0.524709, -0.030402, -0.148025, 0.243612, -0.228045, -0.049974, 0.042432, 0.010301, -0.274377, 0.032743, -0.046026, 0.349773, -0.135558, -0.074797, 0.177027, -0.128227], [-0.169221, 0.432844, 0.192563, 0.402293, -0.184787, 0.212963, 0.142027, 0.110397, -0.059706, 0.219797, 0.215453, -0.279373, -0.269792, 0.114965, 0.267204, -0.071668, -0.018513, 0.119023, -0.047983, 0.329934, 0.018746, -0.139387, 0.009741, 0.206493, -0.27846, 0.151566, -0.074797, -0.050159, -0.159058, -0.096169, 0.072625, -0.087912, -0.156785, 0.204426, 0.247314, -0.15818, 0.22639, -0.018822, 0.230647, 0.195569, -0.041752, 0.309107, -0.181225, -0.406483, 0.038082, -0.148257, -0.051296, -0.028281, 0.078965, -0.013944, -0.157521, -0.159779, 0.133853, 0.269066, 0.067455, 0.200563, 0.033487, 0.042092, -0.119143, 0.439269, 0.015946, 0.138757, 0.186011, -0.167638], [0.128461, 0.317589, 0.154162, 0.374596, 0.042521, -0.023422, 0.513565, 0.045757, 0.158799, 0.141859, 0.533427, 0.191992, 0.268028, 0.119477, 0.058569, -0.059604, -0.106224, 0.073602, 0.504196, 0.321335, 0.271802, 0.319494, 0.121385, 0.486705, -0.186721, 0.098428, 0.281117, -0.000625, -0.211524, -0.224655, -0.109167, 0.036021, 0.071911, 0.106471, 0.097376, -0.200013, 0.128739, 0.171068, 0.08112, -0.028347, 0.514887, 0.307617, -0.145345, -0.185099, -0.050022, -0.294261, -0.058161, 0.130113, -0.177775, 0.077477, 0.504534, 0.311867, 0.283565, 0.177249, -0.307332, -0.038053, 0.293214, 0.344528, 0.203837, 0.336431, 0.124676, 0.261781, 0.25177, 0.234172], [-0.092919, -0.077285, 0.017479, -0.041195, 0.059434, 0.10021, -0.224295, 0.130189, -0.007937, 0.228066, -0.498503, 0.045053, -0.313771, -0.007516, -0.138106, -0.090401, 0.118995, -0.284914, 0.042792, 0.117514, -0.166144, 0.074841, 0.34305, -0.473444, -0.16846, 0.118051, -0.331836, -0.289038, -0.190541, 0.16405, 0.258881, -0.098496, -0.027309, -0.144668, 0.009819, -0.423866, 0.276327, -0.00988, 0.316898, -0.066383, 0.078483, 0.087016, 0.005185, -0.091553, 0.029588, 0.060027, 0.163394, -0.05946, 0.157135, -0.037463, 0.184861, -0.070914, -0.377117, -0.091434, 0.066894, 0.018774, 0.133181, -0.510858, 0.129663, -0.189469, -0.140361, -0.070134, -0.066768, 0.076619], [-0.249279, -0.302418, 0.023036, -0.171332, -0.190301, -0.296458, -0.469107, 0.091506, -0.333956, 0.041003, -0.370915, -0.129915, -0.107185, 0.579251, -0.087632, 0.048854, -0.088745, -0.149114, -0.200974, -0.088541, -0.202467, -0.220816, -0.411029, -0.226971, -0.070891, -0.132784, -0.1913, 0.122226, 0.198148, 0.101842, -0.148198, -0.068132, 0.286402, -0.137047, 0.050706, 0.264349, 0.009835, -0.366488, -0.46767, -0.144394, -0.237854, -0.123111, -0.086602, 0.258112, -0.087525, -0.303875, 0.06654, -0.34365, -0.396223, -0.006731, -0.426211, -0.012403, -0.374236, -0.234156, -0.07448, -0.241415, -0.371087, -0.105874, 0.100176, 0.19613, -0.013868, -0.052431, 0.122273, -0.091052], [0.09286, -0.292239, 0.226163, -0.359858, -0.139143, -0.05525, -0.104754, 0.087007, 0.26299, -0.111995, -0.191897, -0.093609, 0.552174, -0.000492, -0.356243, -0.413541, 0.01561, 0.254394, 0.171541, -0.43317, 0.338713, 0.039016, -0.384069, 0.162032, 0.020714, -0.682344, -0.327728, 0.090905, 0.11209, -0.229065, -0.406093, 0.097225, -0.243828, -0.282571, 0.246735, 0.144013, -0.561998, -0.048192, -0.942014, -0.633338, 0.076752, 0.439811, -0.074432, 0.076003, 0.091162, 0.516214, -0.520201, -0.058555, -0.300029, 0.015495, -0.793012, 0.075113, 0.131304, -0.453967, -0.41097, 0.221311, -0.651814, 0.545269, -0.10443, 0.159529, -0.314602, -0.085597, 0.232154, -0.15787], [-0.074252, -0.093322, 0.1694, 0.271278, -0.113931, 0.343893, 0.038563, -0.233291, 0.031772, 0.602541, 0.232623, 0.298875, 0.179393, 0.047198, 0.19931, 0.468033, 0.310661, 0.241811, 0.115586, -0.447693, 0.005584, 0.294413, -0.048151, 0.49667, 0.303511, 0.334257, 0.275271, -0.225122, 0.194298, 0.074172, 0.36531, 0.20595, -0.115153, 0.421926, -0.477008, 0.070224, 0.427735, -0.088372, 0.138858, -0.336616, -0.101306, -0.552419, -0.133774, -0.249088, 0.175992, 0.292535, -0.051894, 0.326225, 0.088122, 0.720507, 0.10994, 0.32973, 0.395347, 0.343393, 0.283123, -0.233612, -0.086473, -0.04252, -0.058088, -0.376304, 0.453248, -0.257097, 0.19117, 0.033792], [0.348278, -0.353717, 0.149538, -0.235707, 0.111145, 0.190656, -0.250725, -0.004924, 0.193385, 0.088071, 0.012555, -0.222106, 0.126161, 0.238287, -0.295675, -0.230145, 0.378835, -0.107321, -0.107242, -0.317602, -0.075651, 0.058566, 0.230893, -0.266203, 0.143958, 0.297269, 0.120779, 0.125945, 0.082154, 0.461764, -0.087505, 0.351872, 0.209322, -0.174459, 0.034405, -0.074989, 0.329201, 0.064791, 0.447409, -0.25997, -0.01927, 0.278764, 0.068505, 0.228355, 0.180647, 0.16862, -0.331043, 0.446312, 0.189606, 0.154201, 0.199923, -0.286425, -0.07005, -0.201671, -0.017198, -0.335995, 0.349941, -0.259638, -0.035247, -0.216015, 0.161984, -0.270714, 0.340517, 0.028941], [-0.020209, -0.274399, 0.190702, 0.059876, -0.192723, -0.107521, -0.110976, 0.257681, -0.183725, 0.350261, 0.479988, 0.330887, 0.074943, 0.31028, -0.11792, -0.127532, -0.188119, -0.13083, 0.194193, -0.093568, -0.059576, 0.077867, -0.205394, -0.078899, 0.091489, 0.567676, 0.443869, 0.445239, 0.143464, 0.143651, 0.067759, 0.047406, 0.156523, 0.139114, 0.420339, 0.166613, -0.022038, 0.128102, 0.19789, 0.04512, -0.043855, -0.283966, 0.019122, 0.183639, 0.082825, -0.221265, -0.027654, 0.082012, 0.111541, -0.015754, -0.031582, 0.010234, 0.409937, -0.111213, -0.013394, -0.180054, 0.295901, 0.032318, 0.050486, 0.10046, 0.377466, -0.034571, -0.101942, 0.239315], [0.31108, 0.334863, -0.026505, -0.175741, 0.266953, 0.092776, 0.281878, -0.843373, 0.464608, -0.107342, -0.149628, -0.104525, 0.304321, -0.631151, -0.036337, 0.188955, -0.01529, 0.32956, -0.082768, -0.039871, 0.204235, -0.178538, 0.281612, 0.128597, -0.168783, -0.270441, -0.13758, -0.487012, 0.02346, -0.337174, -0.082348, -0.077809, -0.462981, 0.270365, -0.148771, -0.091872, -0.000229, 0.41997, 0.113816, 0.243493, 0.233269, 0.424008, 0.516146, 0.026582, 0.029775, 0.377851, 0.106957, 0.488943, -0.097497, 0.063395, 0.164801, 0.045338, 0.065422, -0.164488, -0.339065, 0.233433, -0.319647, 0.222443, -0.09322, 0.24225, -0.10576, -0.10634, 0.335806, -0.352885], [0.076184, 0.108504, 0.129225, 0.196874, -0.266321, 0.002253, 0.196905, 0.413128, 0.145908, -0.543221, -0.210157, 0.163052, 0.186588, 0.387126, 0.018259, -0.306777, 0.112642, -0.061816, 0.27123, -0.759839, -0.091421, 0.312485, 0.257332, 0.215381, 0.114619, -0.113179, 0.047031, 0.3817, -0.130273, -0.152033, -0.115304, -0.013146, 0.176688, 0.161292, 0.174103, 0.035469, -0.12054, -0.124994, -0.002161, -0.378654, -0.243049, 0.132367, 0.028799, 0.237107, 0.101055, -0.121617, -0.076423, -0.098167, 0.456968, 0.418326, -0.14079, 0.043047, 0.201908, -0.176477, -0.244903, -0.043706, -0.313813, 0.126529, 0.144022, 0.432093, -0.091268, -0.144905, 0.011358, -0.073517], [0.186065, -0.174885, 0.049979, 0.778767, 0.075401, -0.094588, 0.133403, 0.223223, -0.178436, 0.074466, 0.363591, -0.030929, -0.055336, 0.15312, 0.007309, 0.339956, -0.081, -0.259689, 0.03976, -0.301999, -0.183648, 0.434486, 0.031348, -0.022834, 0.32476, 0.335652, 0.41497, 0.076835, 0.179206, 0.208885, 0.20411, 0.214493, 0.41448, -0.021143, -0.203152, 0.131286, -0.100489, -0.074441, -0.024586, 0.104541, 0.135079, -0.206266, -0.174708, -0.017961, 0.159376, -0.018224, -0.156902, 0.064977, 0.118577, 0.105006, 0.204022, -0.205369, 0.285576, -0.099978, 0.225839, -0.308944, 0.273642, -0.133222, 0.302831, 0.071575, -0.202257, 0.074147, -0.133063, 0.112415], [0.018233, -0.034638, 0.036581, -0.083474, 0.124997, -0.075217, -0.09935, 0.206869, 0.226375, -0.164768, -0.480849, 0.108721, -0.029703, 0.225359, 0.127208, 0.144624, -0.191907, -0.149547, -0.202937, -0.274516, -0.190886, 0.035119, -0.038154, -0.172358, 0.19862, 0.041787, -0.175001, -0.224589, 0.04479, -0.165727, 0.011673, -0.368258, 0.167247, -0.056106, 0.122912, 0.037447, 0.235963, -0.227808, -0.046173, 0.346371, -0.017161, 0.082372, -0.031083, -0.1891, -0.089485, -0.083538, -0.328235, 0.201461, 0.122581, 0.145433, -0.034408, -0.250748, -0.159853, -0.332508, 0.024366, -0.192107, -0.000994, -0.074631, -0.022413, -0.236303, 0.081738, 0.220743, -0.031972, 0.316565]], [-0.192518, 0.026085, -0.018764, -0.369895, 0.142612, -0.218777, -0.060328, -0.253151, -0.033579, 0.045847, -0.089961, -0.149274, 0.031966, -0.148009, -0.089215, -0.076904, 0.039179, 0.201844, -0.298022, -0.491988, -0.133916, -0.058365, 0.038228, -0.081856, 0.181037, -0.153481, -0.317659, -0.329987, 0.044721, 0.033449, 0.11051, -0.067186, -0.564768, 0.02491, -0.176244, -0.004851, -0.005393, 0.022683, -0.276333, -0.138061, -0.366389, -0.146782, 0.125556, -0.069152, -0.0697, 0.264147, 0.048008, -0.170619, -0.206284, 0.139969, -0.029351, -0.056589, -0.377647, -0.183517, 0.258813, -0.044941, -0.115219, -0.120637, -0.336539, -0.405908, -0.253558, 0.028176, -0.229662, -0.114817]),
    ([[0.06178, -0.042112, -0.180528, 0.162965, -0.459186, 0.12718, 0.137032, 0.151365, 0.047329, -0.07108, -0.057015, -0.421396, -0.1184, -0.036292, -0.083809, 0.031027, 0.026697, 0.104387, 0.22332, 0.068391, -0.104207, -0.242188, -0.036318, -0.170227, 0.080286, 0.107077, -0.279119, 0.056155, -0.239451, 0.058304, -0.31728, 0.268237], [0.186529, -0.181624, 0.171036, 0.017683, 0.016916, 0.030316, 0.096422, -0.032423, 0.439915, 0.160081, -0.137256, 0.064729, 0.020354, 0.14385, -0.22016, 0.181693, 0.229489, 0.189105, 0.048405, 0.001707, 0.000255, 0.031118, 0.059159, -0.054606, 0.164858, 0.159733, 0.130243, 0.074646, -0.063396, 0.090623, 0.18239, 0.095366], [-0.180512, 0.137729, 0.124498, 0.028923, 0.129299, -0.010309, -0.371211, 0.095049, -0.071163, 0.143528, 0.035006, 0.18935, 0.126218, 0.28808, -0.119937, 0.320975, 0.179026, 0.12189, 0.318641, 0.227285, 0.145846, -0.054131, 0.264014, -0.095237, -0.148761, 0.064789, 0.099916, -0.033786, 0.012428, 0.266329, -0.003366, 0.072736], [-0.670667, -0.003621, 0.143253, 0.037024, 0.111894, -0.17938, -0.283065, -0.168743, 0.185733, 0.21215, 0.136438, 0.383095, -0.06152, -0.121838, 0.188877, -0.134606, 0.021576, -0.452667, 0.104226, 0.033935, 0.05332, 0.098951, 0.095448, 0.528884, -0.121356, -0.1524, 0.205064, -0.059054, 0.174544, 0.030774, 0.049032, 0.495317], [-0.119297, 0.018934, -0.099435, -0.216811, 0.008391, 0.265112, -0.036447, 0.085206, 0.009016, -0.297495, -0.038202, 0.017639, 0.013439, -0.010999, 0.066007, -0.018471, 0.042998, 0.035248, -0.053159, 0.166201, -0.103666, -0.095777, 0.238118, 0.179662, -0.073525, 0.079075, 0.011414, 0.01996, -0.146385, -0.047834, 0.016589, 0.06359], [-0.020129, 0.055215, 0.15767, 0.020345, 0.084525, 0.062798, -0.193158, -0.120037, -0.062555, -0.080958, 0.151483, 0.115936, 0.105024, 0.202168, -0.251139, -0.115912, -0.032243, 0.176913, 0.125477, 0.140526, 0.139092, -0.03832, 0.132101, -0.086224, 0.12765, 0.095659, 0.120583, 0.028542, -0.116984, 0.165477, 0.023757, 0.079795], [0.015713, 0.152831, -0.019637, -0.186036, 0.122201, 0.045239, -0.01587, 0.093907, 0.169194, 0.043726, -0.06615, -0.233295, 0.185066, 0.158008, -0.138112, 0.021129, 0.19921, 0.186808, 0.106254, 0.134569, 0.095682, 0.11554, 0.007063, -0.078397, 0.13413, 0.105144, -0.157719, -0.106467, 0.15202, 0.200588, -0.002191, 0.191404], [0.038472, -0.047945, -9.6e-05, 0.07352, 0.048273, 0.175729, 0.070441, 0.08045, -0.386079, 0.076651, 0.129317, -0.434291, 0.044702, -0.025406, 0.305744, 5.1e-05, -0.263824, -0.06177, 0.038141, -0.068904, -0.101174, -0.095389, -0.405276, -0.337937, -0.154876, 0.000532, -0.051322, -0.139458, 0.174187, 0.088885, -0.099232, -0.106582], [0.049845, -0.121997, 0.086786, -0.278096, -0.359313, 0.003079, 0.015711, 0.142811, -0.012162, -0.244951, 0.054663, -0.6386, -0.284036, -0.045913, -0.112595, 0.065342, -0.061884, 0.168679, 0.064536, -0.100439, -0.26838, 0.19297, -0.019779, 0.056586, 0.013892, 0.052613, 0.040223, 0.041299, -0.427951, 0.113893, -0.309227, -0.556322], [0.223779, 0.054923, 0.143078, -0.037915, 0.123528, 0.076649, 0.068101, 0.074355, -0.26599, -0.157347, 0.086583, -0.039086, 0.128293, 0.131787, 0.159775, 0.217222, 0.028814, 0.017126, -0.119255, 0.111246, 0.153513, 0.157633, -0.24786, -0.24034, 0.064042, 0.153674, 0.184271, -0.041615, -0.063129, 0.205244, -0.050476, 0.018937], [0.220279, -0.005668, 0.064675, 0.045581, 0.158489, 0.1735, 0.398588, 0.049596, 0.819016, 0.163877, 0.183544, -0.286136, 0.172259, 0.138249, -0.330284, 0.075078, 0.270794, 0.234063, 0.191189, 0.181641, 0.120852, 0.03955, 0.236828, 0.121777, -0.012095, 0.169169, 0.121046, -0.053697, 0.292062, 0.386938, 0.113461, 0.574244], [0.21609, -0.020973, 0.12233, -0.485119, 0.24593, 0.064963, 0.174277, -0.013269, 0.264663, -0.22173, -0.179054, -0.582447, 0.068221, -0.2976, -0.033641, 0.139822, -0.066205, 0.007307, -0.108336, -0.199891, -0.129167, -0.100846, 0.031527, -0.150171, 0.137333, -0.083721, -0.486959, -0.116918, -0.306993, 0.085988, -0.380591, -0.387282], [0.104914, -0.216729, -0.083854, -0.07618, -0.409805, 0.008163, 0.108661, 0.060248, 0.016946, 0.209214, -0.15112, -0.033901, -0.179267, -0.147334, -0.352713, -0.097055, -0.028909, 0.075382, 0.07911, -0.189283, -0.125302, -0.117353, -0.240523, -0.173891, -0.150538, 0.038556, -0.137429, -0.180598, -0.341952, 0.073721, -0.208338, -0.465538], [-0.429152, 0.08028, 0.015582, -0.288888, -0.194359, -0.157571, -0.254244, -0.182949, -0.209328, -0.169265, -0.019561, -0.356287, -0.152223, -0.187268, -0.80959, -0.311557, -0.383453, -0.32246, -0.266978, 0.023631, 0.089303, 0.147362, 0.006601, -0.249848, -0.310272, -0.116658, 0.09335, -0.179231, -0.301436, -0.162418, -0.038792, -0.021977], [0.100973, 0.089534, -0.10421, 0.115549, -0.05558, 0.137993, 0.007494, -0.218641, 0.551232, 0.083903, 0.02365, 0.113242, 0.073243, 0.009781, -0.164051, 0.16847, 0.13831, 0.054762, 0.03918, 0.071166, 0.047267, 0.078072, 0.337642, 0.054748, 0.116981, 0.037701, -0.005518, 0.036107, 0.060946, 0.254809, 0.14815, -0.007057], [0.143634, 0.177551, 0.105495, -0.083607, 0.006352, 0.104823, -0.018886, 0.065098, -0.03828, 0.018163, -0.00619, -0.594233, 0.166615, -0.094171, -0.264749, -0.121118, -0.112657, -0.253781, -0.224083, -0.111604, 0.16588, 0.046189, -0.068569, -0.091652, -0.209227, -0.032813, 0.200101, -0.200572, -0.051553, -0.003221, 0.243021, 0.003481], [-0.077998, 0.09768, 0.042715, -0.106344, 0.218354, -0.108895, 0.148788, -0.22917, -0.156598, -0.056258, -0.07327, 0.06654, 0.050725, -0.238987, -0.223311, -0.202954, -0.041206, 0.123946, 0.097337, -0.004897, 0.079333, 0.082464, 0.099266, -0.007637, -0.071427, -0.133049, -0.115589, -0.267118, -0.134357, -0.194022, 0.136298, -0.059745], [-0.072366, -0.131402, -0.126066, -0.059989, -0.146858, 0.175486, -0.107697, 0.060937, -0.332858, -0.478345, -0.224704, 0.143198, -0.173761, -0.17444, -0.278694, 0.151024, -0.049603, 0.043429, 0.169362, -0.053156, -0.031813, -0.027962, 0.081451, 0.261291, -0.209367, 0.012004, -0.351822, -0.154787, -0.2051, 0.045566, -0.18006, -0.084008], [0.130734, -0.136494, -0.351927, -0.10793, 0.404965, 0.062173, 0.022484, 0.098314, 0.33167, 0.441316, -0.107293, -0.461986, 0.012887, 0.042317, -0.35329, -0.043259, 0.075628, 0.095247, 0.089897, -0.106066, 0.088537, -0.083857, 0.119289, 0.016843, 0.20774, -0.026219, -0.00869, 0.084431, 0.162262, 0.063791, 0.17251, 0.130754], [0.066119, -0.152897, -0.282984, -0.269743, -0.237455, 0.003327, 0.131283, 0.172801, 0.179038, -0.151595, -0.081184, 0.421945, -0.432191, 0.345088, -0.004985, 0.100257, 0.036214, -0.227278, 0.066905, -0.423707, -0.457616, -0.123875, -0.018655, -0.17897, 0.148455, 0.010452, -0.257745, 0.074836, -0.066317, 0.29458, -0.18391, -0.188709], [0.200719, -0.009499, -0.090152, -0.206252, -0.304319, 0.127837, 0.042566, 0.054332, -0.159532, 0.147299, -0.168552, 0.074841, 3e-06, -0.130787, 0.243887, 0.142775, 0.092437, 0.170182, 0.090357, -0.071157, 0.002899, -0.35415, 0.036956, 0.010516, -0.135919, -0.013794, -0.16768, -0.10839, 0.070834, 0.183284, -0.138151, 0.025976], [-0.048783, -0.08508, -0.041549, -0.037094, -0.140462, 0.143446, -0.455354, -0.244241, 0.221987, -0.042321, -0.272026, -0.093608, 0.130238, -0.209109, -0.138016, -0.35337, -0.0771, 0.164395, -0.096117, 0.194471, -0.057116, -0.130517, -0.25086, 0.014128, 0.008684, 0.05841, 0.004083, -0.179375, 0.020187, -0.028258, 0.069847, 0.093471], [0.14544, -0.049437, 0.169126, -0.068209, -0.229837, 0.164992, 0.255671, 0.058846, 0.229355, -0.263612, -0.17196, -1.07758, -0.09751, 0.00407, 0.109953, -0.036052, -0.122952, 0.087862, -0.024597, 0.198435, -0.040773, -0.021283, 0.1259, -0.256951, 0.215448, -0.007438, -0.066918, 0.06282, -0.117856, 0.098357, -0.160252, -0.204438], [0.061825, 0.135232, 0.122244, -0.137882, 0.089336, -0.146029, 0.165389, 0.137219, 0.183711, -0.046272, 0.167447, 0.234539, 0.154235, 0.134461, -0.259067, 0.095616, -0.027884, 0.081167, 0.122344, 0.01182, -0.021734, 0.171221, 0.193843, -0.346875, 0.042559, 0.117698, -0.006166, 0.06671, 0.152676, 0.305922, 0.109138, 0.433139], [-0.105502, 0.14313, -0.038932, 0.041544, -0.033377, 0.006041, -0.167783, -0.203151, 0.126431, -0.104057, -0.154273, -0.064419, 0.087547, -0.256597, -0.015525, -0.140391, -0.256541, -0.161437, -0.149309, -0.015764, 0.057287, -0.032392, -0.147701, -0.040745, -0.055704, 0.000939, 0.091285, -0.08699, -0.060095, -0.251682, 0.086393, -0.056745], [0.305915, 0.036057, 0.077988, 0.12306, 0.06759, -0.280345, 0.058134, 0.029495, -0.140428, 0.067882, 0.313637, -0.119796, 0.160737, -0.116262, -0.4801, -0.025997, 0.096531, 0.065164, -0.252754, 0.017413, 0.054685, 0.129642, -0.23796, -0.138288, 0.074737, -0.041403, 0.288702, 0.298808, 0.165992, 0.247101, 0.070109, 0.457675], [-0.05154, 0.103208, 0.124018, -0.094748, -0.054296, 0.040024, 0.318281, -0.360448, -0.148105, 0.111198, 0.155325, 0.128981, 0.192777, -0.140007, -0.127035, 0.001797, -0.099006, 0.080508, 0.007825, 0.143002, 0.144918, 0.091131, -0.365139, -0.119953, 0.138964, -0.122494, -0.018875, -0.086524, 0.23786, -0.193883, 0.198264, 0.273194], [-0.228574, 0.000864, -0.009165, 0.105205, 0.104927, 0.045345, -0.158973, -0.057644, -0.146415, 0.078052, -0.091296, -0.496295, -0.009271, -0.013853, 0.014944, -0.343291, -0.340068, 0.018225, -0.105975, -0.192566, -0.075235, -0.037009, -0.214196, -0.461142, -0.077642, -0.072118, -0.223585, -0.249619, 0.013392, -0.135609, 0.015335, 0.023697], [-0.243102, 0.107426, 0.107879, -0.062736, 0.000998, -0.090491, -0.20856, 0.038197, 0.085287, -0.006553, -0.039705, -0.427219, 0.00124, -0.441885, 0.028874, 0.125812, -0.00901, -0.158286, -0.311475, 0.126553, 0.103982, 0.046841, 0.10493, -0.00671, -0.199419, -0.151288, -0.098388, 0.03453, -0.024577, -0.598159, 0.001306, -0.052107], [0.176753, 0.069601, -0.012869, 0.011676, -0.008117, -0.0452, -0.435956, 0.047724, 0.077679, 0.100199, -0.203606, 0.042442, 0.033462, -0.062214, -0.059108, -0.22092, -0.242723, -0.320102, -0.323417, 0.069808, 0.068802, 0.074936, -0.1042, -0.044516, -0.066391, -0.175786, -0.140568, 0.052865, 0.046811, -0.089007, 0.068953, -0.14571], [-0.067973, 0.122435, 0.154213, 0.083724, -0.030823, 0.034631, -0.224937, 0.001428, -0.615737, 0.248089, 0.079743, -0.100833, 0.176824, 0.169449, 0.038463, 0.231912, -0.176727, 0.071923, -0.033688, 0.111117, 0.152891, 0.079316, -0.146335, -0.298443, 0.153767, 0.148672, -0.016666, -0.255346, -0.043872, 0.053824, 0.115238, -0.030733], [0.115381, 0.14793, -0.042011, -0.090615, 0.154877, 0.115504, -0.239747, -0.090244, -0.165108, 0.032242, -0.128251, 0.144824, -0.023446, -0.316342, -0.839155, 0.099981, 0.003701, -0.118358, -0.010706, -0.046633, 0.133242, 0.1341, 0.105099, 0.118902, -0.220182, 0.051207, 0.152625, -0.257792, -0.092519, -0.153134, 0.006788, -0.020464], [-0.211597, -0.129149, 0.047277, -0.098239, -0.080989, -0.105062, 0.08205, -0.002733, -0.285568, 0.042051, -0.027315, -0.315037, 0.061088, -0.393906, 0.143909, -0.088476, -0.447533, -0.116201, -0.450641, 0.058642, -0.024003, 0.057652, -0.230188, 0.116134, -0.268228, -0.141848, -0.075387, 0.069942, -0.033061, -0.634814, 0.034585, 0.398062], [0.057345, 0.08417, 0.135507, 0.110476, 0.144949, 0.141604, -0.124963, 0.096749, -0.29113, -0.021418, 0.021601, 0.059492, 0.070651, 0.120439, -0.122783, 0.055201, -0.034265, 0.210239, -0.05901, -0.045784, -0.002743, -0.015195, -0.105101, -0.140847, 0.115827, 0.137107, 0.196992, 0.195817, 0.022359, 0.148075, 0.207894, 0.004013], [0.136547, -0.021207, -0.173081, -0.158169, -0.199012, -0.147984, 0.119453, 0.161361, -0.46297, 0.151024, -0.280597, 0.228604, -0.237211, -0.152207, -0.0278, -0.145185, -0.01364, -0.087422, -0.066186, -0.498098, 0.042221, 0.174211, 0.040779, -0.05559, -0.002508, -0.106766, -0.114991, 0.085784, -0.400097, -0.092239, -0.046399, -0.222638], [-0.552458, 0.155154, 0.004511, -0.067379, -0.054107, -0.095372, -0.44617, -0.050814, -0.531648, -0.022298, 0.151914, -0.014528, 0.006827, 0.143073, -0.081074, -0.057459, -0.051521, -0.348283, -0.182204, 0.115424, 0.055969, 0.071158, -0.069303, -0.306955, -0.219593, 0.039849, -0.093414, -0.150861, 0.142006, -0.145297, 0.13397, 0.093349], [0.005417, 0.162013, 0.278739, -0.034611, 0.084134, 0.11675, 0.172667, 0.128775, -0.630671, 0.162937, -0.202629, 0.091089, 0.217023, -0.122133, -0.303591, -0.008062, 0.190626, -0.111527, 0.119878, 0.017072, 0.126134, 0.066542, 0.069589, -0.042773, 0.04941, -0.069788, 0.036468, 0.08325, 0.16145, -0.048813, 0.09915, 0.124566], [0.025927, 0.072688, -0.252573, -0.041637, -0.034389, 0.115184, 0.079447, 0.249991, 0.046125, 0.07997, 0.12261, 0.105766, -0.073277, 0.065886, -0.121484, 0.085386, -0.096628, 0.149895, 0.062689, -0.045257, -0.045119, 0.013757, 0.151, -0.105155, -0.003757, 0.101515, 0.079315, 0.136299, 0.204578, -0.095901, 0.002524, -0.089963], [0.224244, 0.240914, 0.072083, 0.153422, 0.460573, 0.161065, 0.186386, 0.034325, 0.128896, 0.07651, -0.115009, 0.086348, 0.17757, -0.093217, 0.001352, -0.154136, 0.221484, 0.192437, 0.001661, 0.214152, 0.151889, 0.094229, 0.168168, -0.137546, 0.08885, 0.181996, 0.089131, -0.0816, 0.321262, -0.046866, 0.194902, 0.512629], [-0.115034, -0.060871, 0.054454, 0.074616, -0.194801, 0.119135, -0.226912, -0.037192, 0.079049, -0.116578, -0.035718, 0.120774, -0.053844, 0.086271, 0.180316, 0.080048, 0.206334, -0.08332, -0.280603, -0.170118, -0.19523, -0.228171, -0.013337, 0.161195, 0.113508, 0.078709, -0.222312, 0.31668, -0.310856, 0.121699, -0.1599, 0.011813], [0.232924, -0.066143, 0.044132, -0.1018, -0.374434, 0.103554, 0.027614, 0.196728, -0.031011, 0.113911, -0.321648, -0.339556, -0.234683, 0.190068, -0.073207, 0.19364, 0.053084, 0.200097, 0.250453, -0.242259, -0.042035, -0.0161, 0.23726, 0.147149, -0.149317, 0.162198, -0.098756, 0.111922, -0.069806, 0.249313, -0.008855, -0.510459], [0.001452, -0.22804, -0.001873, 0.058582, -0.247725, -0.189724, -0.359966, -0.018624, -0.661101, -0.713941, -0.31389, -0.180669, -0.16149, 0.264804, -0.543261, 0.00602, 0.01331, 0.062264, 0.085012, -0.257592, -0.021951, 0.168796, -0.245679, 0.069087, 0.013445, -0.312726, -0.221366, 0.045965, -0.319282, 0.197041, -0.196765, -0.759476], [-0.140085, -0.031247, 0.000859, 0.222783, -0.291369, 0.106966, -0.042286, 0.140819, -0.049205, -0.078797, 0.047874, -0.157239, 0.020292, 0.018921, 0.185139, -0.009431, -0.144796, 0.082486, -0.088095, -0.200237, -0.140843, -0.03745, 0.126017, 0.183929, 0.000593, 0.098924, 0.241465, 0.071381, -0.322174, -0.05801, -0.064575, -0.186882], [-0.099128, -0.083693, 0.06379, 0.01134, 0.128905, -0.128542, 0.013754, -0.160854, -0.684327, -0.02246, -0.003363, -0.143571, -0.125815, -0.304301, -0.111397, -0.150438, -0.065742, -0.054065, 0.004547, 0.046126, -0.044801, 0.137448, -0.086292, 0.007157, -0.373567, 0.224039, -0.02036, -0.233271, 0.120357, -0.312812, -0.129522, 0.179533], [-0.223964, 0.18221, 0.019874, -0.100951, 0.060329, -0.260508, -0.271788, 0.048134, -0.017803, 0.085268, -0.144983, 0.082138, -0.165753, 0.048509, -0.007067, 0.186115, -0.295392, -0.331652, -0.050144, 0.15068, -0.009715, -0.053075, -0.270137, -0.092865, 0.106835, -0.244993, -0.068575, -0.213167, 0.053179, -0.192737, 0.181738, -0.12729], [-0.435448, 0.059544, 0.006033, 0.018605, -0.005476, 0.006233, -0.482601, -0.040176, -0.224994, 0.087701, -0.007017, -0.281774, 0.008455, -0.022092, 0.06202, -0.433935, -0.152577, 0.072257, 0.059113, -0.003845, 0.032535, -0.03856, 0.177539, 0.197532, -0.003953, -0.031385, -0.087214, -0.042507, 0.036192, -0.272779, -0.04181, 0.025555], [-0.174264, 0.020469, 0.03348, -0.339669, -0.375858, 0.110556, -0.178148, 0.034727, 0.086465, -0.121816, -0.365998, -0.140732, 0.18516, 0.172289, 0.007927, -0.096675, 0.087165, 0.088858, 0.075344, -0.285378, -0.140234, -0.00388, -0.072482, 0.075435, 0.046014, 0.128891, -0.126756, 0.006008, -0.402293, -0.084688, -0.014196, -0.510633], [0.111511, -0.056931, 0.131058, -0.01551, 0.233235, 0.123318, 0.290724, 0.163522, 0.238848, 0.142851, 0.362525, -0.148301, 0.093704, -0.137325, -0.120066, 0.04387, 0.233595, 0.121552, 0.180363, 0.051247, -0.085871, 0.190802, 0.167672, -0.291048, 0.033202, 0.248076, 0.400616, 0.007801, 0.389459, 0.094026, 0.182412, 0.292374], [-0.342984, 0.151675, -0.034389, 0.045109, 0.119227, -0.088162, 0.081426, -0.232877, -0.526181, 0.270082, -0.040248, -0.160886, 0.221577, -0.04313, 0.118229, 0.013172, 0.023481, -0.014217, -0.013845, -0.06202, -0.141876, 0.152483, -0.089596, -0.190368, -0.009773, 0.11274, 0.019171, -0.032919, 0.030974, -0.112644, 0.016505, -0.199552], [0.0852, 0.112753, 0.187429, 0.21306, 0.020125, 0.103247, 0.372806, -0.02808, -0.348033, 0.101239, -0.159708, -0.207377, 0.059072, -0.320426, -0.094368, 0.173128, 0.05365, -0.126622, -0.091021, 0.041908, 0.184295, 0.2105, -0.142995, -0.054742, 0.014734, 0.10286, 0.157564, 0.094905, 0.102979, 0.052617, 0.061645, -0.07565], [0.397827, 0.10483, 0.081513, 0.05235, 0.074848, 0.179693, 0.282672, -0.117467, 0.200989, -0.206517, -0.174111, -0.362434, 0.124761, -0.165568, 0.077742, 0.009974, 0.005948, 0.080274, -0.017728, -0.162255, -0.099071, -0.063499, 0.048993, -0.44798, 0.238544, 0.115676, -0.073111, -0.134543, 0.006385, 0.034761, -0.065343, 0.057507], [-0.061845, 0.036995, -0.135168, 0.086615, -0.169623, 0.109871, -0.097988, 0.052408, -0.095349, 0.082456, 0.036403, -0.253538, -0.087797, 0.154083, -0.045689, 0.002691, 0.120387, 0.228436, 0.011083, -0.151541, -0.090717, -0.196319, -0.05458, 0.108877, -0.064067, 0.109879, 0.02728, 0.053279, -0.239471, 0.042631, -0.082658, 0.262348], [-0.034431, 0.13115, 0.168494, -0.0608, 0.098741, -0.101127, -0.109339, -0.228287, -0.1724, 0.098222, 0.266437, 0.184477, -0.088365, 0.187937, -0.207701, -0.644735, -0.076172, 0.074941, 0.270163, 0.047837, 0.110787, 0.025766, 0.076373, -0.122903, 0.086457, -0.272442, 0.052304, -0.08185, 0.008827, -0.231346, 0.19768, 0.211538], [0.287759, -0.081775, 0.144848, -0.019033, 0.195464, 0.116518, 0.024271, 0.110659, 0.250961, 0.062718, 0.15541, 0.227675, 0.103886, 0.009989, 0.247644, 0.226934, 0.306102, 0.016957, 0.131859, 0.122696, 0.036684, -0.031342, 0.058889, 0.125748, -0.108907, 0.105897, 0.105055, -0.017643, -0.050641, 0.329248, 0.046016, 0.175712], [-0.035764, 0.171518, 0.080095, -0.08, 0.072888, -0.032517, -0.239314, -0.084477, -0.127255, -0.002738, 0.106798, 0.151947, 0.159163, 0.136684, 0.140347, -0.131378, 0.050474, 0.045277, -0.032011, 0.292461, 0.197011, 0.043159, -1.4e-05, -0.03773, -0.013139, -0.010632, 0.010507, 0.106628, 0.088669, -0.011532, 0.121438, 0.127153], [-0.482525, -0.025412, -0.005826, -0.068568, 0.038675, -0.32949, -0.412012, 0.058022, -0.023892, -0.01741, -0.439301, 0.180423, -0.055372, 0.099659, -0.402578, -0.520665, -0.065121, -0.158885, 0.136842, -0.092203, 0.100185, -0.037252, 0.127149, 0.307459, 0.044833, -0.303127, -0.005354, 0.139221, 0.12874, -0.323028, -0.013094, -0.328568], [-0.437423, 0.172504, -0.009921, 0.111288, -0.224061, -0.261158, -0.06288, -0.257704, 0.044719, -0.102612, -0.009223, -0.010872, 0.145952, 0.077784, 0.251377, 0.050891, -0.065638, -0.429869, 0.015062, 0.034802, -0.115318, -0.012545, -0.157082, 0.033768, -0.293931, -0.295589, -0.054515, -0.237833, -0.044629, 0.04518, 0.068667, 0.171922], [0.229142, 0.025451, -0.002464, 0.050591, 0.037726, 0.178146, 0.229712, -0.074901, 0.166935, -0.123435, -0.410763, 0.05946, -0.096848, -0.048816, -0.128411, 0.155028, 0.052179, 0.09058, 0.064568, 0.18595, 0.011607, 0.014994, 0.200032, -0.032882, -0.1107, 0.027322, -0.142023, -0.103143, -0.305891, 0.11029, -0.053325, -0.235424], [-0.354137, 0.044439, -0.147245, -0.13724, 0.238848, -0.011247, -0.083599, -0.20075, -0.321234, 0.122487, 0.029368, 0.058841, -0.054648, 0.015568, -0.039538, -0.16194, -0.048044, -0.124874, -0.108366, -0.023282, -0.11591, 0.085829, -0.106611, 0.009432, 0.003512, -0.033275, 0.014406, -0.038169, -0.228712, -0.380894, 0.003478, 0.238765], [0.074364, 0.105121, -0.135439, 0.012745, 0.356257, 0.133801, 0.145274, -0.018637, 0.025851, 0.255313, -0.193987, -0.430217, -0.170782, 0.092837, -0.198851, 0.005804, -0.023452, 0.009369, -0.059838, 0.052433, 0.006208, 0.053694, -0.183907, -0.340615, 0.13938, 0.097981, -0.080934, 0.03495, 0.054724, 0.25097, 0.242065, 0.050786], [0.453292, 0.005519, 0.187537, 0.044192, 0.11093, 0.027892, 0.2983, 0.02372, -0.328986, 0.130756, 0.128717, 0.28207, 0.233275, 0.289853, -0.35996, -0.066943, 0.162317, 0.39913, 0.05092, 0.211569, 0.104344, 0.138478, -0.375474, -0.090704, 0.367283, -0.162427, 0.080695, 0.179578, 0.093926, 0.003599, 0.09882, 0.202935], [-0.214652, -0.127144, 0.03272, 0.09063, -0.137437, -0.10713, -0.107947, 0.005733, -0.254481, -0.029187, -0.040686, 0.07112, -0.040912, -0.089825, -0.175147, -0.090431, -0.051782, -0.032565, -0.000536, -0.117279, -0.052708, 0.034541, 0.119949, 0.078495, 0.142899, -0.02404, -0.073533, 0.003765, -0.076305, -0.326125, 0.059505, 0.148923], [0.159498, -0.049321, -0.062425, -0.057364, -0.129083, 0.038578, 0.100174, 0.060741, -0.124864, -0.125825, 0.035058, -0.11907, -0.039052, -0.112137, 0.189585, -0.081473, -0.058816, 0.102071, -0.168825, 0.184037, -0.13734, -0.251233, -0.098827, -0.28594, 0.021938, 0.112979, -0.057258, -0.107153, 0.005812, 0.130067, -0.011603, -0.101585], [0.133253, -0.005181, -0.016421, 0.085651, -0.34022, -0.032337, 0.148273, 0.023011, 0.31925, 0.140482, 0.129037, -0.256983, -0.092925, 0.121202, 0.254227, -0.12046, 0.136549, -0.119153, 0.010153, 0.050815, -0.073387, -0.108178, -0.108593, -0.060583, 0.120949, 0.018136, 0.136016, -0.009227, -0.306822, -0.130552, 0.007527, -0.290889]], [-0.20077, 0.170596, 0.169031, 0.092608, 0.064211, 0.064963, -0.053134, 0.148131, -0.085435, -0.235279, -0.078033, -0.571195, 0.059273, 0.002155, 0.046211, -0.016843, 0.072314, 0.04506, -0.16445, 0.099875, 0.230921, 0.119195, 0.128887, 0.096648, -0.278705, 0.099649, -0.01258, 0.050961, -0.121826, -0.215774, 0.078822, -0.161376]),
    ([[0.322758], [-0.113936], [-0.072992], [-0.090109], [-0.141452], [0.093105], [0.269396], [0.129183], [0.548511], [-0.288272], [-0.252748], [0.339548], [-0.088047], [0.159371], [-0.319517], [0.214885], [0.178734], [0.201792], [0.086575], [-0.150062], [-0.062885], [-0.069377], [0.117509], [0.110239], [0.22551], [0.058522], [-0.117045], [0.086855], [-0.211753], [0.202304], [-0.109037], [-0.251461]], [0.069449]),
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

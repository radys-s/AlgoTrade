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
SEQ_XM = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.2432, 0.0, -0.0, 5.880932, 5.881343, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000355, 4.023462]
SEQ_XS = [1.05953, 0.922718, 0.876153, 0.773898, 0.683235, 2.403435, 14.71591, 0.720733, 12.666353, 0.704713, 0.651491, 0.542636, 1.661121, 1.661184, 0.999997, 4.405087, 1.042989, 0.351861, 129.848557, 328.737427, 995.020813, 1.340632]
SEQ_YSC = 1.668535590171814
SEQ_WI = [[0.036391, 0.242363, -0.69061, -0.603953, -0.023129, -0.142056, -0.00592, -0.952689, -0.521256, -0.5668, -0.213249, -0.230103, 0.926895, -0.666272, -0.715379, -0.398968, 0.046413, -0.128167, -0.016587, -0.481889, 0.285659, 0.240286, -0.335013, -0.372545, -0.230813, -0.031437, -0.031856, -0.350103, 0.002484, -0.378565, -0.368797, -0.431719, -0.153856, -0.456736, -0.571228, 0.213684, -0.102733, -0.156524, 0.03639, -0.26837, -0.440005, 0.200209, -0.17817, -0.095665, -0.324601, 0.096348, -0.147888, 0.213883], [-0.763928, 0.104342, 0.666438, -0.797483, 0.068189, 0.753195, 0.514044, -0.194765, 0.04038, 0.028592, 0.955103, 0.545931, -0.361118, 0.040469, 0.003137, -0.341152, 0.027254, 0.305219, 0.213463, -0.24624, 0.296162, 0.022898, 0.615827, -0.424449, -0.164328, -0.289354, -0.490759, -0.256122, -0.125619, -0.69745, -0.073652, 0.208875, 0.095552, 0.097536, 0.039185, -0.776359, -0.162005, -0.127681, 0.00142, 0.266775, -0.073381, 0.01703, 0.148232, 0.08932, -0.104098, 0.426668, 0.36382, -0.152953], [-0.42708, -0.276326, -0.071869, 0.115283, 0.449347, -0.649193, -0.55792, 0.146524, -0.291227, -0.086992, 0.442872, -0.336488, -0.25046, 0.360772, 0.05912, 0.061051, 0.029146, -0.476583, -0.204884, 0.153682, -0.232849, -0.112457, 0.053489, 0.491393, 0.635664, -0.022893, 0.201267, -0.254847, 0.027532, 0.233591, 0.383789, -0.229744, -0.519714, -0.233813, -0.169727, -0.26642, 0.192727, -0.119343, 0.244636, -0.023959, 0.514224, -0.268322, 0.0101, -0.500349, 0.096336, -0.06655, 0.089069, -0.010364], [-0.713175, 0.118195, 0.360618, 0.423972, 0.389491, -0.199077, -0.082002, 0.151844, -0.272901, -0.117893, 0.446803, 0.417357, -0.516936, 0.401162, 0.302029, 0.012161, 0.106989, 0.050092, 0.062689, 0.150211, 0.138637, -0.54245, 0.253315, 0.3309, -0.171275, -0.361358, -0.546472, -0.286173, -0.137204, -0.297858, -0.271221, -0.049157, -0.173216, -0.032963, 0.330148, 0.269868, 0.145052, 0.088346, -0.175627, -0.065131, 0.015535, 0.079188, 0.107593, 0.085305, -0.104829, 0.405677, -0.068515, -0.075537], [-0.362995, -0.188614, -0.129146, -0.225796, 0.009734, 0.807199, -0.234629, 0.288353, 0.615075, 1.026426, -0.213191, -0.084999, -0.024177, -1.483576, 0.692944, -0.941219, -0.35333, -0.615817, -0.092574, -0.163686, -0.230894, 0.361907, -0.198122, 0.111331, -0.199875, 0.312933, -0.641752, 0.122168, -0.146626, -1.664719, 0.234215, -0.051805, -0.991919, 0.361607, -0.31296, -0.812641, 0.425331, -0.076566, -0.111689, 0.24917, 0.002483, -0.057984, 0.520268, -0.133579, -0.239596, 1.113436, 0.414641, 0.466998], [0.129474, -0.359477, 0.529391, 0.002469, -0.719259, 0.189204, 0.21868, -0.084041, -0.387147, 0.1742, 0.003113, 1.079538, -0.16789, -0.295239, -0.072418, 0.011289, 0.656062, -0.560841, 0.455933, -0.202436, -0.257059, -1.236176, 0.215024, -0.338744, -0.304041, 0.052041, 0.259986, 0.772921, -3.084357, 0.408817, -0.54673, 0.072648, 0.287482, 0.257932, 0.030875, 0.125984, 0.740912, -0.730811, 0.059301, 0.087861, -0.533542, -0.275104, -0.262772, -0.053432, 1.128388, 0.025313, -0.068786, -0.033912], [0.155591, -0.196183, -0.212541, 0.475457, 0.044002, 0.326744, -0.940004, -0.554492, -0.195112, 0.159146, 0.336205, 0.315024, -0.060347, -0.153236, -0.752271, -0.361004, 0.341283, 0.21738, 0.005244, -0.341369, -0.511098, 0.387198, 0.364495, 0.133101, -0.101109, -0.104848, -0.304786, -0.249797, 0.227828, 0.539689, 0.520599, 0.234464, 0.057826, -0.190234, -0.0156, -0.143034, 0.220172, 0.121142, -0.055512, -0.203662, 0.059048, 0.586737, 0.346727, -0.038025, 0.133197, -0.308489, -0.001185, 0.411337], [0.236585, -0.291151, -0.396521, 0.075518, 0.055414, 0.414763, -1.31235, -0.7296, 0.031208, 0.665373, 0.066791, 0.03934, 0.24833, 0.122521, -0.914627, 0.156109, 0.309572, 0.309224, 0.158021, -0.219039, -0.284391, 0.197731, 0.232722, -0.453062, -0.147451, 0.122356, -0.135518, -0.540906, 0.042103, 0.015821, 0.088298, 0.158453, 0.139525, 0.124292, -0.126921, 0.073038, 0.345212, 0.106754, -0.115246, 0.135134, -0.024497, 0.214375, -0.083338, -0.177489, -0.199194, -0.18077, -0.1841, 0.422745], [0.099985, -0.416186, -0.713244, 0.374443, -0.178425, 0.21463, -0.763306, -0.676996, -0.039869, 0.376401, -0.096343, 0.293431, -0.20373, 0.288293, -0.740241, -0.150549, -0.043528, 0.512243, 0.249081, -0.269485, -0.176031, 0.143424, 0.331095, 0.209618, -0.39193, -0.191513, -0.006707, -0.702097, 0.360029, 0.449664, 0.210007, 0.423392, -0.070334, 0.270227, 0.021528, 0.037336, -0.235305, -0.01436, -0.108309, -0.46145, -0.261619, -0.158692, -0.313875, -0.074078, 0.192251, -0.275184, 0.267335, 0.029286], [0.092373, 0.941157, 0.007385, -0.445847, 0.438993, 0.879805, 0.666436, 0.817554, -0.038957, -0.668511, -0.355141, 0.351071, 0.189498, -0.11416, -0.342101, 0.578983, -0.409813, -0.10323, -0.450335, 0.129445, -0.168363, 0.059969, -0.441445, 0.468827, -0.241718, 0.657613, 0.114992, -0.853982, -0.156135, -0.1698, 0.297872, 0.153781, 0.448815, 0.309222, 0.229022, -0.054198, 0.014448, -0.082562, 0.064909, -0.725142, -0.02896, -0.459575, -0.077066, 0.010199, 0.220482, -0.125114, 0.375344, 0.203132], [0.284248, 0.781528, -0.257653, -0.000433, 0.264117, -0.781803, -0.031775, -0.107297, 0.190462, -0.073077, -0.765186, 0.115323, 0.351473, 0.172837, -0.10165, -0.117956, 0.376086, -0.782976, -0.418889, -0.059859, 0.280695, -0.046074, -0.206455, 0.183631, -0.231536, -0.17214, -0.464951, -0.374089, 0.410139, -0.408943, -0.280842, -0.648689, -0.072953, 0.12201, 0.213121, 0.044768, -0.009948, -0.135641, -0.013289, 0.044893, 0.106318, -0.005201, 0.189804, 0.070423, 0.014502, 0.090983, -0.183092, -0.08615], [-0.127569, 0.632001, -0.796563, -0.45676, -0.104356, -0.357977, 0.182376, -0.269452, 0.220168, 0.330535, -0.716914, -0.679767, -0.019989, 0.181025, 0.160791, -0.359462, 0.206954, 0.116717, -0.294226, -0.249725, -0.159516, -0.530176, -0.259231, 0.010798, -0.472929, -0.35556, -0.410597, -0.114646, -0.124487, -0.364859, 0.06475, -0.156251, -0.218957, -0.117294, 0.03717, -0.162148, -0.114312, 0.126678, -0.061813, -0.080923, 0.203743, 0.013245, -0.12525, 0.13538, 0.253968, 0.161291, 0.011395, 0.155483], [0.164357, -0.214191, 0.28104, 0.189293, 0.520017, -0.418287, 0.244945, -0.001341, 0.287206, 0.108421, -0.153222, -0.125447, 0.06857, -0.374806, -0.230867, 0.159739, -0.348571, -0.485393, -0.139053, -0.349676, 0.103847, 0.328961, -0.109603, -0.10189, 0.274429, -0.067255, -0.004701, -0.188832, 0.041225, -0.585784, 0.435713, 0.002811, -0.10965, 0.177562, 0.251976, -0.009749, 0.073461, -0.407966, 0.000238, 0.09811, 0.197184, 0.051472, -0.072148, -0.114585, -0.060759, -0.172428, 0.062931, -0.009311]]
SEQ_BI = [-0.075721, -0.019555, -0.287484, 0.283261, -0.108861, -0.25138, 0.02517, -0.106976, 0.161512, -0.125283, 0.218807, -0.164456, -0.301277, -0.022214, 0.313134, -0.016469, 0.933076, 0.647628, 1.083868, 1.015199, 0.49386, 0.293528, 0.51213, 0.371561, 0.760064, 0.810136, 0.817789, 0.678679, 0.764578, 0.325138, 0.788239, 0.394991, 0.000901, 0.252088, -0.039095, 0.22615, 0.245486, 0.340199, -0.144819, -0.159464, 0.229742, -0.020657, 0.44918, -0.080183, 0.317429, -0.205475, 0.167554, -0.298616]
SEQ_WH = [[0.038003, -0.155903, -0.057077, -0.334187, -0.128829, 0.464836, 0.013431, 0.506388, 0.005473, -0.102322, -0.155356, 0.436075, 0.022038, 0.149498, -0.605743, -0.175801, 1.088289, 0.211476, 0.839777, 0.33443, 0.311883, -0.624295, 0.491455, 0.132665, -0.133176, -0.496101, -0.286388, 0.65203, 0.186336, 0.078739, 0.431219, 0.302319, 0.600738, -0.404288, -0.261666, 0.413396, 0.003634, 0.641032, 0.397205, -0.025627, 0.652436, -0.114853, -0.383449, 0.077033, -0.335993, -0.286897, 0.234907, 0.251412], [0.299877, -0.187175, 1.046849, -0.086146, -0.049575, -0.540114, -0.458396, -0.182971, -0.231239, -0.047236, -0.073471, 0.589514, -0.112724, -0.457293, -0.415871, 0.280099, 0.000632, 0.016516, 0.410205, -0.024909, 0.328886, -0.176632, 0.523644, -0.607558, 0.04402, 0.313549, 0.749723, -0.231422, 0.515635, 0.425121, 0.753106, 0.136229, 0.140338, -0.001006, -0.405975, 0.187382, -0.021723, 0.033933, -0.252574, -0.235647, -0.068849, -0.183164, 0.17617, 0.509416, -0.052544, 0.016509, 0.142054, -0.25334], [0.046682, 0.895192, 0.259409, 0.496451, 0.850051, -0.22153, 0.529035, -0.147273, 0.409659, 0.676978, 0.003347, 0.960628, 0.803702, 0.110903, -0.31975, 0.701236, 0.024235, -0.437457, 0.776097, -0.38171, -0.205555, 0.344406, 0.56671, -0.352306, 0.767656, 0.026813, -0.243242, -0.721364, -0.148704, 0.10376, 0.208323, -0.416409, -0.53379, 0.132988, 0.737068, 0.118986, -0.203337, 0.133588, 0.238979, 0.241473, 0.30359, 0.224394, 0.018155, 0.216999, -0.415006, -0.112862, 0.005497, 0.393264], [0.251404, 0.294679, 0.117608, 0.421784, -0.53531, -0.42399, -0.165671, 0.31816, -0.358854, -0.588302, 0.049227, 0.494965, -0.301842, 0.074318, -0.357092, -0.454738, -0.050987, -0.525326, 0.361323, -0.001125, -0.075639, -1.125078, 0.415294, 0.229399, -0.028513, -0.470681, 0.370331, 0.398635, 0.111829, 0.777687, 0.393987, -0.005656, 0.048619, -0.100964, -0.193867, 0.614707, 0.677863, -0.019972, -0.128418, 0.259369, 0.013067, -0.617889, -0.404697, -0.113594, 0.359103, -0.167848, 0.019745, 0.396747], [-0.256335, -0.292613, 0.457437, 0.193573, -0.944746, 0.462062, -0.471839, -0.255886, -0.220121, -0.720267, 0.213006, 0.815869, 0.387393, 0.250243, -0.419765, -0.019314, -0.595924, 0.086819, -0.527984, -0.194411, -0.835794, 0.389707, 0.580448, -0.396618, 0.114888, -0.592616, 0.381149, -0.095991, -0.267111, 0.285614, 0.649712, -0.006733, -0.173571, 0.445809, 0.16951, -0.003498, 0.755073, -0.181579, -0.277161, 0.189541, -0.086958, -0.093225, 0.038517, -0.061144, -0.315396, 0.061917, 0.310559, 0.010731], [-0.157048, -0.734748, 0.437015, -0.116033, 0.285554, 0.386126, -0.142422, -0.079846, 0.128787, 0.487786, 0.24362, 0.053398, -0.180365, -0.174738, 0.110897, 0.220639, 1.014291, 0.158302, 0.278525, 1.136299, 0.725993, 0.705013, 0.11415, 0.780853, 0.352173, -0.178806, 0.430717, 0.884596, 0.444189, 0.433978, 0.862435, 0.50175, 0.327934, -0.005966, -0.070598, -0.068297, -0.515095, 0.469445, -0.149957, -0.022588, 0.370566, 0.209938, 0.17873, -0.126447, 0.384347, -0.351265, 0.294288, -0.154632], [0.131378, 0.057283, -0.170272, 0.271863, 0.038683, 0.285312, 0.121777, 0.836649, -0.047637, 0.412086, -0.308188, -0.029616, -0.052628, 0.063156, -0.12709, 0.11902, 0.128627, 0.490479, 0.378832, -0.714269, 0.282067, -0.196526, 0.132284, -0.825563, -0.345048, -0.639475, 0.021598, -0.625146, -0.061509, -0.039686, -0.34212, -0.068284, 0.499577, -0.449551, 0.189837, 0.394231, -0.07466, -0.559495, 0.759932, 0.473127, -0.054843, 0.162245, -0.278077, 0.04761, -0.283454, 0.117115, 0.087365, 0.564584], [-0.237826, 0.741908, 0.060868, 0.813469, -0.060981, -0.097083, 0.462283, 0.325815, -0.395921, 0.656094, 0.839872, 0.361122, -0.188249, 0.307683, 0.589957, 0.304339, 0.082347, -0.361526, 0.586112, 0.453856, -0.515387, 0.694888, 0.505037, 0.651312, -0.954091, 0.113568, -0.209367, 0.212798, -0.461838, 0.528231, 0.565786, -0.117314, -0.260732, 0.276108, 0.679377, 0.10083, 0.083868, 0.288626, 0.003845, 0.898652, 0.000531, 0.211147, -0.001184, 0.118783, 0.65997, -0.642957, -0.29477, -0.067575], [-0.258285, -0.599538, 0.494092, 0.069025, 0.476332, 0.432842, -0.489526, -0.41801, -0.037392, 0.299786, -0.483966, -0.314138, -0.514209, -0.017583, -0.222266, -0.487185, -0.209089, -0.411467, 0.458307, 0.366763, -0.123161, 0.609482, 0.141468, -0.013108, -0.222718, 0.266026, -0.195532, -0.848815, -0.535097, -0.677288, 0.182181, -0.136567, 0.257121, 0.282768, -0.215778, 0.366395, -0.138672, 0.754631, 0.480555, 0.055339, 0.521459, 0.217765, 0.13847, -0.125387, 0.179693, -0.23663, 0.602538, -0.077552], [-0.241296, -0.309804, 0.355816, 0.247573, 0.132107, 0.238481, 0.114083, -0.287404, 0.15989, 0.20838, 0.512718, 0.028613, -0.243229, -0.69339, 0.187168, -0.02231, 0.170992, 0.354075, 0.671642, 0.328144, 0.522285, 0.76843, -0.006551, 0.146692, -0.873586, 0.085005, -0.122853, -0.131567, -0.213949, -0.404672, 0.371116, -0.198184, -0.378945, 0.513835, 0.315075, -0.608682, -0.61344, -0.293285, -0.334838, -0.09995, 0.208757, 0.401859, 0.609316, 0.078104, -0.050178, 0.074367, -0.065792, -0.515552], [0.04143, -0.283205, 0.135479, -0.127949, 0.4189, -0.131308, 0.107408, 0.028881, 0.408074, 0.00285, 0.364408, 0.100078, -0.228135, -0.127458, 0.025117, 0.132279, 1.028958, 0.585397, 0.562079, 0.497031, 0.533097, 0.797072, 0.751629, -0.009549, 0.597399, 0.780201, 0.136669, 0.824239, 1.063106, 0.41493, 0.748726, 0.552249, -0.160889, 0.408255, -0.233242, -0.09518, 0.007026, -0.077903, -0.07019, -0.290027, -0.085745, 0.225938, 0.349773, 0.161447, -0.209538, -0.016221, -0.073279, -0.553274], [0.609955, 0.214887, -0.434506, -0.012376, -0.761674, -0.025133, 0.437268, 0.556141, -0.533464, -0.399355, -0.205996, -0.274032, 0.10221, 0.206581, 0.055772, 0.063224, -0.367788, -0.2713, -0.068337, -0.276374, -0.233364, -0.004625, -0.550395, 0.127511, -0.017869, -0.092733, -1.151125, -0.207598, 0.230618, 0.117321, -0.051416, -0.266892, -0.111509, -0.162669, 0.085426, 0.409339, 0.132177, -0.299196, -0.358953, 0.154009, -0.182914, -0.443563, -0.064694, 0.79902, 0.029587, -0.003292, -0.051663, 0.15051], [0.491094, 0.131967, -0.570519, -0.048986, -0.563052, -0.381466, 0.309399, -0.222967, 0.364459, -0.279616, -0.054884, -0.144746, -0.68704, 0.252446, 0.192535, -0.793702, 0.676756, -0.235318, -0.495276, 0.130235, 1.330055, -0.185276, -0.571666, 0.150934, 0.273741, -0.219042, 0.397468, 0.208699, 0.469633, 0.54506, -0.150981, 0.005876, -0.177498, -0.124136, -0.581141, 0.248013, -0.271829, -0.274219, -0.281143, -0.13818, -0.282032, 0.046771, -0.100337, -0.061943, 0.526447, -0.316864, -0.450255, -0.05338], [0.254086, 0.232206, -0.259445, -0.43958, -0.271238, 0.169499, -0.127087, -0.224872, 0.365178, 0.024941, 0.190798, 0.001073, 0.791275, -0.272374, 0.311699, 0.150512, -0.803271, 0.005978, -0.355273, -0.236082, -0.163679, -0.253088, -0.759652, -0.211093, -0.056131, -0.851925, -0.421424, -0.952863, 0.177516, 0.313926, -1.069333, -0.320079, -0.391128, 0.192986, 0.288505, -0.207674, -0.077318, -0.331296, -0.332934, -0.065874, -0.559135, 0.195079, 0.267657, 0.636677, -0.185149, 0.444048, 0.182705, -0.136344], [-0.106975, -0.877496, 0.795599, -0.56592, -0.149542, 0.745501, -0.251785, 0.15111, -0.095479, -0.240971, -0.491978, -0.189763, 0.405606, -0.418731, -0.335973, 0.125116, -0.331301, 0.493081, -0.440097, 0.070935, -0.414145, -0.049046, -0.525097, -0.584351, -0.737627, -0.532972, 0.510505, 0.261283, 0.590233, -0.354576, -0.29879, 0.160615, 0.623536, -0.246503, 0.039368, 0.074584, 0.23129, -0.061561, 0.390389, -0.341547, 0.363584, 0.066358, 0.103275, -0.42748, -0.618846, 0.205421, 1.009114, -0.287151], [-0.185344, 0.158031, 0.191678, -0.24547, 0.061886, -0.072308, 0.241733, 0.077763, 0.14288, 0.097496, -0.52767, 0.18464, 0.53989, -0.085437, -0.195889, -0.47158, -0.563463, -0.445923, -0.540327, -0.458308, -0.815619, -0.796841, -0.221286, -0.686365, -0.60927, -0.335201, -0.268075, -0.495268, -0.688545, -0.575669, -0.85659, -0.158723, 0.089601, -0.464377, 0.168359, 0.081407, 0.147369, 0.311632, 0.433402, 0.147974, -0.227367, 0.349053, -0.401923, -0.637057, -0.070905, 0.413798, 0.320047, 0.491108]]
SEQ_BH = [0.174385, -0.199795, 0.072273, -0.04717, -0.13255, -0.014636, -0.026129, -0.026304, 0.055127, -0.088757, 0.330037, 0.13439, 0.010483, 0.109552, 0.006549, 0.095576, 1.265636, 0.268672, 0.912638, 0.607426, 0.775078, 0.499327, 0.827256, 0.698867, 0.549509, 0.594069, 0.633546, 0.888565, 0.60976, 0.312682, 0.636095, 0.311113, 0.154178, 0.04753, 0.059395, -0.146689, 0.051057, -0.107502, -0.376758, -0.061051, -0.048393, 0.148386, 0.356355, -0.296261, 0.006324, -0.148907, -0.129575, -0.315243]
SEQ_HEAD = [
    ([[-0.083774, 0.079666, -0.375305, -0.087649, 0.17255, -0.060567, 0.027867, 0.122392, -0.078459, -0.135031, 0.204061, -0.116485, -0.050121, -0.023103, 0.160479, 0.080238, 0.124292, 0.018232, -0.002763, -0.135571, -0.133542, 0.026543, -0.099434, 0.156068, -0.181926, -0.069324, -0.094812, -0.432824, -0.059464, -0.003227, 0.123138, 0.02929, -0.151563, 0.164202, -0.113856, -0.140903, -0.015015, 0.302021, -0.022027, -0.024127, 0.033052, -0.172804, 0.065462, -0.208603, -0.180804, 0.159727, 0.000572, 0.102839, -0.055944, -0.14136, -0.015493, 0.045999, -0.010622, -0.213255, -0.038201, -0.059087, 0.098561, -0.112565, -0.03008, 0.002561, 0.306174, -0.067691, -0.113174, 0.00728], [0.049295, 0.169263, -0.135715, 0.205757, 0.263757, -0.018565, -0.089073, -0.155898, 0.086358, -0.104232, -0.083968, -0.011819, -0.031455, -0.00584, 0.027565, 0.062779, 0.046561, 0.035534, -0.132455, -0.063391, -0.092431, 0.083979, -0.087998, -0.139663, 0.096223, -0.078184, -0.145683, -0.215939, 0.045678, 0.228571, -0.151124, 0.080898, 0.124312, 0.030453, -0.027658, 0.093162, 0.026991, 0.007293, -0.064988, -0.007387, 0.185894, 0.05432, -0.09004, -0.075737, -0.1115, -0.016524, 0.159706, 0.132046, -0.075825, -0.027538, -0.038669, -0.215624, -0.204602, -0.08825, 0.213126, 0.004822, -0.113513, 0.00512, 0.14195, -0.034775, -0.094299, 0.001338, -0.198471, -0.091518], [0.047205, 0.200531, -0.010908, 0.257943, 0.180699, -0.073518, -0.04479, -0.217561, -0.060712, -0.034312, -0.080756, -0.142171, -0.037006, -0.037469, -0.022893, -0.185119, -0.07898, 0.019374, -0.032715, 0.149887, 0.097478, 0.108533, 0.042955, -0.109349, 0.147441, -0.116822, -0.157386, 0.08473, 0.007547, 0.258598, 0.077196, 0.010421, -0.019163, -0.228429, -0.060283, 0.146049, 0.022386, -0.096918, 0.04851, 0.176761, -0.142076, 0.144239, 0.140272, -0.093913, 0.078101, -0.130063, 0.059969, 0.132734, 0.013465, 0.133374, 0.133254, -0.180173, -0.280308, 0.021318, 0.116241, -0.026497, 0.091123, -0.115488, 0.179176, -0.116338, 0.180609, 0.013134, -0.112894, 0.058706], [0.097044, -0.064197, 0.061866, 0.073794, -0.124604, -0.020464, 0.058606, -0.055731, -0.02057, 0.2639, -0.122943, 0.206971, -0.144548, -0.317628, 0.185461, -0.105583, -0.045886, -0.158938, -0.143503, 0.179061, 0.076489, -0.296245, -0.013007, 0.094185, 0.181772, 0.290784, -0.165592, 0.041914, 0.139708, -0.11298, -0.014823, -0.319518, 0.163038, -0.239617, 0.215127, 0.005359, 0.082352, -0.197119, 0.0905, 0.035028, -0.29191, 0.049763, 0.166988, -0.269282, 0.058026, 0.158834, -0.216778, -0.113906, 0.136057, -0.104822, 0.20418, -0.070448, -0.24012, 0.38925, 0.046066, 0.045005, 0.045762, 0.213155, 0.119274, -0.023335, -0.012706, 0.253609, 0.017734, 0.139686], [0.134666, 0.071441, 0.173535, 0.337322, -0.273666, 0.10743, 0.129009, -0.29491, 0.237079, -0.291516, -0.160725, -0.032736, 0.015489, 0.325008, -0.190285, -0.218259, -0.218064, 0.21182, 0.230325, 0.195851, 0.055622, -0.43204, -0.059985, -0.030316, 0.076456, -0.08935, -0.06282, 0.156899, 0.216335, -0.553871, 0.044028, 0.201934, 0.285139, 0.091925, 0.208806, 0.096942, -0.226061, -0.07083, 0.100785, -0.095333, -0.427993, -0.1076, 0.245613, -0.419425, -0.092809, -0.01824, 0.097534, -0.015315, -0.327184, 0.031157, 0.019533, 0.098088, 0.109735, 0.500102, -0.425029, -0.305437, 0.203059, 0.456114, 0.262181, -0.220602, 0.239003, -0.192579, 0.191489, 0.288006], [0.009309, -0.117538, 0.020285, 0.176231, 0.04754, 0.193781, -0.006212, 0.121713, -0.026689, 0.040522, 0.02993, 0.078419, -0.039099, 0.206408, -0.081024, 0.110766, 0.215898, -0.145864, -0.068125, -0.107026, -0.003654, 0.016082, 0.118973, -0.033497, -0.050544, 0.08051, 0.163039, 0.208528, -0.13113, 0.121517, -0.050194, 0.042193, 0.229469, 0.097264, 0.005224, 0.178599, 0.228331, -0.149685, 0.11375, 0.027062, -0.010618, 0.09282, -0.168881, -0.088979, -0.113735, -0.076417, 0.022262, 0.03824, 0.24785, -0.113522, 0.163212, -0.13583, -0.150568, -0.182021, -0.058753, -0.015038, -0.162801, -0.003606, -0.180254, 0.199444, 0.022984, 0.288424, 0.062962, -0.07435], [-0.066149, 0.186208, -0.299649, 0.231183, -0.162241, -0.320494, 0.249163, 0.105427, 0.172495, 0.003587, -0.264325, 0.041487, -0.239167, 0.414258, -0.508942, -0.165226, -0.251106, -0.242184, 0.209475, 0.076654, 0.06141, -0.148235, 0.233143, -0.163355, 0.117233, 0.207677, -0.089043, -0.218643, 0.45497, 0.120004, -0.180925, 0.076382, 0.105726, 0.325722, -0.236838, 0.11365, -0.435033, 0.389548, 0.196938, 0.024436, -0.071633, 0.091891, 0.188573, -0.223857, 0.135742, -0.058119, 0.025818, 0.107234, -0.272417, -0.154922, 0.00152, -0.085632, -0.136694, 0.416448, 0.017154, -0.259996, -0.121187, -0.094992, 0.091968, -0.444583, 0.073534, -0.020116, -0.166748, 0.039753], [-0.09045, -0.058752, 0.051142, 0.054856, 0.014828, 0.016431, -0.134099, -0.109147, 0.00529, 0.004676, 0.003274, 0.078288, -0.092906, 0.157945, 0.073574, -0.009191, 0.270143, 0.004502, 0.230047, 0.123179, 0.062789, 0.086504, -0.092595, -0.19439, 0.011818, 0.003092, 0.107696, 0.072716, 0.060959, 0.136108, -0.131959, -0.205545, 0.005482, -0.00409, -0.216718, -0.206779, 0.157186, 0.150444, -0.077955, 0.139968, -0.077661, -0.161763, -0.053058, 0.209088, 0.121107, 0.090145, -0.088867, 0.053505, 0.080459, 0.12997, 0.025271, -0.06869, -0.143506, -0.058698, 0.262166, 0.065036, 0.169133, 0.07953, -0.01786, 0.161291, 0.08399, 0.025562, -0.113306, -0.004339], [0.066753, 0.085978, -0.055034, 0.381871, -0.019325, -0.306442, 0.106135, -0.242495, 0.097877, -0.127899, -0.132671, -0.343312, -0.168592, -0.011784, -0.097638, 0.113906, -0.177555, 0.161691, -0.090836, 0.068075, 0.186725, 0.168677, -0.02814, -0.188984, -0.016331, 0.017048, -0.256331, -0.010844, 0.024346, 0.1046, -0.07713, 0.076338, -0.231822, -0.126658, -0.146064, -0.063545, 0.030291, 0.137337, -0.139501, -0.043333, -0.000468, 0.395348, 0.199078, -0.025969, -0.346507, 0.051487, 0.033631, 0.167484, -0.00176, -0.050916, -0.239733, -0.060878, 0.062922, 0.32092, -0.103623, 0.180194, 0.118412, 0.190955, 0.129054, 0.082077, 0.061846, 0.057887, -0.179148, 0.249988], [-0.315152, -0.115834, -0.189731, -0.060721, -0.037017, -0.073668, 0.078804, 0.266341, 0.05228, 0.028267, -0.023813, -0.058431, 0.033382, 0.12161, 0.168226, 0.263568, -0.228114, -0.046987, -0.100145, 0.204676, -0.286167, -0.016305, -0.074146, 0.052311, -0.079627, -0.206977, -0.031379, 0.051924, -0.143373, -0.071506, 0.149412, -0.167704, -0.578638, 0.087411, -0.100956, -0.197464, -0.307426, 0.09391, 0.011766, 0.115766, -0.256519, 0.290938, -0.169405, -0.269889, -0.245693, 0.015234, 0.259409, -0.243881, -0.053636, -0.124868, -0.402019, -0.065733, -0.040316, -0.034634, 0.289632, -0.01711, 0.01651, -0.000668, 0.174055, -0.122539, -0.021739, -0.050629, -0.334381, -0.10112], [-0.029434, -0.136264, -0.067975, -0.133117, -0.058417, 0.14306, -0.122926, -0.012471, -0.12337, 0.076134, 0.106074, -0.192323, -0.024215, -0.02394, -0.041776, 0.139441, -0.01593, -0.040225, 0.061149, -0.231542, 0.00336, -0.01112, -0.071711, 0.079271, 0.055633, 0.152673, 0.111538, -0.015101, 0.007036, 0.056906, -0.077199, 0.09908, 0.081781, -0.141111, 0.159189, -0.071181, 0.029897, -0.034443, -0.028548, -0.054268, -0.010486, -0.155381, -0.075717, -0.056228, 0.133152, 0.073605, -0.048507, 0.231706, -0.164852, 0.105049, -0.016281, -0.005886, -0.154892, 0.035496, 0.175607, 0.009722, 0.03412, 0.02821, 0.064591, -0.140941, -0.013291, -0.081764, -0.098857, -0.118109], [-0.232874, 0.228488, 0.149871, 0.153745, 0.022024, -0.312003, -0.177556, -0.311752, 0.258236, -0.012843, -0.055888, -0.362721, -0.255355, 0.12135, 0.285572, -0.271091, 0.156795, 0.285611, -0.017573, 0.273817, -0.291076, 0.068413, -0.078058, -0.097145, 0.108015, -0.280014, -0.411865, -0.019598, 0.047552, -0.056412, -0.068955, 0.003994, -0.366893, -0.262353, -0.119732, -0.135262, -0.068204, -0.638818, 0.094172, 0.019468, -0.272211, 0.541261, 0.285356, -0.113541, -0.074972, 0.167601, 0.219485, 0.42052, 0.163798, -0.106411, 0.076675, -0.410333, 0.300914, -0.086315, 0.011707, 0.242812, -0.010374, 0.180708, 0.343981, 0.191528, 0.257487, -0.189846, -0.270782, -0.066635], [-0.184102, 0.074997, 0.103361, 0.029119, -0.069834, -0.171954, 0.043132, -0.178486, -0.176746, -0.09841, 0.180314, -0.04369, -0.103915, -0.024328, -0.155822, 0.207298, 0.154308, 0.084298, 0.063133, 0.014411, -0.267067, 0.107584, 0.056645, -0.051862, -0.118563, -0.088677, 0.167521, -0.053242, 0.024715, -0.164708, -0.102215, 0.009378, 0.112495, -0.104945, -0.132734, -0.109567, 0.247413, -0.007217, -0.153518, -0.0892, 0.003727, -0.111824, 0.237457, 0.070491, -0.091138, -0.208123, -0.143336, 0.034469, -0.148751, 0.007129, -0.140059, -0.023217, -0.008032, -0.079437, 0.213144, 0.128252, -0.027905, -0.045751, 0.028997, -0.086945, -0.120327, -0.152635, -0.118244, -0.171346], [-0.096875, 0.231086, 0.004006, 0.025414, -0.01308, -0.11265, -0.13345, -0.141675, 0.057412, -0.153045, 0.021717, 0.040989, 0.045999, 0.22839, -0.095146, 0.024175, 0.168343, 0.122396, -0.247667, 0.031828, -0.06719, -0.040838, 0.086868, 0.1399, -0.034861, -0.078179, 0.153941, -0.085229, 0.007511, 0.03316, 0.076842, 0.091778, 0.195123, -0.099451, 0.084136, 0.159484, 0.023674, 0.094802, -0.063112, -0.080091, -0.160169, -0.150525, -0.17809, -0.045389, -0.161281, -0.149727, -0.148433, -0.12807, -0.028614, -0.090674, 0.233301, 0.026347, 0.011077, 0.043237, 0.062996, 0.146219, 0.059916, 0.012487, 0.051657, -0.03054, -0.053645, 0.227201, 0.285312, 0.054383], [0.007352, -0.079888, -0.064762, 0.118906, -0.139491, 0.00676, -0.164371, -0.083667, -0.178478, -0.061924, 0.05079, -0.148608, 0.133869, -0.242279, 0.360828, -0.231292, 0.012324, -0.106126, 0.117992, 0.055954, -0.118582, 0.064907, 0.350722, 0.199218, 0.244066, -0.117412, 0.056828, 0.107409, -0.267243, 0.22466, -0.320461, 0.020021, -0.406828, -0.280155, -0.200046, -0.066955, 0.154677, 0.16688, -0.010339, 0.296658, -0.141342, 0.212561, -0.300431, -0.00421, -0.313089, 0.099238, -0.072159, 0.165695, -0.196681, 0.088246, -0.060614, 0.011909, 0.075688, 0.060095, 0.28186, -0.086794, 0.086995, -0.100984, 0.036839, 0.017385, -0.1034, 0.176131, 0.109991, -0.019444], [-0.194212, -0.107797, 0.222918, 0.094509, 0.012764, -0.185595, 0.318838, 0.140231, 0.009273, 0.121911, -0.031812, -0.10215, 0.183983, 0.11032, -0.140991, 0.041981, -0.156592, 0.097363, -0.128375, -0.276078, 0.115634, 0.252437, -0.065301, 0.146636, -0.049458, -0.072956, -0.015115, -0.026064, -0.158309, -0.269533, 0.092447, -0.037789, 0.157181, 0.174243, 0.033294, 0.023288, -0.175306, -0.24089, 0.012443, -0.210534, 0.167646, -0.023402, 0.009409, -0.122104, 0.12226, -0.253253, -0.096785, 0.100779, 0.242453, -0.16182, 0.161538, 0.026236, -0.09825, -0.181158, -0.03218, -0.306522, -0.063911, -0.552759, 0.117573, -0.147685, -0.012979, 0.033066, 0.018676, 0.108113], [-0.144025, -0.018857, 0.594848, -0.078525, 0.046918, -0.497208, 0.277601, 0.23148, 0.150561, -0.130571, 0.007756, -0.064605, -0.071359, -0.147762, -0.375163, -0.391012, -0.148693, 0.348944, -0.081586, 0.23031, 0.172462, -0.087223, -0.484006, 0.19088, -0.054021, -0.25645, -0.185701, -0.346314, 0.099272, -0.229504, 0.235417, 0.079471, -0.145561, 0.232414, 0.155617, -0.209305, -0.308519, 0.157062, -0.362745, -0.293799, 0.072126, -0.18467, -0.063353, -0.098882, 0.091045, -0.189664, 0.103722, -0.185124, 0.009934, -0.068856, 0.003261, -0.464286, -0.086602, 0.294146, -0.129444, 0.09251, 0.441449, -0.139355, 0.225899, -0.001495, 0.339753, 0.024757, 0.042704, -0.035251], [0.265897, -0.046769, 0.130926, -0.160147, -0.164482, -0.376729, -0.181866, 0.217222, -0.123093, -0.075183, -0.117853, -0.053961, 0.092515, -0.004657, 0.105715, 0.227323, 0.077819, 0.106871, -0.117753, 0.066392, 0.350393, -0.343357, -0.150079, 0.11492, 0.129316, 0.352891, -0.109584, -0.204699, -0.021888, 0.089558, -0.100431, -0.057884, 0.042413, -0.096223, 0.052652, -0.126438, 0.014627, 0.112606, -0.189738, 0.102945, -0.143365, 0.115763, 0.111575, -0.013899, -0.012165, 0.158523, -0.060293, 0.070848, 0.10702, 0.052437, -0.375784, -0.001804, -0.024849, -0.022166, -0.067882, -0.029384, -0.047901, -0.049051, -0.190319, -0.052414, 0.126212, 0.00271, -0.247935, -0.024406], [-0.028977, -0.00927, 0.067684, 0.07827, -0.058382, 0.04244, 0.1063, 0.066677, 0.063847, -0.08651, -0.113667, -0.003613, -0.034863, 0.159003, 0.070108, -0.079828, 0.030947, -0.02668, 0.186101, 0.129968, 0.083141, 0.022663, -0.032436, -0.110296, -0.083949, -0.053471, 0.072483, -0.059769, -0.014685, 0.02812, 0.089631, 0.199828, -0.021712, 0.041401, -0.060263, 0.004601, -0.070823, 0.033699, -0.003372, 0.089021, -0.115714, 0.045022, -0.040146, 0.071504, 0.008813, -0.035256, -0.105136, -0.111346, 0.038276, -0.087465, -0.071604, 0.04941, -0.0691, -0.027982, -0.011503, -0.055275, 0.007448, 0.03665, 0.095739, -0.195289, -0.14234, -0.127276, 0.1716, -0.009461], [0.095095, 0.198698, 0.180624, -0.01364, 0.027397, -0.078674, 0.164927, 0.123488, 0.161863, 0.070439, -0.175381, -0.189667, -0.171023, 0.41768, -0.417635, 0.013235, -0.246329, 0.106426, 0.009301, -0.097568, 0.10512, -0.116886, 0.029997, -0.69188, 0.402207, 0.040929, 0.364404, -0.186781, 0.330742, -0.366835, 0.326934, 0.078138, 0.124001, -0.172454, -0.21406, -0.218708, -0.226659, -0.18117, -0.10985, -0.396717, 0.137117, -0.396411, 0.11296, -0.193986, 0.352986, -0.216832, 0.179526, 0.083449, -0.108823, 0.233106, -0.110063, 0.092567, -0.056108, 0.205493, 0.068638, 0.32719, -0.443727, 0.009432, 0.224084, -0.221907, 0.242386, 0.024368, -0.051527, 0.114572], [0.099609, -0.34979, 0.120199, 0.017908, -0.23957, -0.152558, 0.036036, 0.024554, 0.119011, 0.221132, -0.449814, 0.031264, 0.222156, -0.064194, -0.12656, 0.0733, 0.335503, 0.216331, -0.452335, -0.10189, -0.015038, 0.128958, 0.038331, -0.158436, -0.106823, -0.276658, 0.176861, 0.283831, -0.240964, 0.318111, -0.203019, -0.09309, -0.077138, -0.057516, -0.080655, 0.082013, 0.075535, -0.051024, 0.097447, 0.091154, -0.017978, -0.064267, -0.102753, 0.172988, -0.030593, 0.279088, -0.023739, -0.069422, 0.255095, -0.227848, -0.136159, -0.064953, 0.17092, -0.265724, -0.05414, 0.19291, -0.135919, -0.106358, -0.024837, 0.177857, -0.149264, 0.092837, -0.041201, 0.091861], [0.079396, 0.196357, 0.413687, 0.052196, 0.074648, 0.279972, -0.314848, -0.037896, -0.198975, 0.033927, 0.149179, 0.039308, 0.005252, 0.073036, -0.087928, -0.08313, -0.14272, -0.357026, -0.062835, -0.109844, -0.051305, -0.039952, -0.365494, -0.140838, -0.283976, -0.264757, 0.350643, 0.05988, 0.11591, 0.119541, -0.066641, -0.080422, -0.027741, -0.156697, 0.036277, -0.206645, 0.239099, 0.231528, 0.371063, -0.161367, -0.059836, 0.042631, 0.384611, 0.053112, 0.000149, 0.053224, -0.119507, 0.005054, 0.325548, -0.089707, 0.089362, 0.013135, -0.016707, 0.042314, 0.087855, -0.163489, -0.046761, 0.018916, 0.198009, 0.04268, 0.047929, -0.10937, -0.079359, 0.119657], [-0.089065, 0.283961, 0.000177, 0.015301, 0.246996, -0.009371, 0.076038, 0.120594, 0.195366, 0.298008, -0.061803, 0.310155, -0.013829, 0.095404, 0.035239, -0.076584, 0.165248, 0.316161, -0.006084, -0.331893, 0.018992, -0.219235, 0.196285, 0.356693, -0.297424, -0.104818, -0.567752, -0.081652, 0.271679, 0.101398, 0.131763, 0.26091, 0.349035, 0.120518, 0.068848, 0.061525, 0.174184, 0.055334, -0.334482, 0.242725, -0.182707, -0.035441, 0.010815, -0.107933, 0.033763, -0.193508, -0.117759, 0.03304, 0.13635, 0.254622, -0.242272, -0.200808, -0.134135, -0.047351, -0.208098, -0.49918, -0.035402, -0.326614, 0.194345, 0.134714, 0.155892, 0.205519, -0.105048, 0.370766], [-0.022897, -0.236599, -0.21115, -0.259701, -0.32514, -0.003106, -0.299065, -0.034517, -0.158109, 0.100573, -0.090974, -0.187564, -0.00019, 0.089401, -0.137498, 0.030388, -0.154952, 0.137768, -0.216475, 0.158721, -0.500458, -0.280517, 0.231502, -0.12916, -0.238545, -0.298141, 0.14918, -0.134937, -0.071377, -0.102277, -0.161355, -0.081868, -0.087712, -0.475086, -0.171756, 0.10311, -0.066975, -0.081226, -0.254527, 0.124913, 0.039095, -0.268548, -0.177555, 0.145666, -0.235082, -0.087017, -0.00073, -0.074431, -0.295576, 0.078271, -0.072923, -0.174633, -0.233873, -0.120142, 0.115022, -0.161196, -0.047488, -0.112777, -0.174447, -0.020614, -0.138572, -0.378707, 0.111749, 0.064015], [-0.109342, 0.007281, 0.345037, 0.228802, 0.12213, 0.185173, -0.049922, 0.176052, -0.089836, 0.083457, 0.152916, -0.124856, 0.070252, 0.103648, -0.143803, 0.105027, 0.225914, 0.101187, 0.051231, 0.064958, -0.043979, -0.237251, 0.343466, 0.045927, -0.169463, 0.033921, -0.090694, 0.291927, 0.033112, 0.064941, 0.00236, -0.225305, -0.286055, -0.14438, 0.02912, 0.563695, 0.718616, 0.032756, -0.073763, 0.396297, 0.226186, 0.468132, 0.51949, 0.344818, 0.403112, 0.406264, -0.118634, -0.037418, -0.01441, 0.546985, 0.158124, 0.171768, -0.116426, 0.041725, -0.081533, -0.114557, -0.233001, -0.150099, -0.139732, -0.066598, 0.163462, -0.17628, 0.212781, 0.42745], [-0.183741, -0.255343, -0.018314, 0.062225, 0.132967, 0.126208, -0.425982, 0.097986, -0.088921, 0.451865, 0.086118, 0.476251, 0.129266, 0.001215, -0.191225, 0.24972, 0.275689, -0.272102, 0.028175, 0.128146, 0.380622, -0.153652, 0.118266, -0.078253, 0.25445, 0.178201, -0.104576, -0.145646, 0.353139, -0.04967, -0.438415, -0.343769, 0.506019, -0.108762, 0.348703, 0.042268, 0.092354, -0.391119, 0.020494, -0.204767, -0.020096, -0.188048, 0.273726, -0.152251, -0.139066, -0.007559, -0.137596, -0.060926, 0.58084, -0.237786, 0.162225, -0.02889, -0.486093, -0.010857, 0.07857, -0.28785, -0.102845, -0.22528, -0.071173, 0.157395, -0.396035, 0.315156, 0.174374, -0.290573], [-0.033894, -0.648718, 0.124317, -0.341194, -0.275259, -0.064863, -0.295569, 0.071507, 0.042993, 0.200306, 0.12208, -0.030322, -0.085257, -0.105976, -0.229202, -0.104108, 0.179266, -0.490927, 0.015024, 0.177601, -0.032076, -0.352615, -0.019163, 0.159723, 0.500682, 0.102891, -0.027985, -0.285297, 0.065518, -0.070162, -0.208834, 0.122461, 0.195927, -0.248174, -0.261317, -0.085482, -0.158197, -0.297851, 0.021734, 0.205668, -0.27311, -0.037046, 0.021441, -0.070018, -0.019251, 0.118323, -0.402148, -0.071076, -0.038632, -0.388076, 0.058426, -0.347347, 0.010579, 0.114988, 0.117859, -0.044855, 0.294012, -0.181988, -0.312051, 0.033524, -0.073654, 0.403485, -0.308087, -0.257837], [0.250967, 0.021212, 0.015149, 0.068735, 0.035441, 0.037434, 0.125251, -0.035132, 0.146997, 0.046408, 0.141001, 0.101098, -0.073654, -0.04321, -0.111851, 0.139088, 0.215292, 0.228707, 0.02789, 0.003585, -0.063412, -0.02362, 0.050749, -0.003099, -0.364433, 0.006775, -0.246076, 0.058324, 0.200969, 0.016779, -0.078909, 0.063839, -0.053159, -0.19248, 0.125292, -0.213849, -0.055961, -0.022949, -0.023963, 0.070443, -0.122391, 0.371332, -0.049041, -0.243214, 0.04733, -0.020842, 0.160993, 0.346917, 0.175256, 0.196102, -0.025953, 0.073379, 0.055654, 0.084515, -0.241663, -0.235498, -0.469977, -0.018733, 0.144592, -0.0978, 0.049351, 0.056743, 0.17616, 0.391096], [0.066879, 0.306192, 0.421244, 0.053658, 0.050786, 0.460042, 0.072181, -0.182574, -0.031919, 0.399738, -0.303941, 0.237183, 0.147637, 0.658946, 0.169356, 0.328377, 0.327564, -0.290668, 0.111524, -0.210688, 0.332408, 0.071507, 0.187469, -0.041571, 0.023101, 0.008505, -0.228606, 0.547122, 0.210426, 0.13275, 0.091423, 0.191748, -0.014412, 0.09363, 0.238078, 0.097198, 0.60407, 0.107884, -0.024798, -0.023153, 0.137697, -0.013956, 0.050769, 0.356966, 0.132715, 0.454842, 0.080433, -0.03175, 0.143416, 0.019611, -0.342845, 0.210509, -0.281316, -0.056246, -0.052104, -0.134062, -0.225745, 0.044942, 0.13511, -0.159157, 0.177059, -0.094042, -0.085462, 0.427916], [0.211231, 0.109343, 0.345816, -0.105303, 0.505661, 0.19998, -0.004444, 0.239491, 0.108862, 0.159345, -0.066535, 0.336864, 0.266449, -0.20097, 0.062235, -0.095709, 0.045132, -0.078961, -0.229902, -0.191517, 0.278807, -0.183054, 0.017382, -0.021741, -0.05718, -0.360374, 0.224964, 0.196405, 0.240452, 0.098984, -0.375602, 0.196352, -0.096367, -0.278194, 0.041206, 0.427283, 0.518202, -0.076441, -0.018931, -0.00156, 0.203557, -0.086473, 0.345231, -0.122842, 0.300916, 0.226771, -0.214974, 0.330604, 0.174551, 0.049098, 0.326871, 0.220032, 0.143954, 0.105492, -0.246985, -0.227748, -0.302796, -0.137139, -0.296853, 0.150846, 0.045284, -0.090942, 0.267043, 0.387549], [0.364176, -0.067143, 0.139244, -0.076132, 0.070083, -0.095573, 0.25595, 0.073296, -0.00076, -0.032855, -0.137401, 0.251436, -0.140236, 0.073568, 0.425086, 0.309019, 0.577121, 0.45229, 0.139939, 0.127462, -0.288366, -0.193272, 0.348725, 0.069124, -0.538362, -0.066087, -0.125892, 0.453746, 0.516093, 0.233666, 0.211208, 0.712807, -0.011737, -0.519416, 0.01837, -0.025221, -0.149577, 0.435109, -0.395584, 0.155829, 0.038942, 0.0293, -0.068438, 0.001524, 0.031074, 0.226801, 0.007152, 0.364941, 0.216962, 0.688208, -0.118986, 0.266675, 0.193583, -0.126982, 0.123446, -0.404438, -0.210636, 0.065843, 0.047094, 0.383488, 0.09747, 0.071386, 0.001787, 0.447076], [0.245151, 0.465439, 0.153887, 0.034109, -0.03215, 0.018461, 0.246801, -0.049934, 0.150049, -0.096503, 0.169719, 0.253451, 0.04645, 0.069044, 0.043093, -0.438048, -0.011999, 0.491704, -0.046214, 0.275884, -0.456452, -0.054367, -0.044709, 0.306563, -0.864537, -0.345159, -0.127595, 0.086721, -0.328554, -0.115774, 0.081888, 0.319708, -0.467052, -0.004631, 0.026678, -0.170158, -0.115493, 0.267898, -0.134622, 0.104141, 0.179743, 0.246376, -0.086619, 0.075032, 0.299457, 0.145287, 0.182235, 0.245472, -0.213325, 0.341685, 0.037463, 0.06334, 0.201935, -0.014701, -0.074526, -0.353813, -0.300365, 0.113789, 0.123636, 0.275804, 0.133513, -0.467421, 0.026413, 0.261458], [-0.018841, -0.080628, -0.12444, -0.428821, -1.099877, 0.028792, -0.022815, -0.040208, -0.024508, -0.276367, -0.250693, -0.220633, -0.057943, 0.194907, -0.402732, -0.402838, -0.160101, 0.053014, 0.096785, -0.156217, -0.302308, 0.084366, -0.053434, -0.051299, -0.417476, -0.422791, -0.239991, -0.215647, 0.031962, -0.324941, 0.071609, 0.085347, -0.218733, -0.162756, -0.360752, -0.365099, -0.284463, 0.020881, -0.011262, -0.064327, -0.577003, 0.025693, -0.182439, -0.285804, -0.199914, -0.463922, 0.080511, -0.000571, -0.128692, 0.142476, 0.137582, -0.402843, -0.140742, -0.111696, 0.111196, -0.085052, -0.365419, 0.008785, -0.1156, 0.174475, -0.213671, -0.107143, 0.047287, 0.038921], [-0.173793, -0.2677, 0.19089, 0.173088, 0.114728, -0.048119, -0.055684, -0.038351, -0.019349, -0.255444, 0.404754, -0.178099, 0.156707, -0.048774, -0.131744, -0.179722, -0.277187, 0.141971, -0.332952, 0.022201, 0.127689, 0.396373, -0.000824, -0.205746, 0.340219, -0.029725, -0.0524, -0.041686, -0.293351, -0.297079, -0.026621, -0.299119, 0.395568, 0.253921, -0.225266, 0.313428, -0.022503, 0.095238, 0.237454, 0.145765, 0.494997, 0.11056, 0.256351, 0.154606, 0.153868, -0.13296, -0.095607, -0.151731, 0.104402, -0.197323, 0.036507, 0.357323, -0.070259, 0.109866, 0.155693, 0.230753, 0.3482, -0.074325, -0.272187, -0.0109, -0.217398, 0.083792, 0.221843, 0.015391], [-0.441183, -0.322249, -0.567864, 0.052014, 0.099708, -0.018041, -0.023049, 0.100292, -0.070511, -0.056965, 0.057758, 0.000236, -0.259797, -0.06284, -0.179147, -0.175745, -0.135898, 0.248739, -0.441774, -0.269159, -0.208916, -0.244504, 0.06627, 0.162863, 0.099911, -0.197628, 0.030303, -0.106801, 0.193535, 0.023057, 0.180599, -0.444029, 0.395484, 0.068497, 0.133299, -0.057411, -0.156026, -0.125218, -0.409879, -0.158422, -0.057101, -0.636064, 0.011146, -0.235192, -0.316272, -0.530249, -0.367764, -0.391118, 0.124061, -0.232488, -0.165408, -0.020446, -0.341318, -0.199361, -0.46521, 0.164354, -0.021576, -0.179833, -0.255314, 0.052346, -0.004702, -0.056487, 0.036974, 0.041761], [0.076155, -0.063319, 0.115155, -0.082436, -0.317106, -0.183411, -0.139633, -0.381966, 0.204791, -0.1738, 0.114258, -0.404009, -0.124157, -0.186725, 0.027245, -0.058124, -0.051531, -0.067826, -0.044598, -0.107486, -0.248821, 0.098952, -0.14859, -0.122351, 0.217375, -0.160296, -0.012182, -0.115037, -0.281465, -0.116738, -0.174109, -0.099304, -0.047517, -0.238753, -0.342106, -0.038568, -0.253191, 0.117958, 0.142455, 0.058339, 0.001495, -0.003466, 0.008186, 0.040424, 0.026588, 0.023442, -0.172136, 0.030926, 0.000863, -0.219851, 0.071421, -0.042897, 0.189439, -0.05665, 0.021142, 0.313357, 0.086878, 0.006194, 0.121347, -0.304728, 0.11075, -0.037405, -0.038757, -0.146608], [-0.029573, -0.185009, 0.244206, -0.448433, -0.096712, -0.126113, 0.041117, -0.330264, 0.203548, -0.226904, -0.331824, -0.343429, -0.268181, 0.12722, 0.124163, -0.382416, 0.10871, -0.054059, 0.513492, 0.262407, -0.375844, 0.027249, -0.631405, -0.218144, 0.195555, -0.286244, -0.397832, 0.002856, 0.312363, 0.100348, 0.171629, 0.432889, -0.211742, 0.086543, -0.144965, -0.762535, -0.058751, 0.234832, 0.102641, -0.507275, -0.265205, -0.129192, -0.109724, -0.103201, -0.092265, 0.009311, -0.181437, -0.036377, 0.344494, 0.259541, 0.07424, -0.192962, 0.845635, -0.295366, -0.173666, -0.015338, 0.171905, 0.035593, 0.314199, -0.265757, 0.083462, 0.174003, -0.253375, 0.215836], [0.157982, 0.296183, 0.356526, 0.304265, 0.350296, -0.063744, 0.102989, 0.216322, -0.107093, -0.012343, 0.253786, 0.100831, 0.135016, -0.167033, 0.234523, 0.256336, 0.111572, -0.183206, 0.131826, 0.126428, 0.061686, 9.1e-05, 0.102692, 0.142441, 0.357768, -0.074279, 0.286317, -0.019933, 0.139258, 0.275551, -0.00501, -0.224225, -0.03931, -0.18384, 0.107478, 0.071609, 0.316644, 0.13698, 0.181536, 0.18254, 0.202103, 0.002488, 0.218929, 0.092946, 0.420333, 0.156888, -0.188082, 0.075956, 0.145839, -0.065996, 0.038005, 0.275712, -0.242282, -0.006141, 0.04338, 0.006905, 0.236047, 0.210263, 0.029437, 0.030928, 0.075316, -0.148733, 0.281757, 0.035106]], [0.088975, -0.323062, -0.291782, -0.428282, -0.246018, -0.199866, -0.164876, -0.090878, -0.281204, 0.175228, -0.070813, 0.251346, -0.18719, 0.171873, -0.24453, -0.079808, 0.089318, -0.063473, -0.045091, -0.295648, -0.092891, -0.490142, -0.030361, -0.005403, -0.686708, -0.210878, -0.124064, -0.209009, 0.172404, -0.213527, -0.284779, 0.13567, -0.135472, -0.396293, 0.137952, -0.331622, -0.022882, -0.16732, -0.262365, -0.201267, -0.257447, 0.002298, 0.079535, -0.235408, -0.210307, -0.174133, -0.025139, -0.180251, 0.05907, -0.142098, 0.13885, -0.386543, -0.52328, -0.242872, -0.040547, 0.047025, -0.404644, -0.157104, -0.098061, 0.138454, -0.307999, 0.005195, 0.057035, -0.310277]),
    ([[0.037529, -0.066153, -0.018139, 0.13886, 0.021976, -0.260677, 0.006428, -0.07404, -0.154156, 0.077095, -0.021516, -0.160498, -0.031759, 0.393161, 0.124403, -0.065291, 0.103383, 0.018908, 0.11762, 0.014983, 0.089298, -0.122253, -0.037451, 0.112007, -0.025138, 0.157484, 0.095035, -0.393559, 0.052575, -0.196978, 0.032551, 0.090187], [0.273585, 0.120726, 0.205131, 0.431567, -0.063075, 0.044454, -0.17748, 0.343132, -0.365616, 0.133707, -0.110134, 0.05435, -0.02026, -0.381682, -0.027257, 0.166322, 0.047897, -0.178128, 0.079163, 0.044464, -0.217096, 0.201866, -0.1718, 0.263103, 0.071926, 0.055906, 0.188306, -0.395253, 0.018806, -0.069679, -0.259952, -0.004471], [-0.007408, -0.066351, 0.175676, 0.313443, -0.042856, -0.231943, 0.184661, 0.164188, 0.171789, 0.024169, 0.123726, 0.123198, -0.004043, -0.294567, 0.075277, 0.048015, 0.170437, 0.057275, 0.151904, 0.069065, -0.065772, 0.226863, 0.181686, 0.331896, 0.118636, -0.011068, -0.121929, -0.444702, 0.176562, 0.481889, 0.114874, -0.043661], [-0.037588, 0.214923, 0.14588, 0.010092, -0.282459, 0.207319, -0.094533, 0.186843, -0.45863, 0.187884, 0.159911, -0.045952, 0.008761, -0.102277, -0.025176, 0.070497, -0.268248, 0.253679, 0.027051, -0.19337, -0.007576, 0.122759, 0.320026, -0.164882, -0.136389, -0.026469, 0.133194, -0.209473, -0.178405, -0.050589, -0.22859, 0.181578], [0.185992, 0.270718, 0.098606, 0.399039, -0.270516, -0.243649, 0.373092, -0.066312, 0.353205, -0.028242, 0.251665, 0.291095, -0.309637, -0.172297, -0.003526, 0.162085, 0.049537, 0.179289, 0.108924, 0.234792, 0.00878, 0.085062, 0.226199, 0.049618, 0.23585, -0.321663, -0.005563, -0.267853, 0.285063, 0.401642, 0.382246, -0.045192], [0.108571, 0.095888, 0.095978, 0.148921, -0.167373, 0.054893, 0.145968, 0.041311, 0.006329, 0.205367, 0.073981, -0.036681, 0.162069, 0.138909, 0.087927, 0.0575, 0.011997, -0.05248, 0.033566, -0.040013, -0.214482, 0.065025, 0.08874, 0.256162, 0.20223, 0.306276, -0.044788, -0.116095, -0.098645, 0.238512, 0.139541, -0.266585], [0.048196, -0.114842, 0.051343, 0.039725, 0.048616, -0.034995, -0.037514, 0.034656, -0.241664, 0.021808, -0.141513, -0.174868, 0.014052, -0.224248, 0.032269, 0.066098, 0.010966, 0.057555, 0.00864, -0.217417, 0.00848, 0.009749, 0.128954, 0.207961, -0.285922, 0.174577, 0.042831, -0.078746, -0.041752, 0.122178, -0.082849, 0.06853], [-0.031135, 0.146407, 0.008762, 0.041873, 0.080414, -0.039194, 0.204877, 0.069247, 0.200441, 0.082864, 0.030294, 0.092652, 0.197802, -0.053671, -0.120665, 0.089407, 0.049983, -0.034215, 0.038877, 0.136507, -0.02533, 0.053862, 0.157693, 0.363707, 0.204425, 0.347385, 0.050929, -0.212976, 0.162151, 0.057778, 0.100096, -0.180458], [-0.1136, 0.021487, 0.032198, 0.035493, 0.137421, -0.116554, -0.005581, -0.096896, -0.394285, 0.107759, 0.106506, -0.173139, -0.039359, -0.125997, 0.052862, -0.108839, 0.182693, 0.173113, -0.035231, 0.065499, -0.120225, 0.02261, 0.011038, -0.018286, -0.035902, 0.083419, 0.11459, -0.037024, -0.144332, -0.180676, 0.006358, -0.047505], [-0.151625, 0.018693, -0.379625, -0.096583, -0.219587, 0.224283, 0.157101, -0.03847, 0.081944, -0.230851, 0.073364, 0.167075, -0.063258, 0.043031, 0.02649, 0.241404, 0.120471, 0.134595, -0.082675, 0.061566, -0.046368, -0.00153, 0.084588, 0.049062, 0.097146, -0.069733, -0.167003, 0.066102, 0.113371, -0.051339, -0.046337, -0.194037], [0.076813, 0.11008, 0.161038, -0.411249, 0.142888, -0.343225, -0.105986, -0.084044, 0.086861, -0.244992, -0.122667, 0.010841, -0.28086, -0.164893, -0.035155, -0.263029, -0.041228, 0.11944, -0.035835, 0.076199, 0.064467, -0.245955, -0.057452, -0.529586, 0.084348, -0.198292, -0.174236, -0.069464, 0.074236, -0.146953, -0.166482, 0.109479], [-0.339896, -0.074021, -0.142133, -0.355781, -0.179275, 0.141626, 0.057169, 0.044036, 0.154969, -0.122328, 0.01662, 0.082774, 0.021474, -0.011548, 0.036092, 0.014415, -0.033066, -0.042179, -0.084005, -0.016442, -0.247035, -0.184018, -0.013561, -0.275583, -0.043871, 0.133512, -0.043717, -0.451901, 0.109052, 0.024597, 0.158457, -0.150091], [0.032177, 0.145734, 0.167977, -0.045909, -0.099444, -0.112725, 0.020862, -0.11094, 0.152721, -0.028012, -0.032367, -0.015024, 0.049054, 0.177387, -0.187998, -0.255746, 0.09117, -0.105152, -0.127594, -0.106185, -0.088909, -0.049655, 0.011535, -0.027212, 0.024001, 0.039063, -0.03742, -0.363309, 0.134492, 0.040555, -0.12272, 0.077363], [-0.121778, 0.047633, -0.13959, -0.029922, -0.157365, -0.072996, -0.321798, -0.007611, -0.266599, 0.064511, 0.111146, -0.027654, 0.09966, -0.148225, -0.035011, -0.117727, -0.009119, -0.086042, 0.152486, -0.075084, -0.041003, 0.075717, -0.239262, 0.0557, -0.517232, -0.003721, 0.162365, 0.077591, 0.01281, -0.294567, -0.024428, -0.169898], [-0.081879, 0.129523, 0.235251, 0.309101, -0.012214, 0.200556, 0.150022, 0.133099, 0.225561, -0.077103, 0.062501, 0.103139, 0.088536, 0.252471, -0.276236, -0.195398, 0.006171, -0.052862, -0.070922, -0.016744, -0.210056, 0.20159, 0.055952, -0.101151, 0.02196, -0.020442, -0.375277, -0.163538, 0.174196, 0.061384, -0.050789, 0.069557], [-0.094375, 0.167425, -0.108237, -0.008259, 0.116415, -0.088045, -0.03113, 0.008671, 0.179965, -0.129427, 0.125073, 0.092903, 0.028774, 0.233937, -0.261024, -0.10464, -0.008554, 0.045531, -0.30356, 0.026099, -0.208812, -0.028038, 0.162377, 0.406109, 0.079847, -0.089033, 0.141022, -0.417851, 0.273766, 0.05579, -0.033297, -0.257011], [-0.058269, -0.128388, -0.118616, 0.137908, -0.100514, -0.035787, -0.025067, -0.195318, -0.045588, -0.137515, 0.159792, 0.037109, -0.122668, -0.20809, -0.049415, 0.02945, 0.113057, -0.105985, -0.230935, -0.100104, -0.033527, 0.077878, -0.047847, -0.388718, 0.096744, -0.150664, 0.115471, -0.32416, 0.238095, 0.203558, -0.009998, 0.432306], [0.033289, 0.000609, 0.142053, -0.082239, -0.130334, -0.077818, -0.093817, 0.068219, -0.256339, 0.086891, -0.029234, 0.014262, 0.027811, -0.184722, 0.070556, -0.162423, -0.207832, -0.13553, 0.146575, -0.341331, -0.070403, 0.214798, -0.135475, 0.114756, -0.343524, 0.034685, 0.017311, -0.024512, -0.008799, -0.438127, -0.516345, 0.054604], [-0.151126, -0.162214, 0.117102, 0.047352, -0.365581, 0.014581, 0.104563, 0.013987, -0.132465, -0.075209, -0.003886, 0.10114, 0.07297, -0.420112, 0.06144, 0.063754, -0.089244, 0.159643, 0.022419, -0.108038, -0.095481, 0.158982, 0.091883, -0.038978, -0.558588, -0.125966, 0.156814, 0.460653, -0.006935, -0.168957, 0.176398, -0.222791], [-0.066931, -0.088682, 0.083365, -0.06232, 0.075569, 0.081512, 0.148496, -0.247272, -0.198982, -0.007212, 0.183878, -0.155254, 0.112154, 0.402645, 0.031424, -0.004415, 0.055525, -0.006057, 0.019531, 0.120503, 0.459505, -0.044939, 0.019504, -0.054458, 0.32294, -0.099423, 0.188508, -0.31266, -0.09125, 0.012827, -0.18386, 0.233305], [-0.379624, -0.047986, -0.301392, -0.377125, 0.173277, -0.072547, -0.078473, -0.34227, 0.014786, -0.083065, -0.004181, -0.004596, 0.339671, -0.189883, -0.300272, 0.165236, -0.171315, 0.080387, -0.23706, -0.111959, -5e-06, -0.161577, 0.073668, -0.123566, 0.025749, 0.124398, 0.018029, -0.335095, -0.020221, 0.139372, -0.042616, -0.312714], [0.306848, -0.082, -0.162491, 0.161378, 0.020191, 0.068761, 0.012092, 0.212984, -0.24308, 0.353445, -0.338538, 0.121958, 0.157146, 0.00723, 0.212623, 0.342852, -0.20977, 0.102018, 0.081889, -0.098654, -0.113505, 0.16349, 0.078605, 0.141759, -0.004753, 0.216242, 0.182146, -0.194218, -0.092294, -0.176459, -0.228323, 0.105366], [0.029341, 0.003863, -0.14806, -0.436321, -0.055567, 0.201863, 0.069321, -0.095847, 0.000917, 0.113109, 0.046633, -0.04492, -0.133052, 0.0092, -0.079241, 0.02182, -0.058682, -0.092109, -0.316076, 0.143509, 0.110278, -0.291409, 0.129509, -0.249259, 0.139896, -0.216862, 0.012311, -0.148327, 0.064923, -0.232034, -0.146914, -0.176612], [-0.155481, 0.127598, 0.047051, 0.114234, -0.268034, 0.192783, -0.024646, 0.15718, 0.103376, -0.081497, -0.000356, -0.10036, -0.024695, 0.133531, 0.056474, -0.37763, -0.046435, 0.024978, 0.108634, -0.06121, 0.038403, -0.101615, 0.081749, -0.454824, -0.077228, -0.354501, -0.578084, 0.226974, 0.044337, -0.167701, -0.074705, -0.035049], [-0.090341, 0.204971, -0.229518, -0.361298, 0.02868, 0.124274, -0.024834, -0.204291, 0.0376, -0.27944, 0.012322, -0.124518, -0.194499, -0.236139, -0.333769, -0.219986, 0.251321, 0.32048, -0.07935, 0.174414, 0.17733, -0.544757, 0.195564, -0.634848, -0.050191, -0.493926, -0.161047, 0.238469, 0.035955, 0.028054, -0.195328, 0.179558], [-0.215952, -0.039464, 0.16769, 0.010711, 0.117071, 0.132541, 0.188278, -0.267571, -0.016891, -0.005777, -0.067207, 0.101538, 0.080682, -0.004038, -0.26076, -0.11671, 0.105468, 0.041994, -0.089018, 0.04532, 0.154403, 0.064087, -0.106986, -0.464625, -0.048826, -0.033972, -0.284623, 0.31773, 0.207956, 0.037379, 0.16094, -0.036552], [-0.252944, 0.139414, -0.126091, -0.377756, -0.017142, -0.013777, -0.108178, -0.137211, -0.140747, -0.42912, 0.05242, 0.049397, -0.060561, -0.090704, -0.169768, -0.182832, 0.054456, 0.000588, -0.053492, -0.1301, 0.212815, -0.007457, 0.073249, -0.634293, 0.172957, -0.528145, 0.063386, -0.55703, 0.188228, 0.225375, -0.073055, 0.100043], [0.301512, 0.034479, 0.036427, 0.233252, -0.08599, 0.037997, 0.014905, -0.023983, 0.143117, 0.126545, 0.0631, 0.077363, -0.149011, 0.159973, -0.06372, 0.210894, 0.091386, -0.159824, -0.116165, 0.228661, -0.240032, 0.009387, 0.152627, 0.237326, 0.183353, 0.426622, 0.147526, -0.281121, 0.174102, 0.305789, -0.10243, -0.074025], [-0.217292, 0.181813, -0.010232, -0.093599, 0.045996, -0.104972, -0.100059, 0.065583, -0.070357, 0.091318, 0.16863, 0.177328, -0.13076, -0.298856, -0.06309, -0.035457, -0.058809, 0.167975, -0.046161, 0.207579, -0.136921, -0.070047, -0.178857, 0.147435, -0.449166, 0.084235, -0.066037, 0.110075, 0.000664, -0.210195, -0.046223, -0.45327], [0.382115, 0.155745, -0.023274, 0.320242, 0.165083, 0.146569, 0.133975, 0.229772, 0.085234, 0.004492, 0.133811, 0.085288, -0.274057, 0.17933, 0.142315, 0.220688, 0.113751, 0.295813, 0.068347, 0.174458, 0.178246, 0.188508, 0.135536, -0.190388, 0.183758, -0.052852, 0.340758, 0.012573, 0.044169, 0.353308, -0.036188, 0.434936], [-0.019561, -0.083602, 0.177291, 0.24166, 0.139917, -0.234831, -0.044341, 0.042251, -0.153322, 0.255744, -0.235103, 0.014219, 0.060284, -0.397934, 0.052702, -0.216857, 0.013455, 0.198938, 0.004839, 0.246778, 0.192625, 0.00609, 0.02399, 0.303036, -0.035972, 0.050213, -0.04598, -0.054732, -0.011452, 0.002213, 0.08196, 0.050744], [-0.00362, -0.253852, -0.059916, -0.082289, 0.023382, -0.058821, -0.014807, -0.08218, -0.089946, 0.093788, -0.041413, -0.098636, 0.139661, -0.092218, 0.219216, 0.093678, -0.060732, -0.124589, 0.026569, -0.168286, -0.267188, 0.008215, -0.150554, -0.127108, -0.299065, 0.054558, 0.17877, 0.048901, -0.06355, -0.193598, 0.143695, -0.070748], [-0.237451, 0.117855, -0.371288, -0.033898, -0.096654, 0.13955, -0.010582, -0.335439, -0.045857, 0.08157, 0.112805, 0.020018, -0.146493, -0.692753, -0.075386, -0.076911, -0.070319, 0.024444, -0.072723, -0.155236, -0.033458, -0.239978, 0.150211, -0.174823, -0.496912, -0.161311, -0.087097, -0.188131, -0.091574, 0.132797, 0.040338, -0.15103], [0.07326, 0.154266, 0.171483, 0.403573, -0.259222, -0.296025, -0.070599, -0.025978, 0.107788, 0.039558, 0.011652, 0.089389, 0.103744, -0.098419, -0.154231, -0.174237, 0.010396, -0.010874, -0.091248, -0.185616, -0.071969, 0.211842, -0.049061, 0.252169, -0.031719, 0.223057, -0.086699, -0.198327, 0.163251, 0.02748, 0.135324, 0.037648], [-0.477048, -0.064477, -0.128536, -0.16789, -0.365422, 0.010441, 0.079087, 0.002008, 0.097653, -0.117796, 0.072896, 0.098446, -0.024825, 0.006836, -0.184829, -0.218303, -0.143232, 0.092464, -0.030272, -0.110453, -0.238304, -0.030305, 0.018318, -0.113152, -0.151366, -0.231734, -0.300144, -0.342951, 0.169788, -0.081243, 0.094498, -0.165307], [-0.133515, 0.104946, -0.400961, -0.413923, -0.099035, -0.057118, -0.090833, -0.266893, 0.110151, 0.046511, 0.074717, -0.046697, -0.009331, -0.218987, -0.238236, -0.171486, -0.180274, 0.145268, -0.090159, -0.088152, 0.217707, -0.347473, 0.235736, 0.146964, 0.084122, -0.025959, 0.002693, 0.260865, -0.08416, 0.223643, 0.022661, -0.057426], [-0.081, 0.023537, -0.131922, 0.182674, -0.000336, 0.1079, 0.086492, -0.052743, 0.014158, -0.015997, 0.079278, 0.00411, 0.027779, -0.770012, 0.087756, 0.088319, -0.031203, 0.090635, -0.033504, -0.072284, 0.108512, -0.12743, 0.03913, 0.032948, 0.32745, 0.053674, 0.074865, -0.046263, 0.198157, 0.324747, 0.118284, 0.131335], [0.274887, 0.093624, -0.085924, -0.135606, -0.077641, -0.11385, -0.055395, 0.350215, 0.026145, -0.142434, 0.147021, -0.245644, 0.104049, 0.215961, -0.126082, 0.063455, -0.004447, 0.013578, -0.04664, -0.039471, -0.132728, -0.032288, -0.029343, -0.099033, 0.207962, 0.090677, -0.053745, 0.302575, 0.201023, 0.320756, 0.005638, -0.123213], [0.049052, -0.188071, 0.091885, 0.148241, -0.071092, -0.008677, -0.340622, 0.090143, 0.047164, 0.052033, -0.172985, -0.011018, -0.124225, 0.026343, 0.078319, -0.071412, 0.03616, 0.03364, 0.142905, -0.061326, 0.135162, -0.155333, -0.026781, 0.068735, -0.477421, 0.097999, -0.007528, -0.308049, -0.1093, -0.281525, 0.170657, -0.094842], [-0.030879, 0.152146, 0.230372, 0.058141, 0.269098, 0.167752, 0.199451, -0.208466, 0.229735, 0.008022, 0.047175, 0.030736, 0.036203, -0.030232, -0.112173, -0.268306, 0.09655, 0.011696, 0.123104, 0.112777, 0.036207, 0.050342, -0.044248, 0.032792, 0.039155, -0.075624, 0.051489, -0.311857, 0.133603, 0.220814, -0.108506, 0.224808], [0.285028, 0.073017, 0.07134, -0.268754, -0.494375, -0.55245, 0.119294, -0.015097, 0.016173, -0.149033, -0.035495, 0.091135, 0.140889, 0.107392, 0.165186, -0.09158, -0.139647, 0.065147, -0.102279, 0.039441, 0.116275, -0.225582, 0.246005, -0.520582, 0.302332, -0.376409, 0.100181, 0.174396, 0.118864, 0.040411, -0.071304, 0.219492], [0.11111, -0.188064, 0.057962, 0.111178, 0.005724, -0.140992, 0.034586, 0.083786, 0.326551, -0.162573, -0.132604, -0.179456, 0.031819, -0.147862, 0.216079, 0.138289, 0.184042, -0.029881, 0.134713, 0.069575, 0.01377, 0.129861, -0.136068, 0.187889, 0.319871, -0.048788, 0.139664, -0.039522, 0.191614, 0.123606, 0.194703, 0.080734], [-0.023764, -0.204397, -0.023067, 0.080587, 0.162983, -0.018299, -0.327651, 0.262822, -0.232678, 0.046982, -0.22067, 0.042012, 0.058173, -0.441552, 0.182396, 0.215857, -0.022785, -0.110717, 0.01511, -0.023719, -0.038369, 0.117942, -0.003094, 0.279568, -0.234777, 0.038713, -0.132083, 0.101441, -0.064166, -0.175778, -0.127785, 0.052854], [0.316774, -0.034655, -0.008769, -0.416659, -0.08651, 0.162806, 0.007474, 0.165084, 0.012242, -0.110953, 0.153481, 0.159755, -0.270174, 0.115089, 0.255765, -0.076285, -0.058278, 0.121193, 0.023823, 0.126565, 0.122121, -0.269524, 0.15631, -0.394153, 0.186303, -0.352292, 0.305305, -0.320951, 0.061706, 0.110877, 0.120419, 0.152674], [0.090494, 0.024099, 0.189585, 0.360079, -0.17616, -0.220078, 0.190923, 0.134274, 0.138149, 0.068487, -0.028113, 0.010734, 0.084332, -0.091387, 0.204775, 0.208072, -0.003857, 0.067822, 0.145194, 0.121668, 0.080969, 0.112515, 0.080321, 0.214862, 0.195069, 0.047575, 0.207251, -0.295514, 0.178893, 0.001017, 0.120606, 0.105811], [-0.128687, -0.060151, 0.169437, -0.069987, 0.128793, 0.125667, -0.049065, -0.056441, 0.145978, -0.013219, 0.022405, 0.0773, 0.113036, 0.317764, 0.073957, 0.159247, 0.093911, 0.021323, 0.060925, -0.062499, -0.276791, 0.250213, 0.038061, 0.106373, 0.204864, 0.091092, 0.002093, -0.050966, 0.117737, 0.180958, 0.011699, 0.058849], [-0.01636, -0.061732, -0.163415, -0.056123, 0.124763, -0.161415, -0.059605, -0.006643, 0.157588, 0.020373, 0.118244, -0.065595, 0.013307, -0.291578, 0.101365, -0.067201, 0.002569, -0.057739, 0.116089, 0.12959, 0.204508, 0.132686, 0.021431, 0.037077, 0.317289, 0.066749, 0.094357, 0.31867, -0.062692, -0.300774, -0.046613, 0.029647], [0.190379, -0.117171, 0.188267, 0.115489, -0.158629, -0.092304, 0.031302, -0.03909, 0.055796, 0.120267, 0.032318, 0.023451, 0.075179, 0.099715, 0.032919, 0.028801, 0.053604, -0.053119, -0.018778, -0.169813, -0.036396, -0.031026, -0.091316, -0.118484, -0.418936, -0.0217, 0.138563, -0.23226, 0.080738, -0.432016, 0.045948, 0.256833], [-0.127152, 0.112963, -0.190976, -0.447791, -0.175812, -0.0043, -0.102524, -0.427728, -0.014918, -0.120714, 0.094631, 0.065732, -0.035024, -0.227974, 0.042738, -0.093755, 0.186883, -0.07841, -0.22883, 0.021325, 0.13511, -0.165437, -0.20902, -0.179638, 0.240522, -0.025791, -0.033687, 0.089506, 0.216474, 0.006716, 0.187006, 0.252483], [0.141101, -0.085102, -0.101232, 0.211366, 0.051364, 0.024914, -0.00231, 0.083694, 0.045553, 0.058173, -0.09648, -0.160743, 0.037504, -0.45284, 0.144385, -0.047772, -0.008934, -0.025297, 0.051239, 0.010785, 0.095904, 0.050336, -0.111501, 0.172253, -0.295275, 0.031843, 0.018861, -0.855219, 0.027625, -0.075399, 0.053658, -0.13103], [0.000467, -0.102857, -0.013464, -0.13067, -0.009731, -0.040917, -0.183255, -0.019116, -0.356043, 0.176352, -0.131857, -0.186844, 0.036199, -0.464501, -0.077642, -0.01634, -0.016231, -0.11361, -0.087865, -0.484604, -0.12689, -0.109576, -0.211818, -0.135825, -0.574622, 0.150366, 0.057021, -0.466056, 0.108213, -0.519651, 0.165949, -0.047513], [-0.075451, 0.22331, 0.236687, -0.14879, 0.001936, -0.277167, 0.155872, 0.147136, 0.258275, -0.131258, 0.102229, 0.11293, -0.233017, 0.239769, -0.108837, -0.149196, 0.096862, 0.008775, 0.025918, 0.101494, -0.092013, 0.015154, 0.12823, -0.13908, 0.149411, -0.599617, -0.144382, -0.126377, 0.223192, 0.092065, 0.122043, 0.102367], [0.192566, 0.054626, 0.298164, 0.27668, -0.195602, -0.467536, 0.029426, 0.066674, 0.140833, 0.250197, -0.019788, -0.027338, -0.12181, 0.168308, 0.110665, 0.174982, -0.011226, -0.038834, 0.124949, -0.03669, 0.119095, 0.206554, -0.058246, 0.24324, 0.052324, 0.060759, 0.06561, 0.318296, -0.122967, -0.122371, -0.014904, 0.177236], [0.214158, 0.316544, 0.129683, 0.161994, -0.158203, 0.117269, 0.124481, 0.055526, 0.120283, 0.250248, 0.173232, 0.075658, 0.057397, -0.126322, -0.012807, 0.03255, -0.109633, 0.410965, 0.080346, 0.055015, 0.257081, -0.004384, 0.480199, 0.088581, 0.037499, 0.185585, 0.121623, -0.544107, -0.20464, 0.358543, -0.069726, 0.064282], [0.108546, 0.062383, -0.37292, -0.280378, 0.052028, 0.194759, 0.019009, -0.1681, 0.231451, -0.09202, -0.08322, -0.144874, -0.038673, -0.369538, 0.193061, 0.201218, -0.104422, 0.101769, 0.070208, 0.251007, 0.089609, -0.075527, 0.059035, -0.066592, 0.109371, -0.005385, 0.142264, -0.269886, 0.099427, -0.125246, -0.332074, 0.148917], [0.069718, 0.085395, -0.105769, -0.095891, 0.026054, -0.068304, -0.195877, 0.189725, -0.031081, -0.337, -0.188675, 0.177144, -0.036686, -0.220229, 0.020608, 0.0504, -0.011683, -0.094294, -0.06102, 0.104968, 0.077854, 0.036423, -0.309572, -0.506307, -0.065511, -0.200647, -0.133755, 0.065575, 0.076669, -0.288292, -0.134279, 0.104539], [-0.23124, 0.02287, 0.20785, 0.202073, 0.270832, -0.570962, 0.045326, 0.062733, 0.083102, 0.213044, -0.09366, -0.303095, 0.071572, -0.049974, -0.227911, -0.118292, -0.177718, -0.28362, 0.177061, -0.324329, -0.040185, -0.059718, -0.332172, -0.103695, -0.034122, -0.535084, -0.18398, 0.005199, 0.062755, -0.17073, -0.180646, 0.118461], [-0.05795, -0.080286, -0.184938, -0.099227, -0.043743, -0.018616, 0.157425, -0.088804, 0.24694, 0.23673, 0.11309, 0.224496, 0.150983, 0.111741, -0.062328, 0.045254, 0.043263, 0.01387, 0.136561, 0.151444, 0.077819, -0.16601, 0.127844, -0.144429, 0.156079, 0.197433, 0.219113, 0.006266, -0.044095, 0.205688, 0.186483, 0.060588], [0.11052, 0.095215, 0.11432, 0.009136, 0.082435, -0.092958, -0.336993, 0.07408, 0.129845, 0.001994, -0.144795, -0.257725, 0.079262, 0.074969, 0.03232, 0.104506, -0.050376, 0.09991, 0.118818, -0.100782, -0.215946, 0.192252, -0.072302, 0.014792, -0.025726, 0.134078, 0.073619, 0.080438, -0.128074, -0.117654, -0.050115, -0.091318], [0.065407, 0.059507, 0.009903, -0.375034, 0.12308, 0.041354, 0.003047, 0.036578, 0.059783, -0.115423, -0.15741, 0.099353, -0.119486, 0.066409, 0.099034, 0.120166, 0.023313, -0.02193, 0.09351, 0.112044, -0.055001, 0.069066, 0.075698, -0.581596, -0.090255, -0.115149, -0.031769, -0.18435, 0.161598, -0.217022, 0.145748, 0.115504], [0.233307, 0.097781, 0.186376, 0.094411, -0.091518, 0.066688, -0.070794, 0.135945, 0.099357, 0.236353, 0.010763, -0.110978, 0.037273, 0.048462, 0.053325, -0.030292, -0.072368, 0.131418, -0.074609, -0.016656, -0.027833, 0.195187, 0.34506, 0.08631, 0.155298, 0.057107, 0.232585, -0.360631, -0.147303, 0.233919, 0.021133, -0.043521], [-0.272651, 0.077809, -0.025223, -0.192168, 0.066857, 0.135725, 0.175088, -0.392618, -0.089321, -0.066415, -0.076781, 0.182898, -0.093468, -0.17139, 0.100126, -0.005293, 0.075287, -0.076762, 0.02082, -0.034558, -0.029655, 0.00777, -0.265552, -0.161069, 0.200502, -0.062591, 0.05043, 0.122965, 0.128565, -0.387413, -0.002882, -0.008845], [-0.063671, 0.125949, 0.090796, -0.346728, 0.010824, -0.162574, 0.162673, -0.081545, 0.09033, -0.197816, 0.0999, 0.0844, -0.158566, 0.044457, -0.064533, -0.228402, 0.089513, 0.00788, -0.006411, 0.100844, 0.105028, -0.055008, 0.038362, -0.317371, -0.09215, -0.28095, -0.143769, -0.051454, 0.038276, 0.133764, 0.08738, -0.009451], [0.01113, 0.077618, 0.186476, 0.110237, -0.065651, -0.139688, -0.195111, 0.070989, -0.402998, 0.173409, 0.1251, -0.186475, -0.003203, 0.145817, -0.008192, 0.099795, 0.054248, -0.127159, 0.033105, -0.345841, -0.222498, 0.142215, -0.199915, 0.148666, -0.483446, -0.031135, 0.087647, 0.062806, 0.051742, -0.34536, 0.003227, -0.128646]], [-0.307673, 0.079822, -0.403505, -0.46715, 0.062348, -0.001987, 0.099523, -0.267802, 0.106935, -0.088413, -0.063957, 0.106035, 0.145547, -0.426941, 0.006823, 0.107249, 0.039019, -0.338485, 0.095478, 0.060089, -0.113122, -0.147229, -0.327444, -0.319242, -0.149515, 0.041651, 0.075571, 0.005205, 0.255434, -0.261832, 0.106303, -0.012815]),
    ([[0.182265], [-0.071948], [0.236879], [0.363876], [-0.11609], [-0.185273], [-0.101342], [0.192824], [-0.132785], [0.126514], [-0.03053], [-0.059969], [0.064021], [0.389107], [0.068736], [0.078416], [-0.033507], [-0.071983], [0.056955], [-0.061452], [0.087684], [0.160752], [-0.244738], [0.262579], [-0.241865], [0.1434], [0.168659], [0.195929], [-0.113513], [-0.317958], [-0.091151], [0.162153]], [0.081849]),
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

"""exp_r4_ens test
mm_r4_mixv (home, R4 candidate): mm_r4_mix (R3 GRU + non-GRU tables fitted on round3 + round4 0-75 %) with the volatility-scaled taker signal and thresholds (pred_scale 1.15, gate_thr 24, slw_thr 3; R4 has 1.4-1.9x round3 volatility): slice A holdout 222,726 / 222,767 (gru3 189,536 / 203,350); walk-forward twin on slice B 241,953 / 249,133 (gru3 240,675 / 241,518).

mm_r4_mix (home, R4 candidate): mm_r3_gru3 (R3 GRU kept) with ridge rfit 19, slow ridges, taker MLP and 500 ms quote MLP refitted on round3 (all) + round4 0-75 % (+ mirrors; research/retrain_multi.py): slice A holdout 198,187 / 210,039 (gru3 189,536 / 203,350); its walk-forward twin exp_r4_mix_wf: slice B 240,040 / 249,204 (gru3 240,675 / 241,518).

exp_r4_mix: mm_r3_gru3 with ridge/slow/MLP/MLPQ refit on round3+round3_mirror (all) + round4+round4_mirror (first 75 %).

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
    # rfit 19 (multi: round3+round3_mirror+round4+round4_mirror, research/retrain_multi.py); params rfit=19
    (0.0169861, (0.3814539, -1.9124198, 4.0507163, -1.9727742, 1.1506434, -0.3190874, 0.010884, 0.1038778, 0.0046135, -0.0092874, -0.1531461, 0.2081766, 0.0400311, -0.0405483, -0.0537366, 0.0001202, 0.1560331, -0.4305973, 0.0004778, 0.0004052, -3.69e-05, -0.0005951)),
)
# exp_r3_mlp: 22-32-16-1 ReLU MLP on the same 22 features, target = 200 ms (robust mid at t+5ms+200ms - mid now), fitted on the
# first 75 % of round3 + mirror (research/diag/mlp_r3.py); holdout corr 0.49 vs 0.463 for the ridge. Inputs clipped at +-8 sd.
MLP_MEAN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.2432, 0.0, -0.0, 5.881423, 5.881551, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000355, 4.023237]
MLP_SCALE = [1.059764, 0.922894, 0.876378, 0.774188, 0.683643, 2.404117, 14.718479, 0.720885, 12.674707, 0.703674, 0.651477, 0.542767, 1.661212, 1.661459, 0.999997, 4.402524, 1.042989, 0.351861, 129.844147, 328.828094, 995.444214, 1.340413]
MLP_LAYERS = [
    ([[0.167737, 0.187968, -0.137388, 0.134786, -0.045501, 0.124601, -0.402818, 0.191184, 0.08205, -0.895144, 0.019977, -0.159408, 0.012598, -0.246979, 0.128134, 0.17084, -0.126864, -0.298794, 0.09293, 0.179686, -0.266784, 0.0867, 0.128622, 0.028522, 0.077595, -0.296583, 0.171259, -0.086596, 0.422049, -0.005077, 0.022484, 0.078917], [0.223727, 0.125992, -0.200133, -0.053732, -0.021447, 0.144178, 0.002697, -0.274733, -0.047937, -0.056509, 0.103894, 0.088339, 0.00714, -0.02412, -0.014676, -0.135893, 0.109601, -0.212796, 0.016091, 0.310103, -0.320552, -0.042949, 0.232096, 0.012034, 0.027313, -0.060835, -0.001957, 0.080005, 0.275295, -0.021941, 0.055134, 0.096902], [-0.286894, -0.158192, -0.044781, 0.027184, 0.233046, -0.238448, 0.170214, -0.066778, 0.077083, 0.235269, -0.078913, 0.25867, 0.158444, -0.140389, -0.076824, 0.267265, 0.130717, 0.300969, 0.001788, 0.14779, -0.28313, 0.067359, 0.301308, -0.225554, 0.223485, 0.354737, 0.031875, -0.059307, 0.351919, -0.268079, 0.277877, 0.225271], [-0.205486, 0.355362, 0.257852, 0.220462, 0.337585, 0.05289, -0.009061, -0.062303, -0.138065, 0.417642, 0.037646, -0.160119, -0.052266, 0.112601, -0.253011, 0.067211, -0.116219, 0.408682, 0.064772, -0.209434, 0.16194, 0.168483, -0.006436, 0.210506, 0.097104, 0.082558, 0.249359, 0.179293, -0.263654, -0.237996, -0.44527, -0.004382], [-0.588895, -0.094681, -0.185865, -0.057078, -0.0832, 0.087271, -0.139836, 0.06551, 0.013875, -0.233207, 0.124288, 0.009331, 0.419, -0.052362, 0.115878, 0.005438, -0.155965, 0.713827, 0.129833, 0.182989, 0.037378, -0.119728, 0.095126, 0.034896, -0.278876, -0.029736, 0.097816, 0.241113, -0.501853, 0.315688, 0.072694, -0.182511], [0.14954, -0.388543, -0.008837, -0.23438, 0.413165, -0.140481, 0.322025, -0.014161, -0.008468, 0.284929, -0.061019, -0.135125, 0.241875, 0.151066, 0.009351, -0.160342, 0.239139, 0.173936, -0.021583, 0.09033, 0.19451, -0.056423, -0.184497, -0.046197, -0.124555, 0.275172, -0.372085, 0.191886, -0.038661, -0.101997, 0.296123, -0.317826], [-0.143828, -0.4378, 0.133894, 0.675126, 0.597495, 0.168509, -0.580594, 0.180364, 0.177329, -0.305333, -0.536568, 0.858188, -0.346884, 0.049936, -0.30348, 0.069209, -0.141229, 0.284537, -0.201625, 0.01443, -0.225471, 0.505668, -0.103025, 0.632152, -0.039504, 0.492465, 0.240614, 0.273858, 0.364527, 0.163308, -0.144025, 0.337032], [0.049601, -0.045581, 0.034438, -0.088092, -0.076497, -0.16104, 0.170714, -0.048016, 0.169244, 0.021446, -0.163429, 0.210974, -0.131506, -0.102431, 0.050432, 0.092231, 0.224199, 0.018182, -0.08137, 0.085771, 0.100208, 0.385577, 0.111765, -0.048118, -0.009352, -0.00251, 0.213842, -0.08766, 0.024004, 0.408504, 0.238074, -0.153006], [-0.088436, -0.109392, -0.418074, -0.327742, -0.324618, -0.734408, -0.216597, -0.63453, -0.513865, -0.386962, 0.061837, -0.046901, -0.106374, -0.467263, -0.270429, 0.079684, -0.611138, -0.132174, 0.133154, 0.152344, -0.599398, -0.056381, 0.368596, 0.085478, -0.183194, -0.213947, -0.502669, -0.057804, 0.502943, -0.263842, 0.090223, 0.281855], [0.290202, 0.079045, 0.116823, -0.129744, -0.182139, 0.005205, 0.176174, -0.781784, 0.213461, -0.152264, 0.008316, 0.125531, -0.006854, -0.349191, 0.234614, 0.131106, -0.410424, 0.195165, -0.074582, -0.822895, -0.216891, 0.234729, -0.136134, -0.004295, 0.140571, -0.080694, -0.012735, 0.135504, -0.123424, 0.248097, 0.18866, -0.568377], [0.009675, 0.055763, -0.154284, 0.142879, 0.031863, -0.032371, 0.146688, 0.025003, 0.186769, -0.109686, 0.00957, -0.15052, -0.050894, -0.025394, -0.020109, -0.132641, -0.152346, -0.050047, -0.078104, -0.028983, -0.058118, -0.045159, 0.058031, -0.061965, -0.178661, 0.020965, -0.000277, 0.008046, 0.024799, 0.106992, -0.179467, -0.065945], [-0.012211, -0.024465, -0.375052, -0.55697, -0.451197, -0.277888, -0.118554, -0.151675, -0.75211, 0.084656, 0.189457, -0.042457, 0.28504, -0.35131, 0.103716, 0.253698, -0.001659, 0.020496, 0.871329, 0.246459, -0.058868, 0.119596, 0.230259, 0.069616, 0.438707, -0.147872, -0.34721, -0.142067, 0.161009, -0.419308, 0.090886, 0.417671], [-0.090496, -0.183459, 0.041298, -0.067951, -0.081229, 0.06989, -0.123544, -0.27019, -0.052236, 0.086084, 0.367271, -0.086811, -0.210137, 0.162085, 0.015762, 0.489837, 0.210928, -0.033389, 0.135099, -0.157999, 0.106368, -0.112738, -0.101558, 0.246944, -0.200326, -0.076242, 0.057999, -0.138295, -0.10916, 0.064592, -0.297804, 0.016123], [-0.052887, -0.05072, -0.30413, -0.172321, 0.17841, 0.041997, -0.196681, -0.038522, 0.249196, -0.125436, 0.318026, -0.343398, -0.446813, -0.108333, 0.10543, 0.257452, 0.120008, 0.023009, 0.05966, -0.032263, 0.261663, -0.505288, -0.139167, -0.027428, -0.057096, -0.002374, -0.100388, -0.128112, 0.04754, -0.191978, -0.012841, -0.318078], [0.067444, -0.099249, -0.66192, -0.560911, -0.35049, -0.424088, 0.70201, -0.414331, 0.275078, -0.14894, 0.136532, -0.306775, 0.134327, -0.691978, -0.657714, -0.162446, -0.006833, -0.134834, -0.37608, 0.338216, -0.114399, -0.05505, 0.130381, 0.164685, -0.071152, -0.218986, -0.325576, -0.299694, 0.153614, 0.396434, -0.1804, 0.335843], [-0.002731, 0.123591, 0.105368, 0.287228, 0.045613, 0.133539, -0.216216, 0.051392, -0.063407, 0.17179, -0.224123, 0.144818, 0.136653, -0.007915, 0.221795, 0.160093, 0.080865, -0.053171, 0.281739, 0.181242, 0.101319, -0.02234, -0.150872, -0.104537, 0.140201, 0.29673, -0.024131, 0.258796, -0.175275, -0.396897, 0.206523, -0.308989], [-0.012253, 0.161414, 0.60046, 0.287586, -0.685566, -0.728524, -0.10674, 0.877053, -0.38239, 0.070558, 0.059856, 0.279842, -0.034744, 0.184467, 0.764707, 0.082535, -0.201695, -0.089445, 0.607131, -0.280961, -0.043402, -0.251791, -0.335526, -0.251452, 0.470467, -0.233193, 0.829516, -0.159901, -0.086339, -0.156788, 0.39536, 0.478699], [0.241762, 0.120645, 0.372967, -0.70362, 0.166897, -0.228166, -0.331561, -0.318888, 0.141117, 0.074461, 0.261362, -0.203933, -0.283429, -0.177152, -0.069184, 0.401367, -0.565647, -0.20813, 0.010511, -0.194778, 0.146011, 0.180047, 0.595036, -0.152062, 0.374834, -0.02455, -0.07564, 0.119928, 0.583717, -0.127012, -0.234129, -0.518469], [-0.051511, -0.023471, 0.125186, 0.122722, 0.046992, 0.075995, -0.196196, 0.032661, 0.103953, -0.04841, 0.083926, 0.067757, -0.02135, 0.235931, 0.044153, -0.314894, -0.042521, 0.054416, -0.054051, -0.108749, 0.078198, -0.127643, 0.03834, -0.050536, 0.13035, 0.057141, -0.064681, 0.295549, 0.020935, 0.03474, 0.090572, 0.042831], [-0.282291, -1.280338, -0.01163, 0.078474, -0.033576, -0.123178, -0.102453, -0.317946, -0.409666, 0.007488, -0.136496, -0.024172, -0.11998, -0.175467, 0.17267, 0.39104, 0.133294, 0.00287, -0.302082, 0.192873, -0.273834, -0.169636, 0.375012, -0.103551, 0.031855, 0.492742, -0.66037, 0.119837, -0.053744, 0.398227, 0.058159, 0.188947], [0.151893, -0.051194, 0.087648, -0.060848, 0.0038, -0.105491, 0.200101, 0.028842, -0.076815, -0.011946, -0.167222, 0.044388, -0.152289, -0.131595, -0.017088, -0.341746, 0.16258, -0.183387, 0.0044, 0.075448, -0.216063, -0.093083, 0.066127, 0.012657, -0.5358, 0.040718, -0.132966, -0.283521, -0.046183, -0.229461, 0.189822, -0.079454], [0.039713, -0.134561, 0.063451, -0.247611, 0.057374, -0.020836, 0.057474, 0.000993, 0.003274, 0.027542, 0.112282, 0.852423, 0.011043, 0.260849, -0.555098, 0.163296, -0.498937, -0.110884, 0.182288, -0.176176, -0.09715, -0.0497, -0.346507, -0.825403, -0.000506, -0.103086, 0.012117, 0.108964, 0.074235, -0.19602, -0.012748, 0.49503]], [-0.319614, -0.158095, -0.03122, 0.188811, 0.040244, -0.009514, 0.198845, -0.306181, -0.646037, -0.125284, 0.6019, -0.206988, 0.02426, -0.173494, 0.110818, -0.054744, 0.3418, -0.219746, -0.696359, -0.395212, -0.180229, -0.525071, -0.141888, 0.072551, -0.230566, -0.728083, -0.026204, 0.777414, -0.081704, -0.022131, 0.042696, 0.057651]),
    ([[0.106602, -0.286832, 0.100834, -0.411439, 0.518966, 0.013067, -0.037714, -0.430896, 0.051929, 0.069895, -0.155523, 0.152984, -0.093256, -0.061116, -0.2918, -0.142227], [-0.119435, -0.090059, -1.259927, -0.568687, -0.259586, -0.964679, -0.018294, -0.212066, 0.135732, -0.015001, -0.134676, -0.020712, -0.166096, 0.199159, 0.009033, 0.061565], [0.185787, 0.096409, 0.080779, -0.000287, -0.45946, 0.364404, 0.405319, 0.045683, 0.274875, 0.012352, 0.178597, 0.18109, -0.169464, 0.247676, -0.090051, -0.148379], [-0.446847, -0.263101, 0.142408, 0.210128, -0.204448, 0.208913, 0.019631, 0.08472, 0.139165, 0.188216, 0.103477, 0.314771, -0.053994, -0.129772, 0.512334, 0.197692], [-0.240875, 0.311409, -0.369803, 0.035565, -0.118732, -0.241278, -0.155941, -0.265428, -0.225564, -0.004799, 0.042571, -0.392449, -0.171976, -0.191392, 0.06208, 0.368451], [0.082979, -0.172901, 0.341608, 0.101058, 0.17377, 0.33505, -0.040051, 0.224005, -0.006976, 0.164601, 0.231607, 0.208257, -0.034152, -0.010938, -0.367431, -0.513344], [0.084386, 0.11728, 0.101788, 0.084339, 0.118992, 0.034862, 0.530901, 0.209418, 0.079989, 0.223759, 0.110805, 0.280122, -0.120886, -0.460781, 0.180694, -0.597076], [-0.122174, -0.34584, -1.027533, -0.162344, 0.131991, 0.253831, 0.183372, -0.152877, 0.137549, 0.32572, 0.300194, -0.055636, -0.129052, 0.183803, 0.124502, 0.249929], [-0.047979, 0.278663, -0.268435, 0.033193, -0.5568, -0.450568, 0.079616, -0.158518, -0.355971, 0.087955, 0.120216, 0.4397, 0.002411, 0.013284, -0.272862, -0.309192], [-0.263991, -0.20083, 0.504441, 0.541107, -0.091448, 0.426495, -0.016144, 0.105167, 0.253861, 0.237973, -0.52854, 0.02921, -0.132174, 0.581109, -0.460537, -0.109538], [0.050366, 0.314193, -0.248904, -0.073001, -0.027912, -0.192936, 0.127598, 0.045687, -0.266473, 0.02128, -0.003061, 0.065037, -0.130101, -0.363347, -0.158573, -0.249831], [0.106088, -0.064971, -0.406235, -0.163241, 0.021555, -0.13851, -0.043786, 0.081094, -0.288831, -0.048672, -0.080694, 0.095374, 0.097963, -0.958411, -0.07869, 0.303275], [-0.193246, -0.047756, 0.020739, 0.099117, 0.222117, 0.012559, 0.239598, 0.188321, -0.091215, -0.248625, -0.186739, -0.69512, 0.032105, -0.194903, 0.310529, -0.163781], [0.413002, 0.025582, -0.171429, -0.123999, -0.074598, -0.313635, -0.096016, -0.058856, -0.012609, 0.293049, 0.095623, 0.06898, 0.146406, -0.537725, 0.105854, -1.242292], [-0.217511, 0.232331, 0.054952, 0.222225, 0.051362, -0.009079, -0.138373, 0.176921, -0.222924, -0.457316, 0.302266, 0.228906, -0.101501, 0.397442, -0.107827, 0.534408], [0.120544, -0.202424, -0.095044, 0.214286, -0.012249, 0.01396, -0.013232, 0.030865, -0.210774, -0.155356, 0.52361, -0.047573, -0.138381, 0.067415, 0.311215, 0.320212], [0.347272, 0.227949, -0.117549, -0.085301, -0.060507, 0.187239, 0.21247, 0.043253, -0.515059, -0.360215, 0.115984, -0.151864, -0.015887, -0.090166, -0.144903, -0.430222], [0.132442, -0.925802, 0.371942, 0.157157, 0.030731, 0.072252, -0.356912, 0.349055, 0.300339, 0.343646, -0.548985, -0.572697, 0.000869, 0.211764, -0.121343, 0.009316], [0.224772, 0.184278, -0.104883, -0.102594, -0.091712, 0.421735, -0.607486, -0.15487, -0.532567, 0.034393, 0.190384, -0.845032, 0.121418, 0.115897, -0.380617, 0.015782], [0.186083, -0.540784, 0.08067, 0.181834, 0.159576, 0.097511, -0.155034, 0.151672, 0.005542, -0.469394, -0.373453, -0.429388, -0.171071, 0.429485, -0.345736, -0.446399], [-0.064563, -0.037591, 0.096003, -0.070986, -0.010088, -0.781513, 0.04956, -0.314835, -0.05422, 0.032341, -0.183041, 0.036449, -0.022245, -0.395753, 0.149732, -0.869338], [0.053822, 0.188773, -0.15618, -0.009805, -0.053572, -0.279277, -0.218749, -0.024686, -0.169501, 0.135578, 0.083385, 0.202335, 0.020143, -0.401388, -0.507919, 0.285397], [0.027474, -0.06916, 0.197428, 0.208148, 0.26487, 0.150313, 0.034954, 0.182916, 0.03257, 0.244455, 0.135057, 0.24823, -0.094567, -0.217599, 0.059605, 0.005982], [-0.035487, 0.069867, -0.16562, -0.218982, -0.159905, -0.254453, 0.236883, 0.02452, 0.329523, 0.369426, -0.043937, -0.116793, -0.08728, -0.162384, 0.091846, -0.033453], [-0.252758, 0.262241, 0.167348, -0.161605, -0.027447, 0.116994, -0.080836, 0.044309, 0.201639, 0.079097, 0.291829, 0.049651, 0.018616, 0.151874, 0.122183, -0.466072], [0.168751, 0.245102, -0.091662, -0.356182, -0.312924, -0.053741, -0.771395, -0.276586, -0.147301, 0.569786, 0.409548, 0.512965, -0.164575, -0.173053, -0.400227, 0.062886], [-0.050703, 0.428238, -0.165027, -0.299126, -0.341997, -1.014854, -0.047002, -0.185258, -0.171224, -0.107592, -0.081459, -0.283446, 0.009471, -0.339218, -0.042036, 0.094896], [0.09001, -0.050602, -0.115939, -0.182723, 0.183156, 0.056999, 0.135814, 0.054567, 0.051336, -0.468332, -0.214647, -0.583703, -0.13293, -0.08298, -0.13682, 0.02136], [0.2874, -0.263244, 0.323982, 0.185909, 0.20717, 0.253573, -0.00632, 0.057213, 0.443971, 0.286647, -0.049734, 0.290883, 0.029736, 0.070768, -0.08591, 0.037799], [-0.314658, -0.487491, -0.043216, 0.144961, 0.225052, 0.013762, -0.322395, 0.361777, 0.149739, 0.380119, 0.033895, -0.298843, -0.202414, 0.017905, -0.211345, -0.148079], [-0.213032, 0.168955, 0.135823, 0.129177, 0.038303, -0.213462, 0.182501, 0.00431, -0.562407, -0.10154, 0.073568, -0.360132, 0.049961, 0.188143, 0.116007, -0.18722], [0.45572, -0.03268, -0.138385, -0.103306, 0.042991, -0.072638, 0.399731, 0.375594, -0.225707, -0.495638, 0.201068, -0.118547, -0.172599, -0.222437, -0.162601, 0.166984]], [0.134368, 0.257774, 0.014342, 0.186677, -0.065266, -0.316538, 0.364659, 0.309315, 0.278653, -0.426298, 0.177742, -0.03967, -0.223774, -0.058486, 0.509364, -0.241451]),
    ([[0.248405], [0.43418], [0.538626], [0.330013], [0.325395], [0.673142], [-0.36096], [0.378976], [-0.577311], [-0.735859], [-0.312503], [-0.50694], [0.266693], [0.741452], [0.511984], [1.192671]], [-0.34408]),
]
# exp_r3_slow: slow-direction ridges (research/diag/slow_r3.py): targets rm(t+1s)/rm(t+5s) - rm(t); (mean, scale, w on clipped z, intercept)
SLW_NAMES = ['d1', 'd5', 'd15', 'd30', 'd60', 'fs20', 'fs50', 'fs70', 'fs150', 'fs300', 'fl1', 'fl3', 'fl10', 'spread', 'hole', 'd5_abs', 'd30_abs']
SLW_STD1 = ([0.0, 0.0, 0.0, 0.0, 0.0, 3.235551291250151e-19, -4.853326936875226e-19, -2.426663468437613e-19, -8.088878228125378e-20, 4.853326936875226e-19, 0.0, 0.0, 0.0, 1.2426752312925702, 0.0, 7.937122146241367, 20.493922322125467], [5.615629838862812, 15.496747018120706, 26.746166564746794, 34.38704311432976, 45.02951410728161, 1.0619958314291302, 0.9254505191878091, 0.878579481743969, 0.7763521174650135, 0.6856217269834721, 997.7126395327831, 1843.6519936918294, 3471.520342042865, 0.5904620416703459, 0.35469850161893585, 13.309818187259422, 27.61282097144313], [0.30001558606461376, 0.36697157409702663, -0.11477796762850129, -0.10685908463199831, -0.05279911810478326, 0.7629809894672391, -3.558942541001653, 6.348834100309926, -3.741642497920976, 2.4767125849278577, -0.21428611432845168, -0.0423323650967772, -0.19513322043255904, -0.004700709949453424, 0.4634823130081002, 0.0007223818556955333, 0.0003723681100327979], 0.0)
SLW_STD5 = ([0.0, 0.0, 0.0, 0.0, 0.0, 3.2380072050901566e-19, -4.857010807635235e-19, -2.4285054038176173e-19, -8.095018012725392e-20, 4.857010807635235e-19, 0.0, 0.0, 0.0, 1.242832373852272, 0.0, 7.940945453768678, 20.50454284910692], [5.617590421166445, 15.50237754368255, 26.75590670122211, 34.3993347429808, 45.0431531895883, 1.062235608435713, 0.9256629506811449, 0.8787796907040197, 0.7765231987188638, 0.685773488800987, 997.6489392772352, 1843.935419321767, 3471.5521787165553, 0.5906352374569319, 0.35483309131351326, 13.314093840978767, 27.620245352079028], [2.0565010218512936, 0.9506262372416432, -0.8315183984978434, -0.7473486128688933, -0.4314968636167152, 0.9466726688595271, -2.460659837994783, 5.17103440609462, -2.093185053845402, 2.283257210618055, -1.13368724269057, -0.07001180030011026, -1.2088337107942146, -0.003092841857178375, -0.12455466613503349, 0.00047515215503538406, 0.00024475095809617213], 0.0)
# exp_r3_mlpq: quote-signal MLPs, 22-32-16-1 ReLU, targets 500 / 1000 ms (research/diag/mlpq_r3.py), same features and clip.
MLPQ = {}
MLPQ[500] = ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.243216, 0.0, -0.0, 5.881366, 5.881495, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000321, 4.023269], [1.059803, 0.922929, 0.87641, 0.774215, 0.683666, 2.404207, 14.719129, 0.720911, 12.675267, 0.703701, 0.651475, 0.542766, 1.661134, 1.661457, 0.999997, 4.402571, 1.043015, 0.351876, 129.849274, 328.842102, 995.482361, 1.340429], [([[-0.11541, 0.042624, -0.046881, -0.072875, -0.079329, -0.031198, -0.044351, 0.147388, 0.267682, -0.578288, -0.120422, 0.080703, 0.18212, -0.154018, 0.15077, -0.208501, -0.032094, -0.351757, 0.121585, 0.087075, 0.002907, 0.238302, 0.046203, -0.060105, 0.046668, -0.0858, 0.244803, 0.067367, 0.929257, 0.052138, 0.078895, 0.055364], [0.228532, 0.248096, -0.161029, -0.007166, -0.629777, 0.229989, 0.110369, -0.220215, -0.067411, 0.000395, 0.227248, -0.002087, -0.216033, 0.027483, 0.074711, -0.110676, 0.075241, -0.062173, 0.053095, 0.332582, -0.126807, -0.198581, 0.193284, -0.023037, -0.086421, -0.071854, -0.048861, 0.044568, -0.016288, 0.188364, -0.022214, -0.059585], [-0.13132, -0.017988, 0.062113, 0.001434, -0.234778, 0.036762, 0.336419, -0.038283, 0.179105, 0.122147, 0.031076, 0.08531, -0.220218, -0.112449, -0.114179, 0.364686, 0.033549, 0.41875, -0.054878, 0.184397, -0.132105, 0.008278, 0.252719, -0.134225, 0.129999, 0.331236, -0.005454, -0.210657, -0.061964, -0.014227, 0.210317, -0.01811], [0.009758, 0.365169, 0.342561, 0.400722, 0.315736, 0.172009, -0.015335, -0.103162, -0.024283, 0.195387, -0.101302, -0.107082, 0.00704, 0.133217, -0.274732, -0.208374, -0.077029, 0.261638, -0.017724, -0.288828, 0.192489, 0.357229, -0.165742, 0.371189, 0.389993, 0.156115, 0.2388, -0.084024, -0.282235, -0.385664, -0.432885, -0.044316], [-0.684216, -0.012542, -0.400801, -0.694909, 0.51735, -0.122428, 0.06859, -0.318549, -0.061553, -0.097093, 0.12091, -0.00996, 0.623277, -0.254818, 0.375717, 0.066279, 0.215558, 0.639178, 0.11162, 0.095233, -0.541058, -0.123832, -0.018401, -0.055039, -0.123815, -0.048973, 0.095898, 0.388891, 0.213566, 0.649968, 0.351456, 0.254802], [0.15674, 0.091349, -0.197634, -0.088785, 0.044219, -0.338233, 0.030482, -0.242724, -0.358424, 0.29279, 0.126492, -0.19526, 0.065471, -0.063003, 0.06849, -0.083191, 0.27995, 0.302467, 0.211532, 0.134877, 0.091203, -0.158658, -0.08921, -0.104219, -0.227699, 0.119279, -0.190366, 0.17641, -0.356902, -0.192294, 0.306565, -0.226498], [-0.016493, -0.215309, 0.517588, -0.450819, -0.193282, 0.504532, -0.225606, -0.214953, -0.212115, -0.814936, -0.23538, 0.539247, -0.121537, -0.070209, -0.482243, -0.070521, -0.992824, 0.30128, -0.299743, 0.141994, -0.55982, 0.139869, -0.100286, 0.330651, 0.112102, 0.22918, -0.636813, 0.117103, -0.006462, 0.071417, -0.119163, -0.076516], [0.034911, -0.03125, 0.015338, 0.006454, -0.070426, 0.014589, 0.012318, 0.14366, -0.048995, 0.133109, -0.272628, 0.089196, -0.151429, -0.200495, -0.027233, -0.04351, 0.090847, -0.050091, 0.108365, -0.047888, -0.083299, 0.207051, 0.10833, -0.034691, -0.218409, 0.03222, -0.074859, -0.250806, -0.176055, -0.005509, -0.083008, 0.002303], [0.240183, -0.643501, -0.056929, 0.29418, 0.096668, -0.32486, 0.479809, -0.526416, -0.326839, -0.367984, 0.41659, -0.33369, -0.046289, -0.239198, -0.342949, 0.227261, -0.627322, 0.259769, -0.033086, 0.374068, -0.056987, 0.082826, 0.063759, -0.005443, -0.075893, -0.043857, -0.337783, -0.0184, 0.034749, -0.395939, -0.032635, 0.56911], [0.13514, 0.266398, 0.170947, 0.274175, -0.41493, -0.215812, 0.127356, -0.781198, 0.256524, -0.056629, -0.082874, 0.257235, 0.277324, -0.187757, 0.136272, 0.477055, -0.489645, -0.107915, -0.032123, -0.82357, -0.066932, 0.300174, -0.061988, -0.135248, -0.335392, -0.075575, 0.124303, 0.312288, -0.201509, 0.418487, 0.095982, -0.635265], [-0.093989, 0.039931, -0.002336, -0.037394, -0.14268, 0.229657, -0.159553, -0.238543, 0.086296, 0.043208, -0.274391, -0.122568, -0.100016, 0.107903, -0.082971, -0.12625, -0.136533, -0.003672, 0.305174, 0.020348, 0.26871, -0.027198, -0.003234, -0.070626, -0.049617, -0.10321, 0.085028, -0.170668, 0.008892, -0.109894, -0.282493, -0.176221], [0.078482, -0.015957, -0.231851, -0.077104, -0.005429, -0.203571, 0.701384, -0.100273, -0.253765, 0.096687, 0.532374, 0.103794, -0.168888, -0.362169, 0.269581, 0.0002, 0.063701, 0.116334, 0.258803, 0.153039, -0.167443, -0.05132, 0.277134, 0.089854, 0.167269, -0.610884, -0.247992, 0.013795, 0.030759, 0.024839, -0.185373, 0.395114], [-0.06422, -0.350497, -0.050344, -0.113418, 0.140301, -0.061023, 0.001333, -0.089136, -0.090621, -0.048377, 0.166066, -0.13079, 0.03658, 0.068093, 0.072699, 0.075159, 0.228096, -0.084453, 0.017159, -0.103483, 0.10429, 0.233942, -0.381758, 0.12999, -0.174962, -0.181692, -0.092741, -0.170303, -0.058386, -0.129045, -0.158159, 0.00317], [-0.049318, -0.170201, -0.122579, -0.158467, -0.079583, 0.032631, 0.200291, -0.091348, 0.103456, 0.102195, 0.153931, -0.082068, -0.161796, 0.296211, 0.082704, -0.229822, 0.269889, 0.068697, 0.157431, -0.215272, -0.124603, -0.032351, -0.162756, 0.102813, -0.149643, -0.038351, 0.001581, -0.031004, 0.038747, -0.194037, -0.003131, -0.307152], [0.171069, -0.090175, -0.144398, -0.362172, -0.265756, -0.486476, 0.374396, -0.027137, 0.231641, -0.057981, 0.112169, -0.374597, 0.168259, -0.276078, -0.383006, -0.248072, 0.00776, -0.130403, 0.092115, 0.15993, 0.036326, 0.253533, 0.083839, 0.196743, -0.268838, -0.620032, 0.364793, -0.039396, 0.147095, 0.26821, -0.041938, 0.142261], [-0.127068, 0.262361, -0.389452, 0.323218, 0.099652, 0.062952, 0.130716, -0.179436, 0.105324, 0.419365, -0.31581, 0.32673, 0.073423, -0.179683, 0.254885, 0.173807, 0.078427, -0.130402, -0.352134, 0.027662, -0.013619, 0.009265, 0.158647, 0.030961, -0.33609, 0.291058, 0.092776, -0.115557, -0.089875, -0.191053, 0.084861, -0.18271], [0.071805, -0.310221, 0.251568, 0.224205, 0.393944, 0.156661, -0.529237, 0.385359, -0.071672, -0.113218, 0.177309, 0.007709, 0.094947, 0.247442, 0.451186, 0.374969, -0.096275, -0.126599, 0.699698, -0.206498, -0.171058, -0.064535, -0.036841, -0.2567, 0.672446, -0.238907, 0.412707, 0.098482, 0.034731, -0.053586, 0.35549, 0.178366], [0.134135, -0.008081, 0.00864, -0.288657, 0.231482, -0.661534, -0.314487, 0.093299, 0.222562, 0.144892, -0.12855, -0.558898, 0.013921, -0.070821, 0.038629, 0.296729, -0.430303, -0.02088, 0.114896, 0.014302, 0.088464, 0.399377, 0.50424, -0.150196, 0.254732, -0.146933, 0.023694, 0.160136, -0.095552, -0.233103, -0.282141, 0.447409], [-0.027848, -0.062961, -0.180237, 0.032011, -0.00317, 0.157638, -0.197812, 0.044707, 0.21111, -0.135887, -0.073761, -0.121794, -0.060629, -0.016343, 0.043478, -0.092252, -0.083407, 0.006143, -0.063349, -0.080291, -0.281282, -0.007602, -0.087036, -0.048031, -0.03247, -0.019634, -0.137273, 0.017267, 0.074423, -0.029791, -0.039455, 0.005495], [-0.450925, -0.17276, -0.07954, -0.12422, 0.04273, -0.040519, 0.124061, -0.103427, -0.447802, -0.11251, 0.150579, 0.299196, 0.253762, -0.244738, -0.079274, 0.236591, 0.057456, 0.064058, -0.413469, 0.162661, -0.383137, -0.647043, 0.568028, -0.401078, 0.162114, 0.145424, -0.922983, -0.22312, -0.044911, 0.14399, 0.023423, 0.108758], [0.407513, -0.031865, 0.267356, 0.167154, -0.026859, -0.226368, -0.103705, 0.022854, -0.519704, 0.368978, 0.081292, 0.167492, -0.190978, -0.102556, -0.014401, -0.208638, 0.017049, -0.24717, 0.032475, 0.179884, -0.000303, -0.212431, 0.03903, 0.020093, -0.049859, 0.290353, -0.262606, -0.045171, -0.005934, -0.226047, 0.032793, 0.023305], [-0.014963, -0.098072, -0.197891, -0.087328, 0.024411, 0.194212, -0.037688, -0.017632, -0.02241, 0.041896, 0.129069, 0.549051, 0.026503, 0.267901, -0.478893, 0.074029, -0.304492, -0.151001, 0.149175, -0.085988, 0.017632, -0.025413, -0.081037, -0.709829, -0.134661, 0.26845, 0.202567, 0.495253, -0.010511, -0.01882, -0.267339, 0.471209]], [-0.513653, -0.702019, 0.154476, -0.185145, -0.113073, -0.006612, -0.65513, -0.48647, -0.714846, -0.819588, 0.554615, -0.48984, 0.111735, 0.12882, -0.135365, 0.109589, 0.499748, -0.293753, -0.747006, -0.2579, -0.247388, -0.424623, -0.044759, -0.242767, -0.291809, -0.356535, -0.10714, 0.309436, -0.174395, -0.233903, 0.083277, 0.029756]), ([[0.105808, -0.414375, -0.24155, 0.152402, 0.523111, -0.272792, 0.021613, -0.199358, 0.136534, 0.194749, 0.063203, 0.202599, -0.095116, 0.747097, -0.051443, 0.366513], [-0.045556, 0.130903, -0.642861, 0.053668, -0.486882, 0.0491, 0.32973, 0.089226, -0.083347, -0.215378, -0.016724, -0.010743, -0.202268, 0.069002, -0.141399, -0.061044], [0.116345, 0.183234, -0.000204, -0.26024, -0.225183, 0.120034, 0.323137, 0.114909, 0.129014, -0.07042, 0.110883, 0.261006, -0.205046, 0.13971, -0.258269, -0.512226], [-0.845135, -0.150092, 0.038772, 0.224027, -0.354642, 0.213332, -0.122686, -0.329492, 0.295428, 0.066137, 0.024045, 0.337517, -0.075052, 0.10007, 0.130729, -0.076519], [-0.309175, -0.209885, 0.276775, 0.359158, 0.120566, 0.209621, -0.232368, -0.238472, 0.500899, 0.407314, -0.167081, -0.407525, -0.201566, 0.122039, 0.299316, -0.062971], [0.272954, -0.062819, 0.344348, 0.270305, 0.231874, 0.300957, 0.400534, 0.121243, -0.097362, -0.033435, 0.297757, -0.040548, -0.038705, -0.034508, 0.134902, -0.524158], [0.084974, -0.033663, 0.500087, 0.217987, 0.23401, 0.102004, 0.115206, 0.263908, 0.043343, 0.289199, 0.100315, 0.628272, -0.122557, -0.419249, 0.081721, 0.105596], [-0.220254, -0.206455, -0.107038, -0.213277, -0.014417, 0.414374, 0.104923, -0.05383, 0.17637, 0.104162, 0.134562, 0.018685, -0.133023, 0.070114, -0.034481, 0.413725], [-0.010807, 0.441236, 0.069813, -0.309708, -0.490967, -0.245938, 0.244748, -0.243722, -0.048837, 0.118941, 0.042342, 0.326316, -0.005201, -0.472393, 0.122758, 0.187027], [0.427327, -0.099284, 0.293417, 0.449167, -0.142944, 0.262495, 0.609297, 0.547813, -0.111484, 0.348848, 0.786202, 0.257029, -0.132174, 0.143393, 0.439696, -0.276569], [0.019612, 0.370147, -0.027187, -0.107256, 0.098894, -0.123985, 0.190306, -0.022039, -0.120544, -0.524844, 0.177958, -0.006771, -0.206062, 0.308735, -0.107037, -0.34343], [-0.028477, -0.111016, -0.382037, -0.069827, 0.01841, 0.197778, -0.193113, 0.025195, -0.588775, -0.00128, 0.122742, 0.288954, 0.097963, 0.048818, -0.312559, -0.20127], [-0.043508, -0.656235, 0.071962, 0.11706, 0.160731, -0.03194, 0.052554, 0.175611, 0.151602, -0.216846, 0.258116, 0.308616, 0.032105, -0.124581, 0.331562, 0.272133], [0.023908, 0.064661, -0.10752, -0.762613, 0.046837, -0.3535, 0.013984, 0.067904, 0.050654, 0.256353, 0.212771, -0.078485, 0.137171, -0.2024, -0.233139, -0.121938], [-0.124443, 0.059647, -0.204347, 0.109237, -0.500995, 0.158471, -0.269433, -0.099687, -0.286613, -0.305106, -0.064847, -0.007202, -0.045901, 0.432074, 0.169446, 0.24053], [-0.055246, 0.26652, 0.053227, -0.003244, -0.113488, 0.266273, -0.031818, 0.146374, -0.322961, 0.259874, 0.109404, 0.131406, -0.141606, -0.356142, 0.000524, 0.17716], [0.212976, 0.113167, -0.184222, -0.233121, -0.120852, 0.093891, 0.375207, 0.255789, -0.589819, -0.129882, 0.128657, -0.364436, -0.015887, -0.499126, 0.069359, -0.337621], [0.110393, -0.844047, 0.238918, 0.209696, -0.007851, 0.246279, -0.448136, 0.128442, 0.376493, 0.444908, -0.550366, 0.112913, 0.000869, 0.086232, 0.13098, -0.001225], [0.130674, -0.316438, 0.013018, -0.122749, 0.041484, -0.080089, -0.724556, -0.368686, 0.024353, -0.092314, 0.119756, -0.631391, 0.086596, 0.451442, 0.004651, 0.262645], [0.124311, -0.167845, 0.218799, 0.113892, 0.203438, 0.098176, 0.041922, 0.279035, -0.051699, -0.418912, -0.493598, -0.037892, -0.18104, -0.345448, -0.077049, -0.115876], [-0.101271, -0.081932, -0.251427, -0.166421, 0.180094, -0.271289, 0.073525, -0.061546, 0.044861, 0.226885, -0.137487, 0.063043, -0.038983, 0.11918, -0.569184, 0.345166], [0.482844, -0.057961, 0.229088, -0.145635, 0.276075, 0.131651, 0.353846, 0.052346, -0.265852, 0.033279, 0.29645, 0.143179, 0.001531, -0.630995, -0.216132, -0.451039], [0.053531, -0.086558, 0.235725, 0.104997, 0.104585, 0.06408, 0.016849, 0.167716, -0.48835, 0.239159, 0.052619, 0.181148, -0.094567, -0.339607, 0.062014, 0.050614], [-0.241585, 0.039517, -0.089838, -0.023412, -0.662066, -0.324893, 0.110337, -0.079014, 0.323984, 0.170282, 0.043131, -0.111486, -0.149613, -0.280427, -0.155624, 0.088721], [-0.071648, 0.214069, -0.446754, -0.500823, -0.096849, -0.222106, -0.110967, 0.011574, 0.112152, -0.282337, 0.226522, -0.013561, 0.011321, -0.192194, -0.172775, -0.199188], [-0.10045, 0.163903, -0.361662, -0.326847, -0.036055, -0.318929, -0.282826, -0.278405, -0.17799, 0.191255, 0.210087, -0.296804, -0.164575, 0.114177, 0.080109, 0.10551], [-0.079828, 0.353049, -0.027054, -0.049603, 0.051893, -1.00526, -0.103092, -0.350895, -0.061205, -0.162798, 0.160733, -0.312416, -0.038623, -0.102965, 0.059551, 0.0044], [0.365354, -0.144495, -0.145209, -0.028567, 0.270301, 0.157341, 0.089668, -0.021855, -0.017634, -0.3209, 0.054306, -0.155973, -0.182974, -0.016684, -0.124478, 0.116843], [0.036122, -0.373261, 0.248902, 0.087888, 0.178318, 0.334694, 0.067843, 0.09854, 0.785346, 0.100745, 0.257163, -0.17939, 0.026672, 0.144607, 0.289176, 0.141633], [0.162362, -0.10951, -0.018315, 0.393643, 0.172685, -0.194763, -0.416879, 0.255716, 0.252828, 0.34097, -0.322864, -0.168465, -0.146855, -0.17133, -0.182178, -0.123853], [-0.027919, 0.265817, 0.095154, 0.120332, -0.172115, 0.202745, 0.208892, 0.157566, -0.154056, -0.311558, 0.130127, -0.188776, 0.04691, 0.198702, 0.120365, 0.108765], [0.187736, 0.071625, -0.233296, -0.099747, 0.090704, -0.139826, 0.26441, 0.193424, -0.352862, -0.187372, 0.175954, -0.086525, -0.204355, -0.52316, -0.326403, -0.537695]], [0.245942, 0.255591, 0.043167, 0.202775, -0.106738, -0.311385, 0.189967, 0.276025, 0.131119, -0.553269, 0.245762, 0.207298, -0.236216, -0.298434, 0.425395, -0.629562]), ([[0.446602], [0.920164], [0.742451], [0.768723], [0.748547], [1.27626], [-0.645524], [0.631514], [-1.344479], [-1.597193], [-0.497254], [-0.756138], [0.591977], [1.695626], [0.535391], [2.09858]], [-0.45827])])
MLPQ[1000] = ([0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 1.233418, -0.0, -0.0, 5.906039, 5.906329, 0.0, -2e-06, 0.0, 0.0, 0.0, 0.0, -0.001637, 4.05786], [1.020024, 0.879398, 0.830559, 0.723165, 0.628344, 2.281009, 12.975401, 0.674001, 10.695116, 0.757238, 0.651143, 0.545656, 1.65171, 1.651716, 0.999999, 4.399457, 1.056413, 0.427436, 127.460831, 323.726532, 938.366638, 1.343881], [([[0.02628, -0.363432, -0.300187, -0.082597, 0.038718, 0.020264, -0.320384, 0.216757, 0.081505, -0.130916, -0.089847, -0.075299, 0.165005, -0.04158, -0.040825, -0.004421, -0.081376, -0.287049, 0.275215, 0.191288, -0.253308, 0.15291, -0.02153, -0.226823, -0.036074, -0.21859, 0.000498, -0.047929, 0.197176, -0.245651, 0.152467, -0.21688], [0.05845, 0.146292, -0.177079, 0.063993, -0.218867, 0.027406, 0.085844, -0.240855, -0.073286, 0.015702, 0.117258, -0.000693, -0.153014, -0.003328, -0.121513, -0.167089, 0.003922, -0.092678, -0.024726, 0.270396, -0.239695, -0.018534, 0.080929, 0.016386, -0.079618, -0.184348, 0.021911, 0.130295, 0.078742, 0.184818, 0.025427, -0.043058], [-0.30063, 0.034765, 0.05708, 0.148024, 0.021363, -0.271922, 0.369315, 0.037669, 0.136034, 0.099037, -0.042406, 0.143921, -0.123686, -0.17832, -0.221682, 0.200641, -0.008565, 0.27138, -0.142181, 0.011812, -0.135575, 0.166644, 0.057843, -0.0359, 0.27496, 0.253812, 0.16198, -0.120128, 0.217159, -0.045631, 0.123004, 0.082698], [-0.32552, 0.354015, 0.131981, 0.138686, 0.219961, 0.196572, 0.172469, -0.242936, -0.218583, 0.31725, -0.095255, -0.150574, 0.081545, -0.111023, -0.082453, 0.063401, 0.060792, 0.306757, 0.090175, -0.314043, 0.023655, 0.247365, 0.008721, 0.27986, 0.26359, -0.014763, 0.269334, 0.103991, -0.141654, -0.155781, -0.474363, 0.160407], [-0.243658, 0.183422, -0.316769, -0.327856, 0.492256, 0.443811, -0.008897, 0.009047, -0.002257, -0.078222, -0.359639, -0.009449, 0.449115, -0.070318, 0.235567, -0.091651, 0.0662, 0.290091, 0.046117, -0.085242, -0.309345, -0.190035, 0.003758, -0.149202, -0.188949, -0.053089, -0.232694, 0.010492, -0.55096, 0.127428, 0.192042, 0.305204], [-0.095277, -0.180898, -0.324454, 0.061605, -0.008912, -0.449429, 0.088346, -0.194214, -0.079898, -0.103524, 0.054892, -0.251713, -0.014354, -0.014501, -0.050379, 0.067322, 0.00466, 0.216744, -0.114633, 0.130761, 0.076533, -0.123817, -0.17226, 0.046684, -0.108438, -0.063985, 0.004123, 0.256789, 0.284225, 0.119876, 0.277011, 0.01993], [-0.095473, -0.315475, 0.463227, -0.244939, -0.023855, -0.181832, 0.024547, 0.111438, -0.09819, -0.279002, -0.551772, 0.297573, -0.161755, 0.142754, -0.195436, 0.31479, -0.026181, 0.285049, -0.257257, -0.019012, -0.030502, -0.203907, 0.148703, 0.258732, 0.290958, 0.405735, -0.19158, 0.256921, 0.31023, -0.075333, 0.16206, 0.503936], [0.00272, 0.043862, 0.144085, -0.148631, -0.054564, 0.015429, 0.160624, -0.038062, 0.131628, 0.150817, -0.116925, 0.028317, -0.138027, -0.152113, -0.128935, 0.125654, 0.149176, -0.071992, 0.098724, -0.120242, 0.165609, -0.015071, -0.00996, 0.100052, -0.07292, -0.185856, 0.224972, -0.208831, 0.043069, 0.15682, 0.126995, -0.03858], [-0.29343, -0.223058, -0.151768, -0.40794, 0.623311, 0.030578, 0.342411, -0.382211, -0.336424, 0.238355, 0.348005, 0.333598, 0.146131, -0.254101, 0.066573, 0.178002, -0.286081, 0.688201, -0.000765, 0.159772, -0.202533, -0.219824, 0.09108, 0.061968, -0.70461, 0.131763, -0.232212, 0.279717, -0.194941, -0.354014, 0.441058, -0.181559], [0.045629, 0.009733, 0.114764, 0.327012, 0.122201, 0.081272, 0.251553, -0.517828, 0.17387, -0.218944, 0.088404, 0.159648, -0.054696, -0.270814, 0.208802, 0.200893, -0.317052, 0.05717, -0.14567, -0.677809, -0.166985, 0.443095, -0.222697, -0.196397, 0.118669, -0.137116, 0.074644, 0.25702, -0.186534, 0.420972, 0.394483, 0.016425], [-0.052515, -0.162131, -0.143092, -0.020105, -0.115492, 0.049815, 0.001105, -0.078825, 0.000356, -0.134416, 0.165267, -0.106918, -0.158789, 0.18022, -0.070934, -0.13067, -0.198709, -0.119138, 0.234674, 0.061093, 0.259348, 0.207043, -0.001345, -0.174668, -0.273214, -0.248124, -0.265936, -0.268493, 0.047131, -0.18379, -0.196665, 0.115494], [-0.01605, -0.044181, -0.032653, -0.166552, -0.172159, 0.069027, 0.196365, -0.21078, -0.315097, 0.073504, 0.237534, 0.098486, 0.135164, -0.26724, 0.231416, -0.052619, 0.281307, 0.229526, 0.283751, 0.169034, 0.176718, -0.134988, 0.236663, 0.102997, 0.173543, 0.073607, -0.017507, 0.366619, 0.188716, 0.067564, 0.28873, 0.324112], [-0.011199, -0.178059, -0.122834, -0.033347, 0.06706, -0.090017, -0.273225, -0.104933, -0.110172, 0.115721, 0.30494, -0.319958, -0.14688, 0.219057, -0.170353, -0.122106, 0.145902, -0.024618, 0.6517, -0.143798, 0.18282, 0.063265, -0.111269, 0.128013, -0.13456, 0.096144, -0.009701, 0.227374, -0.123798, -0.017959, 0.10917, -0.121667], [-0.134427, -0.372124, -0.17819, -0.328052, 0.006634, 0.062286, -0.105225, 0.087762, 0.515324, 0.053265, 0.09412, -0.227193, -0.227417, 0.124036, 0.033106, 0.047096, 0.416823, 0.022654, 0.105586, 0.001457, -0.087033, -0.061514, 0.004436, 0.083336, 0.108088, 0.387937, 0.014007, -0.032625, 0.19962, -0.201453, 0.003172, -0.213997], [-0.00646, -0.087321, 0.010951, -0.500518, 0.148553, 0.085019, 0.36274, -0.059055, 0.080976, 0.284897, 0.271682, -0.154593, -0.043661, -0.243697, -0.202668, -0.123819, 0.095993, 0.053428, -0.098835, 0.174665, -0.103639, -0.167226, -0.143671, 0.045884, 0.003199, -0.07096, -0.037515, -0.424465, 0.094738, 0.225586, -0.000246, 0.143615], [-0.211876, 0.155558, -0.060225, 0.360384, 0.233871, -0.085613, 0.122478, -0.036609, -0.004193, 0.020714, -0.043183, 0.229626, 0.179323, -0.124512, 0.129707, 0.44697, 0.136207, 0.158334, 0.134428, 0.258819, -0.13384, 0.306995, 0.267681, -0.171126, -0.362791, 0.226214, 0.247905, -0.347478, -0.121306, -0.143562, 0.1485, -0.075593], [0.016195, 0.065335, -0.090405, 0.593343, -0.160357, 0.245916, -0.294861, 0.45475, 0.274847, -0.003179, 0.124144, -0.522358, 0.101318, -0.574684, 0.295705, 0.114986, -0.227724, -0.131908, 0.466738, -0.063662, -0.417295, -0.095587, -0.175758, -0.305539, -0.064856, -0.526029, 0.532316, 0.03199, -0.023737, -0.00111, 0.340184, -0.026499], [0.156406, 0.186682, 0.223339, -0.447671, 0.271473, -0.244169, -0.033076, -0.352023, -0.349853, 0.367781, -0.257416, -0.265984, 0.086283, -0.309158, 0.11687, 0.339581, -0.292134, -0.232568, 0.11837, 0.073447, 0.083649, 0.095229, -0.131998, -0.038081, 0.041189, -0.082056, -0.145258, 0.246849, 0.350962, -0.309929, -0.00408, 0.288811], [-0.036384, -0.017552, -0.009032, 0.113676, -0.062519, 0.163813, -0.033, 0.104698, -0.030389, 0.077511, -0.042789, -0.029519, -0.070973, -0.022979, 0.193832, -0.308145, -0.144572, -0.074973, -0.199587, -0.101701, -0.011183, -0.276206, 0.053081, 0.064541, -0.093552, 0.10659, -0.092737, 0.081513, 0.006635, 0.079461, 0.047269, 0.030704], [-0.021999, -0.117211, 0.075734, -0.143001, -0.250168, -0.061696, -0.110454, 0.019545, -0.119176, -0.19909, -0.003257, 0.174502, 0.195423, 0.023776, 0.293199, 0.265261, 0.301452, -0.029184, -0.069606, -0.010445, 0.002943, 0.029006, 0.722559, -0.327656, -0.128888, 0.261586, -0.231636, 0.108865, -0.010676, 0.219569, 0.118775, 0.199565], [0.165229, -0.007146, 0.300859, -0.155253, -0.031882, -0.031798, -0.126467, -0.119002, 0.030983, 0.357428, 0.032603, 0.522197, 0.048694, -0.02594, 0.014005, -0.040425, -0.00238, -0.097633, -0.104104, 0.321051, -0.161289, -0.014594, 0.114032, 0.136863, -0.532133, 0.081785, -0.255012, -0.075671, -0.088848, -0.436953, 0.061618, -0.33933], [0.064095, -0.097559, 0.084855, -0.23899, -0.041873, 0.399672, 0.279778, -0.180052, 0.356163, -0.090146, -0.031446, 0.318742, 0.026262, 0.191605, -0.217917, 0.300327, -0.117108, -0.048977, 0.088357, -0.186315, -0.273792, 0.159073, -0.171125, -0.343617, 0.013256, -0.119513, 0.216895, 0.572569, -0.017171, 0.18691, -0.079317, 0.24992]], [-0.585839, -0.296393, 0.313879, -0.339998, -0.486788, -0.349877, -0.391199, -0.394468, -0.534858, -0.674263, 0.540821, -0.253944, -0.029608, -0.377191, 0.245742, -0.022026, 0.546175, -0.364443, -0.505994, -0.111708, -0.453764, -0.221011, 0.106119, -0.492546, 0.030037, -0.30642, -0.335051, -0.144727, -0.291141, -0.101174, -0.077033, -0.022093]), ([[0.036764, -0.212588, 0.33421, 0.150965, 0.327239, 0.247855, 0.044371, -0.014708, 0.032804, 0.22044, 0.020667, 0.155674, -0.074105, -0.266989, -0.184741, -0.16641], [-0.066874, -0.205631, 0.058292, 0.069414, 0.053751, -0.098852, 0.376369, 0.041605, 0.132577, 0.056221, 0.087704, 0.288081, -0.180692, -0.502556, 0.078443, -0.127009], [0.130702, 0.041429, 0.093183, -0.294784, 0.019126, 0.135138, 0.231576, 0.23535, 0.208976, -0.070235, 0.170349, 0.045112, -0.140339, -0.244974, -0.10764, -0.860864], [-0.374669, -0.292811, -0.271849, 0.136223, -0.376925, 0.003759, -0.037764, -0.526862, -0.119882, -0.068803, -0.11129, 0.132884, -0.054411, -0.134551, 0.434609, -0.059965], [-0.452771, -0.085834, -0.167462, 0.005745, -0.163734, 0.052674, 0.100416, -0.186056, 0.199775, -0.259994, 0.066491, -0.755548, -0.180281, -0.506632, 0.246027, 0.16012], [0.169697, 0.139546, 0.130209, -0.089849, 0.038466, 0.165281, 0.069553, 0.25521, 0.091932, 0.401475, 0.115936, 0.424523, -0.052211, -0.101391, -0.132082, 0.678177], [0.219061, 0.219222, 0.351909, -0.126841, 0.098229, 0.200847, -0.103395, 0.288064, -0.092483, 0.297051, 0.140585, -0.160253, -0.112741, -0.301792, -0.152733, -0.027045], [-0.013269, -0.057563, 0.046583, 0.033437, -0.15017, 0.235841, 0.221814, -0.040013, 0.198485, 0.201846, 0.137033, 0.048061, -0.15325, 0.091519, 0.012713, 0.062032], [-0.030841, 0.043326, -0.091367, -0.210784, -0.227645, 0.03162, 0.355916, 0.025473, -0.049254, 0.238999, 0.118476, 0.034902, 0.034616, -0.724555, 0.253003, 0.057721], [0.218237, -0.537941, -0.056729, 0.030664, 0.073024, 0.082938, -0.308521, 0.196572, -0.448029, 0.288469, -0.013295, -0.621985, -0.134376, -0.841865, 0.067682, 0.316227], [-0.069601, 0.182058, -0.098603, -0.008835, -0.126364, -0.153715, 0.122679, -0.050911, -0.20615, -0.122768, -0.13996, -0.006608, -0.162946, -0.375224, -0.227126, -0.72095], [-0.199034, -0.311205, -0.188406, 0.015625, -0.157938, -0.067654, -0.14799, -0.064001, -0.506469, -0.129391, -0.057507, -0.290307, 0.052254, -0.312923, -0.12971, -0.031783], [-0.108599, -0.430997, -0.036019, 0.047741, 0.075573, -0.054612, 0.161773, 0.093555, 0.061704, 0.071224, 0.083151, -0.272564, 0.032641, 0.276581, 0.399791, 0.110323], [-0.103858, -0.01875, -0.28765, 0.068354, 0.236288, -0.557907, -0.016616, 0.110863, 0.3035, 0.122349, 0.151577, 0.030463, 0.105633, -0.953675, -0.089754, 0.215647], [-0.049331, -0.017039, 0.107893, 0.026788, -0.179851, 0.142361, -0.020642, -0.153094, -0.120289, -0.421441, -0.033311, 0.138253, -0.10228, 0.272307, 0.127256, 0.215484], [-0.115883, 0.1967, -0.011788, 0.059559, -0.043884, 0.046866, -0.016413, -0.014349, -0.281206, 0.269577, 0.111903, 0.094833, -0.139882, 0.105811, -0.223867, 0.110947], [0.08841, -0.235082, -0.10917, -0.043386, -0.094869, 0.030826, -0.17331, 0.191267, -0.124512, -0.509072, -0.013978, -0.472551, -0.046619, -0.069204, -0.005555, 0.025329], [0.124704, -0.274891, 0.37471, 0.09729, -0.122615, 0.270383, 0.033642, 0.284455, 0.122754, 0.26027, -0.05285, 0.467184, 0.000883, -0.012845, 0.078201, 0.197613], [0.045995, -0.182722, -0.075179, 0.080047, -0.149448, 0.356729, -0.047822, -0.13933, -0.136683, -0.440895, 0.184407, -0.226607, 0.102503, 2e-05, 0.183928, 0.453027], [0.063049, 0.065521, -0.018931, 0.159142, 0.21883, 0.08149, -0.062077, 0.118043, 0.24741, -0.465916, -0.192391, -0.701116, -0.173933, 0.281051, -0.265217, 0.095724], [0.054392, -0.060139, 0.198904, 0.056542, 0.13978, -0.496936, 0.145473, -0.114953, 0.055997, 0.284707, -0.072491, 0.116736, -0.066633, -0.882334, -0.044762, 0.218948], [0.033172, -0.045775, -0.086774, -0.099595, 0.127174, -0.282667, 0.238378, -0.249217, -0.030052, 0.257042, 0.207339, 0.285553, 0.003455, 0.111205, -0.186458, 0.154332], [0.015627, -0.014452, -0.008727, 0.116446, 0.151199, 0.093959, -0.562416, 0.064408, -0.216267, 0.179346, 0.20204, -0.436767, -0.151577, -0.092848, -0.038969, 0.138939], [0.164677, -0.052011, -0.489875, -0.17383, -0.16021, -0.111893, 0.065835, -0.083829, 0.2228, 0.349566, 0.107926, 0.18789, -0.165448, -0.323831, 0.182491, -0.45449], [0.162926, 0.321291, 0.051916, -0.143797, -0.04958, 0.206369, 0.049461, -0.00382, 0.279971, -0.077421, 0.134601, -0.116602, 0.018243, 0.258182, 0.092394, -0.143757], [0.041085, 0.209953, -0.254687, -0.138735, 0.033899, -0.183419, -0.400152, -0.068028, 0.030543, 0.50036, -0.167342, -0.200332, -0.214527, -0.304678, -0.068111, -0.136758], [-0.241392, 0.100559, -0.229525, 0.135294, -0.254659, -0.232794, 0.305228, -0.330371, -0.022364, -0.175392, 0.088188, -0.147032, 0.007939, -0.133429, 0.157195, -0.137957], [0.248971, -0.073778, -0.019129, -0.136735, 0.371954, 0.141088, 0.291193, 0.042992, -0.017694, -0.353813, -0.138234, -0.474829, -0.135164, -0.158875, -0.143001, 0.067201], [0.044584, -0.262756, -0.101939, 0.247755, 0.147373, 0.214269, 0.240178, 0.180164, 0.215382, 0.108315, 0.018966, 0.760469, 0.03118, 0.011611, -0.048123, 0.16609], [-0.251322, -0.323019, 0.147069, 0.167467, 0.242037, -0.018986, -0.349595, 0.220131, 0.281066, 0.232048, -0.064186, -0.335505, -0.250834, -0.127645, 0.16123, 0.031918], [0.145292, 0.272564, 0.149639, 0.128554, -0.251594, -0.006316, 0.041444, 0.189865, -0.353045, -0.238899, 0.007344, -0.032442, 0.051707, 0.291039, -0.156524, -0.1002], [0.292529, 0.111147, -0.150659, -0.000599, 0.181839, -0.134804, -0.042586, -0.07375, 0.110309, 0.01023, -0.012953, -0.627039, -0.16528, -0.095937, -0.205564, -0.085954]], [0.141248, 0.263534, 0.079964, 0.266926, -0.035797, -0.418868, 0.040177, 0.103939, 0.140668, -0.456693, -0.007948, 0.215908, -0.239994, -0.089222, 0.367511, -0.489804]), ([[0.589896], [1.24656], [0.795202], [0.84801], [1.374813], [1.569468], [-0.73401], [1.00288], [-1.523917], [-3.0239], [-0.123909], [-1.73551], [0.416893], [2.927867], [1.39967], [2.149822]], [-0.974535])])
# exp_r3_seq: GRU + head weights (research/diag/seq_r3.py export); holdout corr streaming 0.505 vs 0.494 for the MLP.
SEQ_LITE = True
SEQ_TM = [2.73969, -1.6e-05, 1.6e-05, 0.0, 0.047376, 0.047376, 0.0, 0.0, 0.0, 1.231694, 5.907079, 5.907079, 0.0]
SEQ_TSD = [1.080247, 0.118222, 0.118222, 0.089617, 1.451691, 1.451691, 0.632855, 0.196772, 0.156216, 0.572964, 1.651027, 1.651027, 0.652184]
SEQ_XM = [-0.0, -0.0, -0.0, 0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 1.233382, 0.0, -0.0, 5.906633, 5.906633, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.05788]
SEQ_XS = [1.020368, 0.879681, 0.830847, 0.723417, 0.628551, 2.281788, 12.978411, 0.674084, 10.704477, 0.755279, 0.651221, 0.545623, 1.651871, 1.651871, 0.999999, 4.399956, 1.05635, 0.427403, 127.463814, 323.861115, 938.76239, 1.34419]
SEQ_YSC = 1.490180253982544
SEQ_WI = [[0.229102, -0.40139, -0.528024, -0.330295, -0.366072, -0.521249, -0.162857, -0.526011, -0.623727, -0.537097, 0.076265, -0.251674, -0.169837, -0.263135, -0.097052, -0.21004, -0.183888, -0.057175, -0.111486, -0.173709, -0.27799, 0.371826, -0.219055, -0.042791, -0.20599, -0.173884, -0.189076, -0.118241, 0.085325, -0.003733, 0.02171, -0.167547, 0.021253, -0.06059, -0.160962, 0.114273, 0.05224, -0.1299, 0.001044, -0.106125, -0.151806, 0.065807, 0.021898, 2.5e-05, -0.130033, -0.022992, -0.25497, -6e-06], [-0.120357, 0.163209, 0.014291, -0.084067, 0.215118, -0.00412, 0.292222, 0.093146, -0.054728, 0.270186, -0.120017, 0.151667, -0.118864, -0.272867, -0.102464, 0.08224, 0.229617, -0.024143, -0.104143, -0.100867, 0.213904, -0.222547, 0.605152, -0.529798, -0.35376, -0.209398, -0.147999, 0.047944, -0.084492, -0.300755, 0.215656, 0.054365, 0.178046, 0.08393, 0.008386, 0.009949, 0.001503, 0.057073, -0.002392, 0.116808, -0.445775, -0.09849, 0.293669, -0.044832, -0.148245, 0.154914, 0.107693, 0.171752], [-0.197059, -0.085762, -0.159657, 0.123214, 0.071298, 0.184471, -0.140158, -0.036246, -0.190779, -0.136279, 0.131868, -0.126716, -0.08627, -0.0163, -0.156197, 0.139585, -0.367331, -0.459447, -0.354157, 0.104795, -0.425264, 0.274844, -0.066143, -0.021038, 0.17842, -0.034517, 0.137059, 0.112439, -0.552564, -0.049234, 0.254372, 0.031615, -0.144886, -0.215927, 0.11465, -0.098419, -0.0174, 0.030461, 0.362342, -0.122314, 0.138684, -0.321507, -0.099045, -0.211409, 0.077378, -0.009029, 0.410879, -0.09625], [0.058106, 0.127148, 0.03709, 0.123989, 0.278669, -0.12041, -0.038189, -0.146065, -0.324755, 0.205175, 0.115978, 0.11819, -0.303442, -0.198367, 0.159174, 0.232194, -0.224631, -0.190303, 0.000774, 0.266145, -0.134085, -0.102182, 0.058412, -0.12884, -0.306878, -0.065407, -0.194902, 0.165846, -0.304569, -0.258105, 0.028734, 0.221322, -0.011146, -0.019764, 0.094145, 0.22014, 0.026938, 0.210776, -0.133132, -0.125761, -0.048051, 0.045592, 0.009513, -0.085579, -0.060649, 0.320549, 0.003225, -0.103007], [-0.522245, 0.121013, -0.293836, -0.109994, 0.102355, 0.407511, -0.27909, 0.141521, 0.033621, 0.262275, -0.094713, -0.290751, -0.086302, -0.414082, 0.107421, -0.057036, -0.429157, -0.475561, 0.151911, 0.140959, -0.014049, -0.056747, -0.162072, -0.14468, -0.16876, 0.275552, -0.357762, 0.441312, 0.105367, -0.527128, 0.380701, 0.104254, -0.58126, 0.1158, -0.062427, -0.090359, 0.153838, -0.346968, -0.195041, 0.056019, -0.163649, -0.110766, 0.084558, -0.208565, -0.10653, 0.495258, 0.175766, 0.260163], [0.145879, 0.296968, 0.597929, -0.029928, -0.573815, 0.395683, 0.112871, -0.049482, 0.012181, -0.444898, 0.170041, 0.206143, -0.085015, 0.111929, -0.023617, 0.147129, 0.342582, -0.299453, 0.323605, -0.006738, -0.398414, -0.349693, -0.144026, -0.466554, -0.080044, -0.561031, 0.115395, 0.301334, 0.241202, 0.325084, -0.227408, 0.405896, 0.134782, 0.070304, 0.016274, -0.097398, 0.240112, -0.41944, -0.061512, -0.15, -0.041202, -0.633855, -0.199955, 0.005124, -0.000492, 0.094824, -0.102681, -0.002461], [-0.047475, -0.071425, -0.216282, 0.302595, -0.089898, 0.046074, -0.553033, -0.282011, -0.184008, -0.344442, 0.03231, -0.062297, -0.067477, -0.115351, -0.064201, -0.286953, 0.268692, 0.570535, 0.036506, -0.177719, 0.132087, 0.037678, 0.249666, -0.151281, 0.439513, 0.247822, -0.298792, -0.192223, -0.21023, 0.2225, -0.119548, 0.008794, 0.020793, -0.250043, -0.152116, -0.321315, 0.195864, -0.09312, -0.002162, 0.177035, 0.049869, 0.31609, 0.236254, -0.122939, 0.194693, -0.030974, -0.024717, 0.144314], [0.006433, -0.248603, -0.449655, -0.036608, -0.193793, 0.095991, -0.81439, -0.245997, -0.101984, 0.083959, -0.078489, -0.125357, -0.003672, -0.168635, -0.054407, -0.042764, 0.146655, 0.314931, 0.021866, -0.150356, -0.098764, -0.088633, 0.165, -0.23683, 0.229348, 0.321827, -0.245096, -0.022416, 0.008871, 0.114012, -0.010247, 0.118389, 0.173049, 0.076843, -0.16604, -0.02766, 0.235443, -0.112895, 0.016696, 0.182383, 0.008004, 0.272475, -0.048195, -0.086742, 0.064778, -0.093501, -0.131332, 0.246849], [0.077361, -0.28025, -0.520509, 0.239421, -0.337946, -0.068581, -0.639934, -0.248012, 0.053045, -0.107412, -0.243008, 0.196074, -0.223366, -0.253246, 0.056355, -0.300751, 0.120627, 0.348356, 0.178229, -0.271188, 0.140977, -0.042571, 0.198849, -0.010497, 0.164892, -0.021881, -0.230191, -0.211945, 0.086287, 0.520863, -0.106241, 0.190145, 0.076757, -0.060238, 0.128493, 0.067946, -0.154441, -0.098756, -0.099413, -0.08541, -0.103559, -0.045043, 0.019576, 0.014792, 0.212813, -0.190096, 0.118938, 0.188957], [-0.133395, 0.333227, -0.142773, -0.175365, 0.267442, 0.47306, 0.197375, 0.594507, -0.304927, 0.10003, -0.335891, 0.219707, 0.173693, -0.13615, -0.26721, 0.410579, -0.285262, 0.106748, -0.280714, 0.165273, -0.499347, -0.069756, -0.584022, 0.344966, -0.074853, 0.012917, 0.233901, -0.339199, 0.220398, 0.100825, -0.082701, 0.301527, 0.091325, 0.196625, 0.083313, -0.168427, -0.038553, -0.02233, 0.041335, -0.427371, 0.0134, -0.122955, 0.188466, 0.018168, -0.060598, -0.047959, 0.230439, -0.105634], [0.059592, 0.081357, 0.072735, 0.008144, -0.141259, -0.16786, -0.031309, -0.004392, 0.069575, -0.079681, -0.261614, 0.080037, -0.029491, 0.140233, -0.133718, -0.089141, -0.251575, -0.67986, -0.389732, -0.126622, 0.355716, 0.316947, -0.39815, 0.103324, -0.375597, -0.090752, -0.402526, -0.007809, 0.022757, -0.213504, -0.161528, -0.533411, 0.060245, 0.132406, 0.327521, 0.018137, -0.007169, 0.041427, 0.012994, -0.15696, 0.095944, -0.00482, 0.11616, -0.007645, 0.004863, 0.20195, -0.142601, -0.01748], [-0.098847, 0.10678, -0.272739, -0.317044, -0.212534, -0.079103, 0.153022, -0.246806, 0.342318, 0.044445, -0.173691, -0.519484, 0.054165, 0.066094, 0.00815, -0.172803, 0.17591, 0.383608, -0.150461, -0.097678, -0.271461, 0.215012, -0.221201, -0.332687, -0.201771, -0.276977, -0.3295, 0.115017, -0.143357, -0.269351, -0.087788, 0.208339, -0.072912, -0.093167, 0.070529, -0.104165, -0.304428, 0.048559, -0.046728, -0.073403, 0.102011, -0.075361, -0.065913, 0.130478, 0.244398, 0.123329, 0.021299, 0.120885], [0.023732, 0.036401, 0.116701, 0.032638, -0.133175, -0.036381, 0.096534, 0.300745, 0.091197, 0.113786, -0.162143, 0.095276, -0.151084, -0.164487, 0.257288, 0.056142, -0.251666, -0.544558, -0.48125, -0.179908, 0.420663, -0.058845, -0.205714, 0.147753, 0.054538, 0.058403, 0.086911, 0.141737, -0.009492, -0.086649, 0.130208, -0.183422, 0.031237, 0.190964, 0.24582, -0.138173, 0.120738, -0.040916, -0.08575, -0.048421, 0.049852, 0.122805, -0.147887, -0.019726, 0.039633, -0.081348, 0.022273, 0.088315]]
SEQ_BI = [0.043717, 0.095844, -0.190564, 0.178191, -0.015243, -0.042721, 0.148482, -0.009885, 0.06159, 0.155928, 0.191479, -0.042982, -0.05835, -0.013821, 0.297563, 0.100608, 0.51885, 0.577467, 0.694201, 0.619818, 0.365445, 0.262166, 0.581244, 0.380357, 0.536134, 0.765383, 0.770967, 0.567199, 0.574948, 0.335591, 0.616829, 0.340402, 0.034908, 0.146871, -0.037021, 0.26549, 0.111044, 0.307196, -0.072654, -0.060311, 0.059353, 0.018916, 0.237076, 0.001554, 0.23037, -0.152795, 0.095833, -0.264387]
SEQ_WH = [[0.185203, -0.039865, 0.368894, -0.051423, 0.003325, 0.153879, 0.080748, 0.026468, -0.049912, 0.103086, -0.165285, 0.096717, -0.064096, 0.063865, -0.543287, 0.090954, 0.107799, -0.416741, 0.53312, 0.512945, 0.000842, -0.387646, 0.785436, -0.049102, 0.32874, 0.169858, 0.034971, -0.264978, 0.410645, 0.059197, -0.135228, 0.388423, 0.377452, -0.09874, -0.158481, 0.250777, 0.083068, 0.30542, 0.352065, -0.192317, 0.392744, -0.225038, -0.309983, -0.043867, 0.00469, -0.340056, 0.108467, 0.117788], [0.186237, 0.053429, 0.000108, -0.157502, -0.018302, -0.06767, 0.14722, 0.000122, -0.113026, 0.05091, -0.186708, 0.23282, 0.559868, -0.288292, 0.263661, 0.375529, -0.162172, -0.045516, 0.032051, 0.014103, 0.319026, -0.098332, 0.264497, -0.131356, 0.109779, 0.043231, 0.407756, 0.111673, 0.487945, 0.466802, 0.705232, -0.057533, 0.065595, -0.010507, -0.217714, 0.176693, 0.269971, -0.105856, -0.184901, -0.118709, -0.166012, -0.110351, 0.082675, 0.284611, -0.232421, -0.047078, 0.157258, -0.14417], [-0.046022, 0.703642, 0.375707, 0.485421, 0.452616, 0.385374, 0.204341, 0.587759, 0.296667, 0.254602, 0.069019, 0.806515, -0.077377, 0.315173, -0.21999, 0.314014, 0.066207, -0.385451, 0.543105, -0.704236, 0.181319, -0.654181, 0.290342, -0.121446, 0.381441, 0.437658, -0.370511, -0.223328, -0.073081, 0.305794, 0.523339, 0.221829, -0.067153, -0.086385, 0.376847, 0.084281, 0.033898, 0.22479, 0.284998, 0.208524, 0.221257, -0.157314, 0.115826, 0.073172, 0.114522, -0.186913, -0.092525, -0.016432], [0.355889, 0.01888, 0.160055, 0.245022, -0.54021, -0.033688, -0.011172, -0.248334, 0.170435, -0.348791, 0.117975, 0.329658, -0.107708, 0.014929, -0.190581, -0.160514, 0.197274, -0.054933, 0.415763, -0.064198, 0.306439, -0.300006, 0.436991, 0.813956, 0.786799, 0.825771, 0.42564, 0.488727, -0.328557, 0.452079, 0.413033, -0.138441, 0.225946, -0.021465, -0.155051, 0.364393, 0.56703, -0.022682, -0.189944, -0.082486, 0.089789, -0.609469, -0.353612, 0.06363, 0.022968, -0.132607, -0.018688, 0.079147], [-0.090857, 0.005666, -0.030178, -0.003486, -0.024384, 0.335144, -0.330657, -0.08099, -0.17448, -0.472136, 0.145752, 0.142435, 0.153741, 0.052497, -0.086424, 0.084779, -0.036539, -0.204562, -0.221555, -0.284656, -0.371445, 0.155062, 0.420982, 0.06498, 0.722494, 0.310323, 0.043947, 0.120277, -0.413829, 0.209596, 0.180155, 0.067455, -0.218751, 0.35426, -0.243573, 0.202916, 0.411445, -0.280248, -0.073945, -0.086893, -0.121822, -0.286194, -0.126309, 0.135477, -0.199989, -0.090666, 0.311663, 0.013164], [0.190795, 0.098966, 0.32693, 0.056893, 0.193404, 0.070814, 0.319656, -0.186517, 0.107435, 0.510992, 0.166944, 0.005301, -0.12508, -0.101104, -0.313968, 0.323225, 0.753879, 0.443332, 0.45785, 0.630975, 0.376045, 0.318798, 0.434329, -0.19793, 0.079052, 0.253551, 0.865245, 0.128211, 0.379101, -0.1174, 0.793393, 0.21278, 0.276859, -0.006464, 0.054343, 0.150834, -0.214888, 0.307214, -0.186358, -0.054548, 0.110673, 0.102054, 0.082569, 0.004461, 0.005703, -0.15009, 0.044298, -0.233999], [0.202207, -0.017603, 0.393288, 0.391507, -0.090429, 0.171084, -0.120119, 0.122785, -0.121935, 0.428726, -0.049214, 0.16026, -0.660325, 0.066864, -0.405633, -0.086646, -0.133711, -0.471242, 0.333765, 0.259915, 0.146369, -0.696999, -0.109877, -0.576319, -0.287155, -0.508845, 0.182909, -0.938341, 0.167697, -0.117747, -0.668266, -0.062134, 0.361104, -0.254827, 0.236275, 0.320895, -0.117318, 0.187855, 0.401976, 0.199408, 0.148597, 0.021861, -0.116539, -0.250901, -0.119222, -0.023938, 0.258156, 0.189168], [0.126208, 0.156742, -0.10853, 0.22919, -0.039234, 0.103648, 0.0649, 0.127362, 0.211526, 0.059378, 0.29707, 0.297765, -0.137374, 0.24797, 0.243233, -0.205126, 0.15497, 0.31015, 0.097752, 0.165035, 0.009202, 0.350817, -0.199542, 0.244035, -0.157963, 0.313941, 0.072222, 0.398529, -0.546123, -0.140305, 0.219406, 0.392222, -0.043844, -0.183619, 0.234796, 0.090095, -0.013821, 0.454468, -0.086628, 0.431827, 0.20406, 0.283076, 0.015377, -0.316148, 0.110728, -0.187698, 0.15962, 0.22633], [0.069567, -0.04554, 0.738913, 0.382345, -0.162707, 0.373861, 0.0051, 0.020629, -0.084691, 0.05756, 0.00698, 0.002878, -0.459639, 0.187907, -0.340067, -0.041427, -0.347209, -0.309927, 0.333345, 0.216029, -0.004246, -0.306317, -0.20738, -0.117943, -0.293822, 0.068479, -0.057236, -0.49902, 0.182628, -0.456255, -0.385584, -0.41233, 0.197336, -0.278384, 0.299747, -0.050545, -0.221214, 0.373463, 0.393082, 0.148543, 0.328025, 0.121747, -0.085256, -0.436793, 0.126097, -0.271973, 0.340912, 0.236746], [-0.239535, -0.399732, -0.056543, 0.102965, 0.113261, -0.125747, -0.114222, 0.348467, -0.268067, 0.070339, 0.275003, -0.221314, -0.231986, -0.301782, 0.028209, 0.00889, 0.465063, -0.090534, 0.075684, -0.08591, 0.007329, 0.015976, 0.092231, 0.074351, -0.228274, 0.11678, 0.324478, 0.507547, -0.361802, -0.244355, 0.39961, 0.180533, -0.339975, 0.010842, 0.212149, -0.405063, -0.269161, 0.07819, -0.274307, 0.323375, 0.158645, 0.503665, 0.459066, -0.091835, -0.305071, 0.004824, 0.145094, -0.206798], [-0.046934, -0.141639, -0.015316, -0.065448, 0.545576, -0.00401, 0.345876, 0.254612, 0.2631, 0.259234, 0.372782, 0.132433, 0.144015, -0.022568, 0.081012, 0.236818, 0.935611, 0.505616, 0.459441, 0.255526, 0.248898, 0.579007, 0.662744, 0.187274, 0.359695, 0.668434, 0.44817, 0.787551, 0.532688, 0.226871, 0.625874, 0.361031, -0.141444, 0.211079, -0.068866, 0.022483, 0.017298, 0.075359, -0.036775, 0.211153, -0.168255, 0.331639, 0.214535, 0.007375, -0.237614, 0.134083, -0.036938, -0.342389], [-0.151054, 0.041215, -0.295579, -0.546647, -0.296893, -0.412726, 0.241987, -0.18067, -0.042712, -0.632113, -0.217937, -0.200292, 0.387411, -0.055886, -0.108711, -0.320138, -0.209059, -0.295862, -0.372663, -0.444655, -0.098922, 0.176201, -0.081907, -0.069893, -0.17014, 0.077461, -0.779189, -0.155364, 0.148396, 0.333853, -0.167783, -0.007297, 0.01617, -0.160838, -0.197693, 0.236233, 0.224434, -0.395437, -0.207941, -0.139826, -0.141471, -0.173277, 0.003866, 0.344313, -0.035803, 0.023522, -0.207784, 0.264901], [0.088788, 0.06881, -0.296965, -0.017627, -0.224942, -0.351783, 0.448594, -0.146076, 0.301326, 0.210473, 0.168363, 0.059889, -0.069343, 0.39861, 0.302269, -0.229369, 0.640806, 0.050149, 0.239179, 0.229132, 0.396838, 0.370131, -0.522854, 0.150869, -0.432166, 0.05332, 0.605971, 0.358376, 0.60536, 0.200934, 0.012102, -0.026572, 0.13281, -0.105984, -0.131605, 0.240381, -0.546517, 0.356872, -0.115578, -0.06068, -0.189573, 0.421737, 0.04081, -0.186574, 0.235319, -0.236211, -0.275741, 0.116294], [-0.137505, 0.061506, -0.315444, -0.406217, -0.050682, 0.045748, -0.256232, 0.083621, 0.125981, -0.034453, -0.233045, 0.059244, 0.306349, -0.187467, 0.141762, -0.120137, -0.164656, -0.050908, -0.585877, -0.401971, 0.040154, 0.312078, -0.522849, -0.118127, -0.572243, -0.57116, -0.425959, 0.098222, -0.38535, 0.200645, -0.410133, 0.056561, -0.242097, 0.144049, 0.146308, -0.218144, -0.072606, -0.375775, -0.150222, -0.028268, -0.125868, 0.004603, 0.20052, 0.200162, 0.040745, 0.294844, 0.085158, -0.048826], [-0.381971, -0.117985, 0.133032, 0.134638, 0.382539, 0.586142, -0.332008, 0.387007, -0.536319, 0.23146, -0.150312, -0.063804, -0.022247, -0.374485, -0.543365, 0.136631, -0.324103, 0.038288, -0.110409, 0.45949, -0.456035, -0.61475, -0.026116, -0.175718, -0.422846, -0.146288, 0.304111, -0.224202, -0.129557, -0.820456, -0.335384, 0.001184, -0.008018, -0.136815, 0.011087, -0.023949, 0.053638, 0.050987, 0.47108, -0.000274, 0.402213, 0.062119, 0.000136, -0.322198, -0.568002, -0.05596, 0.730043, -0.087874], [-0.200635, 0.049341, 0.22596, -0.137985, -0.234855, -0.117142, 0.070655, 0.05864, 0.143766, -0.190711, -0.34049, 0.030949, -0.031073, 0.032879, 0.090483, -0.428953, -0.555019, -0.195357, -0.326494, -0.207958, -0.329151, -0.511159, -0.432517, -0.484539, -0.491874, -0.667492, -0.692973, -0.536952, -0.498459, -0.202002, -0.490541, 0.053052, -0.033141, -0.021604, 0.12637, -0.039945, 0.128686, -0.009328, 0.212263, -0.130448, -0.057189, 0.209947, -0.244135, -0.212696, 0.103114, 0.096325, 0.097199, 0.107993]]
SEQ_BH = [0.237409, -0.043742, 0.08805, -0.077712, -0.033592, 0.140632, 0.108754, 0.052592, -0.020799, 0.184222, 0.277619, 0.188461, 0.18309, 0.088225, 0.060128, 0.187383, 0.776402, 0.283991, 0.561597, 0.303973, 0.583236, 0.421555, 0.825268, 0.633835, 0.373069, 0.598055, 0.628285, 0.72975, 0.455046, 0.325947, 0.498994, 0.275445, 0.184381, 0.014692, 0.099162, -0.044338, 0.025463, -0.023374, -0.279813, 0.045009, -0.150538, 0.149506, 0.203731, -0.172639, 0.016241, -0.088306, -0.115054, -0.273958]
SEQ_HEAD = [
    ([[-0.031685, 0.021227, -0.157469, -0.06404, 0.000452, -0.134694, 0.032433, 0.050157, -0.043047, 0.015412, 0.081953, -0.081309, -0.020971, -0.005637, 0.035934, 0.043799, 0.09602, 0.074511, -0.01373, -0.016966, -0.084658, -0.053895, 0.021423, 0.09112, -0.045765, 0.025197, -0.055564, -0.142186, -0.08867, -0.156614, 0.142236, -0.017799, -0.025828, 0.084504, -0.03319, -0.130043, 0.069381, 0.104968, -0.130095, -0.02809, 0.045513, -0.113662, 0.053594, 0.063966, -0.100343, 0.103357, 0.001415, 0.050665, 0.082025, -0.071881, -0.006505, 0.03643, -0.052353, -0.13748, -0.091721, -0.089884, 0.006565, -0.108645, -0.017069, -0.038219, 0.201643, -0.04131, -0.068862, 0.00776], [0.059849, 0.07083, -0.036867, 0.141176, 0.096293, -0.041642, -0.035489, -0.131343, 0.112762, -0.054128, -0.106542, 0.043089, -0.014241, -0.111303, -0.047797, 0.046812, 0.031874, 0.020947, -0.062139, -0.002657, -0.088731, -0.015794, -0.013137, -0.003787, 0.085368, -0.008955, -0.064647, -0.088665, 0.045962, 0.043833, -0.093295, 0.057834, 0.113005, 0.030936, 0.030391, 0.04341, 0.101732, -0.014768, -0.048828, 0.018655, 0.120964, 0.01666, -0.112534, 0.0202, -0.069837, 0.078476, 0.092596, 0.113315, -0.01583, -0.032188, -0.09777, -0.152462, -0.07171, 0.072808, 0.089801, -0.044097, -0.110824, 0.020823, 0.113314, -0.017272, -0.087613, -0.025975, -0.119892, -0.043157], [0.038589, 0.098334, -0.014048, 0.151084, 0.086038, -0.058531, -0.010893, -0.159124, 0.012141, -0.036349, -0.086021, -0.073116, -0.022865, -0.092697, -0.080722, -0.123963, -0.049937, -0.022751, 0.041296, 0.130315, 0.060237, 0.033433, 0.068355, -0.007009, 0.085412, -0.07007, -0.059271, 0.063453, 0.027393, 0.100299, 0.085113, 0.035683, -0.028076, -0.12316, -0.033684, 0.093487, 0.117797, -0.025545, 0.047625, 0.142769, -0.1099, 0.063581, 0.044343, -0.021153, 0.056281, -0.051476, 0.026153, 0.102083, 0.03772, 0.061058, 0.020653, -0.119136, -0.128511, 0.06232, 0.028856, -0.049008, 0.069721, -0.107439, 0.139694, -0.074515, 0.11104, -0.020098, -0.054265, 0.052562], [0.057184, -0.070864, -0.05352, -0.009446, -0.059952, -0.003285, 0.07383, -0.047064, 0.068797, 0.118015, -0.104543, 0.061104, -0.139544, -0.118127, 0.122719, -0.070249, -0.018501, -0.122596, 0.002969, 0.140659, 0.053968, -0.130258, -0.032255, -0.05566, 0.062328, 0.126102, -0.101818, -0.052021, 0.098412, -0.098457, 0.06184, -0.090808, 0.057221, -0.030443, 0.023292, -0.008811, 0.166374, 0.01833, 0.064983, -0.034503, -0.185612, -0.019683, 0.016624, -0.23117, -0.007045, 0.066143, -0.108038, -0.100081, 0.084948, -0.142628, 0.147157, -0.083108, -0.128191, 0.160005, 0.063957, 0.097899, 0.081005, 0.073279, 0.136473, -0.119739, -0.049422, 0.18165, -0.063801, 0.070856], [-0.044662, 0.022934, 0.104073, 0.134661, -0.13455, 0.03039, 0.062553, -0.155458, 0.075801, -0.165505, -0.102209, -0.084563, 0.043328, 0.210293, -0.01574, -0.132884, -0.065562, 0.179321, 0.018582, 0.14892, 0.054439, -0.056019, -0.003289, -0.054822, 0.022857, -0.099457, -0.078514, 0.060757, 0.004966, -0.313042, 0.016657, 0.10538, 0.174201, 0.095945, 0.085367, 0.076834, -0.023959, 0.127935, -0.017862, -0.016548, -0.20988, -0.078979, -0.075522, -0.23139, -0.099722, 0.016187, 0.054099, -0.060614, -0.120637, -0.059978, 0.069877, 0.045286, 0.091884, 0.042278, -0.093862, -0.04565, 0.197396, 0.17315, 0.169829, -0.131297, 0.087745, -0.007272, 0.052406, 0.12699], [0.051095, -0.028366, -0.048393, 0.137135, -0.009853, 0.120958, -0.00018, 0.063106, 0.012453, -0.01909, 0.006158, 0.058927, -0.064638, 0.121376, -0.099011, 0.099014, 0.066428, -0.104803, 0.066649, -0.084555, -0.012903, -0.04806, 0.13501, 0.065224, -0.074266, 0.079155, 0.148208, 0.071559, -0.056175, 0.006384, 0.009384, 0.092137, 0.143836, 0.048577, 0.004133, 0.079353, 0.16524, -0.072626, 0.086029, -0.006796, -0.034648, 0.050902, -0.114372, -0.085727, -0.087462, 0.0043, 0.058638, 0.059994, 0.138236, -0.033986, 0.077367, -0.125451, -0.036721, -0.042105, -0.062169, -0.012535, -0.106325, 0.006082, -0.105204, 0.109536, 0.020482, 0.156864, -0.006131, -0.027234], [0.066773, 0.054246, -0.115106, 0.086174, -0.184568, -0.180128, 0.167244, 0.03431, 0.235099, -0.056045, -0.038726, -0.038145, -0.169543, 0.303093, -0.193897, -0.103093, -0.001867, 0.019546, 0.044557, 0.162254, -0.028743, -0.053489, -0.020029, -0.095466, -0.015609, 0.070674, -0.054111, -0.173109, 0.188892, -0.026932, 0.11464, 0.075534, 0.030624, 0.067166, -0.201038, 0.046984, -0.054548, 0.124389, 0.144125, 0.034729, 0.043451, 0.048749, 0.02461, -0.146757, 0.100706, -0.263584, 0.114075, 0.126867, -0.22103, -0.027086, -0.029948, -0.052871, -0.02295, 0.032356, -0.181802, -0.029113, 0.014992, 0.049748, 0.09877, -0.09292, 0.034369, -0.007608, -0.044502, 0.080764], [-0.029332, -0.105672, -0.105507, 0.04409, 0.072233, 0.030286, -0.12847, -0.080798, -0.004696, 0.00506, 0.070036, 0.075683, -0.033916, 0.071532, -0.074469, -0.059568, 0.091529, -0.009065, 0.112302, 0.114251, 0.076549, -0.021181, -0.102481, -0.134628, 0.058813, 0.117827, 0.094589, 0.050376, 0.074208, -0.005481, -0.117813, -0.147945, 0.038968, 0.080223, -0.045841, -0.10195, -0.014665, -0.104477, -0.059109, -0.080576, -0.00366, -0.103425, 0.000626, 0.05361, -0.014798, 0.071205, 0.026788, 0.030348, 0.004502, 0.093257, 0.011857, -0.022169, -0.08562, 0.154866, 0.150932, -0.00348, -0.019239, 0.149301, 0.036199, 0.021079, 0.041256, 0.018883, -0.129109, 0.03259], [0.1185, 0.141755, 0.044304, 0.325857, -0.005665, -0.152363, 0.105203, -0.135099, 0.217249, -0.08627, 0.038555, -0.219321, -0.161329, 0.06005, -0.135624, 0.027716, -0.083883, 0.207429, -0.052967, -0.007725, -0.068047, 0.144226, -0.104692, -0.218453, 0.025399, 0.045265, -0.105528, -0.115234, 0.089878, 0.177135, 0.041013, 0.083663, -0.193685, 0.027866, -0.07008, -0.012568, -0.031576, -0.002364, 0.106227, -0.045617, 0.078445, 0.194337, 0.025298, 0.203674, -0.130454, -0.100697, 0.083056, 0.222983, -0.007878, 0.040874, -0.037777, -0.176578, 0.096552, -0.123631, -0.114893, -0.037999, -0.076867, -0.032524, 0.238788, 0.070557, 0.058881, -0.129522, -0.034547, 0.231403], [-0.10434, 0.079894, -0.02077, -0.030928, 0.043059, -0.032013, 0.079921, 0.215408, 0.098468, 0.054513, 0.114255, 0.02548, 0.070066, 0.062576, 0.077202, 0.2727, 0.080026, 0.071176, -0.09735, 0.204537, -0.197011, 0.116813, 0.072256, 0.096388, -0.028297, -0.138025, -0.014603, 0.083659, 0.029398, -0.059589, 0.071897, 0.006758, -0.204207, -0.181453, -0.003359, 0.040691, -0.08321, 0.191727, -0.091504, 0.084751, -0.242624, 0.109278, -0.135191, -0.079264, 0.066911, 0.075852, 0.15751, -0.136919, -0.068781, -0.067398, -0.198659, 0.005617, 0.003417, 0.031574, 0.224379, 0.005018, 0.078418, 0.045212, 0.162667, 0.017868, -0.057919, -0.07131, -0.27206, 0.028967], [0.02821, -0.029638, 0.006478, -0.05979, -0.128643, 0.097038, -0.041501, 0.003577, -0.046744, 0.021363, 0.166063, -0.099936, -0.034163, 0.079551, 0.003761, 0.006532, 0.023321, -0.162354, 0.044311, -0.09772, 0.052316, -0.104764, -0.070826, 0.137227, 0.094865, 0.050181, 0.022863, 0.013058, 0.012721, 0.049078, -0.044087, 0.169949, -0.018688, -0.127389, -0.009999, -0.050397, -0.078723, -0.039862, 0.034366, -0.025483, -0.029026, 0.083694, 0.034033, -0.005078, 0.069512, -0.049201, -0.083536, 0.112656, -0.04908, 0.064304, -0.100057, 0.1314, -0.068902, 0.103528, 0.200103, 0.113428, -0.017043, -0.054541, 0.0678, -0.00733, -0.088295, -0.043348, -0.166139, -0.068998], [0.105417, 0.089162, 0.116684, 0.063358, 0.053807, -0.180593, 0.075021, -0.285453, 0.202223, -0.101038, -0.128347, -0.171785, -0.147646, -0.06441, 0.08286, -0.225492, 0.046631, 0.285512, 0.14555, 0.047423, -0.202106, 0.08033, 0.006158, 0.003628, -0.095289, -0.247808, -0.187247, -0.072479, 0.003099, 0.03055, -0.081997, 0.033272, -0.204195, -0.22535, -0.162476, -0.114666, -0.114609, -0.331978, 0.140379, -0.075868, -0.144221, 0.204937, 0.097734, 0.120764, -0.192557, 0.116446, 0.194081, 0.304155, -0.046738, 0.03219, -0.00171, -0.204437, 0.075016, -0.017123, -0.07795, 0.00798, -0.039274, 0.099114, 0.133817, 0.085062, 0.23533, -0.124078, -0.076702, -0.061699], [-0.071355, 0.047254, 0.030485, 0.053246, 0.041665, -0.080879, 0.058646, -0.093995, -0.093321, 0.00617, 0.095569, 0.038854, -0.053056, -0.107141, -0.111589, 0.129445, 0.066032, 0.118266, -0.093395, 0.006642, -0.173778, 0.079328, 0.087916, -0.057864, -0.000122, 0.004624, 0.01194, -0.0392, -0.058531, 0.074023, -0.126316, -0.082346, -0.01804, -0.107388, -0.160911, -0.031508, 0.034098, 0.08785, -0.062554, 0.059412, 0.007753, 0.048362, 0.282389, 0.041108, -0.076572, -0.129339, -0.08585, 0.072426, 0.008158, -0.016968, -0.150884, -0.036549, -0.016013, 0.026023, 0.122062, 0.029817, 0.002206, -0.153512, 0.009524, 0.01772, 0.012903, -0.128848, -0.186159, -0.124766], [-0.13438, 0.048022, 0.000218, 0.008743, 0.03357, 0.035125, -0.065476, -0.060903, 0.048827, -0.108548, 0.086129, -0.021501, 0.011591, 0.095879, -0.141803, -0.0367, -0.025777, 0.325039, -0.178827, 0.007311, -0.120929, 0.015755, 0.032024, -0.060159, 0.139555, -0.01545, 0.060603, -0.079945, -0.070674, 0.020357, -0.010481, 0.023416, 0.152229, 0.036731, 0.090814, 0.037151, -0.005235, 0.237783, -0.076266, -0.067351, -0.027836, -0.172794, -0.073266, -0.022787, -0.093691, -0.010541, -0.062556, -0.074661, -0.07133, 0.059946, 0.127018, 0.017023, -0.070223, 0.060028, -0.100764, 0.167003, 0.049429, -0.059708, -0.032057, -0.162291, -0.054277, 0.077277, 0.070862, 0.044641], [0.031065, 0.029733, 0.11461, 0.021035, 0.095193, -0.063191, -0.059979, -0.034473, -0.109923, -0.060249, -0.056167, 0.014858, 0.138267, -0.126111, 0.188544, -0.172915, 0.046432, -0.031034, -0.034204, 0.02986, -0.114533, -0.096542, 0.107132, 0.113506, 0.049309, -0.067097, -0.040731, 0.019685, -0.221369, 0.062516, -0.176324, 0.039305, -0.163069, -0.016684, -0.075934, -0.06275, 0.060413, 0.066181, -0.142104, 0.082841, 0.049543, 0.046906, -0.164748, 0.024726, -0.11998, -0.056403, -0.086899, 0.05964, -0.013614, 0.041731, -0.066193, -0.040918, 0.043077, 0.116394, 0.160429, -0.028219, 0.039116, -0.210043, -0.045193, 0.058165, -0.077243, 0.203835, 0.052941, -0.034307], [-0.038972, 0.054036, 0.063759, 0.070254, 0.001078, -0.231484, 0.176156, 0.051211, 0.032311, 0.036799, -0.062225, -0.101106, 0.081918, 0.029498, 0.025894, 0.035464, -0.090166, 0.157247, -0.055195, -0.107492, -0.048379, -0.039344, -0.062176, 0.114273, -0.067815, 0.012936, -0.018591, 0.056291, -0.085082, -0.038718, -0.018024, 0.082185, -0.039504, 0.019505, -0.082719, -0.03057, -0.033308, -0.172679, -0.043628, -0.019743, 0.049889, 0.032198, 0.121189, -0.056622, 0.026517, -0.032164, 0.000549, 0.099122, 0.149379, -0.066863, 0.056714, -0.00612, -0.060235, -0.162506, 0.075213, -0.000739, 0.045688, -0.190409, 0.071723, -0.094298, 0.082151, 0.083758, -0.046608, 0.031813], [0.133791, 0.09645, 0.146294, -0.047519, 0.025893, -0.210816, 0.106685, 0.147146, 0.086216, -0.216223, -0.048752, 0.030868, -0.051504, -0.023072, -0.142814, -0.255783, 0.104161, 0.079664, -0.030764, 0.164631, 0.056994, 0.235761, -0.24338, 0.086417, -0.104062, -0.217261, -0.048146, -0.041148, -0.008996, -0.291209, 0.067935, 0.179878, 0.068781, 0.134088, 0.078985, -0.0899, -0.031401, -0.07445, -0.279059, -0.049849, -0.163451, -0.171594, -0.082521, 0.118547, -0.233185, -0.067994, 0.081671, -0.075341, 0.012413, 0.062546, 0.065332, -0.157993, -0.068669, -0.156482, -0.067756, 0.023541, 0.236377, -0.023355, 0.201414, 0.047238, 0.153543, 0.106298, 0.063693, 0.238332], [0.201271, -0.082875, -0.053811, -0.039925, -0.124329, -0.36523, -0.123425, 0.122662, -0.099814, 0.001644, 0.034685, 0.018673, 0.11813, -0.092492, 0.050924, 0.245587, -0.108321, 0.096615, -0.099394, 0.006589, 0.365883, -0.113972, -0.031771, 0.059504, 0.078697, 0.416977, -0.021867, 0.038276, -0.059885, 0.050346, -0.114536, -0.105814, 0.11133, -0.051097, 0.086055, -0.174041, -0.056289, -0.097306, -0.160355, 0.039885, -0.060609, 0.014186, -0.050305, -0.365646, 0.145685, 0.048884, -0.124185, 0.079159, -0.035783, 0.191709, -0.273104, -0.02169, -0.254755, -0.019205, 0.077757, -0.114923, 0.021091, 0.044687, -0.121157, 0.057735, 0.222806, 0.102224, -0.153108, -0.115122], [-0.016011, -0.035549, 0.04978, -0.030447, -0.046906, -0.04392, 0.091602, 0.023738, 0.025979, -0.086123, -0.190481, -0.045961, -0.108788, 0.124057, 0.023836, 0.003618, 0.006599, -0.004382, 0.073533, 0.04818, 0.027386, 0.077625, -0.005374, -0.078185, 0.007556, 0.030143, 0.111766, -0.036061, 0.076941, -0.047973, 0.159448, 0.088059, 0.043712, 0.105099, -0.07255, 0.061355, -0.134838, 0.111959, 0.014668, 0.018115, -0.03983, -0.058259, -0.128917, 0.110365, -0.09603, -0.11694, -0.026086, -0.107735, -0.119773, 0.015297, -0.131683, 0.072222, -0.039077, -0.014072, 0.038651, -0.040399, 0.007727, 0.018117, 0.094859, -0.079274, -0.058287, -0.058093, 0.103143, 0.065649], [0.14936, 0.127447, -0.097433, 0.047407, -0.05065, -0.104363, 0.040956, 0.066689, 0.131211, -0.008646, -0.228825, -0.150012, -0.239402, 0.227899, -0.358128, 0.02144, -0.10978, 0.051986, 0.016969, -0.114568, 0.047977, -0.005717, -0.060366, -0.291395, 0.183931, -0.062697, 0.295244, -0.019309, 0.483146, -0.049182, 0.109436, -0.012784, 0.108388, -0.109563, -0.244849, -0.1116, -0.001972, -0.027732, -0.089136, -0.19291, 0.059806, -0.033034, 0.105043, -0.067552, 0.12693, 0.026147, 0.19883, 0.025066, -0.05182, 0.21878, 0.008799, 0.046669, 0.005881, -0.140062, 0.01222, 0.038913, -0.365579, -0.007378, 0.176527, -0.191783, 0.123379, -0.189432, -0.06822, 0.102081], [0.071515, -0.127245, 0.113136, 0.041864, -0.096917, -0.151655, 0.044605, -0.020206, 0.034512, 0.17199, -0.167272, -0.072454, 0.046314, 0.104611, -0.136037, 0.044415, 0.129617, 0.055524, -0.105597, 0.033476, -0.145982, -0.014775, 0.015467, -0.02147, 0.068067, -0.060466, 0.189454, 0.162387, 0.027066, 0.124525, -0.230901, 0.004364, -0.03363, 0.032316, 0.028232, 0.125365, -0.048713, 0.065641, 0.13313, -0.000309, -0.031287, 0.050519, -0.049251, 0.023321, -0.105213, 0.142375, 0.053173, 0.041796, 0.079632, -0.023601, -0.026905, -0.054546, -0.074348, -0.048519, 0.17486, 0.012545, -0.323038, 0.104899, -0.012183, 0.005406, 0.00062, -0.179198, -0.064366, -0.031586], [0.00561, -0.080422, 0.042778, 0.02516, 0.073917, 0.058217, -0.190522, -0.047535, -0.142896, -0.021823, -0.047039, 0.128519, 0.025133, -0.01512, -0.093218, -0.098488, -0.008958, -0.137087, 0.004798, -0.048227, -0.033752, -0.160495, -0.300567, 0.027847, -0.083185, -0.122785, 0.129827, -0.008862, 0.080904, 0.023772, -0.036125, -0.066919, 0.145793, -0.125153, 0.039773, -0.162746, -0.00491, -0.043482, 0.241375, -0.064597, -0.04275, 0.11657, -0.027508, -0.014227, 0.02587, 0.194843, -0.050374, -0.086982, 0.03066, -0.122327, 0.038435, 0.006965, 0.041777, -0.187561, -0.007978, -0.320548, 0.119251, -0.132292, 0.088276, 0.051008, 0.033449, 0.021507, -0.078336, -0.021187], [-0.015386, 0.123325, 0.051316, -0.053622, 0.26311, -0.075999, -0.022275, 0.195073, 0.094544, 0.170124, 0.10786, 0.163857, 0.110567, 0.019647, 0.024968, -0.087371, 0.126525, 0.07113, -0.148594, -0.049521, 0.075887, -0.108266, 0.175168, 0.194614, -0.130307, 0.009204, -0.283896, 0.066889, 0.065786, 0.026985, -0.054476, 0.120648, 0.253401, 0.228143, 0.102986, 0.073756, 0.133541, 0.000563, -0.178458, 0.087639, -0.178792, 0.018549, 0.003839, 0.054156, -0.024918, -0.010273, -0.01501, 0.013379, 0.119963, -0.036871, -0.166234, -0.171835, -0.12246, 0.163719, 0.016817, -0.148677, -0.025721, 0.0062, 0.123133, 0.146514, 0.011868, 0.210336, 0.094983, 0.045757], [0.055775, 0.059929, -0.093116, -0.128623, -0.112495, -0.156681, -0.148443, -0.06997, -0.079197, 0.074708, -0.097069, -0.07892, 0.016587, 0.069969, -0.04741, 0.012378, -0.134611, 0.036026, -0.120953, 0.11805, -0.093712, -0.210853, 0.093806, -0.162581, 0.050989, -0.245569, 0.061737, -0.004026, -0.018651, 0.003716, -0.132367, -0.045627, -0.156123, -0.224357, -0.186716, 0.027984, -0.031733, -0.114882, -0.11506, 0.008023, 0.037228, -0.11257, -0.07855, -0.041725, -0.191334, 0.009631, 0.058391, -0.093596, -0.070769, 0.015036, 0.067431, -0.106894, -0.017115, -0.180848, 0.009358, -0.108942, 0.040037, -0.098863, -0.087945, -0.020651, -0.144559, -0.107037, -0.057847, -0.057116], [-0.043829, -0.135852, 0.128497, 0.096492, 0.156569, 0.269973, -0.032509, 0.108003, -0.064141, 0.001467, -0.025645, -0.126664, 0.111326, -0.097624, 0.089364, 0.113021, 0.106368, 0.107237, -0.017595, -0.051504, 0.081467, -0.216409, 0.194374, 0.081284, -0.238711, -0.003892, -0.158994, 0.20606, 0.092989, 0.034994, -0.192074, -0.029334, -0.014621, -0.103641, 0.026519, 0.087893, -0.039517, 0.286393, 0.070044, 0.105298, 0.169296, 0.082282, 0.05439, -0.081596, 0.119182, -0.226022, 0.049372, 0.01452, -0.217138, 0.039139, 0.112059, 0.175218, -0.106527, 0.28489, 0.050836, 0.037839, -0.245669, -0.057906, -0.069406, 0.005489, 0.069936, -0.095624, 0.044942, -0.11112], [0.08752, -0.092096, 0.016903, -0.054409, -0.044802, -0.059631, -0.215432, 0.002753, -0.061902, 0.145342, 0.0934, 0.133598, 0.100471, 0.007828, 0.020347, 0.037668, 0.023144, -0.14185, -0.017176, -0.036729, 0.194826, -0.081092, 0.004266, -0.030982, -0.097752, 0.024634, -0.104429, -0.030772, 0.016386, -0.151473, -0.43995, -0.261614, 0.114729, 0.135142, 0.073353, -0.072452, -0.076068, -0.057375, 0.027219, -0.140599, -0.125449, -0.084667, 0.098929, -0.243643, -0.07764, -0.018444, -0.136385, 0.075023, 0.181076, -0.154758, 0.049873, -0.183773, -0.211051, 0.061712, 0.113461, -0.139269, -0.193302, 0.122495, -0.068809, 0.119136, -0.218873, -0.06453, 0.031136, -0.203134], [0.103309, -0.089632, 0.131068, -0.088026, -0.173589, -0.136716, -0.215953, 0.103046, 0.080303, 0.075245, -0.048572, -0.104593, -0.051011, -0.055264, -0.119029, -0.059557, -0.004779, -0.288142, 0.117075, 0.044664, 0.153966, -0.069857, -0.021094, 0.014836, 0.154747, 0.069299, 0.120082, 0.029344, -0.036169, 0.061106, -0.047922, 0.096908, 0.102394, 0.042443, -0.05057, -0.11535, -0.03412, -0.222574, 0.045508, 0.024353, 0.049693, 0.049352, -0.147457, 0.178721, 0.087588, 0.182608, -0.005959, -0.108292, 0.066079, -0.153266, -0.150265, -0.067964, 0.036837, -0.002851, 0.103885, -0.155015, 0.167203, 0.029834, -0.058385, 0.113859, -0.116904, 0.117466, -0.161896, -0.070104], [0.120414, 0.066898, 0.003256, 0.036297, 0.060026, 0.024761, 0.205189, 0.011388, 0.107486, -0.050087, 0.045224, 0.194795, -0.051977, 0.135642, 0.030496, 0.111168, 0.132796, 0.132289, 0.03586, -0.209418, -0.084515, -0.105236, 0.102789, -0.033626, -0.264148, 0.020196, -0.312688, -0.048181, 0.09457, -0.016007, -0.051595, -0.099847, 0.118378, 0.059444, 0.156379, 0.05756, -0.058848, 0.093686, 0.041704, 0.153996, -0.120003, -0.092194, -0.036555, -0.107228, 0.047037, -0.060085, 0.009274, 0.138817, -0.12313, 0.033932, 0.104894, 0.01921, -0.190797, 0.177661, -0.078336, -0.11932, -0.238944, 0.043842, -0.020213, -0.070361, -0.0114, 0.082587, 0.081248, 0.164337], [0.091764, 0.024933, 0.122666, 0.186115, 0.287051, 0.409569, -0.103501, 0.003912, -0.105675, 0.319629, -0.085445, 0.247147, 0.120617, 0.220483, 0.042914, 0.215181, 0.264624, -0.036194, -0.134302, -0.077682, 0.152192, 0.09605, 0.102959, 0.224047, -0.050965, -0.008854, -0.300753, 0.237392, 0.132135, 0.092822, 0.024717, 0.104749, 0.126015, 0.140725, 0.239759, 0.069412, 0.344076, 0.08911, -0.101181, 0.173741, -0.001506, -0.009305, -0.009167, 0.119785, -0.025281, 0.171521, 0.128691, -0.064074, 0.158225, -0.035491, -0.130529, 0.049413, -0.068445, 0.347087, 0.10392, -0.028873, -0.158064, 0.104429, 0.000633, 0.028416, 0.142464, 0.030914, -0.022615, 0.141067], [0.355773, 0.055875, -0.044867, 0.080992, 0.12688, 0.010562, 0.181441, 0.157831, 0.20483, -0.080586, -0.024349, 0.125252, 0.093735, 0.034597, 0.157085, -0.071856, -0.043918, 0.125948, 0.014724, -0.106353, 0.020111, 0.021321, 0.031643, -0.186081, -0.222824, -0.139765, -0.279557, -0.231652, -0.032575, 0.116905, -0.060049, 0.215337, 0.009261, -0.203761, -0.161162, 0.050762, 0.086664, -0.179429, 0.06668, 0.020396, 0.093808, 0.294971, 0.05293, 0.036337, 0.161695, -0.143613, -0.054068, 0.346617, -0.089495, 0.049894, 0.208898, 0.176012, -0.06748, -0.014251, -0.161717, 0.169954, -0.287207, -0.031933, -0.044891, 0.086885, 0.275016, -0.143167, 0.181912, 0.352755], [0.014056, 0.143281, 0.072842, 0.067714, 0.065368, 0.140079, 0.047649, 0.222971, -0.009626, 0.025922, -0.031369, 0.267646, 0.02601, 0.219156, 0.092105, 0.1556, 0.189556, 0.192348, -0.0074, 0.045915, 0.001381, -0.015939, 0.15761, -0.035516, -0.021811, 0.03588, -0.254298, 0.275249, 0.218342, 0.284369, 0.138326, 0.148166, 0.068749, -0.067695, 0.024317, 0.074041, -0.029609, 0.256732, -0.215881, 0.229164, 0.048853, 0.032642, -0.001745, 0.073574, 0.075143, 0.034538, -0.017028, 0.030187, 0.112876, 0.410351, -0.026438, 0.006636, -0.008196, 0.398895, -0.034753, -0.035016, 0.020652, 0.028995, 0.06072, 0.15577, 0.102745, 0.094711, -0.005006, 0.103514], [0.190988, 0.225876, 0.023129, 0.137681, -0.002362, 0.088457, 0.368301, 0.0199, 0.325081, -0.109163, 0.11997, 0.059418, 0.036675, 0.018907, 0.058492, -0.036002, -0.080535, 0.206464, 0.131004, 0.125078, -0.183818, -0.052762, -0.097073, -0.088673, -0.222267, 0.030082, -0.123201, -0.239596, -0.09138, 0.155654, 0.144349, 0.250482, -0.142957, 0.046604, -0.097805, -0.004119, -0.043041, 0.223053, 0.075155, 0.103565, 0.00563, 0.296112, -0.128341, 0.241428, 0.252901, -0.201694, 0.091064, 0.138172, -0.14514, 0.232376, 0.031193, 0.006796, 0.11126, -0.020422, -0.181913, -0.105588, -0.053506, 0.025744, 0.189058, -0.039284, 0.167421, -0.235887, 0.079511, 0.247374], [0.063409, 0.122155, 0.045186, -0.214719, -0.256851, -0.123536, 0.135216, 0.016413, 0.085015, -0.288697, -0.079694, -0.045541, -0.163705, 0.147933, -0.050996, -0.156747, -0.107916, -0.023336, 0.23264, -0.142707, -0.072538, -0.050542, 0.050985, -0.079311, -0.08243, -0.26136, -0.155366, -0.206786, 0.230067, 0.092011, 0.126305, -0.047854, -0.195526, -0.262026, -0.167056, -0.112268, 0.019318, 0.099664, 0.067398, -0.010063, -0.221074, 0.012442, -0.200575, 0.004734, 0.198369, -0.244754, 0.138205, -0.02779, -0.158491, 0.176236, 0.142517, -0.297983, -0.030487, -0.231822, -0.069125, -0.087311, -0.197824, 0.07061, 0.029136, -0.041558, -0.104667, -0.078962, -0.091625, 0.174532], [-0.161063, -0.198605, 0.003581, 0.00818, -0.150074, -0.050686, -0.100972, -0.068042, -0.087299, -0.150767, 0.10833, -0.189059, 0.04707, -0.167819, -0.143452, -0.139639, -0.196354, 0.048255, -0.16766, -0.031251, 0.060765, 0.169056, 0.019418, -0.10545, 0.140529, -0.042527, 0.211431, 0.104633, -0.067228, -0.122339, 0.091726, -0.084251, 0.139919, 0.206796, -0.081801, -0.002763, -0.063379, 0.024329, -0.041806, 0.010405, -0.013014, -0.139158, -0.023241, -0.108313, -0.173972, 0.120689, -0.167859, -0.14096, -0.049126, -0.255251, 0.033308, 0.076987, -0.024278, -0.100736, -0.055993, -0.096293, 0.182777, -0.118889, -0.142295, -0.108898, -0.148058, -0.100557, 0.08107, -0.121296], [-0.154477, -0.100766, -0.011946, -0.069527, 0.060754, 0.104064, 0.026739, 0.09767, -0.010027, 0.003371, 0.198078, -0.052921, -0.039337, -0.021796, 0.139507, -0.03973, -0.07823, 0.088364, -0.164203, -0.060024, -0.18046, -0.100363, 0.119423, 0.091546, -0.082649, -0.004232, -0.026429, 0.070908, -0.097222, -0.244094, 0.001381, -0.011006, 0.022509, 0.020512, 0.074233, -0.052334, -0.226897, 0.246732, -0.270306, 0.040094, 0.003104, -0.23453, 0.14328, -0.129231, -0.142942, 0.00512, -0.08226, -0.048443, -0.075978, -0.123847, -0.019005, 0.002929, -0.142864, -0.172547, 0.010162, 0.100807, -0.084515, -0.038533, -0.093821, -0.04684, 0.066437, -0.061506, -0.041346, 0.026521], [-0.115453, -0.065699, -0.077426, 0.127798, -0.104053, -0.007145, -0.072576, -0.132485, -0.010818, -0.038024, 0.017464, -0.21804, -0.091805, -0.208185, -0.223656, -0.031525, -0.10557, -0.141656, -0.12266, -0.040555, -0.088293, 0.133736, -0.079275, -0.087146, 0.090714, -0.045262, 0.173949, -0.151306, -0.015974, 0.173128, 0.045384, -0.162615, -0.203556, -0.074852, -0.18125, -0.141366, -0.174412, 0.007791, 0.021931, 0.060794, 0.184408, 0.04001, 0.093899, 0.149252, 0.010232, 0.005562, -0.10276, 0.074342, -0.04366, -0.140708, 0.064208, 0.136719, 0.160394, -0.251914, -0.102365, 0.160128, 0.05145, -0.19969, -0.004088, -0.130246, 0.052406, -0.004101, 0.074633, -0.207565], [0.022129, 0.230968, 0.117251, -0.148016, 0.271032, -0.022027, 0.070698, -0.00136, 0.144874, 0.105052, -0.173771, -0.039317, -0.132599, 0.151769, -0.004804, 0.007186, 0.2174, 0.07785, 0.207396, 0.018035, -0.291427, 0.059253, -0.12501, -0.012139, -0.178172, -0.087871, -0.337289, 0.179813, 0.237808, 0.210843, 0.220111, 0.186122, -0.05955, -0.114896, 0.058684, -0.002078, 0.078035, -0.082209, -0.157354, -0.108627, 0.034105, -0.03008, -0.156869, 0.240464, 0.121256, 0.283331, 0.048887, -0.097761, 0.21786, 0.293166, 0.086352, -0.078481, 0.19078, 0.111343, 0.041954, -0.104543, 0.080513, 0.14961, 0.215889, -0.09288, 0.007327, 0.106757, -0.14399, 0.261226], [0.037979, 0.049581, -0.007039, 0.21884, 0.219592, 0.095722, -0.003119, 0.07322, -0.120522, -0.006174, 0.088754, 0.028906, 0.109141, -0.15953, 0.031792, 0.028896, 0.04119, 0.057768, 1.2e-05, 0.107816, 0.091144, 0.215769, 0.093007, 0.042826, 0.23605, 0.100942, 0.205168, 0.026188, -0.005946, 0.017948, 0.128231, -0.059014, 0.164248, 0.07682, 0.034627, 0.04382, 0.139758, -0.040211, 0.016481, 0.114596, 0.168715, -0.015232, 0.081964, -0.09234, 0.056259, 0.014867, -0.156395, 0.014517, 0.092146, -0.060735, -0.02247, 0.291753, -0.116149, 0.03355, -0.010469, 0.06611, -0.056264, 0.009508, -0.082305, 0.094499, 0.018572, -0.092495, 0.186505, -0.106119]], [0.107508, -0.110564, -0.010966, -0.162276, -0.140788, -0.187936, 0.05751, -0.041428, -0.098358, 0.090421, 0.07477, 0.157739, -0.117256, 0.047302, 0.10988, -0.068345, 0.026868, -0.078468, -0.005226, -0.136069, -0.037818, -0.256489, 0.043688, -0.054132, -0.175778, -0.117774, 0.01425, -0.105267, 0.057897, -0.066209, -0.21452, 0.038547, -0.010696, -0.104979, 0.136203, -0.102127, 0.051373, 0.066812, -0.116601, -0.122747, -0.04451, -0.035252, 0.074005, -0.021555, 0.008939, 0.023724, 0.002212, -0.160312, -0.052336, -0.068605, 0.062035, -0.276644, -0.164706, -0.144092, -0.034555, 0.057268, -0.157183, 0.030793, -0.035615, 0.100525, -0.185708, 0.030753, 0.018088, -0.112724]),
    ([[0.086004, -0.026513, 0.010593, 0.069014, -0.008799, -0.136986, 0.046195, -0.061395, -0.045075, 0.040014, -0.045507, -0.027353, -0.010383, 0.003415, 0.116538, -0.038872, 0.010211, -0.044279, 0.137632, 0.107141, 0.017347, -0.110276, 0.051092, 0.082694, 0.033991, 0.094844, 0.066681, -0.027098, 0.057027, -0.130939, -0.071935, 0.089399], [0.011127, 0.100934, 0.024014, 0.009584, -0.076731, 0.063526, 0.0158, 0.158261, -0.062782, 0.103892, 0.013337, 0.012421, 0.017902, -0.079194, -0.006125, 0.122844, 0.085819, -0.162481, 0.10559, 0.088788, -0.170974, 0.129976, -0.103412, 0.021938, 0.011588, -0.001876, 0.13602, -0.009015, -0.020395, -0.04801, -0.119951, -0.083609], [0.069063, -0.065064, 0.098902, -0.024163, -0.106756, -0.00015, 0.051224, 0.094142, 0.049572, 0.037635, 0.051344, 0.033727, -0.038394, 0.001083, 0.04778, -0.038608, 0.097207, 0.064384, 0.121642, -0.034941, -0.07891, 0.068196, 0.094793, 0.106887, -0.08652, 0.01334, -0.006268, -0.050564, 0.030776, 0.081536, 0.104012, -0.009039], [-0.007391, 0.14795, 0.133776, 0.046867, 0.00676, 0.122057, -0.120165, 0.081875, -0.205149, 0.118182, 0.042148, 0.012042, 0.008178, -0.040472, 0.040165, 0.091536, -0.167041, 0.089809, 0.030487, -0.006891, -0.023605, 0.051635, -0.001365, -0.00893, -0.093401, -0.012905, 0.075898, -0.046207, -0.075358, 0.001762, -0.022498, 0.075472], [0.03444, 0.149068, -0.079632, 0.068301, -0.206371, 0.107099, 0.1436, -0.161068, 0.141816, -0.138041, 0.164733, 0.069595, 0.013166, -0.039256, -0.090325, -0.02944, 0.013174, 0.065779, -0.022246, 0.10686, -0.113452, -0.101372, 0.124872, -0.123576, 0.038554, -0.091266, -0.195653, 0.022932, 0.13676, 0.103293, 0.162807, 0.014619], [-0.016412, 0.139021, -0.114137, 0.003164, -0.081567, 0.03245, 0.186011, -0.032474, 0.033738, 0.002804, 0.161936, 0.0408, 0.107467, -0.117919, 0.055418, -0.060575, 0.148525, 0.060996, -0.0682, 0.037906, -0.080218, 0.100427, 0.066734, 0.262836, 0.226025, 0.134381, 0.048517, 0.073409, -0.01424, 0.236214, 0.1598, -0.067501], [0.076319, -0.072569, 0.055603, 0.078515, 0.027056, 0.036018, 0.046998, 0.083835, -0.103611, -0.038897, -0.158382, -0.090263, -0.001615, 0.022072, 0.024508, 0.088289, 0.063978, -0.096213, 0.022425, -0.134276, 0.00503, -0.043968, -0.055794, 0.136703, -0.178636, 0.113034, 0.035812, -0.137637, 0.028725, -0.029314, -0.109437, 0.097822], [0.044229, 0.098104, 0.058708, 0.11808, -0.028361, -0.007832, 0.14411, 0.111024, 0.103517, 0.112777, 0.076777, 0.073785, 0.090646, -0.024884, -0.027508, 0.075628, 0.084697, 0.021376, 0.159543, 0.090592, -0.085239, 0.062818, 0.084886, 0.238108, 0.186066, 0.201378, 0.117063, 0.00392, 0.085947, 0.114879, 0.102018, -0.11656], [-0.001498, 0.01296, 0.045113, 0.102637, 0.023001, -0.003409, 0.025756, -0.020506, -0.06391, 0.119092, -0.02577, -0.035228, 0.024653, -0.063834, 0.078465, 0.014949, 0.07117, 0.053904, 0.029305, 0.011581, -0.173402, 0.03246, 0.002072, 0.088873, -0.126191, 0.100926, 0.145226, -0.000248, -0.080565, -0.094678, 0.044811, -0.014945], [0.019438, 0.005052, -0.033487, -0.027395, -0.06193, 0.155654, 0.069831, 0.038869, 0.107538, -0.012634, 0.090958, 0.124592, -0.030723, 0.040911, -0.012278, 0.078382, 0.089355, 0.156366, 0.083552, 0.056386, 0.079964, -0.077707, 0.114303, -0.181826, 0.050205, -0.080737, -0.074353, -0.067479, 0.059641, 0.061988, -0.01285, -0.032331], [-0.040579, 0.134669, 0.116926, -0.046573, 0.055023, -0.192101, 0.007194, -0.090592, 0.139519, -0.046125, 0.001741, 0.088028, -0.132671, -0.078307, -0.053274, -0.168161, 0.087465, 0.110861, -0.046367, 0.097207, -0.015767, -0.105548, -0.045279, -0.021944, 0.079915, -0.053912, -0.068183, -0.027336, 0.093929, -0.046488, -0.037835, 0.062069], [-0.144444, -0.056437, 0.00628, -0.028255, -0.075282, 0.038395, 0.003183, 0.006712, 0.107093, -0.175584, 0.081727, 0.093532, 0.031907, 0.014465, -0.026971, -0.108108, 0.039637, -0.005168, -0.067357, -9.3e-05, -0.08238, -0.057048, -0.020231, -0.203413, -0.005222, 0.028627, -0.082392, -0.030324, 0.054698, 0.019459, 0.110703, -0.081339], [0.044531, 0.13114, 0.154438, -0.101649, 0.033212, 0.029087, 0.03303, -0.082195, 0.12968, 0.037595, 0.014605, 0.049043, 0.02261, 0.041404, 0.008675, -0.143959, 0.126562, -0.040098, -0.099566, -0.002767, -0.096641, -0.100087, -0.015299, -0.023531, 0.103531, 0.018046, 0.00344, 0.019432, 0.11071, 0.110548, -0.013321, 0.046954], [0.051805, 0.051229, -0.212527, 0.007225, -0.00519, -0.04943, -0.217581, 0.121475, -0.106305, -0.004351, 0.056328, 0.023487, 0.099753, -0.109656, -0.036105, -0.02893, -0.15679, 0.023235, 0.133206, -0.096264, -0.020878, -0.020094, -0.044921, 0.051328, -0.129338, -0.023114, 0.117499, -0.059987, 0.065308, -0.221238, 0.080669, -0.141481], [-0.103769, 0.100288, 0.131873, -0.08658, -0.031225, 0.109198, 0.104706, -0.06148, 0.136261, -0.153899, 0.061485, 0.080465, 0.044812, 0.062228, 0.014804, -0.157315, 0.025185, -0.068341, -0.11148, -0.007181, -0.106056, -0.001893, 0.049887, -0.340327, 0.029308, -0.150889, -0.137957, -0.018701, 0.127347, 0.086565, -0.032711, 0.057075], [0.093044, 0.091821, 0.014175, 0.014994, 0.067447, -0.072275, 0.026168, 0.10635, 0.111818, 0.072129, 0.136653, 0.000833, 0.052559, 0.110663, 0.031681, 0.0135, -0.017727, 0.063841, -0.022602, 0.019771, -0.083284, -0.027864, 0.139028, 0.174554, 0.060587, 0.098598, 0.100254, -0.08938, 0.160667, 0.110663, 0.037649, -0.131354], [0.011822, 0.011508, -0.135416, 0.076223, -0.12356, 0.064286, 0.072579, -0.084624, 0.108362, 0.000304, 0.082995, 0.097037, 0.04215, -0.011957, -0.039806, 0.043535, 0.126428, -0.027093, -0.078969, -0.055067, -0.036512, 0.054231, 0.009319, -0.040002, -0.030377, -0.046109, 0.049298, -0.019996, 0.135279, 0.130338, 0.068673, 0.000898], [0.079419, -0.019623, 0.172558, -0.028475, -0.076543, -0.121237, 0.130095, 0.196341, -0.191495, 0.031126, -0.117459, -0.010583, 0.054515, 0.172367, 0.088991, -0.007881, 0.039425, -0.132614, 0.137771, -0.17575, -0.062935, 0.186589, -0.104818, 0.152219, -0.191739, -0.016607, 0.030739, 0.071311, 0.001445, 0.004368, 0.004815, 0.012734], [-0.113162, -0.118232, -0.023511, -0.016738, -0.144046, -0.094397, 0.013215, 0.051155, -0.038309, 0.019474, 0.021308, -0.075006, 0.135533, -0.058704, 0.092176, 0.152388, 0.019989, -0.009489, 0.091249, 0.008044, 0.031248, 0.105243, 0.08626, -0.025094, -0.118297, 0.006787, 0.103956, 0.138392, -0.021823, -0.088337, -0.10418, -0.077326], [0.073704, -0.009724, 0.095664, 0.118484, 0.073686, 0.148012, 0.053213, -0.060102, -0.09886, -0.014428, 0.100283, 0.00734, 0.108885, -0.023914, 0.089423, 0.033815, 0.022413, 0.081325, 0.046924, 0.047878, -0.005747, 0.059755, -0.029584, 0.079829, 0.109882, -0.033976, 0.114161, -0.06646, -0.144497, 0.05735, -0.031806, 0.155368], [-0.111285, 0.051426, -0.22396, -0.154678, 0.005254, 0.146676, 0.030522, -0.083193, 0.081772, -0.085454, 0.107314, 0.114346, 0.073403, -0.173355, -0.097449, -0.073079, -0.021254, 0.186201, -0.108887, 0.013157, 0.088652, -0.144788, 0.145768, -0.113652, 0.129981, -0.059953, -0.047015, -0.046216, 0.048883, 0.152222, 0.084523, -0.073588], [0.049409, -0.121086, 0.100057, 0.16652, -0.025706, 0.086502, 0.020807, 0.190404, -0.157144, 0.162998, -0.17271, -0.092073, 0.112341, -0.006216, 0.082224, 0.118805, -0.024303, 3.7e-05, 0.038979, -0.055657, 0.046838, 0.098699, 0.013673, 0.191524, -0.083385, 0.064735, -0.002443, 0.180264, -0.03814, -0.003058, -0.117815, -0.056313], [-0.202487, 0.031018, -0.06288, -0.126155, -0.016192, 0.012707, 0.093572, -0.049896, -0.033828, 0.003919, 0.067782, -0.039828, -0.139278, -0.006325, -0.090583, 0.067627, 0.050944, -0.104064, -0.140465, 0.072025, 0.131693, -0.140452, 0.074016, -0.156052, 0.036181, -0.072437, -0.052208, -0.158065, 0.102861, -0.027007, 0.014844, -0.058507], [-0.076464, 0.09888, 0.093026, 0.060652, -0.049204, 0.181658, 0.012175, 0.048287, 0.110953, -0.05807, 0.041219, 0.000437, -0.046774, 0.07871, 0.029431, -0.080839, 0.093919, 0.025873, 0.009497, 0.02664, 0.033862, -0.01442, 0.065675, -0.163015, -0.05973, -0.160747, -0.258254, 0.122104, 0.051411, 0.011634, -0.003409, -0.032291], [-0.021876, 0.094448, 0.045103, 0.017861, 0.042887, 0.028245, -0.055319, -0.184578, -0.0823, -0.120163, -0.125732, -0.007916, -0.049648, 0.038808, -0.126249, -0.093673, 0.030676, 0.091999, -0.064034, -0.023116, 0.069609, -0.219121, 0.069804, -0.146823, -0.219576, -0.127983, -0.026917, 0.119715, 0.036812, -0.038697, 0.056561, 0.111356], [-0.103972, -0.013293, 0.086896, -0.098017, 0.001362, -0.010416, 0.13041, -0.162622, -0.01754, 0.036677, -0.024184, 0.104636, 0.010469, -0.027114, -0.082777, -0.091779, 0.118571, 0.142453, -0.109158, 0.109256, 0.071097, -0.075386, -0.00836, -0.271716, 0.081157, -0.053413, -0.102287, 0.096352, 0.131975, 0.117786, 0.14061, 0.04296], [-0.107938, 0.110887, -0.068306, -0.178821, 0.083402, -0.027159, -0.052636, -0.115186, -0.071039, -0.195808, -0.005304, 0.073764, -0.082624, -0.063048, -0.053389, -0.264538, 0.081271, 0.029406, -0.03615, -0.059237, 0.166175, -0.195198, 0.040202, -0.435428, 0.088226, -0.370924, 0.019178, -0.190337, 0.116127, 0.026298, 0.087311, 0.0739], [0.009981, 0.068211, -0.239215, -0.000199, 0.043913, 0.106726, -0.008511, -0.008012, 0.087845, -0.031653, 0.046142, 0.069618, -0.08829, 0.046888, -0.08496, 0.112724, 0.042906, -0.006477, -0.005755, 0.127662, -0.017265, 0.019328, 0.117529, 0.024763, 0.081381, 0.211231, 0.007029, 0.008757, 0.070088, 0.133398, -0.012884, -0.051518], [-0.0642, 0.026943, -0.04821, -0.03792, 0.113085, -0.105245, -0.209076, 0.103651, -0.058172, 0.077553, 0.06994, 0.051493, 0.000662, -0.009048, -0.039981, -0.049385, -0.165789, 0.053539, 0.056755, 0.074402, 0.035476, -0.015168, -0.07007, 0.011423, -0.224768, 0.108303, -0.028128, 0.035952, -0.008199, -0.306694, -0.080596, -0.097875], [0.219604, 0.036915, 0.009673, 0.098761, 0.149985, 0.153104, 0.078875, 0.152357, 0.00103, 0.201883, 0.046767, 0.021327, -0.110051, -0.016247, 0.122448, 0.071323, 0.075177, 0.114047, 0.040024, 0.100282, -0.037026, 0.027857, 0.028244, -0.082058, -0.020489, 0.124544, 0.054902, -0.072991, -0.041755, 0.000718, -0.03418, 0.103794], [0.106861, -0.128923, 0.199084, 0.212854, 0.073117, -0.200505, 0.038081, 0.042897, -0.140065, 0.175036, -0.211335, -0.059037, 0.10136, -0.143561, 0.127085, 0.015017, 0.003322, -0.054, 0.019458, 0.051429, -0.148163, 0.109848, -0.070357, 0.199145, -0.038844, 0.167573, 0.014511, 0.220436, 0.01072, -0.140057, -0.079829, -0.048084], [0.040875, -0.067612, -0.001209, -0.027533, 0.057937, 0.061439, 0.054046, -0.03883, -0.022732, 0.045612, -0.034991, -0.049915, 0.094655, -0.131658, 0.114048, 0.103088, 0.019539, -0.087558, 0.002402, -0.018846, -0.112222, -0.034911, -0.022944, 0.002826, -0.127879, 0.014091, 0.112555, -0.082623, -0.033079, -0.008104, -0.011936, -0.088948], [-0.115363, 0.04994, -0.265824, -0.071579, 0.007357, 0.028508, -0.058929, -0.212886, 0.012029, -0.050216, 0.039075, 0.058768, 0.008629, -0.143998, 0.014063, -0.048765, -0.063424, -0.048225, 0.005529, -0.116594, -0.105526, -0.14799, -0.045956, -0.151003, -0.00174, -0.077694, -0.034475, 0.004573, -0.052292, -0.030997, 0.046166, -0.190403], [-0.0229, 0.137846, -0.197211, -0.025565, -0.135511, -0.035324, -0.034573, 0.03364, 0.16549, -0.143709, 0.081567, 0.095671, 8e-05, -0.049985, -0.015472, -0.098159, 0.042633, 0.089766, -0.067165, -0.05963, 0.037273, 0.109274, -0.063319, 0.078543, -0.001044, 0.114191, 0.048642, -0.197532, 0.108904, 0.065086, 0.097566, -0.097591], [-0.233071, -0.031001, -0.067302, -0.084422, -0.02951, -0.01422, 0.08146, -0.045643, 0.101707, -0.137465, 0.136835, 0.129308, -0.026976, 0.00145, -0.156931, -0.182579, -0.039251, 0.128018, -0.043808, -0.04587, -0.056154, -0.005489, 0.045605, -0.072484, -0.064084, -0.144454, -0.067346, -0.074085, 0.142866, 0.065207, 0.103146, -0.095006], [-0.031265, 0.103299, -0.126469, -0.055592, -0.154093, -0.004101, 0.007213, 0.008983, 0.056037, 0.087113, 0.082579, 0.00194, -0.013071, 0.019644, -0.074439, -0.017162, -0.03228, -0.01136, -0.044221, -0.034819, 0.007393, -0.045797, 0.112046, 0.145761, -0.000558, 0.007281, 0.078376, 0.17404, -0.003218, 0.120058, 0.072066, -0.051297], [-0.080885, 0.10152, -0.022697, 0.113029, -0.003439, 0.166777, 0.050253, -0.038642, 0.066773, -0.018944, 0.068816, 0.044935, 0.045881, -0.059331, 0.053089, 0.035341, -0.055483, 0.07022, 0.043441, -0.074244, -0.140539, -0.069838, 0.026343, 0.088872, 0.018099, 0.0998, 0.05441, 0.072796, 0.075266, 0.106597, 0.07207, 0.111237], [0.041782, 0.077706, -0.208761, -0.124083, -0.261056, -0.039223, -0.007629, 0.130184, -0.026538, -0.11037, 0.124118, -0.05375, 0.083735, 0.054816, -0.072596, 0.109563, 0.069558, 0.048666, -0.003374, 0.097906, -0.069872, 0.024819, 0.020273, -0.07763, 0.220079, -0.004383, 0.089291, 0.041508, 0.109318, 0.135663, -0.00469, 0.021562], [0.037375, -0.00638, 0.113904, 0.162621, -0.045426, -0.071009, -0.013734, 0.123254, 0.002102, 0.131565, -0.083281, 0.106762, -0.032696, 0.056123, 0.197523, 0.045822, 0.036398, -0.001991, 0.119156, 0.035465, 0.032882, -0.02727, 0.046004, 0.052007, -0.334588, 0.155689, 0.018443, -0.003815, -0.06472, -0.116085, 0.032306, -0.057356], [-0.090501, 0.095692, 0.057711, -0.018364, 0.045071, 0.139334, 0.107119, -0.0916, 0.081456, -0.047479, 0.034086, 0.029744, 0.071669, 0.018632, 0.021514, -0.035457, 0.049683, 0.061673, 0.058323, -0.015909, 0.015726, 0.030165, -0.021944, 0.10822, -0.013613, -0.055829, 0.07355, -0.044483, 0.010918, 0.149222, -0.007417, 0.064342], [0.209884, 0.041835, -0.006134, 0.084116, -0.251499, -0.062268, 0.076172, 0.023379, -0.023943, 0.124314, -0.000362, 0.06164, -0.027352, -0.002711, 0.057105, -0.037684, -0.047498, 0.041273, -0.063935, 0.040341, 0.05996, -0.02915, 0.091828, -0.082006, 0.180683, -0.105732, 0.028546, 0.061245, 0.063457, 0.055695, -0.038785, 0.129498], [0.070621, -0.114451, 0.062401, 0.092511, -0.0255, -0.050104, 0.01644, 0.125938, 0.127192, -0.020182, -0.030354, -0.104645, -0.067634, -0.082243, 0.157725, 0.012054, 0.122524, -0.011471, 0.072361, 0.013577, -0.063159, 0.038227, -0.014973, 0.061838, 0.109856, -0.002539, -0.014762, -0.050191, 0.084868, 0.090258, -0.022367, 0.036601], [-0.046652, -0.101064, -0.03866, -0.088304, 0.094026, -0.162929, -0.057343, 0.049702, -0.101058, 0.025198, -0.054727, -0.00309, 0.044961, -0.093768, 0.063801, 0.016367, 0.050179, -0.10698, -0.060974, -0.088139, 0.214163, -0.063462, -0.040275, 0.034427, -0.006172, 0.082247, -0.115187, -0.084738, -0.070244, -0.004736, -0.062679, 0.001833], [0.255113, -0.063215, 0.069613, -0.019295, -0.085368, 0.120959, -0.050473, 0.128812, -0.066868, 0.137708, 0.07947, 0.096133, -0.053262, 0.025804, 0.085362, 0.005302, -0.016005, 0.099351, 0.091259, 0.082293, 0.021403, -0.036092, 0.087482, 0.225753, 0.094041, 0.007708, 0.093785, -0.009847, -0.023403, 0.05158, 0.091171, 0.058983], [-0.011139, 0.008231, -0.015037, 0.068912, -0.204759, -0.133376, 0.080987, 0.100328, 0.025336, 0.107085, -0.029841, -0.053706, 0.052207, -0.002056, 0.155812, 0.108948, 0.013909, 0.003455, 0.158674, 0.058985, -0.003662, 0.01975, 0.03414, -0.014794, 0.162134, 0.065629, 0.155137, -0.003448, 0.067498, -0.036587, 0.082626, -0.038966], [-0.192607, 0.002867, -0.032217, -0.014929, 0.074116, 0.094961, -0.095219, -0.148092, 0.115069, -0.024705, 0.018694, 0.024049, 0.078758, 0.016594, -0.050561, 0.038386, -0.076428, 0.066461, -0.002994, -0.028402, -0.035345, 0.066378, -0.016102, -0.042007, -0.01392, -0.015504, -0.074848, 0.028015, 0.060381, -0.059509, -0.014306, -0.01003], [0.082741, 0.012824, -0.056855, -0.024028, 0.063865, -0.045878, -0.016879, 0.103819, 0.158581, 0.094046, 0.078712, 0.035378, -0.015241, -0.074812, 0.068598, 0.011352, -0.064756, -0.024696, 0.113559, 0.126624, 0.066335, 0.11623, 0.08611, 0.082961, -0.027036, 0.080575, 0.038231, 0.072678, -0.03159, -0.094375, -0.087795, 0.065936], [0.131173, -0.079589, 0.241185, 0.022955, -0.050616, -0.12157, 0.070279, 0.015704, -0.043063, 0.150769, -0.056036, 0.022327, 0.050411, 0.074654, 0.059266, 0.057161, 0.073148, -0.138526, 0.015436, -0.059393, 0.057178, -0.035617, -0.002607, 0.060012, -0.081565, 0.05597, 0.087193, -0.024943, 0.061543, -0.089208, -0.051397, 0.122678], [0.008876, 0.142444, -0.084136, -0.111111, -0.050361, 0.153593, -0.030466, -0.177325, 0.086145, 0.005763, 0.074866, 0.166455, 0.032184, -0.012725, 0.104916, -0.044281, 0.136831, 0.092692, -0.107726, 0.089603, -0.036295, -0.053846, 0.052611, -0.015347, 0.123377, 0.003896, 0.031696, -0.099351, 0.09065, 0.053801, 0.089419, 0.063244], [0.088751, -0.022557, -0.042396, 0.048385, 0.009664, 0.004067, -0.07053, 0.086776, 0.007861, 0.104814, -0.109626, -0.055094, 0.087875, -0.131555, 0.056966, 0.031407, 0.027158, -0.082177, 0.072136, 0.04584, 0.108801, 0.081106, -0.050769, 0.129245, -0.031165, 0.040097, 0.032217, -0.01386, -0.031681, 0.034361, 0.081808, 0.029474], [-0.040242, -0.065472, -0.02172, -0.054897, 0.018073, 0.039803, -0.072552, -0.066191, -0.195949, 0.122423, -0.132942, -0.048412, 0.06807, -0.04895, -0.02578, 0.001948, -0.019311, -0.185375, -0.056835, -0.258146, -0.108127, -0.006933, -0.166222, -0.039694, -0.385638, 0.079878, 0.068522, 0.076252, 0.037116, -0.107936, 0.105538, -0.009509], [0.021029, 0.190702, 0.148132, 0.023288, -0.14838, 0.039586, 0.124942, 0.018289, 0.175101, 0.101592, 0.107845, 0.121739, -0.162333, 0.109851, 0.003489, -0.027056, 0.163941, 0.027398, 0.01031, 0.087503, -0.249468, -0.017094, 0.106283, -0.197692, 0.232152, -0.147727, -0.145958, -0.075852, 0.172113, 0.12358, 0.128502, 0.118471], [0.112123, 0.031202, 0.089697, 0.126056, -0.150212, -0.107755, 0.00677, -0.008237, 0.103711, 0.113556, 0.016301, -0.005567, -0.049507, 0.072875, 0.071372, 0.103431, 0.064644, -0.040657, 0.093302, 0.017604, 0.066494, 0.12215, -0.033674, 0.142137, 0.077866, -0.072736, 0.023575, 0.151844, -0.061777, 0.055003, 0.065123, 0.05702], [-0.128774, 0.212762, -0.131165, -0.11974, 0.023152, 0.251452, 0.119882, -0.023068, 0.076966, -0.096362, 0.123453, 0.072113, -0.003764, -0.103734, -0.223999, -0.018158, 0.121401, 0.212079, -0.070628, 0.017945, 0.090876, -0.149502, 0.196413, -0.134056, -0.019688, 0.084371, -0.057812, -0.134395, 0.035833, 0.208863, 0.083605, -0.090009], [0.040549, -0.014861, -0.222078, 0.018822, 0.028634, 0.088472, 0.033274, -0.075782, 0.156617, -0.069301, -0.019812, -0.082574, 0.01228, -0.135473, 0.093149, 0.103532, 0.040265, 0.151682, 0.108876, 0.132569, 0.026365, -0.038645, 0.171083, 0.005127, 0.120322, 0.010727, 0.072504, -0.033556, 0.074935, 0.070615, -0.073924, 0.095762], [-0.051899, 0.083238, -0.103369, -0.067879, 0.036544, -0.120903, -0.090581, -0.024046, -0.089301, -0.094037, -0.11608, 0.073166, 0.049897, -0.012713, 0.000363, 0.010302, 0.002768, -0.148465, -0.016089, 0.018362, 0.062389, 0.060375, -0.079091, -0.270565, -0.067108, -0.063116, 0.024908, 0.085668, 0.015366, -0.176005, -0.058108, 0.023252], [-0.131987, -0.041126, 0.253633, 0.179932, 0.191051, -0.097721, -0.03057, 0.012786, -0.000559, -0.106917, -0.061369, -0.155894, 0.159026, -0.111993, -0.213537, -0.081899, -0.178578, -0.117004, 0.049039, -0.246543, 0.024993, 0.128086, -0.292137, -0.268738, -0.099675, -0.325402, -0.166131, 0.165782, -0.038727, -0.137441, -0.128893, -0.089834], [0.019478, 0.003082, -0.108574, 0.075247, 0.041937, 0.091083, -0.074054, 0.020837, 0.077184, 0.132053, 0.054959, 0.116643, 0.107742, -0.070799, -0.048315, 0.051795, -0.145379, 0.086479, 0.112805, -0.044898, 0.068481, -0.06599, 0.11052, 0.048384, -0.257542, 0.102762, 0.132572, -0.043491, -0.097384, 0.045957, 0.045374, 0.053772], [0.148042, 0.042705, 0.022861, 0.012708, 0.016569, 0.012657, -0.111829, 0.101106, 0.08475, 0.011599, -0.128436, -0.080475, 0.067497, -0.071544, 0.024818, 0.07449, -0.070185, 0.05954, 0.092254, -0.001046, -0.12043, 0.121954, -0.062237, 0.031242, 0.032535, 0.100322, -0.005213, 0.057838, -0.100461, 0.042778, -0.019015, -0.007141], [-0.003786, 0.041285, 0.089951, 0.032271, -0.087289, -0.036711, 0.004593, -0.017578, 0.057743, 0.02232, -0.062973, 0.07324, -0.090243, 0.070512, -0.06165, 0.083769, 0.085457, 0.097163, 0.070753, 0.081167, -0.027248, 0.061558, 0.076496, -0.325954, -0.073416, -0.160393, -0.092233, -0.033741, 0.098156, -0.071041, 0.100725, 0.061391], [0.216839, -0.031484, 0.179481, 0.040351, -0.066281, 0.014258, -0.066736, 0.097873, -0.04813, 0.175448, -0.079942, -0.064727, 0.073765, -0.067777, 0.086291, -0.011033, -0.108609, -0.088596, -0.011296, 0.022522, 0.033387, 0.169991, 0.064049, 0.093426, 0.113674, 0.038746, 0.147674, -0.017069, -0.072986, 0.12287, 0.048837, 0.015684], [-0.231461, -0.000485, 0.008317, 0.027041, -0.039692, 0.100804, 0.09056, -0.185147, -0.050734, -0.200024, -0.084101, 0.073325, 0.022452, -0.033906, 0.00845, -0.0387, -0.03068, 0.071208, -0.060459, -0.022427, -0.053849, -0.091574, -0.07008, -0.143782, 0.074034, -0.170267, -0.051239, 0.104305, 0.011125, -0.034757, -0.048688, 0.007656], [0.04342, 0.080537, -0.017669, -0.025367, -0.107339, -0.076513, 0.136547, -0.043917, 0.052355, -0.072423, 0.103169, 0.126408, -0.079424, 0.065512, 0.074181, -0.026529, 0.124712, -0.011794, -0.018982, 0.11833, 0.07983, -0.068474, 0.02716, -0.227603, -0.011409, -0.051119, -0.054066, -0.001901, -0.000252, 0.09111, 0.075177, 0.023711], [0.004639, 0.068315, 0.014465, -0.043673, -0.073457, 0.009424, -0.126665, 0.034661, -0.108228, 0.114492, 0.02923, 0.048688, 0.038216, -0.061587, 0.03028, 0.072531, -0.000697, -0.118131, 0.06275, -0.167622, -0.061941, 0.074176, -0.269748, 0.120063, -0.336087, -0.064362, 0.059649, -0.160882, 0.031521, -0.247463, -0.049617, -0.091714]], [-0.178231, 0.070373, -0.201895, -0.061309, 0.023016, -0.00621, 0.127397, -0.068742, 0.057256, -0.089357, 0.02212, 0.080281, 0.056584, -0.131822, -0.038231, 0.078998, 0.076534, -0.136099, 0.076774, 0.064615, -0.01667, -0.071563, -0.095591, -0.151519, -0.141545, -0.017118, 0.002431, -0.003789, 0.141431, -0.069155, 0.06807, 0.047294]),
    ([[0.195203], [-0.102915], [0.284452], [0.055022], [-0.132014], [-0.207791], [-0.122255], [0.174276], [-0.126385], [0.165357], [-0.0507], [-0.051491], [0.075384], [0.125821], [0.107202], [0.080982], [-0.051544], [-0.08176], [0.127555], [-0.062354], [0.130269], [0.176456], [-0.21218], [0.167154], [-0.177637], [0.145142], [0.160593], [0.04298], [-0.110151], [-0.13233], [-0.095831], [0.149445]], [0.060887]),
]
SEQ2_TM = [2.745782, -5.4e-05, 5.4e-05, 0.0, 0.050103, 0.050103, -0.0, 0.0, 0.0, 1.237664, 5.893173, 5.893173, 0.0]
SEQ2_TSD = [1.07979, 0.125496, 0.125496, 0.094703, 1.452965, 1.452965, 0.649941, 0.208375, 0.168072, 0.588022, 1.658685, 1.658685, 0.651067]
SEQ2_XM = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2432, -0.0, 0.0, 5.88164, 5.881639, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.023517]
SEQ2_XS = [1.061412, 0.924298, 0.877535, 0.775314, 0.684658, 2.407208, 14.731594, 0.721419, 12.696027, 0.710327, 0.651765, 0.542971, 1.662607, 1.662607, 0.999997, 4.405632, 1.042989, 0.351861, 129.904099, 329.227386, 997.076355, 1.342303]
SEQ2_YSC = 1.668535590171814
SEQ2_WI = [[-0.408016, -0.585414, -0.110448, -0.487438, -0.012745, -0.28401, 0.338238, -0.227699, -0.242136, 0.148578, -0.794334, -0.952209, -1.148239, 0.385852, -0.17556, 0.238497, 0.085321, 0.44322, -0.802274, -0.435012, -0.48618, 0.157569, -0.384558, -0.075942, 0.248302, 0.059519, -0.048035, -0.004753, -0.321311, -0.092071, -0.234706, -0.203578, 0.020498, -0.036652, -0.444409, 0.452424, 0.124349, -0.256666, 0.460693, -0.148862, 0.325451, -0.051673, -0.15277, 0.087208, 0.023511, 0.051286, 0.295903, -0.337023], [0.325929, -0.09859, -0.248503, 0.302629, -0.2608, 0.834745, -0.008872, 0.788245, 0.352959, -0.28103, -0.426801, -1.266803, -0.257445, 0.204917, 0.733773, 0.150787, -0.407437, 0.231279, -0.201509, 0.386949, 0.09884, -0.393802, 0.038952, -0.096853, 0.261799, -0.647128, 0.118449, 0.042437, 0.015731, 0.240332, -0.485718, 0.430095, -0.060942, -0.552524, 0.363232, 0.040418, -0.140306, -0.275452, 0.037291, -0.158404, 0.071778, -0.522932, -0.273612, 0.021099, -0.011072, -0.100592, -0.181802, 0.236025], [0.331165, -0.107356, -0.711654, -0.099452, 0.168315, -0.498393, -0.432073, 0.295006, -0.343172, 0.036911, 0.204578, -0.088387, -0.11919, -0.455014, -0.362748, 0.410292, 0.291273, -0.371987, -0.533872, -0.202563, 0.180283, -0.200944, -0.363248, 0.259741, -0.429648, 0.022931, -0.366864, 0.085001, 0.593463, 0.243563, 0.025581, -0.091797, 0.108425, 0.000194, -0.391421, -0.268491, -0.092034, 0.123792, -0.242231, 0.005489, 0.141646, 0.078162, 0.082325, -0.178, 0.353059, 0.081549, 0.311763, -0.316314], [-0.286526, -0.080343, 0.054728, 0.180667, -0.445752, 0.197812, 0.599902, 0.158746, -0.163346, 0.064441, -0.145816, 0.133942, -0.335275, 0.046066, -0.124188, 0.343439, -0.238369, -0.298038, -0.451211, 0.078756, 0.228347, 0.440294, -0.391886, -0.051209, -0.065045, -0.057626, -0.244074, 0.175188, 0.011686, 0.491681, -0.212002, 0.288129, 0.106143, -0.070165, 0.119419, -0.261181, 0.222673, -0.039176, 0.170644, -0.121383, -0.163138, -0.139436, 0.32605, -0.109874, 0.570376, 0.284416, -0.142257, -0.066469], [-0.40797, 0.438289, -0.520957, 0.108426, -0.104792, 0.38548, -0.153328, -0.058037, -0.624528, -1.302072, 0.662055, -0.469413, 0.074713, 0.231259, 0.348538, -0.743264, 0.10436, 0.950044, -0.475428, 0.057788, 0.514365, -0.130679, -0.620363, -0.002451, 0.535736, -2.054306, 0.375039, -0.072535, 0.1174, -0.205476, -0.480126, 0.156518, 0.315099, 0.191498, -0.131501, -0.276984, 0.086735, -0.181489, 0.15446, 0.298023, -0.162185, -1.551636, -0.796131, 0.332023, -0.067538, 0.043797, -0.915344, 0.176355], [-0.095563, -0.057776, 0.179053, -0.4518, -0.954933, -1.154379, 0.167423, 0.17654, -0.172495, -0.613336, -0.338911, -0.143434, -0.974159, -0.238073, 0.538456, -0.844811, -0.623136, -0.688915, 0.196752, 0.559455, -0.21854, 0.110051, 0.296308, -1.762144, 0.432498, -0.103192, -0.148974, 0.169548, -0.523176, -0.075768, 0.083988, -0.190005, -0.010452, -0.977857, 0.098394, 0.047373, -0.110416, -0.097418, 0.643149, 0.761181, -0.170722, 0.018828, -0.058145, -0.213256, -0.792571, -0.038135, 0.440035, 0.652964], [0.035707, -0.079143, 0.365524, -0.012635, 0.426174, 0.341852, 0.119024, 0.109854, -0.576987, 0.264509, -0.119644, 0.36833, -0.054204, -0.031111, -0.004817, 0.017756, 0.346762, -0.136957, 0.450918, 0.027809, -0.225857, -0.008296, -0.419409, -0.07953, 0.087553, -0.536895, 0.237133, 0.345762, -0.43419, 0.246956, -0.112262, 0.3368, -0.063051, -0.453809, -0.209437, -0.203299, 0.184252, 0.403674, -0.179058, -0.005248, 0.161917, -0.141195, 0.273297, -0.128248, -0.287978, -0.520432, -0.054741, 0.100035], [0.088342, 0.280201, 0.119519, 0.400287, 0.001682, 0.387457, -0.017495, -0.187257, -0.351768, -0.008426, -0.327983, 0.126067, -0.062729, -0.560938, 0.232246, -0.190318, 0.325277, 0.031707, 0.382825, -0.049845, -0.013551, 0.061269, -0.029774, 0.034264, -0.251896, 0.020323, 0.268085, -0.086058, -0.038804, -0.055351, -0.334617, -0.047341, 0.20782, -0.112144, -0.513323, 0.106138, -0.189532, -0.001307, 0.274865, 0.106436, -0.045657, -0.135356, -0.013474, -0.184285, 0.108372, -0.110338, -0.256523, 0.22812], [-0.147697, 0.602141, 0.10733, 0.447405, 0.246823, 0.517504, -0.207764, -0.29343, -0.990067, 0.255859, -0.306284, 0.071793, -0.058942, -0.561567, 0.620133, -0.294212, -0.279363, -0.507389, 0.348063, -0.267134, 0.176374, -0.148982, -0.093973, -0.044505, 0.392463, 0.261171, 0.262141, 0.008596, -0.35118, 0.067505, -0.20659, -0.081229, 0.25191, -0.184737, -0.253141, -0.270399, -0.455368, 0.029295, 0.084201, -0.010791, -0.032276, 0.137416, 0.002113, -0.198119, -0.121234, 0.39619, -0.015901, -0.128433], [0.297731, -0.915964, -0.352226, 0.585921, 0.171479, 0.046599, 0.066132, -0.339738, 0.083661, 0.041026, 0.009835, 0.236742, 0.178132, -0.481089, -0.777091, 0.08089, -0.226558, 0.016205, 0.271639, 0.082636, 0.075584, -0.228986, -0.159467, -0.640585, 0.237705, -0.083865, 0.140403, -0.333513, 0.342874, 0.355998, 0.395754, 0.401207, -0.807775, 0.163544, 0.074256, 0.010653, 0.030223, 0.123399, 0.061378, -0.213452, -0.199149, -0.075025, -0.06042, 0.205699, -0.080194, 0.140625, -0.285385, -0.184207], [-0.088643, 0.360215, -0.277466, -0.276346, -0.558812, -0.596423, 0.03937, 0.122807, 0.297608, 0.048394, -0.006634, -0.115695, -0.220633, -0.013688, -0.214766, -0.389406, 0.782446, 0.100523, -0.064874, -0.292177, -0.786369, 0.400855, -0.328862, 0.334819, -0.734867, -0.419223, -0.188976, -0.37818, -0.221768, 0.135801, -0.068619, 0.262507, 0.006299, -0.073787, 0.310791, -0.123138, -0.198717, 0.173263, 0.389448, -0.016882, 0.115054, -0.03822, -0.121763, 0.089455, -0.166817, -0.035267, -0.041793, 0.222571], [-0.012067, 0.061441, -0.928291, -0.139792, -0.401451, -0.308195, -0.538715, -0.188891, 0.336279, 0.032416, -0.104355, -0.166959, 0.216483, -0.028139, 0.216183, -0.170327, -0.259787, -0.264982, -0.277904, -0.384184, 0.231171, -0.022496, -0.342555, 0.121725, -0.503164, 0.148655, -0.173627, -0.180887, -0.239051, 0.289806, -0.232061, 0.134099, -0.167579, -0.178905, 0.173417, -0.087905, 0.138617, 0.234926, -0.209912, 0.005121, 0.025828, 0.003597, -0.18437, 0.114107, 0.085425, -0.160925, 0.045836, 0.031861], [-0.062474, -0.301292, 0.449291, 0.254165, 0.218261, -0.503485, 0.35038, -0.24672, -0.130791, -0.22103, -0.017549, -0.084059, -0.228205, 0.299985, -0.206107, -0.054433, 0.289011, 0.203363, 0.083172, -0.369768, -1.087012, 0.500275, -0.308004, 0.253317, 0.131327, 0.16401, 0.130641, -0.035166, 0.395289, -0.151008, 0.088497, -0.45443, -0.144713, -0.23829, -0.167655, -0.333579, -0.080616, -0.139748, 0.102412, -0.01994, -0.190677, 0.167649, 0.143785, 0.060738, 0.102402, 0.011868, -0.101893, -0.200753]]
SEQ2_BI = [0.063895, 0.60359, 0.208456, -0.18828, 0.012348, 0.163803, 0.350625, 0.151843, -0.205947, -0.221086, 0.093702, 0.101655, 0.245435, 0.070762, 0.247832, 0.057788, 0.426974, 0.472061, 0.585854, 0.40725, 0.837041, 0.986343, 0.738429, 0.835665, 1.339084, 0.425133, 0.445904, 0.465909, 0.710287, 0.529526, 0.520311, 0.218151, -0.357031, 0.09241, 0.195861, 0.196252, -0.221353, -0.411905, -0.266584, 0.12721, 0.389463, -0.07781, -0.142197, -0.269994, 0.045126, -0.144215, -0.277019, 0.402885]
SEQ2_WH = [[0.076266, 0.128005, 0.174846, 0.022059, 0.336952, 0.01585, -0.110819, 0.556595, 0.97668, -0.140903, -0.036824, 0.242349, -0.003116, 0.438649, 0.122249, 0.100433, 0.708039, -0.506915, -0.223856, 0.083256, -0.116799, -0.594013, 0.168191, 0.380004, -0.678684, -0.047049, -0.652251, 0.134914, 0.439642, -0.56084, -0.303939, -0.817753, 0.698335, -0.402704, 0.257191, -0.391608, 0.541378, 0.568778, -0.569663, 0.085597, 0.372051, -0.187425, 0.268229, 0.270768, 0.284746, -0.270172, 0.238816, -0.166146], [-0.26474, -0.263101, 0.242601, 0.101258, 0.163504, 0.73138, -1.19928, -0.451964, -0.727777, 0.127575, 0.087848, 0.565722, 0.351414, -0.77777, -0.345663, -0.459538, -0.2001, 0.089947, 0.877896, 0.65955, 0.168815, 0.341956, 0.900483, 0.350989, 0.373378, -0.760202, -0.122974, -0.243405, -0.627252, 0.263207, 0.656451, 0.775451, -0.258133, 0.601885, 0.202441, 0.040011, -0.321605, 0.083818, -0.380387, -0.277883, -0.275716, 0.47057, -0.264935, -0.326026, -0.019846, -0.734513, 0.091987, 0.146977], [-0.373271, 0.258748, -0.595863, 0.178098, 0.240105, 0.631063, 0.466016, 0.109682, 0.318008, 0.54966, 0.309263, 1.08311, 0.300123, -0.132002, 0.756158, 0.026134, 0.220135, 0.546875, 0.738219, 0.221633, 0.161334, 0.328816, 0.463641, 0.433623, 0.434503, 0.03145, 0.848224, 0.595311, 0.16234, 0.189524, 0.46453, 0.63737, -0.200324, 0.748646, 0.078504, 0.037942, 0.215796, -0.038268, -0.026632, 0.356123, 0.469303, 0.431006, 0.482832, 0.17266, -0.633411, 0.025278, -0.032881, 0.289276], [-1.015607, -0.216975, 0.175215, -0.048729, -0.43989, -0.390127, -0.166545, -0.792882, -0.663627, -0.199803, -0.786599, -1.078724, -0.53936, -0.115916, -0.279452, -0.270678, 0.290134, 0.035476, 0.255429, -0.118285, -0.061145, -0.310093, 0.328267, 0.117387, 0.547749, -0.212429, 0.415265, -0.327816, -0.6011, 0.989929, -0.10426, 0.401315, -0.390902, -0.532614, 0.265896, 0.712328, -0.357761, -0.603603, 0.167176, 0.392852, 0.340697, 0.145643, -0.498818, 0.024241, -0.429497, 0.012686, -0.039566, -0.120912], [-0.037001, -0.141478, -0.833151, 0.343448, -0.132744, 0.59379, -0.612447, 0.335379, 0.296739, 0.10828, -0.250987, 0.121984, 0.219854, 0.270306, -0.130649, -0.042613, -0.422901, -0.406363, -0.171225, 0.467329, -0.074527, -0.041244, -0.657919, -0.036554, -0.222672, -0.70541, 0.027481, -0.575618, -0.654295, -0.816808, 0.002871, -0.741146, 0.025302, -0.255492, -0.173515, -0.035593, 0.356458, 0.937838, -0.25305, -0.27926, -0.193493, 0.117243, 0.034757, -0.254133, 0.246551, -0.070684, -0.143653, 0.122277], [0.236446, -0.167291, -0.310329, -0.247281, 0.188151, 0.146348, -0.044937, 0.321207, 0.766452, 0.174471, -0.095148, 0.343962, -0.285813, -0.186938, -0.038699, -0.027845, -0.739166, -0.280266, -0.635139, -0.098779, -1.196018, 0.118371, -0.476106, -0.951025, -1.116961, -0.803358, -0.683918, -0.190869, -0.663154, -0.413467, -0.629686, -0.750062, 0.216678, 0.127591, -0.143375, -0.275466, 0.074054, 0.754563, -0.138111, -0.227319, 0.476982, -0.094652, -0.215631, -0.054551, 0.170534, 0.450379, 0.180791, -0.244912], [0.005218, -0.029487, 0.424051, 0.542489, 0.30069, -0.387876, 0.479294, -0.057852, -0.470419, 0.242338, -0.292842, 0.306991, -0.300135, -0.551301, 0.095537, 0.618308, 0.32384, -0.282134, 0.476537, 0.160747, -0.774631, -0.566189, -0.169372, 0.126942, 0.223301, 0.044255, 0.316003, 0.483425, 0.1533, -0.296239, -0.481594, 0.183123, -0.534505, -0.047874, -0.485675, -0.234658, -0.029365, -0.285036, 0.72076, 0.121483, -0.453557, -0.013934, -0.05531, 0.153872, -0.362734, -0.573151, 0.018966, -0.155452], [-0.135896, 0.796538, -0.080532, -0.322726, -0.376343, -0.404794, 0.079694, -0.036355, 0.051482, -0.252497, 0.211612, -0.78109, -0.063145, 0.223722, -0.138007, -0.138664, 0.176629, 0.301331, -0.046209, -0.33507, -0.032995, -0.426229, -0.101449, -0.580649, 0.69395, 0.791167, 0.060266, 0.453578, 0.368021, -0.13595, 0.365796, -0.275549, 0.026229, -0.066483, 0.119081, 0.467358, 0.262525, -0.106647, -0.209298, 0.523403, 0.866741, 0.021991, 0.280118, 0.19766, -0.107491, 0.807134, 0.00368, 0.195736], [0.043751, 0.186756, -0.509399, 0.038338, -0.819668, -0.075591, 0.096546, 0.745644, 0.62915, 0.152871, -0.46636, -0.918343, -0.495289, 0.942704, -0.164997, -0.497718, 0.493957, 0.850283, -0.175206, 0.20937, -0.247193, 0.296629, 0.97273, 0.338148, 0.856694, -0.510572, 0.108434, -0.17962, 0.387879, 0.664724, 0.834278, 0.218904, 0.056123, -0.314619, 0.530148, 0.450668, -0.417614, -0.122333, -0.813662, 0.361101, 0.676625, -0.126849, 0.41995, -0.153576, 0.036651, 0.677643, -0.161981, 0.154627], [0.035682, -0.257589, 0.76653, 0.258888, 0.196716, -0.262631, -0.226834, -0.227434, -0.288441, 0.333112, 0.449562, 0.951694, 0.288525, -1.082209, 0.020065, 0.034991, 0.141202, -0.617016, -0.103532, 0.064221, 0.108266, 0.196922, 0.002487, -0.637083, 0.401355, -0.252697, 0.201241, 0.245457, -0.421502, 0.380742, 0.169487, -0.208133, -0.257639, 0.418408, 0.238689, 0.03646, -0.148956, 0.243724, -0.084515, -0.473028, -0.230726, 0.363709, 0.140727, 0.373085, -0.2823, -0.171181, 0.607673, 0.253804], [0.655792, 0.131774, 0.38562, 0.307248, 0.772364, 0.10844, 0.222425, 0.238725, -0.247463, 0.955757, 0.275293, 0.107343, 0.02823, 0.0052, 0.227069, 0.154742, 0.029777, -0.590043, 0.254156, 0.72338, 0.774371, -0.503014, -0.61085, -0.43417, 0.166414, -0.582533, 0.3431, 0.603738, 0.52778, -0.884812, 0.367725, 0.501936, 0.169032, -0.214139, -0.172806, -0.026806, -0.47159, -0.245581, -0.043539, 0.019291, 0.105921, 0.420671, 0.52902, 0.528648, 0.031505, -0.100271, -0.019304, -0.408519], [-0.115575, -0.324958, 0.85685, 0.222593, 0.538418, -0.423027, -0.127276, -0.045821, 0.452255, 0.485781, 0.028729, 0.241272, -0.097082, 0.195134, 0.267671, 0.31461, -0.184412, -0.148402, -0.015241, -0.417538, -0.037411, -0.981366, -0.756465, -0.631842, -0.784722, -0.487819, -0.062179, -0.048916, -0.353305, -0.555396, -1.124472, 0.028231, -0.085953, 0.000448, -0.287845, -0.276452, -0.134866, 0.221858, -0.240835, 0.192625, -0.201783, 0.558439, 0.164887, 0.484688, -0.130661, 0.312496, 0.468064, -0.128497], [0.092855, 0.133133, -0.504691, -0.049733, -0.329825, 0.335707, -0.227538, 0.119365, 0.498596, -0.400279, 0.031433, 0.167745, 0.30634, 0.392377, 0.12946, -0.022536, 0.383389, -0.069334, 0.342965, 0.363707, 0.135836, 1.289327, 0.059715, 0.734705, 0.257967, -0.628868, 0.168089, -0.041965, 0.249825, -0.437147, 0.175739, -0.566789, 0.357144, 0.435193, 0.131776, 0.097072, 0.194377, 0.206863, -0.5464, -0.470618, -0.008894, -0.117539, -0.32404, -0.493862, 0.172405, -0.2448, -0.345318, -0.446404], [-0.530278, -0.336706, 0.261231, -0.246432, -0.138597, -0.397996, 0.648375, 0.136157, 0.023795, 0.959705, -0.470483, -0.222439, 0.027651, 0.28422, 0.514205, 0.530785, -0.350758, 0.546616, -0.721294, -0.786051, 0.172798, 0.689725, -0.462879, 0.343743, -0.273938, -0.01741, 0.59118, 0.379739, -0.072886, -0.189542, 0.821132, -0.458921, -0.276126, -0.419776, -0.735752, 0.00787, -0.321588, -0.117399, -0.094858, 0.165324, 0.352236, 0.353014, -0.066968, 0.956681, -0.086605, 0.321603, -0.45897, -0.039965], [-0.204577, -0.545789, 0.155505, -0.094634, 0.18308, 0.164817, -0.425414, -0.062073, -0.270045, 0.377994, 0.015169, 0.381656, 0.084883, -0.541772, -0.038757, -0.175167, -0.233436, -0.416642, 0.032999, -0.445259, 0.228824, -0.491243, -0.218854, -0.582896, -0.158402, -0.309524, -0.837833, 0.024097, -0.097743, -0.356639, -0.161474, -0.08981, 0.268904, -0.070674, 0.585091, 0.207618, -0.350728, 0.066115, -0.272468, 0.275632, 0.147501, -0.161756, 0.517678, 0.54247, -0.234112, 0.082436, 0.464394, 0.021149], [0.407553, 0.168739, -0.572329, -0.375748, -0.164553, 0.447707, 0.30852, 0.057713, -0.352659, -0.198309, -0.034185, -0.114272, 0.153828, -0.016556, 0.125593, -0.042734, 0.720564, 0.042535, 0.251497, -0.155494, 0.209191, -0.479972, 0.08234, -0.200557, 0.548082, 1.140816, 0.309113, 0.399059, 0.231585, 0.026314, -0.194268, 0.592825, -0.312718, 0.333548, -0.074971, -0.597704, -0.558323, -0.04642, -0.330881, -0.190973, 0.052679, -0.304097, 0.312455, -0.081522, 0.197318, 0.448291, 0.195048, 1.126577]]
SEQ2_BH = [-0.194642, 0.342952, -0.052875, -0.244731, -0.103445, 0.341764, 0.126488, 0.163518, -0.228501, -0.296111, 0.493773, 0.208116, 0.356397, -0.031762, 0.209163, -0.070434, 0.278248, 0.557824, 0.447513, 0.567304, 0.551642, 0.741853, 0.452704, 0.592697, 1.152675, 0.462579, 0.734704, 0.553743, 0.940194, 0.640453, 0.642155, 0.381823, 0.1009, 0.309079, -0.1041, -0.119817, -0.336362, -0.337241, 0.204151, 0.218735, 0.425931, 0.212988, -0.048179, -0.381481, 0.287742, 0.225095, 0.034034, 0.013047]
SEQ2_HEAD = [
    ([[0.092036, -0.034087, 0.226, 0.195639, 0.160746, -0.224694, 0.245956, -0.142036, 0.124066, -0.2628, 0.310743, 0.022724, -0.11516, 0.012431, -0.24804, -0.055532, 0.109355, 0.011841, 0.104621, 0.172766, 0.037837, -0.335891, -0.111841, 0.422887, 0.087804, -0.218328, 0.211154, 0.009764, -0.065539, 0.034114, -0.056208, 0.031701, -0.217233, -0.210399, -0.120584, 0.153736, -0.121807, -0.090079, 0.005821, 0.080779, 0.090734, 0.156734, -0.155319, 0.04044, 0.076875, 0.021665, -0.0628, -0.587664, -0.161503, -0.072175, 0.138269, -0.084723, -0.169851, 0.012345, -0.052613, 0.195779, -0.112486, -0.029359, 0.09009, 0.156778, 0.26746, -0.015889, -0.042958, 0.043705], [0.023682, -0.083907, 0.017938, 0.105469, -0.097792, -0.108975, 0.114687, -0.030515, 0.112683, -0.240597, 0.184289, -0.002856, 0.075518, -0.127256, -0.164089, 0.049035, 0.050524, 0.123553, 0.039271, -0.098455, -0.046676, -0.022944, 0.036693, -0.029537, -0.119828, -0.026761, -0.007126, 0.098784, -0.093812, -0.035112, 0.049862, -0.039381, 0.028686, -0.198406, 0.06389, -0.12798, -0.176817, 0.086677, -0.066271, 0.030746, -0.065037, 0.059791, 0.083602, -0.114053, -0.069951, -0.051984, 0.103656, -0.249508, 0.101561, 0.078704, 0.119822, 0.30423, -0.145717, -0.136975, 0.268977, -0.013516, 0.061069, -0.054996, 0.014972, 0.266934, -0.008153, 0.056118, -0.014038, -0.010328], [0.129796, -0.074721, -0.052614, 0.064084, -0.076149, -0.180595, 0.171812, -0.01781, 0.119361, -0.167186, 0.174795, -0.127065, 0.091149, -0.045446, -0.06628, 0.030671, -0.141589, 0.154189, 0.04337, 0.064636, 0.061234, -0.111509, 0.064618, -0.119351, -0.187069, 0.048865, -0.140072, 0.13724, 0.036125, -0.179065, -0.051238, -0.055939, 0.06175, 0.018388, -0.093085, -0.272208, 0.0506, 0.005926, -0.074349, -0.198288, 0.108077, -0.072203, 0.067766, 0.077055, -0.113913, -0.0656, 0.070698, -0.03209, -0.012593, -0.098104, -0.091445, 0.158148, -0.17202, -0.163337, 0.053701, -0.258315, 0.053195, 0.170449, -0.103749, 0.056378, -0.083552, 0.020735, -0.045485, -0.075858], [0.02617, -0.14106, -0.372327, -0.097029, -0.227588, 0.188108, -0.187062, 0.119916, -0.005722, 0.039482, -0.192519, 0.100638, 0.177989, 0.098503, -0.120331, 0.086284, 0.217059, -0.29123, 0.250462, -0.20524, 0.147648, 0.015283, 0.072975, -0.110239, 0.275659, 0.072869, 0.012376, -0.173327, 0.205059, 0.024411, -0.133225, 0.030515, 0.271954, -0.033761, 0.093317, -0.036015, 0.232625, -0.086112, -0.05984, -0.074332, 0.010661, -0.270958, -0.186729, -0.109048, 0.115597, -0.153862, -0.184984, 0.327922, -0.07563, 0.09766, -0.053139, -0.293036, -0.226393, 0.053298, 0.045033, 0.0667, 0.233035, -0.017346, 0.22692, -0.096779, -0.222444, 0.132253, 0.167856, 0.166221], [0.091852, 0.216724, -0.401339, -0.082636, 0.2608, -0.097157, 0.089052, -0.076581, 0.278158, 0.03115, -0.274681, 0.087953, 0.234899, 0.512399, -0.015935, -0.11395, -0.169099, 0.069868, 0.429328, 0.274964, 0.224612, 0.055023, -0.019305, -0.115669, -0.022374, -0.043454, -0.205028, -0.20839, -0.081392, -0.228726, -0.532582, 0.072214, 0.248891, -0.059882, 0.298015, -0.111729, 0.002642, 0.364633, 0.068863, -0.007669, -0.00649, -0.361812, 0.020232, -0.027031, -0.134786, -0.306981, 0.012376, 0.250679, -0.105146, 0.019302, -0.073895, -0.131284, -0.211411, 0.167417, -0.424373, 0.00271, -0.206246, 0.078333, 0.017896, -0.163254, -0.508515, 0.090762, 0.010563, 0.118551], [-0.253717, -0.185393, 0.060189, -0.024909, -0.070552, -0.07949, -0.165017, 0.147931, 0.033045, -0.069387, -0.072568, -0.133434, -0.141377, -0.217199, -0.027775, 0.128908, -0.007608, 0.079408, -0.1017, -0.025109, 0.150795, -0.061078, -0.070415, -0.079519, -0.061941, 0.059322, 0.01666, -0.030257, -0.003383, 0.116159, 0.07324, -0.036227, 0.219102, -0.012133, -0.08573, 0.013178, 0.084327, -0.046754, 0.026188, -0.169752, 0.021111, 0.040269, 0.180863, 0.047931, 0.044031, -0.057464, -0.218211, 0.21458, 0.117067, 0.125509, -0.099812, 0.171889, 0.030336, 0.083104, 0.308152, -0.224183, 0.021609, 0.085507, 0.015121, 0.01431, -0.04857, -0.015337, 0.025942, -0.071053], [-0.23632, 0.069663, -0.274266, -0.421499, -0.013648, -0.112653, 0.009249, -0.027191, -0.068253, 0.147527, 0.22548, 0.27839, 0.124184, 0.342454, 0.175581, 0.206891, -0.155238, -0.240551, -0.02031, 0.252964, -0.049656, 0.494645, 0.158274, 0.435449, -0.05185, -0.308433, -0.098374, 0.218449, -0.144381, -0.057739, -0.052893, -0.008034, 0.100734, -0.054289, -0.206944, -0.140597, -0.216266, 0.082913, 0.163181, 0.143243, -0.315992, -0.189419, 0.130208, 0.090619, -0.0039, -0.194411, 0.301902, -0.366244, 0.147208, 0.082711, 0.190401, 0.316378, -0.253122, -0.166425, -0.111199, -0.267259, -0.297498, -0.413537, -0.035901, 0.044964, 0.130522, -0.162722, -0.249459, 0.289818], [0.042296, -0.104677, -0.132671, 0.094908, 0.077431, -0.051083, 0.083556, 0.123708, 0.020229, 0.114052, -0.004064, -0.029829, 0.008362, 0.008598, -0.065732, 0.02914, 0.056093, 0.08613, -0.005441, -0.04612, -0.083182, 0.291359, -0.075541, -0.031218, -0.204359, 0.103745, -0.005758, 0.092479, -0.049624, 0.055044, 0.238997, 0.078069, -0.104696, 0.074739, 0.044373, -0.110377, -0.006577, 0.001636, 0.074758, -0.174474, -0.007432, 0.062966, 0.012105, -0.013358, -0.062673, -0.032919, 0.301405, 0.079127, -0.094039, 0.097938, 0.028325, -0.183849, -0.06744, -0.104488, 0.14288, -0.038548, -0.300189, -0.09989, -0.233002, -0.112357, 0.040448, -0.304123, -0.125919, -0.070226], [-0.086651, -0.079229, -0.082137, -0.101139, 0.12406, 0.043245, -0.048249, -0.072491, 0.190196, -0.054634, 0.109351, 0.255078, 0.034394, -0.154442, -0.09549, 0.16353, -0.131532, -0.083435, 0.085778, -0.072367, 0.187064, 0.184514, -0.163021, -0.134933, -0.220344, 0.091276, 0.061189, 0.108298, -0.269548, -0.055253, -0.091405, -0.439824, -0.315707, -0.072116, -0.1745, -0.084474, 0.278929, 0.092976, 0.160729, 0.063879, 0.061134, 0.014949, 0.158242, -0.498136, -0.322157, -0.112962, 0.158159, -0.057285, 0.095688, 0.060818, 0.030939, 0.03615, -0.113782, -0.076162, 0.129001, -0.018792, -0.164367, 0.075967, -0.147367, 0.014645, -0.00266, -0.17011, 0.210698, 0.051055], [-0.325351, -0.228485, -0.01689, 0.210181, -0.191292, -0.069956, -0.014241, 0.087791, -0.149201, 0.192642, -0.329919, 0.162605, -0.157241, -0.465233, -0.04584, -0.465746, 0.092075, -0.102758, -0.011488, -0.016851, 0.258802, 0.01537, -0.613894, -0.015016, 0.01892, -0.076478, -0.27206, -0.121428, -0.117595, 0.107523, 0.164644, 0.132196, -0.198778, -0.145936, -0.016298, -0.392733, 0.020316, 0.112337, 0.065518, 0.068273, -0.143608, -0.438333, 0.041513, 0.098032, 0.122657, -0.20904, -0.085252, -0.050258, -0.040243, 0.046267, -0.083695, 0.080841, -0.181689, 0.124188, -0.039929, -0.039827, -0.062796, -0.03884, -0.230532, 0.093024, -0.077075, -0.091644, 0.3217, 0.061039], [0.20803, 0.046191, -0.049144, 0.012267, 0.105379, -0.176319, 0.072162, 0.187649, -0.16066, -0.109188, -0.151238, 0.052825, -0.141007, 0.115622, -0.152876, -0.110181, 0.190869, -0.025643, 0.03354, 0.065243, -0.07073, -0.087912, 0.057649, 0.10945, -0.026817, 0.069728, 0.098459, 0.013794, -0.012695, 0.281311, -0.002971, 0.230153, -0.014356, 0.091367, 0.003445, -0.026355, -0.100611, 0.019307, -0.020669, -0.040811, -0.001984, 0.066797, 0.020158, 0.13064, -0.106041, 0.127808, -0.106927, -0.017126, 0.102916, -0.137501, 0.022514, 0.183169, -0.018564, -0.019287, 0.036483, 0.072802, 0.0789, -0.195824, -0.061929, 0.004651, 0.101965, -0.031993, -0.077329, -0.154375], [0.389793, -0.089785, -0.100406, 0.198247, -0.024385, -0.20793, 0.098031, -0.010721, 0.176894, -0.353901, 0.151835, 0.401419, 0.07731, -0.210214, 0.400527, -0.420964, -0.095447, 0.154464, 0.091482, -0.031367, 0.369901, 0.075115, 0.337849, -0.326748, 0.166161, -0.203253, -0.066337, -0.010314, -0.06661, -0.092678, -0.206259, -0.040488, -0.113084, -0.225277, 0.015106, -0.115525, 0.004704, 0.141044, 0.332909, 0.029012, 0.503032, 0.373432, -0.048557, -0.281105, -0.238878, 0.1527, 0.253473, -0.286447, 0.058405, -0.226901, 0.066224, -0.006222, -0.359252, -0.257191, 0.095313, -0.178003, -0.130062, 0.221939, -0.429812, 0.452513, -0.15213, -0.440394, 0.16884, 0.102139], [0.125567, 0.111865, 0.050044, -0.164953, -0.022126, 0.12702, -0.021652, 0.142957, -0.096773, 0.033347, 0.064849, 0.738965, 0.233893, 0.013869, -0.09243, 0.028455, 0.301492, 0.093455, -0.107413, -0.172448, -0.024688, 0.179374, 0.051235, -0.124293, -0.004005, 0.261205, -0.13769, 0.187529, -0.130331, 0.019859, -0.059713, 0.022595, -0.03285, 0.008413, 0.099272, -0.060573, -0.155033, 0.015871, 0.005498, -0.033399, 0.025758, 0.242267, 0.000182, 0.226588, -0.066418, 0.198316, 0.047505, 0.21827, 0.148064, -0.128946, 0.080706, 0.059947, 0.04904, -0.043343, -0.013734, 0.079632, -0.092028, -0.046765, 0.255792, 0.231965, -0.061728, 0.165463, -0.144967, -0.100203], [-0.298128, -0.002879, -0.12357, 0.163402, -0.164177, -0.043488, -0.059106, 0.140081, 0.127175, 0.002114, 0.030343, 0.381407, -0.054994, 0.202225, -0.012165, 0.166343, 0.094194, 0.062629, 0.010162, 0.008706, -0.171009, 0.033695, 0.013892, 0.006241, -0.011498, 0.12038, -0.07076, -0.095021, 0.026535, -0.160484, -0.100692, -0.139331, -0.005408, -0.062215, 0.032125, -0.05039, -0.031638, -0.076551, -0.088351, -0.137219, 0.123386, 0.033056, -0.09116, 0.43281, -0.141336, 0.02836, 0.143135, -0.083336, 0.133047, 0.04976, -0.173898, 0.074999, -0.06278, -0.13146, 0.083332, 0.039248, -0.130342, 0.205884, 0.320638, 0.228235, -0.122487, 0.253946, -0.107691, -0.018419], [0.078961, -0.012452, 0.087349, 0.198108, 0.198949, 0.068962, 0.020751, 0.137109, 0.026855, -0.135858, 0.007598, -0.215756, -0.097968, 0.044713, 0.031875, -0.195159, 0.168772, -0.461686, -0.045615, 0.041972, 0.124107, -0.058621, -0.013352, -0.170996, 0.181274, 0.073865, -0.275981, -0.004818, -0.5461, 0.098997, 0.141543, -0.03418, -0.108863, 0.004722, -0.03909, 0.29051, 0.315702, 0.056897, 0.455091, -0.312673, 0.0939, -0.059558, -0.155545, 0.115585, 0.1079, 0.080182, 0.08406, 0.020839, 0.327726, 0.16735, -0.115178, 0.056801, -0.049093, -0.355917, 0.01567, 0.545698, 0.136362, -0.230699, 0.228057, 0.11339, 0.004207, -0.089665, 0.105364, -0.299835], [-0.118478, 0.102048, 0.487927, -0.027731, 0.084216, -0.191992, 0.231247, -0.000849, 0.026791, -0.122889, -0.194084, -0.145409, 0.143191, 0.17489, 0.145687, 0.110712, -0.114798, -0.000454, -0.11518, -0.182702, 0.123608, -0.32939, -0.262562, -0.052665, -0.129733, -0.1192, -0.070609, -0.15071, -0.234808, -0.061622, -0.052924, -0.250715, -0.077767, -0.07914, 0.36503, 0.086069, -0.330748, -0.2555, -0.425587, -0.045325, -0.024967, -0.139948, -0.027159, -0.098403, -0.173139, -0.068457, -0.153724, 0.044414, -0.228797, -0.012359, -0.075329, 0.313879, 0.064243, 0.209323, 0.100531, -0.128729, 0.243698, 0.168745, 0.297601, -0.152463, 0.174615, 0.186524, 0.068572, 0.014811], [-0.160165, 0.292632, -0.089028, 0.031209, -0.064582, -0.308882, 0.242714, -0.042629, -0.064803, -0.133631, -0.189975, 0.019089, 0.427322, -0.256962, -0.015924, 0.05554, -0.188526, 0.55343, 0.086904, -0.011135, 0.256417, 0.246801, 0.005681, 0.30909, 0.013408, -0.179915, 0.055855, -0.127872, 0.220056, -0.056184, -0.130146, -0.264577, 0.025063, -0.447431, -0.555919, 0.254591, -0.335488, -0.071479, -0.28241, 0.066651, 0.461921, 0.081505, -0.121117, -0.205524, -0.064814, 0.046576, -0.019788, 0.133445, -0.474236, -0.401674, -0.053887, -0.024648, -0.054658, 0.368151, 0.02391, 0.029172, 0.184514, 0.21323, -0.405475, -0.25704, -0.279294, -0.100964, -0.011543, -0.219496], [0.121514, 0.235307, 0.093841, 0.105583, 0.018125, 0.270683, 0.209206, 0.062792, 0.133474, -0.069941, -0.165152, 0.171006, -0.093584, -0.01164, 0.072425, 0.213795, 0.18961, 0.186391, -0.140208, -0.114116, -0.228502, 0.010367, -0.049237, 0.254201, 0.108666, -0.327575, 0.491633, 0.042965, 0.023595, -0.02365, 0.118383, 0.170967, 0.218882, -0.043804, 0.191083, -0.113905, 0.248163, -0.168821, 0.286356, -0.049131, 0.027481, -0.084174, -0.023351, -0.008708, 0.129282, -0.143386, -0.133518, 0.217605, -0.197911, -0.047437, 0.109561, -0.099198, -0.042314, -0.087645, 0.039843, 0.016744, 0.197712, 0.045415, -0.034303, -0.164452, -0.386016, 0.298481, -0.047069, 0.038743], [-0.00132, 0.017295, -0.093589, 0.27786, -0.050835, -0.192067, 0.008598, -0.040917, -0.152918, 0.138347, 0.264345, -0.103491, -0.210774, 0.091794, 0.012304, -0.011522, -0.04312, 0.152282, -0.045453, 0.040197, 0.058987, -0.037544, -0.225182, 0.075796, -0.064014, -0.052441, -0.050054, -0.017828, 0.1547, -0.154257, 0.073461, -0.179703, -0.025867, -0.044482, 0.123582, 0.032218, 0.036125, 0.070293, -0.130018, 0.04984, 0.122301, -0.144327, 0.070833, -0.023964, -0.063848, 0.187811, 0.179186, 0.036794, 0.012767, -0.082822, -0.079288, 0.072936, 0.092556, 0.062534, -0.00518, -0.078507, -0.023284, -0.080234, -0.004105, 0.000159, -0.024626, 0.040566, -0.016965, -0.067451], [0.092344, 0.275188, -0.048943, -0.471394, 0.054185, 0.045506, 0.143692, 0.226793, 0.040888, 0.04993, -0.206886, 0.156826, -0.017522, 0.132125, -0.100134, -0.240595, -0.210514, -0.028199, 0.171064, -0.19386, 0.088992, -0.197369, 0.164743, 0.170601, -0.133017, -0.108689, -0.016426, 0.252942, -0.029533, -0.388183, 0.02493, 0.030018, 0.34232, -0.113146, -0.289803, 0.033109, -0.213048, -0.00421, -0.270042, 0.020148, -0.41947, -0.357529, 0.467143, 0.220208, -0.473199, -0.119693, 0.297615, 0.095718, 0.051555, -0.093816, 0.263878, 0.201989, -0.24341, 0.308118, -0.220622, -0.660964, -0.17687, 0.021502, -0.030858, -0.144959, -0.158624, -0.222748, -0.042587, 0.237754], [-0.093485, 0.031752, 0.131897, -0.133577, -0.262303, -0.046217, -0.063982, 0.075554, 0.266698, 0.119091, -0.1147, -0.304037, 0.017442, -0.308809, 0.009124, -0.050768, -0.212931, 0.029405, -0.2473, -0.091549, -0.110927, -0.067847, -0.164208, -0.287973, -0.023047, 0.170826, -0.009122, 0.197022, 0.19162, 0.071082, -0.022179, -0.417794, -0.268104, 0.059175, -0.125238, 0.124147, 0.376843, -0.111511, 0.215559, 0.281664, 0.05542, 0.247275, 0.051737, 0.129836, -0.07627, -0.040533, -0.003288, -0.019348, 0.044658, 0.075209, -0.253646, -0.089526, 0.040555, -0.243631, 0.097758, -0.168517, -0.300892, -0.362795, 0.040167, -0.01112, 0.363317, -0.213925, 0.106148, 0.25481], [0.074676, -0.128372, -0.025231, 0.30531, -0.094746, -0.099972, -0.005694, 0.283202, 0.239787, 0.019298, 0.271039, 0.147552, -0.217213, 0.107801, -0.054703, -0.125909, -0.333988, -0.395108, -0.056503, 0.168426, -0.109998, -0.264683, 0.329235, 0.138048, -0.295975, 0.322286, 0.139958, -0.077337, 0.324254, -0.016282, 0.04397, 0.045917, -0.180546, -0.099804, -0.225004, -0.01897, -0.166978, 0.138828, -0.122431, -0.131276, -0.010381, -0.09061, -0.011367, 0.288255, -0.089989, 0.213508, -0.154429, 0.23649, -0.323411, -0.236179, 0.311357, -0.154942, 0.049544, -0.098198, 0.003319, -0.063435, -0.035255, 0.106956, -0.28799, 0.081972, 0.14912, 0.100122, 0.230628, 0.740728], [0.386718, 0.000702, -0.043849, 0.169158, 0.083218, 0.192383, 0.323674, -0.291278, 0.267579, 0.140985, 0.474173, -0.129914, -0.028855, -0.225004, 0.006947, -0.102896, 0.178754, -0.065504, 0.064368, 0.152509, 0.036501, 0.157033, 0.213297, 0.206673, -0.159724, 0.145403, 0.050914, -0.279804, -0.1236, -0.195216, 0.000476, 0.201111, -0.339382, 0.211126, 0.084328, 0.237389, -0.032253, -0.08115, 0.291894, 0.191255, 0.349852, 0.372958, 0.072405, -0.226238, -0.129581, 0.216751, -0.0955, 0.363207, -0.250901, -0.27532, 0.415664, -0.218932, 0.177082, -0.047784, -0.114544, -0.166925, 0.044578, 0.066925, -0.075296, 0.114011, 0.368455, -0.039825, 0.335668, 0.367192], [-0.168796, 0.201866, -0.031375, 0.148378, 0.122381, -0.150639, 0.127013, -0.126918, 0.208546, 0.030193, 0.208338, 0.116357, -0.19735, -0.174052, -0.008242, 0.062688, 0.01847, 0.055757, 0.041216, -0.162664, 0.135608, -0.124123, -0.071314, 0.187771, -0.014626, -0.087865, -0.134386, -0.325217, 0.312632, 0.130723, 0.087512, 0.276978, -0.191043, 0.045619, -0.419551, -0.116234, -0.054612, 0.16457, 0.071729, -0.013552, -0.04957, -0.303357, 0.261161, -0.227348, 0.029344, 0.209062, 0.011558, -0.398643, 0.078093, -0.208169, 0.339443, 0.040396, -0.033549, 0.191748, 0.182634, 0.102231, -0.041967, 0.286299, 0.061309, -0.166155, -0.274364, -0.107754, -0.091959, 0.001483], [0.047589, -0.189132, -0.075173, 0.302115, 0.07211, 0.221226, -0.160648, 0.027891, 0.122437, 0.065024, 0.212999, -0.334236, -0.218452, 0.032043, 0.092322, -0.029782, -0.050965, 0.14265, -0.040491, -0.060538, -0.054783, 0.268448, 0.163897, 0.013819, 0.175122, 0.046446, 0.111304, 0.150971, -0.133179, -0.12387, 0.15294, 0.008801, -0.064555, 0.182362, -0.321567, -0.364639, 0.070512, -0.197761, 0.295882, 0.041043, -0.131414, -0.022744, -0.115334, -0.063795, 0.013134, 0.01177, 0.177538, -0.098627, 0.260679, 0.002061, -0.287152, -0.359525, -0.205885, -0.152408, 0.101367, -0.307485, 0.223073, -0.04136, -0.16958, -0.264724, 0.137544, -0.109298, -0.040508, 0.047313], [-0.108386, -0.246672, -0.150284, 0.125606, 0.006693, -0.148793, -0.074121, 0.153732, -0.06726, 0.109058, -0.093659, -0.170646, -0.164007, 0.191793, -0.114804, 0.161438, 0.086391, 0.012533, -0.330801, 0.145968, 0.089003, 0.037693, -0.112808, -0.323776, 0.005769, -0.063361, -0.05515, 0.01111, 0.112409, -0.34551, -0.214718, 0.033095, 0.235056, -0.050872, 0.118512, -0.025833, -0.160472, -0.060638, -0.47984, -0.325713, -0.185982, 0.096188, -0.157376, -0.043285, 0.281649, -0.235673, -0.066297, 0.058713, -0.524709, -0.030402, -0.148025, 0.243612, -0.228045, -0.049974, 0.042432, 0.010301, -0.274377, 0.032743, -0.046026, 0.349773, -0.135558, -0.074797, 0.177027, -0.128227], [-0.169221, 0.432844, 0.192563, 0.402293, -0.184787, 0.212963, 0.142027, 0.110397, -0.059706, 0.219797, 0.215453, -0.279373, -0.269792, 0.114965, 0.267204, -0.071668, -0.018513, 0.119023, -0.047983, 0.329934, 0.018746, -0.139387, 0.009741, 0.206493, -0.27846, 0.151566, -0.074797, -0.050159, -0.159058, -0.096169, 0.072625, -0.087912, -0.156785, 0.204426, 0.247314, -0.15818, 0.22639, -0.018822, 0.230647, 0.195569, -0.041752, 0.309107, -0.181225, -0.406483, 0.038082, -0.148257, -0.051296, -0.028281, 0.078965, -0.013944, -0.157521, -0.159779, 0.133853, 0.269066, 0.067455, 0.200563, 0.033487, 0.042092, -0.119143, 0.439269, 0.015946, 0.138757, 0.186011, -0.167638], [0.128461, 0.317589, 0.154162, 0.374596, 0.042521, -0.023422, 0.513565, 0.045757, 0.158799, 0.141859, 0.533427, 0.191992, 0.268028, 0.119477, 0.058569, -0.059604, -0.106224, 0.073602, 0.504196, 0.321335, 0.271802, 0.319494, 0.121385, 0.486705, -0.186721, 0.098428, 0.281117, -0.000625, -0.211524, -0.224655, -0.109167, 0.036021, 0.071911, 0.106471, 0.097376, -0.200013, 0.128739, 0.171068, 0.08112, -0.028347, 0.514887, 0.307617, -0.145345, -0.185099, -0.050022, -0.294261, -0.058161, 0.130113, -0.177775, 0.077477, 0.504534, 0.311867, 0.283565, 0.177249, -0.307332, -0.038053, 0.293214, 0.344528, 0.203837, 0.336431, 0.124676, 0.261781, 0.25177, 0.234172], [-0.092919, -0.077285, 0.017479, -0.041195, 0.059434, 0.10021, -0.224295, 0.130189, -0.007937, 0.228066, -0.498503, 0.045053, -0.313771, -0.007516, -0.138106, -0.090401, 0.118995, -0.284914, 0.042792, 0.117514, -0.166144, 0.074841, 0.34305, -0.473444, -0.16846, 0.118051, -0.331836, -0.289038, -0.190541, 0.16405, 0.258881, -0.098496, -0.027309, -0.144668, 0.009819, -0.423866, 0.276327, -0.00988, 0.316898, -0.066383, 0.078483, 0.087016, 0.005185, -0.091553, 0.029588, 0.060027, 0.163394, -0.05946, 0.157135, -0.037463, 0.184861, -0.070914, -0.377117, -0.091434, 0.066894, 0.018774, 0.133181, -0.510858, 0.129663, -0.189469, -0.140361, -0.070134, -0.066768, 0.076619], [-0.249279, -0.302418, 0.023036, -0.171332, -0.190301, -0.296458, -0.469107, 0.091506, -0.333956, 0.041003, -0.370915, -0.129915, -0.107185, 0.579251, -0.087632, 0.048854, -0.088745, -0.149114, -0.200974, -0.088541, -0.202467, -0.220816, -0.411029, -0.226971, -0.070891, -0.132784, -0.1913, 0.122226, 0.198148, 0.101842, -0.148198, -0.068132, 0.286402, -0.137047, 0.050706, 0.264349, 0.009835, -0.366488, -0.46767, -0.144394, -0.237854, -0.123111, -0.086602, 0.258112, -0.087525, -0.303875, 0.06654, -0.34365, -0.396223, -0.006731, -0.426211, -0.012403, -0.374236, -0.234156, -0.07448, -0.241415, -0.371087, -0.105874, 0.100176, 0.19613, -0.013868, -0.052431, 0.122273, -0.091052], [0.09286, -0.292239, 0.226163, -0.359858, -0.139143, -0.05525, -0.104754, 0.087007, 0.26299, -0.111995, -0.191897, -0.093609, 0.552174, -0.000492, -0.356243, -0.413541, 0.01561, 0.254394, 0.171541, -0.43317, 0.338713, 0.039016, -0.384069, 0.162032, 0.020714, -0.682344, -0.327728, 0.090905, 0.11209, -0.229065, -0.406093, 0.097225, -0.243828, -0.282571, 0.246735, 0.144013, -0.561998, -0.048192, -0.942014, -0.633338, 0.076752, 0.439811, -0.074432, 0.076003, 0.091162, 0.516214, -0.520201, -0.058555, -0.300029, 0.015495, -0.793012, 0.075113, 0.131304, -0.453967, -0.41097, 0.221311, -0.651814, 0.545269, -0.10443, 0.159529, -0.314602, -0.085597, 0.232154, -0.15787], [-0.074252, -0.093322, 0.1694, 0.271278, -0.113931, 0.343893, 0.038563, -0.233291, 0.031772, 0.602541, 0.232623, 0.298875, 0.179393, 0.047198, 0.19931, 0.468033, 0.310661, 0.241811, 0.115586, -0.447693, 0.005584, 0.294413, -0.048151, 0.49667, 0.303511, 0.334257, 0.275271, -0.225122, 0.194298, 0.074172, 0.36531, 0.20595, -0.115153, 0.421926, -0.477008, 0.070224, 0.427735, -0.088372, 0.138858, -0.336616, -0.101306, -0.552419, -0.133774, -0.249088, 0.175992, 0.292535, -0.051894, 0.326225, 0.088122, 0.720507, 0.10994, 0.32973, 0.395347, 0.343393, 0.283123, -0.233612, -0.086473, -0.04252, -0.058088, -0.376304, 0.453248, -0.257097, 0.19117, 0.033792], [0.348278, -0.353717, 0.149538, -0.235707, 0.111145, 0.190656, -0.250725, -0.004924, 0.193385, 0.088071, 0.012555, -0.222106, 0.126161, 0.238287, -0.295675, -0.230145, 0.378835, -0.107321, -0.107242, -0.317602, -0.075651, 0.058566, 0.230893, -0.266203, 0.143958, 0.297269, 0.120779, 0.125945, 0.082154, 0.461764, -0.087505, 0.351872, 0.209322, -0.174459, 0.034405, -0.074989, 0.329201, 0.064791, 0.447409, -0.25997, -0.01927, 0.278764, 0.068505, 0.228355, 0.180647, 0.16862, -0.331043, 0.446312, 0.189606, 0.154201, 0.199923, -0.286425, -0.07005, -0.201671, -0.017198, -0.335995, 0.349941, -0.259638, -0.035247, -0.216015, 0.161984, -0.270714, 0.340517, 0.028941], [-0.020209, -0.274399, 0.190702, 0.059876, -0.192723, -0.107521, -0.110976, 0.257681, -0.183725, 0.350261, 0.479988, 0.330887, 0.074943, 0.31028, -0.11792, -0.127532, -0.188119, -0.13083, 0.194193, -0.093568, -0.059576, 0.077867, -0.205394, -0.078899, 0.091489, 0.567676, 0.443869, 0.445239, 0.143464, 0.143651, 0.067759, 0.047406, 0.156523, 0.139114, 0.420339, 0.166613, -0.022038, 0.128102, 0.19789, 0.04512, -0.043855, -0.283966, 0.019122, 0.183639, 0.082825, -0.221265, -0.027654, 0.082012, 0.111541, -0.015754, -0.031582, 0.010234, 0.409937, -0.111213, -0.013394, -0.180054, 0.295901, 0.032318, 0.050486, 0.10046, 0.377466, -0.034571, -0.101942, 0.239315], [0.31108, 0.334863, -0.026505, -0.175741, 0.266953, 0.092776, 0.281878, -0.843373, 0.464608, -0.107342, -0.149628, -0.104525, 0.304321, -0.631151, -0.036337, 0.188955, -0.01529, 0.32956, -0.082768, -0.039871, 0.204235, -0.178538, 0.281612, 0.128597, -0.168783, -0.270441, -0.13758, -0.487012, 0.02346, -0.337174, -0.082348, -0.077809, -0.462981, 0.270365, -0.148771, -0.091872, -0.000229, 0.41997, 0.113816, 0.243493, 0.233269, 0.424008, 0.516146, 0.026582, 0.029775, 0.377851, 0.106957, 0.488943, -0.097497, 0.063395, 0.164801, 0.045338, 0.065422, -0.164488, -0.339065, 0.233433, -0.319647, 0.222443, -0.09322, 0.24225, -0.10576, -0.10634, 0.335806, -0.352885], [0.076184, 0.108504, 0.129225, 0.196874, -0.266321, 0.002253, 0.196905, 0.413128, 0.145908, -0.543221, -0.210157, 0.163052, 0.186588, 0.387126, 0.018259, -0.306777, 0.112642, -0.061816, 0.27123, -0.759839, -0.091421, 0.312485, 0.257332, 0.215381, 0.114619, -0.113179, 0.047031, 0.3817, -0.130273, -0.152033, -0.115304, -0.013146, 0.176688, 0.161292, 0.174103, 0.035469, -0.12054, -0.124994, -0.002161, -0.378654, -0.243049, 0.132367, 0.028799, 0.237107, 0.101055, -0.121617, -0.076423, -0.098167, 0.456968, 0.418326, -0.14079, 0.043047, 0.201908, -0.176477, -0.244903, -0.043706, -0.313813, 0.126529, 0.144022, 0.432093, -0.091268, -0.144905, 0.011358, -0.073517], [0.186065, -0.174885, 0.049979, 0.778767, 0.075401, -0.094588, 0.133403, 0.223223, -0.178436, 0.074466, 0.363591, -0.030929, -0.055336, 0.15312, 0.007309, 0.339956, -0.081, -0.259689, 0.03976, -0.301999, -0.183648, 0.434486, 0.031348, -0.022834, 0.32476, 0.335652, 0.41497, 0.076835, 0.179206, 0.208885, 0.20411, 0.214493, 0.41448, -0.021143, -0.203152, 0.131286, -0.100489, -0.074441, -0.024586, 0.104541, 0.135079, -0.206266, -0.174708, -0.017961, 0.159376, -0.018224, -0.156902, 0.064977, 0.118577, 0.105006, 0.204022, -0.205369, 0.285576, -0.099978, 0.225839, -0.308944, 0.273642, -0.133222, 0.302831, 0.071575, -0.202257, 0.074147, -0.133063, 0.112415], [0.018233, -0.034638, 0.036581, -0.083474, 0.124997, -0.075217, -0.09935, 0.206869, 0.226375, -0.164768, -0.480849, 0.108721, -0.029703, 0.225359, 0.127208, 0.144624, -0.191907, -0.149547, -0.202937, -0.274516, -0.190886, 0.035119, -0.038154, -0.172358, 0.19862, 0.041787, -0.175001, -0.224589, 0.04479, -0.165727, 0.011673, -0.368258, 0.167247, -0.056106, 0.122912, 0.037447, 0.235963, -0.227808, -0.046173, 0.346371, -0.017161, 0.082372, -0.031083, -0.1891, -0.089485, -0.083538, -0.328235, 0.201461, 0.122581, 0.145433, -0.034408, -0.250748, -0.159853, -0.332508, 0.024366, -0.192107, -0.000994, -0.074631, -0.022413, -0.236303, 0.081738, 0.220743, -0.031972, 0.316565]], [-0.192518, 0.026085, -0.018764, -0.369895, 0.142612, -0.218777, -0.060328, -0.253151, -0.033579, 0.045847, -0.089961, -0.149274, 0.031966, -0.148009, -0.089215, -0.076904, 0.039179, 0.201844, -0.298022, -0.491988, -0.133916, -0.058365, 0.038228, -0.081856, 0.181037, -0.153481, -0.317659, -0.329987, 0.044721, 0.033449, 0.11051, -0.067186, -0.564768, 0.02491, -0.176244, -0.004851, -0.005393, 0.022683, -0.276333, -0.138061, -0.366389, -0.146782, 0.125556, -0.069152, -0.0697, 0.264147, 0.048008, -0.170619, -0.206284, 0.139969, -0.029351, -0.056589, -0.377647, -0.183517, 0.258813, -0.044941, -0.115219, -0.120637, -0.336539, -0.405908, -0.253558, 0.028176, -0.229662, -0.114817]),
    ([[0.06178, -0.042112, -0.180528, 0.162965, -0.459186, 0.12718, 0.137032, 0.151365, 0.047329, -0.07108, -0.057015, -0.421396, -0.1184, -0.036292, -0.083809, 0.031027, 0.026697, 0.104387, 0.22332, 0.068391, -0.104207, -0.242188, -0.036318, -0.170227, 0.080286, 0.107077, -0.279119, 0.056155, -0.239451, 0.058304, -0.31728, 0.268237], [0.186529, -0.181624, 0.171036, 0.017683, 0.016916, 0.030316, 0.096422, -0.032423, 0.439915, 0.160081, -0.137256, 0.064729, 0.020354, 0.14385, -0.22016, 0.181693, 0.229489, 0.189105, 0.048405, 0.001707, 0.000255, 0.031118, 0.059159, -0.054606, 0.164858, 0.159733, 0.130243, 0.074646, -0.063396, 0.090623, 0.18239, 0.095366], [-0.180512, 0.137729, 0.124498, 0.028923, 0.129299, -0.010309, -0.371211, 0.095049, -0.071163, 0.143528, 0.035006, 0.18935, 0.126218, 0.28808, -0.119937, 0.320975, 0.179026, 0.12189, 0.318641, 0.227285, 0.145846, -0.054131, 0.264014, -0.095237, -0.148761, 0.064789, 0.099916, -0.033786, 0.012428, 0.266329, -0.003366, 0.072736], [-0.670667, -0.003621, 0.143253, 0.037024, 0.111894, -0.17938, -0.283065, -0.168743, 0.185733, 0.21215, 0.136438, 0.383095, -0.06152, -0.121838, 0.188877, -0.134606, 0.021576, -0.452667, 0.104226, 0.033935, 0.05332, 0.098951, 0.095448, 0.528884, -0.121356, -0.1524, 0.205064, -0.059054, 0.174544, 0.030774, 0.049032, 0.495317], [-0.119297, 0.018934, -0.099435, -0.216811, 0.008391, 0.265112, -0.036447, 0.085206, 0.009016, -0.297495, -0.038202, 0.017639, 0.013439, -0.010999, 0.066007, -0.018471, 0.042998, 0.035248, -0.053159, 0.166201, -0.103666, -0.095777, 0.238118, 0.179662, -0.073525, 0.079075, 0.011414, 0.01996, -0.146385, -0.047834, 0.016589, 0.06359], [-0.020129, 0.055215, 0.15767, 0.020345, 0.084525, 0.062798, -0.193158, -0.120037, -0.062555, -0.080958, 0.151483, 0.115936, 0.105024, 0.202168, -0.251139, -0.115912, -0.032243, 0.176913, 0.125477, 0.140526, 0.139092, -0.03832, 0.132101, -0.086224, 0.12765, 0.095659, 0.120583, 0.028542, -0.116984, 0.165477, 0.023757, 0.079795], [0.015713, 0.152831, -0.019637, -0.186036, 0.122201, 0.045239, -0.01587, 0.093907, 0.169194, 0.043726, -0.06615, -0.233295, 0.185066, 0.158008, -0.138112, 0.021129, 0.19921, 0.186808, 0.106254, 0.134569, 0.095682, 0.11554, 0.007063, -0.078397, 0.13413, 0.105144, -0.157719, -0.106467, 0.15202, 0.200588, -0.002191, 0.191404], [0.038472, -0.047945, -9.6e-05, 0.07352, 0.048273, 0.175729, 0.070441, 0.08045, -0.386079, 0.076651, 0.129317, -0.434291, 0.044702, -0.025406, 0.305744, 5.1e-05, -0.263824, -0.06177, 0.038141, -0.068904, -0.101174, -0.095389, -0.405276, -0.337937, -0.154876, 0.000532, -0.051322, -0.139458, 0.174187, 0.088885, -0.099232, -0.106582], [0.049845, -0.121997, 0.086786, -0.278096, -0.359313, 0.003079, 0.015711, 0.142811, -0.012162, -0.244951, 0.054663, -0.6386, -0.284036, -0.045913, -0.112595, 0.065342, -0.061884, 0.168679, 0.064536, -0.100439, -0.26838, 0.19297, -0.019779, 0.056586, 0.013892, 0.052613, 0.040223, 0.041299, -0.427951, 0.113893, -0.309227, -0.556322], [0.223779, 0.054923, 0.143078, -0.037915, 0.123528, 0.076649, 0.068101, 0.074355, -0.26599, -0.157347, 0.086583, -0.039086, 0.128293, 0.131787, 0.159775, 0.217222, 0.028814, 0.017126, -0.119255, 0.111246, 0.153513, 0.157633, -0.24786, -0.24034, 0.064042, 0.153674, 0.184271, -0.041615, -0.063129, 0.205244, -0.050476, 0.018937], [0.220279, -0.005668, 0.064675, 0.045581, 0.158489, 0.1735, 0.398588, 0.049596, 0.819016, 0.163877, 0.183544, -0.286136, 0.172259, 0.138249, -0.330284, 0.075078, 0.270794, 0.234063, 0.191189, 0.181641, 0.120852, 0.03955, 0.236828, 0.121777, -0.012095, 0.169169, 0.121046, -0.053697, 0.292062, 0.386938, 0.113461, 0.574244], [0.21609, -0.020973, 0.12233, -0.485119, 0.24593, 0.064963, 0.174277, -0.013269, 0.264663, -0.22173, -0.179054, -0.582447, 0.068221, -0.2976, -0.033641, 0.139822, -0.066205, 0.007307, -0.108336, -0.199891, -0.129167, -0.100846, 0.031527, -0.150171, 0.137333, -0.083721, -0.486959, -0.116918, -0.306993, 0.085988, -0.380591, -0.387282], [0.104914, -0.216729, -0.083854, -0.07618, -0.409805, 0.008163, 0.108661, 0.060248, 0.016946, 0.209214, -0.15112, -0.033901, -0.179267, -0.147334, -0.352713, -0.097055, -0.028909, 0.075382, 0.07911, -0.189283, -0.125302, -0.117353, -0.240523, -0.173891, -0.150538, 0.038556, -0.137429, -0.180598, -0.341952, 0.073721, -0.208338, -0.465538], [-0.429152, 0.08028, 0.015582, -0.288888, -0.194359, -0.157571, -0.254244, -0.182949, -0.209328, -0.169265, -0.019561, -0.356287, -0.152223, -0.187268, -0.80959, -0.311557, -0.383453, -0.32246, -0.266978, 0.023631, 0.089303, 0.147362, 0.006601, -0.249848, -0.310272, -0.116658, 0.09335, -0.179231, -0.301436, -0.162418, -0.038792, -0.021977], [0.100973, 0.089534, -0.10421, 0.115549, -0.05558, 0.137993, 0.007494, -0.218641, 0.551232, 0.083903, 0.02365, 0.113242, 0.073243, 0.009781, -0.164051, 0.16847, 0.13831, 0.054762, 0.03918, 0.071166, 0.047267, 0.078072, 0.337642, 0.054748, 0.116981, 0.037701, -0.005518, 0.036107, 0.060946, 0.254809, 0.14815, -0.007057], [0.143634, 0.177551, 0.105495, -0.083607, 0.006352, 0.104823, -0.018886, 0.065098, -0.03828, 0.018163, -0.00619, -0.594233, 0.166615, -0.094171, -0.264749, -0.121118, -0.112657, -0.253781, -0.224083, -0.111604, 0.16588, 0.046189, -0.068569, -0.091652, -0.209227, -0.032813, 0.200101, -0.200572, -0.051553, -0.003221, 0.243021, 0.003481], [-0.077998, 0.09768, 0.042715, -0.106344, 0.218354, -0.108895, 0.148788, -0.22917, -0.156598, -0.056258, -0.07327, 0.06654, 0.050725, -0.238987, -0.223311, -0.202954, -0.041206, 0.123946, 0.097337, -0.004897, 0.079333, 0.082464, 0.099266, -0.007637, -0.071427, -0.133049, -0.115589, -0.267118, -0.134357, -0.194022, 0.136298, -0.059745], [-0.072366, -0.131402, -0.126066, -0.059989, -0.146858, 0.175486, -0.107697, 0.060937, -0.332858, -0.478345, -0.224704, 0.143198, -0.173761, -0.17444, -0.278694, 0.151024, -0.049603, 0.043429, 0.169362, -0.053156, -0.031813, -0.027962, 0.081451, 0.261291, -0.209367, 0.012004, -0.351822, -0.154787, -0.2051, 0.045566, -0.18006, -0.084008], [0.130734, -0.136494, -0.351927, -0.10793, 0.404965, 0.062173, 0.022484, 0.098314, 0.33167, 0.441316, -0.107293, -0.461986, 0.012887, 0.042317, -0.35329, -0.043259, 0.075628, 0.095247, 0.089897, -0.106066, 0.088537, -0.083857, 0.119289, 0.016843, 0.20774, -0.026219, -0.00869, 0.084431, 0.162262, 0.063791, 0.17251, 0.130754], [0.066119, -0.152897, -0.282984, -0.269743, -0.237455, 0.003327, 0.131283, 0.172801, 0.179038, -0.151595, -0.081184, 0.421945, -0.432191, 0.345088, -0.004985, 0.100257, 0.036214, -0.227278, 0.066905, -0.423707, -0.457616, -0.123875, -0.018655, -0.17897, 0.148455, 0.010452, -0.257745, 0.074836, -0.066317, 0.29458, -0.18391, -0.188709], [0.200719, -0.009499, -0.090152, -0.206252, -0.304319, 0.127837, 0.042566, 0.054332, -0.159532, 0.147299, -0.168552, 0.074841, 3e-06, -0.130787, 0.243887, 0.142775, 0.092437, 0.170182, 0.090357, -0.071157, 0.002899, -0.35415, 0.036956, 0.010516, -0.135919, -0.013794, -0.16768, -0.10839, 0.070834, 0.183284, -0.138151, 0.025976], [-0.048783, -0.08508, -0.041549, -0.037094, -0.140462, 0.143446, -0.455354, -0.244241, 0.221987, -0.042321, -0.272026, -0.093608, 0.130238, -0.209109, -0.138016, -0.35337, -0.0771, 0.164395, -0.096117, 0.194471, -0.057116, -0.130517, -0.25086, 0.014128, 0.008684, 0.05841, 0.004083, -0.179375, 0.020187, -0.028258, 0.069847, 0.093471], [0.14544, -0.049437, 0.169126, -0.068209, -0.229837, 0.164992, 0.255671, 0.058846, 0.229355, -0.263612, -0.17196, -1.07758, -0.09751, 0.00407, 0.109953, -0.036052, -0.122952, 0.087862, -0.024597, 0.198435, -0.040773, -0.021283, 0.1259, -0.256951, 0.215448, -0.007438, -0.066918, 0.06282, -0.117856, 0.098357, -0.160252, -0.204438], [0.061825, 0.135232, 0.122244, -0.137882, 0.089336, -0.146029, 0.165389, 0.137219, 0.183711, -0.046272, 0.167447, 0.234539, 0.154235, 0.134461, -0.259067, 0.095616, -0.027884, 0.081167, 0.122344, 0.01182, -0.021734, 0.171221, 0.193843, -0.346875, 0.042559, 0.117698, -0.006166, 0.06671, 0.152676, 0.305922, 0.109138, 0.433139], [-0.105502, 0.14313, -0.038932, 0.041544, -0.033377, 0.006041, -0.167783, -0.203151, 0.126431, -0.104057, -0.154273, -0.064419, 0.087547, -0.256597, -0.015525, -0.140391, -0.256541, -0.161437, -0.149309, -0.015764, 0.057287, -0.032392, -0.147701, -0.040745, -0.055704, 0.000939, 0.091285, -0.08699, -0.060095, -0.251682, 0.086393, -0.056745], [0.305915, 0.036057, 0.077988, 0.12306, 0.06759, -0.280345, 0.058134, 0.029495, -0.140428, 0.067882, 0.313637, -0.119796, 0.160737, -0.116262, -0.4801, -0.025997, 0.096531, 0.065164, -0.252754, 0.017413, 0.054685, 0.129642, -0.23796, -0.138288, 0.074737, -0.041403, 0.288702, 0.298808, 0.165992, 0.247101, 0.070109, 0.457675], [-0.05154, 0.103208, 0.124018, -0.094748, -0.054296, 0.040024, 0.318281, -0.360448, -0.148105, 0.111198, 0.155325, 0.128981, 0.192777, -0.140007, -0.127035, 0.001797, -0.099006, 0.080508, 0.007825, 0.143002, 0.144918, 0.091131, -0.365139, -0.119953, 0.138964, -0.122494, -0.018875, -0.086524, 0.23786, -0.193883, 0.198264, 0.273194], [-0.228574, 0.000864, -0.009165, 0.105205, 0.104927, 0.045345, -0.158973, -0.057644, -0.146415, 0.078052, -0.091296, -0.496295, -0.009271, -0.013853, 0.014944, -0.343291, -0.340068, 0.018225, -0.105975, -0.192566, -0.075235, -0.037009, -0.214196, -0.461142, -0.077642, -0.072118, -0.223585, -0.249619, 0.013392, -0.135609, 0.015335, 0.023697], [-0.243102, 0.107426, 0.107879, -0.062736, 0.000998, -0.090491, -0.20856, 0.038197, 0.085287, -0.006553, -0.039705, -0.427219, 0.00124, -0.441885, 0.028874, 0.125812, -0.00901, -0.158286, -0.311475, 0.126553, 0.103982, 0.046841, 0.10493, -0.00671, -0.199419, -0.151288, -0.098388, 0.03453, -0.024577, -0.598159, 0.001306, -0.052107], [0.176753, 0.069601, -0.012869, 0.011676, -0.008117, -0.0452, -0.435956, 0.047724, 0.077679, 0.100199, -0.203606, 0.042442, 0.033462, -0.062214, -0.059108, -0.22092, -0.242723, -0.320102, -0.323417, 0.069808, 0.068802, 0.074936, -0.1042, -0.044516, -0.066391, -0.175786, -0.140568, 0.052865, 0.046811, -0.089007, 0.068953, -0.14571], [-0.067973, 0.122435, 0.154213, 0.083724, -0.030823, 0.034631, -0.224937, 0.001428, -0.615737, 0.248089, 0.079743, -0.100833, 0.176824, 0.169449, 0.038463, 0.231912, -0.176727, 0.071923, -0.033688, 0.111117, 0.152891, 0.079316, -0.146335, -0.298443, 0.153767, 0.148672, -0.016666, -0.255346, -0.043872, 0.053824, 0.115238, -0.030733], [0.115381, 0.14793, -0.042011, -0.090615, 0.154877, 0.115504, -0.239747, -0.090244, -0.165108, 0.032242, -0.128251, 0.144824, -0.023446, -0.316342, -0.839155, 0.099981, 0.003701, -0.118358, -0.010706, -0.046633, 0.133242, 0.1341, 0.105099, 0.118902, -0.220182, 0.051207, 0.152625, -0.257792, -0.092519, -0.153134, 0.006788, -0.020464], [-0.211597, -0.129149, 0.047277, -0.098239, -0.080989, -0.105062, 0.08205, -0.002733, -0.285568, 0.042051, -0.027315, -0.315037, 0.061088, -0.393906, 0.143909, -0.088476, -0.447533, -0.116201, -0.450641, 0.058642, -0.024003, 0.057652, -0.230188, 0.116134, -0.268228, -0.141848, -0.075387, 0.069942, -0.033061, -0.634814, 0.034585, 0.398062], [0.057345, 0.08417, 0.135507, 0.110476, 0.144949, 0.141604, -0.124963, 0.096749, -0.29113, -0.021418, 0.021601, 0.059492, 0.070651, 0.120439, -0.122783, 0.055201, -0.034265, 0.210239, -0.05901, -0.045784, -0.002743, -0.015195, -0.105101, -0.140847, 0.115827, 0.137107, 0.196992, 0.195817, 0.022359, 0.148075, 0.207894, 0.004013], [0.136547, -0.021207, -0.173081, -0.158169, -0.199012, -0.147984, 0.119453, 0.161361, -0.46297, 0.151024, -0.280597, 0.228604, -0.237211, -0.152207, -0.0278, -0.145185, -0.01364, -0.087422, -0.066186, -0.498098, 0.042221, 0.174211, 0.040779, -0.05559, -0.002508, -0.106766, -0.114991, 0.085784, -0.400097, -0.092239, -0.046399, -0.222638], [-0.552458, 0.155154, 0.004511, -0.067379, -0.054107, -0.095372, -0.44617, -0.050814, -0.531648, -0.022298, 0.151914, -0.014528, 0.006827, 0.143073, -0.081074, -0.057459, -0.051521, -0.348283, -0.182204, 0.115424, 0.055969, 0.071158, -0.069303, -0.306955, -0.219593, 0.039849, -0.093414, -0.150861, 0.142006, -0.145297, 0.13397, 0.093349], [0.005417, 0.162013, 0.278739, -0.034611, 0.084134, 0.11675, 0.172667, 0.128775, -0.630671, 0.162937, -0.202629, 0.091089, 0.217023, -0.122133, -0.303591, -0.008062, 0.190626, -0.111527, 0.119878, 0.017072, 0.126134, 0.066542, 0.069589, -0.042773, 0.04941, -0.069788, 0.036468, 0.08325, 0.16145, -0.048813, 0.09915, 0.124566], [0.025927, 0.072688, -0.252573, -0.041637, -0.034389, 0.115184, 0.079447, 0.249991, 0.046125, 0.07997, 0.12261, 0.105766, -0.073277, 0.065886, -0.121484, 0.085386, -0.096628, 0.149895, 0.062689, -0.045257, -0.045119, 0.013757, 0.151, -0.105155, -0.003757, 0.101515, 0.079315, 0.136299, 0.204578, -0.095901, 0.002524, -0.089963], [0.224244, 0.240914, 0.072083, 0.153422, 0.460573, 0.161065, 0.186386, 0.034325, 0.128896, 0.07651, -0.115009, 0.086348, 0.17757, -0.093217, 0.001352, -0.154136, 0.221484, 0.192437, 0.001661, 0.214152, 0.151889, 0.094229, 0.168168, -0.137546, 0.08885, 0.181996, 0.089131, -0.0816, 0.321262, -0.046866, 0.194902, 0.512629], [-0.115034, -0.060871, 0.054454, 0.074616, -0.194801, 0.119135, -0.226912, -0.037192, 0.079049, -0.116578, -0.035718, 0.120774, -0.053844, 0.086271, 0.180316, 0.080048, 0.206334, -0.08332, -0.280603, -0.170118, -0.19523, -0.228171, -0.013337, 0.161195, 0.113508, 0.078709, -0.222312, 0.31668, -0.310856, 0.121699, -0.1599, 0.011813], [0.232924, -0.066143, 0.044132, -0.1018, -0.374434, 0.103554, 0.027614, 0.196728, -0.031011, 0.113911, -0.321648, -0.339556, -0.234683, 0.190068, -0.073207, 0.19364, 0.053084, 0.200097, 0.250453, -0.242259, -0.042035, -0.0161, 0.23726, 0.147149, -0.149317, 0.162198, -0.098756, 0.111922, -0.069806, 0.249313, -0.008855, -0.510459], [0.001452, -0.22804, -0.001873, 0.058582, -0.247725, -0.189724, -0.359966, -0.018624, -0.661101, -0.713941, -0.31389, -0.180669, -0.16149, 0.264804, -0.543261, 0.00602, 0.01331, 0.062264, 0.085012, -0.257592, -0.021951, 0.168796, -0.245679, 0.069087, 0.013445, -0.312726, -0.221366, 0.045965, -0.319282, 0.197041, -0.196765, -0.759476], [-0.140085, -0.031247, 0.000859, 0.222783, -0.291369, 0.106966, -0.042286, 0.140819, -0.049205, -0.078797, 0.047874, -0.157239, 0.020292, 0.018921, 0.185139, -0.009431, -0.144796, 0.082486, -0.088095, -0.200237, -0.140843, -0.03745, 0.126017, 0.183929, 0.000593, 0.098924, 0.241465, 0.071381, -0.322174, -0.05801, -0.064575, -0.186882], [-0.099128, -0.083693, 0.06379, 0.01134, 0.128905, -0.128542, 0.013754, -0.160854, -0.684327, -0.02246, -0.003363, -0.143571, -0.125815, -0.304301, -0.111397, -0.150438, -0.065742, -0.054065, 0.004547, 0.046126, -0.044801, 0.137448, -0.086292, 0.007157, -0.373567, 0.224039, -0.02036, -0.233271, 0.120357, -0.312812, -0.129522, 0.179533], [-0.223964, 0.18221, 0.019874, -0.100951, 0.060329, -0.260508, -0.271788, 0.048134, -0.017803, 0.085268, -0.144983, 0.082138, -0.165753, 0.048509, -0.007067, 0.186115, -0.295392, -0.331652, -0.050144, 0.15068, -0.009715, -0.053075, -0.270137, -0.092865, 0.106835, -0.244993, -0.068575, -0.213167, 0.053179, -0.192737, 0.181738, -0.12729], [-0.435448, 0.059544, 0.006033, 0.018605, -0.005476, 0.006233, -0.482601, -0.040176, -0.224994, 0.087701, -0.007017, -0.281774, 0.008455, -0.022092, 0.06202, -0.433935, -0.152577, 0.072257, 0.059113, -0.003845, 0.032535, -0.03856, 0.177539, 0.197532, -0.003953, -0.031385, -0.087214, -0.042507, 0.036192, -0.272779, -0.04181, 0.025555], [-0.174264, 0.020469, 0.03348, -0.339669, -0.375858, 0.110556, -0.178148, 0.034727, 0.086465, -0.121816, -0.365998, -0.140732, 0.18516, 0.172289, 0.007927, -0.096675, 0.087165, 0.088858, 0.075344, -0.285378, -0.140234, -0.00388, -0.072482, 0.075435, 0.046014, 0.128891, -0.126756, 0.006008, -0.402293, -0.084688, -0.014196, -0.510633], [0.111511, -0.056931, 0.131058, -0.01551, 0.233235, 0.123318, 0.290724, 0.163522, 0.238848, 0.142851, 0.362525, -0.148301, 0.093704, -0.137325, -0.120066, 0.04387, 0.233595, 0.121552, 0.180363, 0.051247, -0.085871, 0.190802, 0.167672, -0.291048, 0.033202, 0.248076, 0.400616, 0.007801, 0.389459, 0.094026, 0.182412, 0.292374], [-0.342984, 0.151675, -0.034389, 0.045109, 0.119227, -0.088162, 0.081426, -0.232877, -0.526181, 0.270082, -0.040248, -0.160886, 0.221577, -0.04313, 0.118229, 0.013172, 0.023481, -0.014217, -0.013845, -0.06202, -0.141876, 0.152483, -0.089596, -0.190368, -0.009773, 0.11274, 0.019171, -0.032919, 0.030974, -0.112644, 0.016505, -0.199552], [0.0852, 0.112753, 0.187429, 0.21306, 0.020125, 0.103247, 0.372806, -0.02808, -0.348033, 0.101239, -0.159708, -0.207377, 0.059072, -0.320426, -0.094368, 0.173128, 0.05365, -0.126622, -0.091021, 0.041908, 0.184295, 0.2105, -0.142995, -0.054742, 0.014734, 0.10286, 0.157564, 0.094905, 0.102979, 0.052617, 0.061645, -0.07565], [0.397827, 0.10483, 0.081513, 0.05235, 0.074848, 0.179693, 0.282672, -0.117467, 0.200989, -0.206517, -0.174111, -0.362434, 0.124761, -0.165568, 0.077742, 0.009974, 0.005948, 0.080274, -0.017728, -0.162255, -0.099071, -0.063499, 0.048993, -0.44798, 0.238544, 0.115676, -0.073111, -0.134543, 0.006385, 0.034761, -0.065343, 0.057507], [-0.061845, 0.036995, -0.135168, 0.086615, -0.169623, 0.109871, -0.097988, 0.052408, -0.095349, 0.082456, 0.036403, -0.253538, -0.087797, 0.154083, -0.045689, 0.002691, 0.120387, 0.228436, 0.011083, -0.151541, -0.090717, -0.196319, -0.05458, 0.108877, -0.064067, 0.109879, 0.02728, 0.053279, -0.239471, 0.042631, -0.082658, 0.262348], [-0.034431, 0.13115, 0.168494, -0.0608, 0.098741, -0.101127, -0.109339, -0.228287, -0.1724, 0.098222, 0.266437, 0.184477, -0.088365, 0.187937, -0.207701, -0.644735, -0.076172, 0.074941, 0.270163, 0.047837, 0.110787, 0.025766, 0.076373, -0.122903, 0.086457, -0.272442, 0.052304, -0.08185, 0.008827, -0.231346, 0.19768, 0.211538], [0.287759, -0.081775, 0.144848, -0.019033, 0.195464, 0.116518, 0.024271, 0.110659, 0.250961, 0.062718, 0.15541, 0.227675, 0.103886, 0.009989, 0.247644, 0.226934, 0.306102, 0.016957, 0.131859, 0.122696, 0.036684, -0.031342, 0.058889, 0.125748, -0.108907, 0.105897, 0.105055, -0.017643, -0.050641, 0.329248, 0.046016, 0.175712], [-0.035764, 0.171518, 0.080095, -0.08, 0.072888, -0.032517, -0.239314, -0.084477, -0.127255, -0.002738, 0.106798, 0.151947, 0.159163, 0.136684, 0.140347, -0.131378, 0.050474, 0.045277, -0.032011, 0.292461, 0.197011, 0.043159, -1.4e-05, -0.03773, -0.013139, -0.010632, 0.010507, 0.106628, 0.088669, -0.011532, 0.121438, 0.127153], [-0.482525, -0.025412, -0.005826, -0.068568, 0.038675, -0.32949, -0.412012, 0.058022, -0.023892, -0.01741, -0.439301, 0.180423, -0.055372, 0.099659, -0.402578, -0.520665, -0.065121, -0.158885, 0.136842, -0.092203, 0.100185, -0.037252, 0.127149, 0.307459, 0.044833, -0.303127, -0.005354, 0.139221, 0.12874, -0.323028, -0.013094, -0.328568], [-0.437423, 0.172504, -0.009921, 0.111288, -0.224061, -0.261158, -0.06288, -0.257704, 0.044719, -0.102612, -0.009223, -0.010872, 0.145952, 0.077784, 0.251377, 0.050891, -0.065638, -0.429869, 0.015062, 0.034802, -0.115318, -0.012545, -0.157082, 0.033768, -0.293931, -0.295589, -0.054515, -0.237833, -0.044629, 0.04518, 0.068667, 0.171922], [0.229142, 0.025451, -0.002464, 0.050591, 0.037726, 0.178146, 0.229712, -0.074901, 0.166935, -0.123435, -0.410763, 0.05946, -0.096848, -0.048816, -0.128411, 0.155028, 0.052179, 0.09058, 0.064568, 0.18595, 0.011607, 0.014994, 0.200032, -0.032882, -0.1107, 0.027322, -0.142023, -0.103143, -0.305891, 0.11029, -0.053325, -0.235424], [-0.354137, 0.044439, -0.147245, -0.13724, 0.238848, -0.011247, -0.083599, -0.20075, -0.321234, 0.122487, 0.029368, 0.058841, -0.054648, 0.015568, -0.039538, -0.16194, -0.048044, -0.124874, -0.108366, -0.023282, -0.11591, 0.085829, -0.106611, 0.009432, 0.003512, -0.033275, 0.014406, -0.038169, -0.228712, -0.380894, 0.003478, 0.238765], [0.074364, 0.105121, -0.135439, 0.012745, 0.356257, 0.133801, 0.145274, -0.018637, 0.025851, 0.255313, -0.193987, -0.430217, -0.170782, 0.092837, -0.198851, 0.005804, -0.023452, 0.009369, -0.059838, 0.052433, 0.006208, 0.053694, -0.183907, -0.340615, 0.13938, 0.097981, -0.080934, 0.03495, 0.054724, 0.25097, 0.242065, 0.050786], [0.453292, 0.005519, 0.187537, 0.044192, 0.11093, 0.027892, 0.2983, 0.02372, -0.328986, 0.130756, 0.128717, 0.28207, 0.233275, 0.289853, -0.35996, -0.066943, 0.162317, 0.39913, 0.05092, 0.211569, 0.104344, 0.138478, -0.375474, -0.090704, 0.367283, -0.162427, 0.080695, 0.179578, 0.093926, 0.003599, 0.09882, 0.202935], [-0.214652, -0.127144, 0.03272, 0.09063, -0.137437, -0.10713, -0.107947, 0.005733, -0.254481, -0.029187, -0.040686, 0.07112, -0.040912, -0.089825, -0.175147, -0.090431, -0.051782, -0.032565, -0.000536, -0.117279, -0.052708, 0.034541, 0.119949, 0.078495, 0.142899, -0.02404, -0.073533, 0.003765, -0.076305, -0.326125, 0.059505, 0.148923], [0.159498, -0.049321, -0.062425, -0.057364, -0.129083, 0.038578, 0.100174, 0.060741, -0.124864, -0.125825, 0.035058, -0.11907, -0.039052, -0.112137, 0.189585, -0.081473, -0.058816, 0.102071, -0.168825, 0.184037, -0.13734, -0.251233, -0.098827, -0.28594, 0.021938, 0.112979, -0.057258, -0.107153, 0.005812, 0.130067, -0.011603, -0.101585], [0.133253, -0.005181, -0.016421, 0.085651, -0.34022, -0.032337, 0.148273, 0.023011, 0.31925, 0.140482, 0.129037, -0.256983, -0.092925, 0.121202, 0.254227, -0.12046, 0.136549, -0.119153, 0.010153, 0.050815, -0.073387, -0.108178, -0.108593, -0.060583, 0.120949, 0.018136, 0.136016, -0.009227, -0.306822, -0.130552, 0.007527, -0.290889]], [-0.20077, 0.170596, 0.169031, 0.092608, 0.064211, 0.064963, -0.053134, 0.148131, -0.085435, -0.235279, -0.078033, -0.571195, 0.059273, 0.002155, 0.046211, -0.016843, 0.072314, 0.04506, -0.16445, 0.099875, 0.230921, 0.119195, 0.128887, 0.096648, -0.278705, 0.099649, -0.01258, 0.050961, -0.121826, -0.215774, 0.078822, -0.161376]),
    ([[0.322758], [-0.113936], [-0.072992], [-0.090109], [-0.141452], [0.093105], [0.269396], [0.129183], [0.548511], [-0.288272], [-0.252748], [0.339548], [-0.088047], [0.159371], [-0.319517], [0.214885], [0.178734], [0.201792], [0.086575], [-0.150062], [-0.062885], [-0.069377], [0.117509], [0.110239], [0.22551], [0.058522], [-0.117045], [0.086855], [-0.211753], [0.202304], [-0.109037], [-0.251461]], [0.069449]),
]
SEQ3_TM = [2.745782, -5.4e-05, 5.4e-05, 0.0, 0.050103, 0.050103, -0.0, 0.0, 0.0, 1.237664, 5.893173, 5.893173, 0.0]
SEQ3_TSD = [1.07979, 0.125496, 0.125496, 0.094703, 1.452965, 1.452965, 0.649941, 0.208375, 0.168072, 0.588022, 1.658685, 1.658685, 0.651067]
SEQ3_XM = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.2432, 0.0, -0.0, 5.880932, 5.881343, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000355, 4.023462]
SEQ3_XS = [1.05953, 0.922718, 0.876153, 0.773898, 0.683235, 2.403435, 14.71591, 0.720733, 12.666353, 0.704713, 0.651491, 0.542636, 1.661121, 1.661184, 0.999997, 4.405087, 1.042989, 0.351861, 129.848557, 328.737427, 995.020813, 1.340632]
SEQ3_YSC = 1.668535590171814
SEQ3_WI = [[0.036391, 0.242363, -0.69061, -0.603953, -0.023129, -0.142056, -0.00592, -0.952689, -0.521256, -0.5668, -0.213249, -0.230103, 0.926895, -0.666272, -0.715379, -0.398968, 0.046413, -0.128167, -0.016587, -0.481889, 0.285659, 0.240286, -0.335013, -0.372545, -0.230813, -0.031437, -0.031856, -0.350103, 0.002484, -0.378565, -0.368797, -0.431719, -0.153856, -0.456736, -0.571228, 0.213684, -0.102733, -0.156524, 0.03639, -0.26837, -0.440005, 0.200209, -0.17817, -0.095665, -0.324601, 0.096348, -0.147888, 0.213883], [-0.763928, 0.104342, 0.666438, -0.797483, 0.068189, 0.753195, 0.514044, -0.194765, 0.04038, 0.028592, 0.955103, 0.545931, -0.361118, 0.040469, 0.003137, -0.341152, 0.027254, 0.305219, 0.213463, -0.24624, 0.296162, 0.022898, 0.615827, -0.424449, -0.164328, -0.289354, -0.490759, -0.256122, -0.125619, -0.69745, -0.073652, 0.208875, 0.095552, 0.097536, 0.039185, -0.776359, -0.162005, -0.127681, 0.00142, 0.266775, -0.073381, 0.01703, 0.148232, 0.08932, -0.104098, 0.426668, 0.36382, -0.152953], [-0.42708, -0.276326, -0.071869, 0.115283, 0.449347, -0.649193, -0.55792, 0.146524, -0.291227, -0.086992, 0.442872, -0.336488, -0.25046, 0.360772, 0.05912, 0.061051, 0.029146, -0.476583, -0.204884, 0.153682, -0.232849, -0.112457, 0.053489, 0.491393, 0.635664, -0.022893, 0.201267, -0.254847, 0.027532, 0.233591, 0.383789, -0.229744, -0.519714, -0.233813, -0.169727, -0.26642, 0.192727, -0.119343, 0.244636, -0.023959, 0.514224, -0.268322, 0.0101, -0.500349, 0.096336, -0.06655, 0.089069, -0.010364], [-0.713175, 0.118195, 0.360618, 0.423972, 0.389491, -0.199077, -0.082002, 0.151844, -0.272901, -0.117893, 0.446803, 0.417357, -0.516936, 0.401162, 0.302029, 0.012161, 0.106989, 0.050092, 0.062689, 0.150211, 0.138637, -0.54245, 0.253315, 0.3309, -0.171275, -0.361358, -0.546472, -0.286173, -0.137204, -0.297858, -0.271221, -0.049157, -0.173216, -0.032963, 0.330148, 0.269868, 0.145052, 0.088346, -0.175627, -0.065131, 0.015535, 0.079188, 0.107593, 0.085305, -0.104829, 0.405677, -0.068515, -0.075537], [-0.362995, -0.188614, -0.129146, -0.225796, 0.009734, 0.807199, -0.234629, 0.288353, 0.615075, 1.026426, -0.213191, -0.084999, -0.024177, -1.483576, 0.692944, -0.941219, -0.35333, -0.615817, -0.092574, -0.163686, -0.230894, 0.361907, -0.198122, 0.111331, -0.199875, 0.312933, -0.641752, 0.122168, -0.146626, -1.664719, 0.234215, -0.051805, -0.991919, 0.361607, -0.31296, -0.812641, 0.425331, -0.076566, -0.111689, 0.24917, 0.002483, -0.057984, 0.520268, -0.133579, -0.239596, 1.113436, 0.414641, 0.466998], [0.129474, -0.359477, 0.529391, 0.002469, -0.719259, 0.189204, 0.21868, -0.084041, -0.387147, 0.1742, 0.003113, 1.079538, -0.16789, -0.295239, -0.072418, 0.011289, 0.656062, -0.560841, 0.455933, -0.202436, -0.257059, -1.236176, 0.215024, -0.338744, -0.304041, 0.052041, 0.259986, 0.772921, -3.084357, 0.408817, -0.54673, 0.072648, 0.287482, 0.257932, 0.030875, 0.125984, 0.740912, -0.730811, 0.059301, 0.087861, -0.533542, -0.275104, -0.262772, -0.053432, 1.128388, 0.025313, -0.068786, -0.033912], [0.155591, -0.196183, -0.212541, 0.475457, 0.044002, 0.326744, -0.940004, -0.554492, -0.195112, 0.159146, 0.336205, 0.315024, -0.060347, -0.153236, -0.752271, -0.361004, 0.341283, 0.21738, 0.005244, -0.341369, -0.511098, 0.387198, 0.364495, 0.133101, -0.101109, -0.104848, -0.304786, -0.249797, 0.227828, 0.539689, 0.520599, 0.234464, 0.057826, -0.190234, -0.0156, -0.143034, 0.220172, 0.121142, -0.055512, -0.203662, 0.059048, 0.586737, 0.346727, -0.038025, 0.133197, -0.308489, -0.001185, 0.411337], [0.236585, -0.291151, -0.396521, 0.075518, 0.055414, 0.414763, -1.31235, -0.7296, 0.031208, 0.665373, 0.066791, 0.03934, 0.24833, 0.122521, -0.914627, 0.156109, 0.309572, 0.309224, 0.158021, -0.219039, -0.284391, 0.197731, 0.232722, -0.453062, -0.147451, 0.122356, -0.135518, -0.540906, 0.042103, 0.015821, 0.088298, 0.158453, 0.139525, 0.124292, -0.126921, 0.073038, 0.345212, 0.106754, -0.115246, 0.135134, -0.024497, 0.214375, -0.083338, -0.177489, -0.199194, -0.18077, -0.1841, 0.422745], [0.099985, -0.416186, -0.713244, 0.374443, -0.178425, 0.21463, -0.763306, -0.676996, -0.039869, 0.376401, -0.096343, 0.293431, -0.20373, 0.288293, -0.740241, -0.150549, -0.043528, 0.512243, 0.249081, -0.269485, -0.176031, 0.143424, 0.331095, 0.209618, -0.39193, -0.191513, -0.006707, -0.702097, 0.360029, 0.449664, 0.210007, 0.423392, -0.070334, 0.270227, 0.021528, 0.037336, -0.235305, -0.01436, -0.108309, -0.46145, -0.261619, -0.158692, -0.313875, -0.074078, 0.192251, -0.275184, 0.267335, 0.029286], [0.092373, 0.941157, 0.007385, -0.445847, 0.438993, 0.879805, 0.666436, 0.817554, -0.038957, -0.668511, -0.355141, 0.351071, 0.189498, -0.11416, -0.342101, 0.578983, -0.409813, -0.10323, -0.450335, 0.129445, -0.168363, 0.059969, -0.441445, 0.468827, -0.241718, 0.657613, 0.114992, -0.853982, -0.156135, -0.1698, 0.297872, 0.153781, 0.448815, 0.309222, 0.229022, -0.054198, 0.014448, -0.082562, 0.064909, -0.725142, -0.02896, -0.459575, -0.077066, 0.010199, 0.220482, -0.125114, 0.375344, 0.203132], [0.284248, 0.781528, -0.257653, -0.000433, 0.264117, -0.781803, -0.031775, -0.107297, 0.190462, -0.073077, -0.765186, 0.115323, 0.351473, 0.172837, -0.10165, -0.117956, 0.376086, -0.782976, -0.418889, -0.059859, 0.280695, -0.046074, -0.206455, 0.183631, -0.231536, -0.17214, -0.464951, -0.374089, 0.410139, -0.408943, -0.280842, -0.648689, -0.072953, 0.12201, 0.213121, 0.044768, -0.009948, -0.135641, -0.013289, 0.044893, 0.106318, -0.005201, 0.189804, 0.070423, 0.014502, 0.090983, -0.183092, -0.08615], [-0.127569, 0.632001, -0.796563, -0.45676, -0.104356, -0.357977, 0.182376, -0.269452, 0.220168, 0.330535, -0.716914, -0.679767, -0.019989, 0.181025, 0.160791, -0.359462, 0.206954, 0.116717, -0.294226, -0.249725, -0.159516, -0.530176, -0.259231, 0.010798, -0.472929, -0.35556, -0.410597, -0.114646, -0.124487, -0.364859, 0.06475, -0.156251, -0.218957, -0.117294, 0.03717, -0.162148, -0.114312, 0.126678, -0.061813, -0.080923, 0.203743, 0.013245, -0.12525, 0.13538, 0.253968, 0.161291, 0.011395, 0.155483], [0.164357, -0.214191, 0.28104, 0.189293, 0.520017, -0.418287, 0.244945, -0.001341, 0.287206, 0.108421, -0.153222, -0.125447, 0.06857, -0.374806, -0.230867, 0.159739, -0.348571, -0.485393, -0.139053, -0.349676, 0.103847, 0.328961, -0.109603, -0.10189, 0.274429, -0.067255, -0.004701, -0.188832, 0.041225, -0.585784, 0.435713, 0.002811, -0.10965, 0.177562, 0.251976, -0.009749, 0.073461, -0.407966, 0.000238, 0.09811, 0.197184, 0.051472, -0.072148, -0.114585, -0.060759, -0.172428, 0.062931, -0.009311]]
SEQ3_BI = [-0.075721, -0.019555, -0.287484, 0.283261, -0.108861, -0.25138, 0.02517, -0.106976, 0.161512, -0.125283, 0.218807, -0.164456, -0.301277, -0.022214, 0.313134, -0.016469, 0.933076, 0.647628, 1.083868, 1.015199, 0.49386, 0.293528, 0.51213, 0.371561, 0.760064, 0.810136, 0.817789, 0.678679, 0.764578, 0.325138, 0.788239, 0.394991, 0.000901, 0.252088, -0.039095, 0.22615, 0.245486, 0.340199, -0.144819, -0.159464, 0.229742, -0.020657, 0.44918, -0.080183, 0.317429, -0.205475, 0.167554, -0.298616]
SEQ3_WH = [[0.038003, -0.155903, -0.057077, -0.334187, -0.128829, 0.464836, 0.013431, 0.506388, 0.005473, -0.102322, -0.155356, 0.436075, 0.022038, 0.149498, -0.605743, -0.175801, 1.088289, 0.211476, 0.839777, 0.33443, 0.311883, -0.624295, 0.491455, 0.132665, -0.133176, -0.496101, -0.286388, 0.65203, 0.186336, 0.078739, 0.431219, 0.302319, 0.600738, -0.404288, -0.261666, 0.413396, 0.003634, 0.641032, 0.397205, -0.025627, 0.652436, -0.114853, -0.383449, 0.077033, -0.335993, -0.286897, 0.234907, 0.251412], [0.299877, -0.187175, 1.046849, -0.086146, -0.049575, -0.540114, -0.458396, -0.182971, -0.231239, -0.047236, -0.073471, 0.589514, -0.112724, -0.457293, -0.415871, 0.280099, 0.000632, 0.016516, 0.410205, -0.024909, 0.328886, -0.176632, 0.523644, -0.607558, 0.04402, 0.313549, 0.749723, -0.231422, 0.515635, 0.425121, 0.753106, 0.136229, 0.140338, -0.001006, -0.405975, 0.187382, -0.021723, 0.033933, -0.252574, -0.235647, -0.068849, -0.183164, 0.17617, 0.509416, -0.052544, 0.016509, 0.142054, -0.25334], [0.046682, 0.895192, 0.259409, 0.496451, 0.850051, -0.22153, 0.529035, -0.147273, 0.409659, 0.676978, 0.003347, 0.960628, 0.803702, 0.110903, -0.31975, 0.701236, 0.024235, -0.437457, 0.776097, -0.38171, -0.205555, 0.344406, 0.56671, -0.352306, 0.767656, 0.026813, -0.243242, -0.721364, -0.148704, 0.10376, 0.208323, -0.416409, -0.53379, 0.132988, 0.737068, 0.118986, -0.203337, 0.133588, 0.238979, 0.241473, 0.30359, 0.224394, 0.018155, 0.216999, -0.415006, -0.112862, 0.005497, 0.393264], [0.251404, 0.294679, 0.117608, 0.421784, -0.53531, -0.42399, -0.165671, 0.31816, -0.358854, -0.588302, 0.049227, 0.494965, -0.301842, 0.074318, -0.357092, -0.454738, -0.050987, -0.525326, 0.361323, -0.001125, -0.075639, -1.125078, 0.415294, 0.229399, -0.028513, -0.470681, 0.370331, 0.398635, 0.111829, 0.777687, 0.393987, -0.005656, 0.048619, -0.100964, -0.193867, 0.614707, 0.677863, -0.019972, -0.128418, 0.259369, 0.013067, -0.617889, -0.404697, -0.113594, 0.359103, -0.167848, 0.019745, 0.396747], [-0.256335, -0.292613, 0.457437, 0.193573, -0.944746, 0.462062, -0.471839, -0.255886, -0.220121, -0.720267, 0.213006, 0.815869, 0.387393, 0.250243, -0.419765, -0.019314, -0.595924, 0.086819, -0.527984, -0.194411, -0.835794, 0.389707, 0.580448, -0.396618, 0.114888, -0.592616, 0.381149, -0.095991, -0.267111, 0.285614, 0.649712, -0.006733, -0.173571, 0.445809, 0.16951, -0.003498, 0.755073, -0.181579, -0.277161, 0.189541, -0.086958, -0.093225, 0.038517, -0.061144, -0.315396, 0.061917, 0.310559, 0.010731], [-0.157048, -0.734748, 0.437015, -0.116033, 0.285554, 0.386126, -0.142422, -0.079846, 0.128787, 0.487786, 0.24362, 0.053398, -0.180365, -0.174738, 0.110897, 0.220639, 1.014291, 0.158302, 0.278525, 1.136299, 0.725993, 0.705013, 0.11415, 0.780853, 0.352173, -0.178806, 0.430717, 0.884596, 0.444189, 0.433978, 0.862435, 0.50175, 0.327934, -0.005966, -0.070598, -0.068297, -0.515095, 0.469445, -0.149957, -0.022588, 0.370566, 0.209938, 0.17873, -0.126447, 0.384347, -0.351265, 0.294288, -0.154632], [0.131378, 0.057283, -0.170272, 0.271863, 0.038683, 0.285312, 0.121777, 0.836649, -0.047637, 0.412086, -0.308188, -0.029616, -0.052628, 0.063156, -0.12709, 0.11902, 0.128627, 0.490479, 0.378832, -0.714269, 0.282067, -0.196526, 0.132284, -0.825563, -0.345048, -0.639475, 0.021598, -0.625146, -0.061509, -0.039686, -0.34212, -0.068284, 0.499577, -0.449551, 0.189837, 0.394231, -0.07466, -0.559495, 0.759932, 0.473127, -0.054843, 0.162245, -0.278077, 0.04761, -0.283454, 0.117115, 0.087365, 0.564584], [-0.237826, 0.741908, 0.060868, 0.813469, -0.060981, -0.097083, 0.462283, 0.325815, -0.395921, 0.656094, 0.839872, 0.361122, -0.188249, 0.307683, 0.589957, 0.304339, 0.082347, -0.361526, 0.586112, 0.453856, -0.515387, 0.694888, 0.505037, 0.651312, -0.954091, 0.113568, -0.209367, 0.212798, -0.461838, 0.528231, 0.565786, -0.117314, -0.260732, 0.276108, 0.679377, 0.10083, 0.083868, 0.288626, 0.003845, 0.898652, 0.000531, 0.211147, -0.001184, 0.118783, 0.65997, -0.642957, -0.29477, -0.067575], [-0.258285, -0.599538, 0.494092, 0.069025, 0.476332, 0.432842, -0.489526, -0.41801, -0.037392, 0.299786, -0.483966, -0.314138, -0.514209, -0.017583, -0.222266, -0.487185, -0.209089, -0.411467, 0.458307, 0.366763, -0.123161, 0.609482, 0.141468, -0.013108, -0.222718, 0.266026, -0.195532, -0.848815, -0.535097, -0.677288, 0.182181, -0.136567, 0.257121, 0.282768, -0.215778, 0.366395, -0.138672, 0.754631, 0.480555, 0.055339, 0.521459, 0.217765, 0.13847, -0.125387, 0.179693, -0.23663, 0.602538, -0.077552], [-0.241296, -0.309804, 0.355816, 0.247573, 0.132107, 0.238481, 0.114083, -0.287404, 0.15989, 0.20838, 0.512718, 0.028613, -0.243229, -0.69339, 0.187168, -0.02231, 0.170992, 0.354075, 0.671642, 0.328144, 0.522285, 0.76843, -0.006551, 0.146692, -0.873586, 0.085005, -0.122853, -0.131567, -0.213949, -0.404672, 0.371116, -0.198184, -0.378945, 0.513835, 0.315075, -0.608682, -0.61344, -0.293285, -0.334838, -0.09995, 0.208757, 0.401859, 0.609316, 0.078104, -0.050178, 0.074367, -0.065792, -0.515552], [0.04143, -0.283205, 0.135479, -0.127949, 0.4189, -0.131308, 0.107408, 0.028881, 0.408074, 0.00285, 0.364408, 0.100078, -0.228135, -0.127458, 0.025117, 0.132279, 1.028958, 0.585397, 0.562079, 0.497031, 0.533097, 0.797072, 0.751629, -0.009549, 0.597399, 0.780201, 0.136669, 0.824239, 1.063106, 0.41493, 0.748726, 0.552249, -0.160889, 0.408255, -0.233242, -0.09518, 0.007026, -0.077903, -0.07019, -0.290027, -0.085745, 0.225938, 0.349773, 0.161447, -0.209538, -0.016221, -0.073279, -0.553274], [0.609955, 0.214887, -0.434506, -0.012376, -0.761674, -0.025133, 0.437268, 0.556141, -0.533464, -0.399355, -0.205996, -0.274032, 0.10221, 0.206581, 0.055772, 0.063224, -0.367788, -0.2713, -0.068337, -0.276374, -0.233364, -0.004625, -0.550395, 0.127511, -0.017869, -0.092733, -1.151125, -0.207598, 0.230618, 0.117321, -0.051416, -0.266892, -0.111509, -0.162669, 0.085426, 0.409339, 0.132177, -0.299196, -0.358953, 0.154009, -0.182914, -0.443563, -0.064694, 0.79902, 0.029587, -0.003292, -0.051663, 0.15051], [0.491094, 0.131967, -0.570519, -0.048986, -0.563052, -0.381466, 0.309399, -0.222967, 0.364459, -0.279616, -0.054884, -0.144746, -0.68704, 0.252446, 0.192535, -0.793702, 0.676756, -0.235318, -0.495276, 0.130235, 1.330055, -0.185276, -0.571666, 0.150934, 0.273741, -0.219042, 0.397468, 0.208699, 0.469633, 0.54506, -0.150981, 0.005876, -0.177498, -0.124136, -0.581141, 0.248013, -0.271829, -0.274219, -0.281143, -0.13818, -0.282032, 0.046771, -0.100337, -0.061943, 0.526447, -0.316864, -0.450255, -0.05338], [0.254086, 0.232206, -0.259445, -0.43958, -0.271238, 0.169499, -0.127087, -0.224872, 0.365178, 0.024941, 0.190798, 0.001073, 0.791275, -0.272374, 0.311699, 0.150512, -0.803271, 0.005978, -0.355273, -0.236082, -0.163679, -0.253088, -0.759652, -0.211093, -0.056131, -0.851925, -0.421424, -0.952863, 0.177516, 0.313926, -1.069333, -0.320079, -0.391128, 0.192986, 0.288505, -0.207674, -0.077318, -0.331296, -0.332934, -0.065874, -0.559135, 0.195079, 0.267657, 0.636677, -0.185149, 0.444048, 0.182705, -0.136344], [-0.106975, -0.877496, 0.795599, -0.56592, -0.149542, 0.745501, -0.251785, 0.15111, -0.095479, -0.240971, -0.491978, -0.189763, 0.405606, -0.418731, -0.335973, 0.125116, -0.331301, 0.493081, -0.440097, 0.070935, -0.414145, -0.049046, -0.525097, -0.584351, -0.737627, -0.532972, 0.510505, 0.261283, 0.590233, -0.354576, -0.29879, 0.160615, 0.623536, -0.246503, 0.039368, 0.074584, 0.23129, -0.061561, 0.390389, -0.341547, 0.363584, 0.066358, 0.103275, -0.42748, -0.618846, 0.205421, 1.009114, -0.287151], [-0.185344, 0.158031, 0.191678, -0.24547, 0.061886, -0.072308, 0.241733, 0.077763, 0.14288, 0.097496, -0.52767, 0.18464, 0.53989, -0.085437, -0.195889, -0.47158, -0.563463, -0.445923, -0.540327, -0.458308, -0.815619, -0.796841, -0.221286, -0.686365, -0.60927, -0.335201, -0.268075, -0.495268, -0.688545, -0.575669, -0.85659, -0.158723, 0.089601, -0.464377, 0.168359, 0.081407, 0.147369, 0.311632, 0.433402, 0.147974, -0.227367, 0.349053, -0.401923, -0.637057, -0.070905, 0.413798, 0.320047, 0.491108]]
SEQ3_BH = [0.174385, -0.199795, 0.072273, -0.04717, -0.13255, -0.014636, -0.026129, -0.026304, 0.055127, -0.088757, 0.330037, 0.13439, 0.010483, 0.109552, 0.006549, 0.095576, 1.265636, 0.268672, 0.912638, 0.607426, 0.775078, 0.499327, 0.827256, 0.698867, 0.549509, 0.594069, 0.633546, 0.888565, 0.60976, 0.312682, 0.636095, 0.311113, 0.154178, 0.04753, 0.059395, -0.146689, 0.051057, -0.107502, -0.376758, -0.061051, -0.048393, 0.148386, 0.356355, -0.296261, 0.006324, -0.148907, -0.129575, -0.315243]
SEQ3_HEAD = [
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
        'gate_thr': 24.0,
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
        'pred_scale': 1.15,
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
        'ens_n': 2,  # exp_r4_ens: extra seed GRUs averaged with the base GRU (0 = base)
        'ens_w0': -1.0,  # weight of the base GRU (< 0 = equal weights)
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
        'slw_thr': 3.0,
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
            # exp_r4_ens: the base GRU + ens_n seed GRUs, ONE block-diagonal GRU and head (one matmul per layer). Members
            # with their own normalisation get their own copy of the clipped token / head features (group k rows).
            mem = [(SEQ_TM, SEQ_TSD, SEQ_XM, SEQ_XS, SEQ_YSC, SEQ_WI, SEQ_BI, SEQ_WH, SEQ_BH, SEQ_HEAD)]
            mem += [(SEQ2_TM, SEQ2_TSD, SEQ2_XM, SEQ2_XS, SEQ2_YSC, SEQ2_WI, SEQ2_BI, SEQ2_WH, SEQ2_BH, SEQ2_HEAD), (SEQ3_TM, SEQ3_TSD, SEQ3_XM, SEQ3_XS, SEQ3_YSC, SEQ3_WI, SEQ3_BI, SEQ3_WH, SEQ3_BH, SEQ3_HEAD)][:max(0, int(params['ens_n']))]
            M = len(mem)
            w0 = float(params['ens_w0'])
            mw = [1.0 / M] * M if w0 < 0 or M == 1 else [w0] + [(1.0 - w0) / (M - 1)] * (M - 1)
            groups = []
            gi = []
            for mm in mem:
                k = next((q for q, gg in enumerate(groups) if gg[0] == mm[0] and gg[1] == mm[1] and gg[2] == mm[2] and gg[3] == mm[3]), -1)
                if k < 0:
                    groups.append(mm[:4]); k = len(groups) - 1
                gi.append(k)
            G = len(groups)
            nt = len(SEQ_TM)
            n1 = len(SEQ_BH) // 3
            n = self.sq_n = M * n1
            ntg = G * nt
            tm = np.concatenate([np.array(gg[0]) for gg in groups]); tsd = np.concatenate([np.array(gg[1]) for gg in groups])
            self.sq_xm = np.concatenate([np.array(gg[2]) for gg in groups]); self.sq_xs = np.concatenate([np.array(gg[3]) for gg in groups])
            self.sq_g = G
            W = np.zeros((ntg + n, 4 * n))
            bias = np.zeros(4 * n)
            for m, mm in enumerate(mem):
                wi = np.array(mm[5]); bi = np.array(mm[6]); wh = np.array(mm[7]); bh = np.array(mm[8])
                tr = slice(gi[m] * nt, (gi[m] + 1) * nt)
                wn = wi / tsd[tr, None]
                off = (tm[tr] / tsd[tr]) @ wi
                hr = slice(ntg + m * n1, ntg + (m + 1) * n1)
                for blk in (0, 1):
                    c = slice(blk * n + m * n1, blk * n + (m + 1) * n1); g = slice(blk * n1, (blk + 1) * n1)
                    W[tr, c] = 0.5 * wn[:, g]; W[hr, c] = 0.5 * wh[:, g]
                    bias[c] = 0.5 * (bi[g] - off[g] + bh[g])
                g = slice(2 * n1, 3 * n1)
                c = slice(2 * n + m * n1, 2 * n + (m + 1) * n1); W[tr, c] = wn[:, g]; bias[c] = bi[g] - off[g]
                c = slice(3 * n + m * n1, 3 * n + (m + 1) * n1); W[hr, c] = wh[:, g]; bias[c] = bh[g]
            self.sq_w = W
            self.sq_b = bias
            # heads: [x_1..x_G (22 each), h_1..h_M] -> M*64 -> M*32 -> 1 (weighted mean of member outputs * own YSC / SEQ_YSC)
            hd = [[(np.array(w), np.array(b)) for w, b in mm[9]] for mm in mem]
            nx = hd[0][0][0].shape[0] - n1
            a1 = hd[0][0][0].shape[1]; a2 = hd[0][1][0].shape[1]
            W1 = np.zeros((G * nx + n, M * a1)); B1 = np.zeros(M * a1)
            W2 = np.zeros((M * a1, M * a2)); B2 = np.zeros(M * a2)
            W3 = np.zeros((M * a2, 1)); B3 = np.zeros(1)
            for m, ((w1, b1), (w2, b2), (w3, b3)) in enumerate(hd):
                cs = slice(m * a1, (m + 1) * a1)
                W1[gi[m] * nx:(gi[m] + 1) * nx, cs] = w1[:nx]; W1[G * nx + m * n1:G * nx + (m + 1) * n1, cs] = w1[nx:]
                B1[cs] = b1
                W2[cs, m * a2:(m + 1) * a2] = w2; B2[m * a2:(m + 1) * a2] = b2
                sc = mw[m] * mem[m][4] / SEQ_YSC
                W3[m * a2:(m + 1) * a2] = w3 * sc; B3 += b3 * sc
            self.sq_head = [(W1, B1), (W2, B2), (W3, B3)]
            self.sq_lo = tm - 8.0 * tsd; self.sq_hi = tm + 8.0 * tsd
            self.sq_buf = np.zeros(ntg + n)
            self.sq_tva = self.sq_buf[:ntg]
            self.sq_tv = self.sq_buf[:nt]
            self.sq_h = self.sq_buf[ntg:]  # the GRU state lives in the input buffer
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
        tva = self.sq_tva
        for k in range(1, self.sq_g):
            tva[k * len(tv_):(k + 1) * len(tv_)] = tv_
        np.maximum(tva, self.sq_lo, out=tva)
        np.minimum(tva, self.sq_hi, out=tva)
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
                h = h * self.mlp_scale + self.mlp_mean
                if self.sq_g > 1:
                    h = np.tile(h, self.sq_g)
                h = np.clip((h - self.sq_xm) / self.sq_xs, -8.0, 8.0)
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

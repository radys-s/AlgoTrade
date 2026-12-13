"""mm_r3_gru3 (home, R3 upload candidate): mm_r3_gru2 (gate_thr 14) + rt_ms 150, fq_k_sp2 1.5 and a 50 ms hysteresis after passive flips (hy_only 1, hy_ms 50, hy_k 0.2; exp_r3_hyst): round3 653,327 / mirror 639,714 / round2 447,310; holdout 157,925 / 158,799 / 112,106 (gru2 638,024 / 625,673 / 447,035; holdout 157,152 / 158,439 / 112,310).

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
    # rfit 19 (h200_r3m_75); params rfit=19
    (0.005415, (0.3303941, -1.9259269, 4.2404875, -1.4825975, 0.5955986, -0.4271199, 0.0057687, 0.0997469, 0.0100156, -0.0028265, -0.1671455, 0.2063794, 0.0448473, -0.0450412, -0.0610664, 0.0078129, 0.11599, -0.4641638, 0.0004312, 0.0003986, -1.65e-05, -0.0001859)),
)
# exp_r3_mlp: 22-32-16-1 ReLU MLP on the same 22 features, target = 200 ms (robust mid at t+5ms+200ms - mid now), fitted on the
# first 75 % of round3 + mirror (research/diag/mlp_r3.py); holdout corr 0.49 vs 0.463 for the ridge. Inputs clipped at +-8 sd.
MLP_MEAN = [0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 1.233382, -0.0, -0.0, 5.906055, 5.906348, 0.0, -1e-06, 0.0, 0.0, 0.0, 0.0, -0.001637, 4.057909]
MLP_SCALE = [1.019957, 0.879338, 0.830501, 0.723114, 0.628298, 2.28085, 12.9744, 0.673953, 10.69429, 0.757186, 0.651131, 0.545643, 1.651632, 1.651633, 0.999999, 4.399308, 1.05635, 0.427403, 127.451202, 323.701813, 938.297913, 1.343849]
MLP_LAYERS = [
    ([[0.066943, 0.120272, -0.358368, -0.115884, 0.010945, -0.175679, -0.261411, 0.112239, 0.1838, -0.114866, -0.031451, -0.188784, 0.022319, -0.149227, 0.267015, -0.132292, -0.076388, -0.41682, 0.115046, 0.201321, -0.458292, 0.162697, -0.017254, 0.008661, 0.536648, -0.250936, 0.146941, 0.062188, 0.481761, -0.221041, 0.14004, -0.049273], [0.049527, 0.165229, -0.239083, -0.042354, -0.066629, 0.171265, 0.111111, -0.316688, 0.045589, 0.025842, 0.140061, 0.121268, -0.035111, 0.166081, -0.061191, -0.202608, 0.138511, -0.094053, -0.030576, 0.335219, -0.271021, -0.113142, 0.220937, 0.135911, -0.409814, -0.085793, -0.027404, 0.105903, 0.136293, 0.185961, -0.016854, 0.015552], [-0.291672, -0.119207, 0.030961, 0.122247, 0.162517, -0.094942, 0.253666, 0.014278, 0.172065, 0.15009, 0.000265, 0.284292, 0.071912, 0.026779, -0.134713, 0.259852, 0.100663, 0.353949, -0.17241, 0.146077, -0.115363, 0.022841, 0.222134, -0.084045, -0.273249, 0.304072, 0.020471, -0.134488, 0.218031, 0.028553, 0.187728, 0.151106], [-0.000635, 0.089779, 0.184897, 0.234758, 0.233159, 0.197303, -0.01192, -0.023077, -0.234368, 0.319151, 0.03369, -0.048972, 0.095157, 0.048649, -0.08427, 0.080902, 0.048699, 0.44223, 0.101248, -0.178398, 0.191833, 0.172732, -0.034094, 0.12217, 0.079339, -0.030245, 0.243988, 0.179318, -0.185257, -0.080207, -0.311141, -0.000833], [0.02545, 0.052024, 0.083945, -0.174566, 0.154057, 0.081128, -0.086149, 0.056167, -0.055505, -0.062265, -0.273824, 0.004291, 0.398352, -0.115718, 0.13195, -0.158535, 0.013204, 0.368176, 0.465274, 0.018586, -0.167041, 0.070921, -0.116818, -0.138021, 0.283977, 0.015354, -0.037041, 0.221298, -0.432361, 0.116947, 0.09942, -0.205754], [-0.046082, -0.213961, 0.017157, 0.016043, 0.291605, -0.152497, -0.017401, -0.098684, 0.067304, -0.117707, 0.091451, 0.021718, 0.179773, 0.047944, 0.019562, -0.060467, 0.116437, 0.25667, 0.103636, 0.148801, 0.20462, -0.072123, -0.020666, 0.04013, -0.551843, 0.124648, -0.116716, 0.190634, 0.145153, 0.111042, 0.234161, -0.266948], [-0.028178, -0.366293, -0.235355, -0.112522, 0.095321, 0.514204, -0.46427, -0.196664, -0.001375, -0.428219, -0.426284, 0.696893, -0.087232, 0.609089, -0.240243, 0.362304, 0.199522, 0.29372, -0.169118, 0.154267, 0.083371, -0.019951, -0.06784, 0.19711, 0.025124, 0.024469, 0.509556, 0.141625, 0.075955, 0.434384, 0.241584, 0.398111], [0.026493, -0.025249, 0.182736, 0.092406, 0.042804, -0.024718, 0.143291, -0.101047, 0.120779, 0.138127, -0.100367, 0.053303, -0.2141, -0.118666, 0.025511, 0.11286, 0.062464, 0.058981, 0.015699, -0.046808, 0.060583, 0.044302, -0.017981, -0.077249, 0.103769, 0.222212, 0.117276, -0.101792, -0.034874, 0.181032, 0.020078, -0.134994], [-0.242958, -0.416172, -0.276257, -0.101694, -0.209015, -0.275512, 0.229838, -0.588181, -0.427902, 0.175556, -0.204039, 0.022584, 0.000452, -0.222633, -0.082669, 0.574998, -0.678333, 0.558933, -0.408714, 0.075776, -0.285633, -0.319221, 0.195898, 0.081872, -0.206058, 0.023249, -0.312369, 0.244347, -0.012093, 0.129399, 0.266651, 0.445851], [0.32444, 0.071472, -0.14634, 0.261524, -0.62179, 0.131166, 0.251585, -0.65535, 0.188753, -0.094319, 0.018025, 0.12533, 0.178684, -0.396574, 0.226798, 0.242977, -0.631209, -0.172422, -0.085186, -0.600798, -0.357081, 0.342211, -0.288159, 0.10646, 0.065198, 0.145692, -0.162816, -0.045557, -0.073317, 0.379005, 0.102916, -0.077891], [0.088014, -0.072944, 0.081135, 0.048031, -0.118287, 0.210904, -0.004548, 0.086928, 0.057418, 0.023458, -0.145608, 0.039913, -0.104034, 0.049363, 0.019398, -0.040156, -0.028357, -0.068551, 0.277338, -0.088502, -0.00418, 0.124905, 0.18883, 0.01386, -0.152409, 0.036733, -0.261399, 0.008652, 0.185204, -0.166706, -0.176721, 0.10537], [-0.322693, -0.158956, -0.401976, -0.129965, -0.402451, -0.190516, -0.011472, -0.330192, -0.49554, 0.31314, -0.022773, -0.121285, 0.069603, -0.418982, 0.01482, 0.209771, -0.027682, 0.177813, -0.067498, 0.172307, -0.042609, -0.143668, -0.101161, 0.026613, 0.120705, -0.196704, 0.024583, -0.191531, -0.073524, -0.132547, 0.279965, 0.400684], [-0.085093, -0.081297, 0.325137, -0.176173, -0.026384, -0.227667, -0.047251, -0.191921, 0.022097, 0.163785, 0.240984, -0.286312, -0.007035, -0.027705, -0.092092, 0.233661, 0.311685, -0.036284, 0.032067, -0.163136, 0.05885, 0.011786, -0.204477, 0.228237, -0.106065, -0.136709, -0.223084, -0.16489, -0.075028, -0.084014, -0.247336, 0.010806], [-0.282997, -0.12814, -0.19534, -0.334562, 0.428732, 0.038923, -0.040778, -0.04184, 0.344938, 0.069975, -0.066574, -0.385734, -0.176927, 0.086314, 0.157292, 0.128472, 0.268988, 0.019416, 0.08695, -0.041762, 0.06346, -0.092785, -0.189507, -0.047271, 0.010201, 0.186727, -0.085047, -0.106782, 0.023611, -0.128958, -0.026165, -0.363271], [-0.065195, -0.153132, -0.080385, -0.688909, -0.027196, -0.292153, 0.712369, -0.328982, 0.042757, 0.01859, 0.055972, -0.251503, -0.05227, -0.105975, -0.615423, -0.423421, 0.12091, -0.256202, -0.377161, 0.237194, -0.183856, 0.154538, -0.161818, 0.24888, -0.041748, -0.151389, -0.304998, -0.231785, 0.105836, 0.203381, -0.116649, 0.179649], [-0.18632, 0.241947, 0.097802, 0.473644, 0.038817, -0.20453, -0.191199, -0.076638, -0.058033, 0.084998, -0.076714, -0.071364, 0.235598, -0.028088, 0.16679, 0.246116, -0.152069, -0.090617, -0.089045, 0.143986, 0.1488, 0.2621, 0.13354, -0.263948, -0.116339, 0.078125, -0.075966, -0.080283, -0.200206, -0.238513, 0.248191, -0.104852], [-0.024095, 0.113596, -0.123797, 0.358121, -0.100889, -0.125164, -0.090714, 0.520833, -0.13413, 0.195057, -0.063276, 0.018434, 0.120175, -0.694796, 0.261976, 0.487608, -0.038586, -0.010077, 0.567651, -0.202001, -0.142432, -0.605223, -0.20975, -0.192642, 0.034903, -0.203975, 0.590032, -0.255833, 0.035756, -0.125958, 0.440037, -0.094081], [0.154172, 0.114625, 0.569564, -0.111379, -0.610456, -0.613659, -0.478289, -0.190994, -0.009435, -0.055415, -0.04209, -0.210513, -0.2225, 0.161215, 0.048415, 0.026395, 0.460373, -0.18949, -0.184556, 0.010055, 0.06885, 0.219711, 0.23177, 0.127199, 0.34185, -0.062599, 0.240196, -0.073394, 0.475098, -0.403108, -0.285911, -0.105996], [-0.108529, 0.096269, -0.025211, -0.055042, -0.139981, 0.050161, -0.15435, -0.015445, 0.053185, -0.043506, -0.127909, -0.077368, -0.061149, -0.022121, 0.016729, -0.0872, -0.043714, 0.044695, -0.109019, -0.057356, 0.032643, 0.050282, -0.035206, -0.008852, -0.027579, 0.044184, -0.00963, 0.270621, 0.025517, -0.068444, 0.08516, -0.008622], [-0.222509, -0.92691, 0.094995, -0.03933, -0.112769, -0.193575, -0.030115, 0.017401, -0.058151, -0.002767, -0.061206, 0.270805, 0.052331, -0.086804, 0.185191, 0.168124, 0.161172, 0.018984, -0.25976, 0.007301, -0.03831, -0.233665, 0.329697, -0.082291, 0.070424, 0.328462, -0.496405, 0.101706, 0.021723, 0.304964, 0.181378, 0.141366], [0.164095, -0.051133, 0.195924, -0.078633, -0.266317, -0.194948, 0.154941, -0.10852, -0.117282, 0.199036, 0.254971, 0.090201, -0.030095, 0.055339, 0.049931, -0.062985, 0.086792, -0.181168, -0.202497, 0.045323, -0.071063, -0.103218, 0.138162, 0.082975, 0.078019, 0.421609, -0.160835, -0.178847, -0.043429, -0.057394, -0.038515, 0.038923], [0.070086, -0.139566, -0.061042, -0.292309, 0.041117, 0.032878, -0.005407, -0.031323, 0.168689, -0.1224, 0.498416, 0.393255, 0.079576, -0.096018, -0.479617, 0.28723, -0.266583, 0.032518, 0.008717, -0.130674, -0.003462, -0.048226, -0.435315, -0.629183, -0.011066, -0.059616, 0.111921, 0.405622, -0.054787, -0.085482, -0.095232, 0.261683]], [-0.278376, -0.099034, -0.204593, -0.053975, -0.317732, -0.091683, -0.047354, -0.174534, -0.609226, -0.704569, 0.499123, -0.472611, 0.247864, 0.067568, 0.046678, 0.155329, 0.341443, -0.088468, -0.009622, -0.350855, -0.295885, -0.24397, 0.113148, -0.169626, -0.001047, -0.296195, 0.034764, 0.312772, -0.120348, 0.103988, -0.091402, 0.082136]),
    ([[0.168585, -0.252286, 0.039887, -0.109907, 0.12596, -0.167051, 0.246393, -0.141371, -0.030026, 0.061707, 0.194228, 0.128337, 0.154953, -0.144466, -0.231496, -0.158408], [-0.11185, -0.001954, -0.65748, -0.182059, -0.130215, -0.272908, 0.144975, -0.485061, 0.083155, -0.127845, 0.105343, 0.033351, 0.012089, 0.038348, 0.233256, 0.046223], [0.024713, -0.003143, 0.275231, -0.060463, -0.017949, 0.334513, 0.250913, 0.346796, 0.339438, 0.160482, 0.332899, 0.175774, -0.150747, 0.211427, -0.002518, -0.014795], [-0.639437, -0.2416, -0.044399, 0.032352, -0.251727, 0.198805, -0.183777, -0.061502, 0.036179, 0.057994, 0.031361, 0.127759, -0.055203, -0.106212, 0.319384, 0.326432], [-0.454435, 0.080872, -0.268573, -0.007907, -0.122726, -0.313976, -0.476468, -0.122549, 0.012155, -0.238251, -0.023788, -0.505511, -0.714493, 0.285875, 0.009196, 0.221654], [-0.002674, 0.189375, 0.278, 0.258679, 0.018169, 0.326685, 0.267519, -0.120731, 0.02031, 0.181177, 0.200836, 0.302716, 0.040863, -0.609574, -0.25271, 0.319428], [0.108734, 0.15706, 0.250209, 0.043576, 0.129074, 0.156547, 0.323675, 0.143479, 0.353787, 0.107248, 0.185543, 0.321341, -0.235009, -0.170051, -0.024423, -0.551516], [-0.113804, -0.3113, -0.11749, -0.104168, -0.010707, 0.30636, 0.158643, -0.111952, 0.148734, 0.194378, 0.208802, 0.004262, -0.460504, 0.139871, -0.000776, 0.065859], [0.181902, 0.068307, 0.026174, -0.216895, -0.245778, -0.13641, 0.246353, 0.124476, 0.327407, 0.336649, 0.338545, 0.100827, 0.251603, -0.167972, 0.373931, -0.116822], [0.239059, -0.197664, 0.080324, 0.126201, 0.162274, -0.011076, -0.010038, 0.100613, -0.45117, 0.229271, 0.00641, -0.816061, 0.598643, 0.146778, -0.073125, 0.00545], [0.097529, -0.057735, -0.1484, -0.040611, -0.176287, -0.487833, -0.097353, -0.108813, -0.227546, 0.116581, -0.055772, -0.125936, -0.076689, 0.064261, -0.137101, -0.478306], [-0.033589, -0.106713, -0.262553, -0.04954, -0.170773, 0.019786, -0.323806, -0.068054, -0.264491, 0.194995, 0.033952, -0.326182, 0.3498, -0.495059, -0.40789, -0.048604], [-0.127255, 0.1263, 0.132122, -0.012348, 0.143074, 0.180594, 0.115362, 0.134678, 0.115873, -0.409901, 0.17746, -0.176669, -0.013763, -0.117479, 0.22609, 0.187761], [0.054243, 0.351503, -0.186892, 0.074319, 0.077268, -0.150439, -0.117804, 0.128678, 0.090459, 0.180649, 0.251682, 0.042095, 0.266992, -0.689368, -0.441449, -0.421321], [-0.215694, -0.024014, 0.145645, 0.06306, -0.108096, 0.161536, 0.006547, 0.066546, -0.054053, -0.477606, 0.027263, 0.170556, 0.112535, 0.397616, 0.059122, 0.322156], [0.181385, 0.199542, -0.161469, 0.035065, 0.032752, -0.142462, 0.157537, 0.000695, -0.627874, -0.368862, 0.120877, 0.054108, 0.010247, 0.032214, -0.118763, 0.310466], [0.261721, -0.075117, -0.31792, -0.005442, -0.132271, 0.012447, 0.160078, 0.033721, -0.324435, -0.236227, 0.047451, -0.516395, -0.122214, -0.12113, -0.126514, -0.469225], [0.093794, -0.562656, 0.307276, 0.140741, 0.155311, 0.063097, 0.028136, 0.28139, 0.275088, 0.54642, -0.204701, 0.636974, 0.217433, 0.157309, 0.022828, 0.015885], [0.127768, 0.132281, -0.386891, -0.072621, -0.230695, 0.143519, -0.469635, -0.453128, -0.023589, -0.187015, 0.205327, -0.430509, 0.124684, -0.09954, -0.001156, -0.33405], [0.137309, -0.147078, 0.070003, 0.216889, 0.261085, 0.064633, -0.012219, 0.134411, 0.194118, -0.022313, -0.344139, 0.290876, 0.173418, 0.321086, -0.363999, -0.223875], [0.042691, -0.089243, 0.230801, -0.101536, 0.249435, -0.040305, 0.027876, -0.104094, 0.170332, 0.218709, -0.07791, -0.036683, -0.110513, -0.443043, 0.016472, -0.409957], [0.205812, 0.130191, -0.097385, -0.106529, 0.005118, -0.424658, -0.164644, -0.260955, 0.046359, 0.126803, 0.047614, 0.107673, 0.280215, -0.384282, -0.192837, 0.22982], [-0.038826, -0.047256, 0.058717, 0.141466, 0.181242, 0.115117, -0.036607, 0.136449, -0.184992, -0.005515, 0.12189, 0.000646, -0.535637, -0.156596, -0.084076, -0.170541], [-0.223482, 0.15001, -0.052376, -0.110291, -0.267031, -0.330386, -0.166686, -0.13269, 0.153282, 0.403131, 0.116884, 0.03204, -0.180861, -0.192244, 0.187456, -0.175297], [0.003585, -4e-06, 0.07922, -0.163196, 0.074003, 0.028042, 0.013547, 0.335226, 0.371282, -0.229818, 0.179316, 0.030298, 0.013467, 0.249659, -0.010651, -0.152682], [0.032085, 0.102724, -0.165203, -0.223382, -0.114059, -0.094106, -0.541972, -0.280941, -0.170173, 0.000357, 0.062926, -0.835212, -0.487093, -0.053907, 0.132584, 0.08954], [-0.023315, 0.119127, -0.102696, 0.290801, -0.093167, -0.744975, 0.123413, -0.277015, 0.035289, 0.101998, 0.089249, -0.114926, 0.166078, -0.347571, -0.090007, 0.022492], [0.044123, 0.089042, -0.075957, -0.12383, 0.073883, 0.070634, 0.114846, -0.029639, -0.029193, -0.432353, -0.11187, -0.296778, -0.113306, -0.199852, -0.015916, -0.101034], [0.166041, -0.346702, 0.277411, 0.239204, 0.185581, 0.175612, 0.292734, 0.182268, 0.295251, -0.003075, 0.007127, 0.308381, -0.029198, 0.024698, -0.014589, 0.107169], [0.078143, -0.537069, 0.121968, 0.149884, 0.210873, -0.207563, -0.346699, 0.206404, -0.13718, 0.171427, 0.155044, -0.267504, -0.131033, 0.001403, -0.066493, -0.118575], [-0.050594, 0.259558, 0.143369, -0.021736, 0.006612, 0.091827, 0.185095, 0.029657, -0.236907, -0.35728, 0.191691, -0.451339, -0.041276, 0.285251, -0.123816, 0.025568], [0.402898, -0.17066, -0.077135, 0.040564, 0.174057, -0.153129, 0.122233, 0.173263, -0.085006, -0.159128, -0.147667, -0.08058, 0.127474, 0.091702, -0.177335, -0.331555]], [0.043458, 0.149123, 0.110197, 0.342115, -0.086261, -0.190143, 0.149109, 0.146057, -0.040206, -0.240387, 0.123344, 0.219386, -0.231043, -0.214568, 0.421145, -0.260841]),
    ([[0.298042], [0.399064], [0.435127], [0.414081], [0.317696], [0.666317], [-0.287826], [0.446264], [-0.610079], [-0.767302], [-0.174593], [-0.626661], [0.825489], [0.968076], [0.43161], [0.946813]], [-0.338221]),
]
# exp_r3_slow: slow-direction ridges (research/diag/slow_r3.py): targets rm(t+1s)/rm(t+5s) - rm(t); (mean, scale, w on clipped z, intercept)
SLW_NAMES = ['d1', 'd5', 'd15', 'd30', 'd60', 'fs20', 'fs50', 'fs70', 'fs150', 'fs300', 'fl1', 'fl3', 'fl10', 'spread', 'hole', 'd5_abs', 'd30_abs']
SLW_STD1 = ([0.0, 0.0, 0.0, 0.0, 0.0, -7.546108291001272e-19, 7.546108291001272e-19, 0.0, 0.0, 1.6978743654752861e-18, 0.0, 0.0, 0.0, 1.232240613980502, 0.0, 5.966187927815806, 14.89545073636175], [4.84636859198212, 11.75951390089026, 19.444828455429125, 25.35692689478354, 34.69348778951227, 1.023785965479704, 0.8835995739934038, 0.8341675367341286, 0.7258298308787036, 0.6303098602816982, 939.3928403585505, 1665.0692101965788, 2975.0770665754285, 0.5677248883233125, 0.43221930100946554, 10.133645385319308, 20.520703908685007], [-0.30162275415038114, 0.02823086719450577, -0.06996426376957159, -0.03961008184054012, 0.003341342517940403, 0.6996990466473364, -3.8994252920921424, 6.68434148334, -4.354653838744496, 2.4396694005261232, 0.231590644527058, -0.09355699340554056, -0.18760311208474853, -0.008353986196611391, 0.38980241135999855, 0.0015446629860642585, 0.0004657713673523611], (0.0))
SLW_STD5 = ([0.0, 0.0, 0.0, 0.0, 0.0, -7.552361978829417e-19, 7.552361978829417e-19, 0.0, 0.0, 1.6992814452366187e-18, 0.0, 0.0, 0.0, 1.2323782729860528, 0.0, 5.969883379890588, 14.899700394933951], [4.848318109281616, 11.764292345260863, 19.451727900064906, 25.36585477477367, 34.7066439494089, 1.0240868561669956, 0.8838581897273222, 0.8344085493754315, 0.7260306565079572, 0.6304745466287232, 939.6747578125994, 1665.547042902018, 2974.5372827629403, 0.5678948771639639, 0.4323983605128832, 10.137014689510544, 20.528651114869255], [-0.15786874499637382, 0.2747852896221565, -0.7038221822907381, -0.2257156563518991, 0.0037097989813588183, 0.3887871050456339, -0.30905971967311574, 1.6286919405225677, -0.8860508726649116, 0.6063206771629822, 0.3573265603031138, -0.255600756384128, -1.057809738347582, -0.012269982157182408, -0.5156724413798738, 0.0022674487048791395, 0.0006840598087049105], (0.0))
# exp_r3_mlpq: quote-signal MLPs, 22-32-16-1 ReLU, targets 500 / 1000 ms (research/diag/mlpq_r3.py), same features and clip.
MLPQ = {}
MLPQ[500] = ([0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 1.233398, -0.0, -0.0, 5.906047, 5.906341, 0.0, -1e-06, 0.0, 0.0, 0.0, 0.0, -0.001637, 4.057889], [1.019985, 0.879362, 0.830525, 0.723134, 0.628317, 2.280914, 12.974841, 0.673973, 10.694654, 0.757209, 0.651131, 0.54564, 1.651657, 1.65166, 0.999999, 4.399385, 1.056378, 0.427418, 127.455505, 323.712799, 938.328491, 1.343882], [([[0.115109, 0.08131, -0.481813, -0.033026, -0.035607, -0.06865, -0.508995, 0.227342, 0.021407, -0.22998, -0.287102, -0.178263, 0.107989, -0.090605, 0.199303, -0.138347, -0.026529, -0.294793, 0.001721, 0.071763, -0.266043, -0.003354, -0.07766, -0.008722, 0.004604, -0.116805, 0.005479, 0.108453, 0.29898, -0.15498, 0.072663, -0.063772], [0.08769, 0.149117, -0.250442, 0.010093, -0.035912, 0.175083, 0.064414, -0.295316, 0.036123, 0.1519, 0.087482, 0.041627, -0.194121, -0.045303, -0.006856, -0.146292, 0.030236, -0.230171, -0.009391, 0.232014, -0.258071, -0.080572, 0.208026, 0.039167, -0.132178, -0.049618, -0.068801, 0.046952, 0.127808, 0.194819, -0.044145, -0.003987], [-0.266126, -0.093176, 0.026431, 0.055216, 0.222501, -0.126468, 0.415956, 0.002549, 0.266536, 0.238942, 0.034284, 0.195732, -0.167629, -0.170927, -0.196969, 0.297339, -0.036176, 0.148772, -0.11925, 0.053945, -0.09908, 0.159437, 0.236204, -0.098253, 0.185261, 0.326333, 0.073272, -0.222619, 0.236005, 0.018491, 0.114234, 0.101216], [-0.030971, 0.196108, 0.222997, 0.214366, 0.173242, 0.188922, 0.334656, -0.130267, -0.138726, 0.281685, 0.059938, -0.131253, 0.067455, 0.105312, -0.319866, 0.068162, -0.066349, 0.21627, 0.022132, -0.242165, 0.276485, 0.324566, 0.063787, 0.25966, 0.3882, -0.101718, 0.389858, 0.070626, -0.230057, -0.21201, -0.437887, 0.128943], [-0.104698, 0.093788, -0.18043, -0.195878, 0.148768, -0.054328, -0.027779, -0.042905, -0.215658, -0.315049, -0.272297, 0.161117, 0.441851, -0.033491, 0.244433, -0.104716, 0.017434, 0.50229, 0.382223, 0.121333, -0.184043, -0.271823, 0.064372, -0.201825, 0.069882, -0.14777, -0.10573, 0.236696, -0.592918, 0.233478, 0.311388, -0.034302], [-0.102519, -0.31588, -0.191132, -0.036516, 0.205428, -0.292731, 0.140924, -0.270616, 0.074158, -0.062893, -0.03157, -0.177386, 0.037616, -0.113725, 0.063291, 0.062435, 0.016837, 0.144181, 0.245639, 0.149041, 0.048, -0.030262, -0.005333, -0.023866, -0.124105, -0.103331, -0.013642, 0.20814, 0.249844, 0.140061, 0.212924, -0.022641], [-0.145737, 0.123118, 0.266918, -0.154178, 0.525502, 0.082521, 0.357779, -0.127305, 0.129955, -0.210581, -0.274216, 0.646637, -0.608116, 0.256869, -0.309918, 0.166673, -0.089959, 0.245354, -0.296633, -0.043799, -0.033266, -0.365897, -0.029972, 0.261553, 0.161181, 0.32231, -0.142665, -0.056436, 0.11609, 0.503542, 0.073304, 0.337991], [0.010023, -0.031729, 0.221711, -0.097427, -0.09831, -0.020864, 0.196795, -0.025679, 0.013509, 0.214285, -0.104273, 0.002678, 0.044222, 0.015359, 0.035346, 0.146186, 0.089557, 0.028707, 0.165488, -0.016088, 0.122614, 0.116689, -0.065433, -0.094468, 0.071323, 0.256305, 0.050983, -0.30004, 0.008667, 0.175388, 0.003072, 0.076042], [-0.044712, -0.335733, -0.35422, -0.179145, -0.308059, -0.040498, 0.816857, -0.631996, -0.436549, 0.057177, 0.392975, 0.109243, 0.202032, -0.098387, -0.1613, 0.592864, 0.069968, 0.351654, -0.149132, -0.198207, -0.107817, -0.257237, 0.224818, 0.086145, -0.310643, 0.137517, -0.413977, 0.022462, 0.568893, 0.089471, 0.304746, 0.073402], [0.307617, 0.198516, -0.011837, 0.31397, -0.011644, -0.114495, -0.229954, -0.69023, 0.259967, -0.004998, 0.28715, 0.345677, 0.039612, -0.353215, 0.162263, 0.201599, -0.191179, 0.279943, -0.035721, -0.873456, -0.195453, 0.440526, -0.206786, -0.200491, 0.107341, -0.011388, -0.03055, 0.275617, -0.013686, 0.41657, 0.191921, -0.011356], [-0.007512, -0.100997, 0.158744, -0.062291, -0.005208, 0.014861, 0.103861, 0.010875, -0.107833, 0.089424, -0.075439, 0.07113, -0.112056, -0.051424, 0.15266, -0.225319, -0.186682, -0.253783, 0.068688, 0.074682, 0.115944, 0.292323, 0.130906, -0.103793, -0.210985, -0.271156, -0.146921, -0.033059, 0.068966, -0.173479, -0.326958, 0.044835], [-0.293766, -0.014759, -0.239696, -0.120804, -0.256313, -0.110954, 0.052427, -0.14453, -0.207265, 0.276011, 0.099352, 0.066597, -0.075492, -0.375897, 0.118436, 0.229526, 0.446694, 0.2202, 0.059842, 0.172016, -0.189967, -0.057838, 0.058855, 0.097717, 0.057487, -0.160291, -0.211831, 0.27925, 0.148212, 0.039902, 0.17616, 0.484504], [-0.087051, -0.209873, 0.017324, 0.127079, 0.084773, 0.140061, -0.036246, -0.203272, -0.101121, -0.042156, -0.023212, -0.15853, 0.101139, 0.069891, -0.086772, -0.063974, 0.463618, -0.096305, 0.197799, -0.18594, 0.172228, 0.122812, -0.109458, 0.1599, -0.518722, -0.102582, -0.204714, 0.205109, -0.147882, -0.149087, -0.209181, -0.244766], [-0.254743, -0.126187, -0.076998, -0.252473, 0.406508, 0.206606, -0.068291, 0.055321, 0.477239, -0.016189, 0.085828, -0.224513, -0.308259, -0.266456, -0.003084, 0.004895, 0.130246, -0.040233, 0.086394, -0.035288, 0.107073, -0.069314, -0.063121, -0.048023, -0.092764, -0.09863, -0.068292, -0.136035, 0.171861, -0.226231, 0.02435, -0.22302], [-0.052619, -0.127311, 0.005488, -0.504799, -0.43054, -0.440891, 0.158251, -0.075181, 0.345987, 0.236556, 0.147496, -0.34722, -0.0452, -0.036106, -0.386265, -0.265135, 0.078254, -0.197558, -0.207254, 0.101348, -0.265949, 0.255541, -0.003083, 0.192721, 0.200683, -0.195185, -0.341508, -0.375652, 0.152378, 0.086826, -0.059544, 0.057144], [-0.13775, 0.242909, -0.005907, 0.44844, -0.415135, -0.372315, -0.216782, -0.008496, -0.061756, 0.063716, -0.076524, -0.071264, 0.309635, -0.212554, 0.064809, 0.337121, -0.0081, 0.07664, -0.049354, 0.11408, -0.218488, -0.092531, 0.465593, -0.082356, -0.15722, -0.052206, 0.056863, 0.039156, -0.157993, -0.150267, 0.112872, -0.201406], [0.141609, -0.127156, -0.08208, 0.373559, -0.053354, -0.006918, -0.231946, 0.517365, -0.027706, 0.201558, 0.287923, -0.059449, 0.007901, 0.039504, 0.599348, 0.433473, -0.206942, -0.074132, 0.540262, -0.135382, -0.051343, -0.135425, -0.170685, -0.116639, -0.230237, -0.268847, 0.613923, 0.087198, -0.057924, 0.150436, 0.452446, 0.147452], [-0.064263, 0.278875, 0.170945, -0.812123, 0.129643, -0.345258, -0.081733, -0.335755, -0.159335, -0.038192, -0.653121, -0.149873, 0.018238, 0.115026, -0.020372, 0.013565, -0.047387, 0.08097, 0.373992, -0.084767, -0.007531, 0.098308, 0.164801, -0.264834, 0.126127, -0.16459, 0.097245, -0.003784, 0.080837, -0.172237, -0.012318, 0.34499], [-0.082329, 0.028847, -0.037552, 0.031313, -0.131903, -0.02273, 0.001399, 0.086937, 0.026009, -0.082261, -0.132608, -0.05406, -0.094803, 0.110767, -0.06258, -0.081498, -0.1238, -0.028089, -0.055431, -0.103229, -0.238426, 0.011909, 0.1937, -0.045414, -0.106124, -0.014605, -0.090673, 0.012243, -0.002725, 0.096515, 0.056717, 0.087911], [-0.327925, -0.354286, 0.033337, -0.200396, 0.078204, -0.000625, -0.036924, 0.000585, -0.066808, 0.001351, 0.137458, 0.293542, 0.228481, -0.205807, 0.170008, 0.1919, 0.588821, 0.034542, -0.296234, 0.072862, -0.111831, -0.256547, 0.24892, -0.239631, 0.005729, 0.12444, -0.503377, -0.075771, 0.013446, -0.003297, 0.049894, -0.004127], [0.27244, 0.029346, 0.203111, 0.028286, -0.187616, -0.117, -0.163532, -0.009975, -0.038063, 0.393999, 0.187416, 0.162314, -0.014199, 0.013896, 0.212023, -0.206297, -0.097191, -0.041453, -0.10745, 0.257097, -0.329072, 0.171151, 0.109605, 0.086465, -0.467505, 0.557462, -0.314047, -0.2525, 0.008148, -0.171068, -0.023366, -0.157404], [0.090283, -0.186987, -0.035271, -0.256407, 0.045629, 0.198763, -0.048447, -0.115413, 0.208447, -0.24229, 0.276619, 0.341334, 0.135446, 0.335644, -0.144817, 0.349127, -0.054681, -0.015183, 0.062379, -0.333045, -0.006188, 0.087574, 0.056237, -0.520558, 0.180935, 0.044444, 0.112337, 0.588327, -0.066598, -0.001226, -0.061122, 0.396077]], [-0.372347, -0.499918, -0.188837, -0.056223, -0.181156, 0.003637, -0.163869, -0.32384, -0.831185, -0.574919, 0.175337, -0.136583, -0.26222, -0.074937, 0.039918, 0.112298, 0.443901, -0.05605, 0.032003, -0.113589, -0.120146, -0.04158, 0.275286, -0.160633, 0.167644, -0.305702, 0.043595, -0.125528, -0.117764, -0.182941, 0.022267, 0.125932]), ([[-0.027571, -0.192883, -0.347745, 0.003811, 0.393574, 0.315324, 0.172431, -0.050025, -0.015271, 0.029441, 0.228554, 0.039888, 0.05789, -0.322095, -0.283432, -0.287397], [-0.516558, -0.180118, -0.22989, -0.280263, -0.220198, 0.124947, 0.335766, -0.137457, 0.064612, 0.091685, 0.184085, 0.021986, 0.046635, -0.230553, -0.03998, -0.040155], [0.264683, 0.099662, 0.184927, -0.1882, 0.036348, 0.244889, 0.26155, 0.257839, 0.252649, -0.077098, 0.186338, 0.15112, -0.24361, -0.037689, -0.150445, 0.043713], [-0.432379, -0.529689, 0.037091, 0.112402, -0.174819, 0.273874, -0.120713, -0.085909, 0.104011, -0.12416, 0.09996, 0.111862, -0.024285, -0.21911, 0.396906, -0.38468], [-0.217629, 0.204877, -0.120021, 0.020856, -0.11155, -0.012376, -0.180681, -0.17877, 0.106232, -0.298243, -0.264039, -0.360213, -0.180375, 0.015746, 0.11138, -0.470938], [0.063312, 0.113532, 0.17034, 0.070951, -0.04261, 0.080077, 0.221567, 0.018596, 0.045228, 0.307195, 0.073176, 0.188384, -0.232729, -0.229723, -0.299516, -0.21771], [0.056707, 0.003541, 0.146726, 0.098616, 0.113662, 0.12565, 0.257192, 0.227652, 0.137563, 0.532293, 0.056374, 0.411372, -0.154828, -0.669552, -0.116143, -0.017964], [-0.101517, -0.207592, -0.144319, -0.054479, -0.066972, 0.298298, 0.173618, -0.150759, 0.082006, 0.136435, 0.142844, -0.023351, -0.691815, 0.094354, 0.178209, 0.097141], [-0.044074, 0.190889, 0.288308, -0.311091, -0.75981, -0.048301, 0.511061, -0.025749, 0.358775, 0.269606, 0.287984, 0.069557, -0.159675, -0.374379, 0.28878, -0.199024], [0.249384, -0.72588, 0.001731, 0.007052, 0.137179, -0.276184, -0.367004, 0.089363, -0.254962, 0.021374, -0.040686, -0.078688, -0.419414, -0.437615, -0.175822, 0.094268], [0.176473, 0.028815, 0.026196, 0.033194, -0.064246, -0.38243, 0.139448, -0.033864, -0.135825, -0.066798, -0.020727, -0.053612, -0.124619, -0.471133, -0.0338, -0.765846], [-0.197948, -0.126046, -0.23739, 0.003467, -0.115913, 0.112551, -0.273635, -0.081429, -0.220967, 0.092315, -0.00708, -0.433149, -0.318495, -0.10326, -0.208953, 0.040635], [-0.239361, -0.622824, 0.041045, 0.082334, 0.022787, 0.174476, 0.180614, 0.123924, 0.204871, 0.09193, 0.233018, 0.308447, -0.668923, 0.264364, 0.185073, 0.241751], [-0.107393, 0.153394, -0.357966, 0.000194, 0.230583, -0.30471, 0.053541, 0.105979, 0.227124, 0.094895, 0.092704, 0.044728, 0.132688, -0.229915, -0.235589, -0.759849], [-0.244567, 0.081194, 0.07362, 0.171076, -0.228859, 0.228338, -0.074355, -0.040903, -0.059604, -0.189602, -0.039561, 0.362199, -0.118674, 0.421706, 0.33095, 0.137971], [-0.009388, 0.151339, 0.023937, 0.1112, -0.005057, 0.025711, 0.104544, -0.017875, -0.714073, -0.228809, 0.05757, -0.001946, 0.161567, 0.094676, -0.047479, 0.199499], [0.234889, -0.180448, -0.033876, 0.069956, -0.12887, 0.089671, -0.009197, -0.00356, -0.359505, -0.30836, -0.030578, -0.54559, -0.626562, -0.064614, -0.176315, -0.077614], [0.121374, -0.12841, 0.294677, 0.02278, 0.036726, 0.218473, -0.071181, 0.318749, 0.216688, 0.321945, -0.202713, 0.183378, -0.028863, 0.070938, 0.123052, 0.276189], [0.295418, -0.202506, -0.228601, 0.028921, -0.017109, -0.102226, -0.232673, -0.3637, 0.009982, -0.12841, -0.024512, -0.746574, 0.209217, -0.260951, -0.128635, 0.084713], [0.061995, 0.057549, 0.014073, 0.200728, 0.315521, 0.215353, -0.300167, 0.085389, 0.10956, -0.393146, -0.27488, -0.060099, -0.047562, 0.257816, -0.330261, -0.016686], [-0.03017, 0.007836, -0.102176, -0.13593, 0.030219, -0.551862, 0.090825, -0.057643, 0.01743, 0.219743, -0.193572, 0.077315, -0.003199, -0.178152, 0.002861, 0.080977], [0.129695, 0.140087, 0.130868, -0.235848, 0.004614, -0.368368, 0.332013, -0.025784, 0.109194, 0.097701, 0.172828, 0.454377, 0.251621, 0.088554, -0.159965, -0.021441], [-0.052951, 0.0147, 0.032005, 0.090394, 0.095634, 0.014506, -0.068332, -0.000865, -0.113952, 0.035284, 0.174354, -0.845791, -0.82915, -0.130916, -0.113619, 0.163424], [-0.066457, -0.041319, -0.222609, -0.145888, -0.054722, -0.344231, 0.034595, -0.150036, 0.175916, 0.238161, 0.036528, 0.122612, -0.069512, -0.474215, 0.293481, 0.085179], [-0.013744, 0.267296, -0.212125, -0.126317, 0.033841, 0.041463, 0.117248, 0.163385, 0.231587, -0.159418, 0.231955, 0.145253, 0.175698, -0.169891, 0.022792, -0.574972], [-0.046273, -0.030519, -0.204473, -0.19274, 0.030095, -0.25686, -0.449842, -0.306331, -0.152954, 0.226623, 0.009407, -0.500178, -0.186803, -0.286045, 0.104134, 0.011833], [-0.125458, 0.113711, -0.139693, 0.086296, -0.382783, -0.214655, 0.313744, -0.627059, -0.141977, -0.001737, 0.096826, -0.247034, 0.218764, -0.27585, 0.058044, -0.399138], [0.313673, -0.099728, -0.027795, -0.119856, 0.263856, 0.125975, 0.261776, 0.037098, -0.000654, -0.326278, -0.238669, -0.167382, 0.177572, -0.5667, -0.224387, 0.137225], [0.028506, -0.250241, 0.36016, 0.263846, 0.132327, 0.231349, 0.310536, 0.212473, 0.081309, 0.072361, 0.026478, 0.633416, -0.094806, 0.002471, 0.148398, 0.203716], [-0.126785, 0.042597, 0.026755, 0.155432, 0.364866, -0.127499, -0.162217, 0.287633, -0.286054, 0.161216, 0.122574, -0.304419, -0.009432, 0.007609, 0.102193, -0.152798], [-0.026782, 0.180205, 0.246158, 0.012003, -0.056198, 0.137258, 0.151755, 0.080839, -0.325863, -0.381937, 0.14843, -0.184154, -0.080751, 0.300176, 0.023724, -0.025867], [0.233108, 0.079817, -0.284902, -0.001156, 0.056095, -0.255498, -0.054593, 0.028927, 0.243284, -0.131359, 0.002102, -0.116436, -0.005287, -0.216927, -0.07909, -0.160026]], [0.307555, 0.241415, 0.201411, 0.218637, -0.061865, -0.307291, 0.064863, 0.08104, 0.035137, -0.532488, 0.024755, 0.111849, -0.04148, -0.077175, 0.278864, -0.409452]), ([[0.533238], [0.73617], [0.542852], [0.532674], [0.773582], [1.47966], [-0.544173], [0.713273], [-0.867546], [-1.493959], [-0.233072], [-1.243846], [1.697017], [2.181837], [0.79342], [1.35674]], [-0.625446])])
MLPQ[1000] = ([0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 1.233418, -0.0, -0.0, 5.906039, 5.906329, 0.0, -2e-06, 0.0, 0.0, 0.0, 0.0, -0.001637, 4.05786], [1.020024, 0.879398, 0.830559, 0.723165, 0.628344, 2.281009, 12.975401, 0.674001, 10.695116, 0.757238, 0.651143, 0.545656, 1.65171, 1.651716, 0.999999, 4.399457, 1.056413, 0.427436, 127.460831, 323.726532, 938.366638, 1.343881], [([[0.02628, -0.363432, -0.300187, -0.082597, 0.038718, 0.020264, -0.320384, 0.216757, 0.081505, -0.130916, -0.089847, -0.075299, 0.165005, -0.04158, -0.040825, -0.004421, -0.081376, -0.287049, 0.275215, 0.191288, -0.253308, 0.15291, -0.02153, -0.226823, -0.036074, -0.21859, 0.000498, -0.047929, 0.197176, -0.245651, 0.152467, -0.21688], [0.05845, 0.146292, -0.177079, 0.063993, -0.218867, 0.027406, 0.085844, -0.240855, -0.073286, 0.015702, 0.117258, -0.000693, -0.153014, -0.003328, -0.121513, -0.167089, 0.003922, -0.092678, -0.024726, 0.270396, -0.239695, -0.018534, 0.080929, 0.016386, -0.079618, -0.184348, 0.021911, 0.130295, 0.078742, 0.184818, 0.025427, -0.043058], [-0.30063, 0.034765, 0.05708, 0.148024, 0.021363, -0.271922, 0.369315, 0.037669, 0.136034, 0.099037, -0.042406, 0.143921, -0.123686, -0.17832, -0.221682, 0.200641, -0.008565, 0.27138, -0.142181, 0.011812, -0.135575, 0.166644, 0.057843, -0.0359, 0.27496, 0.253812, 0.16198, -0.120128, 0.217159, -0.045631, 0.123004, 0.082698], [-0.32552, 0.354015, 0.131981, 0.138686, 0.219961, 0.196572, 0.172469, -0.242936, -0.218583, 0.31725, -0.095255, -0.150574, 0.081545, -0.111023, -0.082453, 0.063401, 0.060792, 0.306757, 0.090175, -0.314043, 0.023655, 0.247365, 0.008721, 0.27986, 0.26359, -0.014763, 0.269334, 0.103991, -0.141654, -0.155781, -0.474363, 0.160407], [-0.243658, 0.183422, -0.316769, -0.327856, 0.492256, 0.443811, -0.008897, 0.009047, -0.002257, -0.078222, -0.359639, -0.009449, 0.449115, -0.070318, 0.235567, -0.091651, 0.0662, 0.290091, 0.046117, -0.085242, -0.309345, -0.190035, 0.003758, -0.149202, -0.188949, -0.053089, -0.232694, 0.010492, -0.55096, 0.127428, 0.192042, 0.305204], [-0.095277, -0.180898, -0.324454, 0.061605, -0.008912, -0.449429, 0.088346, -0.194214, -0.079898, -0.103524, 0.054892, -0.251713, -0.014354, -0.014501, -0.050379, 0.067322, 0.00466, 0.216744, -0.114633, 0.130761, 0.076533, -0.123817, -0.17226, 0.046684, -0.108438, -0.063985, 0.004123, 0.256789, 0.284225, 0.119876, 0.277011, 0.01993], [-0.095473, -0.315475, 0.463227, -0.244939, -0.023855, -0.181832, 0.024547, 0.111438, -0.09819, -0.279002, -0.551772, 0.297573, -0.161755, 0.142754, -0.195436, 0.31479, -0.026181, 0.285049, -0.257257, -0.019012, -0.030502, -0.203907, 0.148703, 0.258732, 0.290958, 0.405735, -0.19158, 0.256921, 0.31023, -0.075333, 0.16206, 0.503936], [0.00272, 0.043862, 0.144085, -0.148631, -0.054564, 0.015429, 0.160624, -0.038062, 0.131628, 0.150817, -0.116925, 0.028317, -0.138027, -0.152113, -0.128935, 0.125654, 0.149176, -0.071992, 0.098724, -0.120242, 0.165609, -0.015071, -0.00996, 0.100052, -0.07292, -0.185856, 0.224972, -0.208831, 0.043069, 0.15682, 0.126995, -0.03858], [-0.29343, -0.223058, -0.151768, -0.40794, 0.623311, 0.030578, 0.342411, -0.382211, -0.336424, 0.238355, 0.348005, 0.333598, 0.146131, -0.254101, 0.066573, 0.178002, -0.286081, 0.688201, -0.000765, 0.159772, -0.202533, -0.219824, 0.09108, 0.061968, -0.70461, 0.131763, -0.232212, 0.279717, -0.194941, -0.354014, 0.441058, -0.181559], [0.045629, 0.009733, 0.114764, 0.327012, 0.122201, 0.081272, 0.251553, -0.517828, 0.17387, -0.218944, 0.088404, 0.159648, -0.054696, -0.270814, 0.208802, 0.200893, -0.317052, 0.05717, -0.14567, -0.677809, -0.166985, 0.443095, -0.222697, -0.196397, 0.118669, -0.137116, 0.074644, 0.25702, -0.186534, 0.420972, 0.394483, 0.016425], [-0.052515, -0.162131, -0.143092, -0.020105, -0.115492, 0.049815, 0.001105, -0.078825, 0.000356, -0.134416, 0.165267, -0.106918, -0.158789, 0.18022, -0.070934, -0.13067, -0.198709, -0.119138, 0.234674, 0.061093, 0.259348, 0.207043, -0.001345, -0.174668, -0.273214, -0.248124, -0.265936, -0.268493, 0.047131, -0.18379, -0.196665, 0.115494], [-0.01605, -0.044181, -0.032653, -0.166552, -0.172159, 0.069027, 0.196365, -0.21078, -0.315097, 0.073504, 0.237534, 0.098486, 0.135164, -0.26724, 0.231416, -0.052619, 0.281307, 0.229526, 0.283751, 0.169034, 0.176718, -0.134988, 0.236663, 0.102997, 0.173543, 0.073607, -0.017507, 0.366619, 0.188716, 0.067564, 0.28873, 0.324112], [-0.011199, -0.178059, -0.122834, -0.033347, 0.06706, -0.090017, -0.273225, -0.104933, -0.110172, 0.115721, 0.30494, -0.319958, -0.14688, 0.219057, -0.170353, -0.122106, 0.145902, -0.024618, 0.6517, -0.143798, 0.18282, 0.063265, -0.111269, 0.128013, -0.13456, 0.096144, -0.009701, 0.227374, -0.123798, -0.017959, 0.10917, -0.121667], [-0.134427, -0.372124, -0.17819, -0.328052, 0.006634, 0.062286, -0.105225, 0.087762, 0.515324, 0.053265, 0.09412, -0.227193, -0.227417, 0.124036, 0.033106, 0.047096, 0.416823, 0.022654, 0.105586, 0.001457, -0.087033, -0.061514, 0.004436, 0.083336, 0.108088, 0.387937, 0.014007, -0.032625, 0.19962, -0.201453, 0.003172, -0.213997], [-0.00646, -0.087321, 0.010951, -0.500518, 0.148553, 0.085019, 0.36274, -0.059055, 0.080976, 0.284897, 0.271682, -0.154593, -0.043661, -0.243697, -0.202668, -0.123819, 0.095993, 0.053428, -0.098835, 0.174665, -0.103639, -0.167226, -0.143671, 0.045884, 0.003199, -0.07096, -0.037515, -0.424465, 0.094738, 0.225586, -0.000246, 0.143615], [-0.211876, 0.155558, -0.060225, 0.360384, 0.233871, -0.085613, 0.122478, -0.036609, -0.004193, 0.020714, -0.043183, 0.229626, 0.179323, -0.124512, 0.129707, 0.44697, 0.136207, 0.158334, 0.134428, 0.258819, -0.13384, 0.306995, 0.267681, -0.171126, -0.362791, 0.226214, 0.247905, -0.347478, -0.121306, -0.143562, 0.1485, -0.075593], [0.016195, 0.065335, -0.090405, 0.593343, -0.160357, 0.245916, -0.294861, 0.45475, 0.274847, -0.003179, 0.124144, -0.522358, 0.101318, -0.574684, 0.295705, 0.114986, -0.227724, -0.131908, 0.466738, -0.063662, -0.417295, -0.095587, -0.175758, -0.305539, -0.064856, -0.526029, 0.532316, 0.03199, -0.023737, -0.00111, 0.340184, -0.026499], [0.156406, 0.186682, 0.223339, -0.447671, 0.271473, -0.244169, -0.033076, -0.352023, -0.349853, 0.367781, -0.257416, -0.265984, 0.086283, -0.309158, 0.11687, 0.339581, -0.292134, -0.232568, 0.11837, 0.073447, 0.083649, 0.095229, -0.131998, -0.038081, 0.041189, -0.082056, -0.145258, 0.246849, 0.350962, -0.309929, -0.00408, 0.288811], [-0.036384, -0.017552, -0.009032, 0.113676, -0.062519, 0.163813, -0.033, 0.104698, -0.030389, 0.077511, -0.042789, -0.029519, -0.070973, -0.022979, 0.193832, -0.308145, -0.144572, -0.074973, -0.199587, -0.101701, -0.011183, -0.276206, 0.053081, 0.064541, -0.093552, 0.10659, -0.092737, 0.081513, 0.006635, 0.079461, 0.047269, 0.030704], [-0.021999, -0.117211, 0.075734, -0.143001, -0.250168, -0.061696, -0.110454, 0.019545, -0.119176, -0.19909, -0.003257, 0.174502, 0.195423, 0.023776, 0.293199, 0.265261, 0.301452, -0.029184, -0.069606, -0.010445, 0.002943, 0.029006, 0.722559, -0.327656, -0.128888, 0.261586, -0.231636, 0.108865, -0.010676, 0.219569, 0.118775, 0.199565], [0.165229, -0.007146, 0.300859, -0.155253, -0.031882, -0.031798, -0.126467, -0.119002, 0.030983, 0.357428, 0.032603, 0.522197, 0.048694, -0.02594, 0.014005, -0.040425, -0.00238, -0.097633, -0.104104, 0.321051, -0.161289, -0.014594, 0.114032, 0.136863, -0.532133, 0.081785, -0.255012, -0.075671, -0.088848, -0.436953, 0.061618, -0.33933], [0.064095, -0.097559, 0.084855, -0.23899, -0.041873, 0.399672, 0.279778, -0.180052, 0.356163, -0.090146, -0.031446, 0.318742, 0.026262, 0.191605, -0.217917, 0.300327, -0.117108, -0.048977, 0.088357, -0.186315, -0.273792, 0.159073, -0.171125, -0.343617, 0.013256, -0.119513, 0.216895, 0.572569, -0.017171, 0.18691, -0.079317, 0.24992]], [-0.585839, -0.296393, 0.313879, -0.339998, -0.486788, -0.349877, -0.391199, -0.394468, -0.534858, -0.674263, 0.540821, -0.253944, -0.029608, -0.377191, 0.245742, -0.022026, 0.546175, -0.364443, -0.505994, -0.111708, -0.453764, -0.221011, 0.106119, -0.492546, 0.030037, -0.30642, -0.335051, -0.144727, -0.291141, -0.101174, -0.077033, -0.022093]), ([[0.036764, -0.212588, 0.33421, 0.150965, 0.327239, 0.247855, 0.044371, -0.014708, 0.032804, 0.22044, 0.020667, 0.155674, -0.074105, -0.266989, -0.184741, -0.16641], [-0.066874, -0.205631, 0.058292, 0.069414, 0.053751, -0.098852, 0.376369, 0.041605, 0.132577, 0.056221, 0.087704, 0.288081, -0.180692, -0.502556, 0.078443, -0.127009], [0.130702, 0.041429, 0.093183, -0.294784, 0.019126, 0.135138, 0.231576, 0.23535, 0.208976, -0.070235, 0.170349, 0.045112, -0.140339, -0.244974, -0.10764, -0.860864], [-0.374669, -0.292811, -0.271849, 0.136223, -0.376925, 0.003759, -0.037764, -0.526862, -0.119882, -0.068803, -0.11129, 0.132884, -0.054411, -0.134551, 0.434609, -0.059965], [-0.452771, -0.085834, -0.167462, 0.005745, -0.163734, 0.052674, 0.100416, -0.186056, 0.199775, -0.259994, 0.066491, -0.755548, -0.180281, -0.506632, 0.246027, 0.16012], [0.169697, 0.139546, 0.130209, -0.089849, 0.038466, 0.165281, 0.069553, 0.25521, 0.091932, 0.401475, 0.115936, 0.424523, -0.052211, -0.101391, -0.132082, 0.678177], [0.219061, 0.219222, 0.351909, -0.126841, 0.098229, 0.200847, -0.103395, 0.288064, -0.092483, 0.297051, 0.140585, -0.160253, -0.112741, -0.301792, -0.152733, -0.027045], [-0.013269, -0.057563, 0.046583, 0.033437, -0.15017, 0.235841, 0.221814, -0.040013, 0.198485, 0.201846, 0.137033, 0.048061, -0.15325, 0.091519, 0.012713, 0.062032], [-0.030841, 0.043326, -0.091367, -0.210784, -0.227645, 0.03162, 0.355916, 0.025473, -0.049254, 0.238999, 0.118476, 0.034902, 0.034616, -0.724555, 0.253003, 0.057721], [0.218237, -0.537941, -0.056729, 0.030664, 0.073024, 0.082938, -0.308521, 0.196572, -0.448029, 0.288469, -0.013295, -0.621985, -0.134376, -0.841865, 0.067682, 0.316227], [-0.069601, 0.182058, -0.098603, -0.008835, -0.126364, -0.153715, 0.122679, -0.050911, -0.20615, -0.122768, -0.13996, -0.006608, -0.162946, -0.375224, -0.227126, -0.72095], [-0.199034, -0.311205, -0.188406, 0.015625, -0.157938, -0.067654, -0.14799, -0.064001, -0.506469, -0.129391, -0.057507, -0.290307, 0.052254, -0.312923, -0.12971, -0.031783], [-0.108599, -0.430997, -0.036019, 0.047741, 0.075573, -0.054612, 0.161773, 0.093555, 0.061704, 0.071224, 0.083151, -0.272564, 0.032641, 0.276581, 0.399791, 0.110323], [-0.103858, -0.01875, -0.28765, 0.068354, 0.236288, -0.557907, -0.016616, 0.110863, 0.3035, 0.122349, 0.151577, 0.030463, 0.105633, -0.953675, -0.089754, 0.215647], [-0.049331, -0.017039, 0.107893, 0.026788, -0.179851, 0.142361, -0.020642, -0.153094, -0.120289, -0.421441, -0.033311, 0.138253, -0.10228, 0.272307, 0.127256, 0.215484], [-0.115883, 0.1967, -0.011788, 0.059559, -0.043884, 0.046866, -0.016413, -0.014349, -0.281206, 0.269577, 0.111903, 0.094833, -0.139882, 0.105811, -0.223867, 0.110947], [0.08841, -0.235082, -0.10917, -0.043386, -0.094869, 0.030826, -0.17331, 0.191267, -0.124512, -0.509072, -0.013978, -0.472551, -0.046619, -0.069204, -0.005555, 0.025329], [0.124704, -0.274891, 0.37471, 0.09729, -0.122615, 0.270383, 0.033642, 0.284455, 0.122754, 0.26027, -0.05285, 0.467184, 0.000883, -0.012845, 0.078201, 0.197613], [0.045995, -0.182722, -0.075179, 0.080047, -0.149448, 0.356729, -0.047822, -0.13933, -0.136683, -0.440895, 0.184407, -0.226607, 0.102503, 2e-05, 0.183928, 0.453027], [0.063049, 0.065521, -0.018931, 0.159142, 0.21883, 0.08149, -0.062077, 0.118043, 0.24741, -0.465916, -0.192391, -0.701116, -0.173933, 0.281051, -0.265217, 0.095724], [0.054392, -0.060139, 0.198904, 0.056542, 0.13978, -0.496936, 0.145473, -0.114953, 0.055997, 0.284707, -0.072491, 0.116736, -0.066633, -0.882334, -0.044762, 0.218948], [0.033172, -0.045775, -0.086774, -0.099595, 0.127174, -0.282667, 0.238378, -0.249217, -0.030052, 0.257042, 0.207339, 0.285553, 0.003455, 0.111205, -0.186458, 0.154332], [0.015627, -0.014452, -0.008727, 0.116446, 0.151199, 0.093959, -0.562416, 0.064408, -0.216267, 0.179346, 0.20204, -0.436767, -0.151577, -0.092848, -0.038969, 0.138939], [0.164677, -0.052011, -0.489875, -0.17383, -0.16021, -0.111893, 0.065835, -0.083829, 0.2228, 0.349566, 0.107926, 0.18789, -0.165448, -0.323831, 0.182491, -0.45449], [0.162926, 0.321291, 0.051916, -0.143797, -0.04958, 0.206369, 0.049461, -0.00382, 0.279971, -0.077421, 0.134601, -0.116602, 0.018243, 0.258182, 0.092394, -0.143757], [0.041085, 0.209953, -0.254687, -0.138735, 0.033899, -0.183419, -0.400152, -0.068028, 0.030543, 0.50036, -0.167342, -0.200332, -0.214527, -0.304678, -0.068111, -0.136758], [-0.241392, 0.100559, -0.229525, 0.135294, -0.254659, -0.232794, 0.305228, -0.330371, -0.022364, -0.175392, 0.088188, -0.147032, 0.007939, -0.133429, 0.157195, -0.137957], [0.248971, -0.073778, -0.019129, -0.136735, 0.371954, 0.141088, 0.291193, 0.042992, -0.017694, -0.353813, -0.138234, -0.474829, -0.135164, -0.158875, -0.143001, 0.067201], [0.044584, -0.262756, -0.101939, 0.247755, 0.147373, 0.214269, 0.240178, 0.180164, 0.215382, 0.108315, 0.018966, 0.760469, 0.03118, 0.011611, -0.048123, 0.16609], [-0.251322, -0.323019, 0.147069, 0.167467, 0.242037, -0.018986, -0.349595, 0.220131, 0.281066, 0.232048, -0.064186, -0.335505, -0.250834, -0.127645, 0.16123, 0.031918], [0.145292, 0.272564, 0.149639, 0.128554, -0.251594, -0.006316, 0.041444, 0.189865, -0.353045, -0.238899, 0.007344, -0.032442, 0.051707, 0.291039, -0.156524, -0.1002], [0.292529, 0.111147, -0.150659, -0.000599, 0.181839, -0.134804, -0.042586, -0.07375, 0.110309, 0.01023, -0.012953, -0.627039, -0.16528, -0.095937, -0.205564, -0.085954]], [0.141248, 0.263534, 0.079964, 0.266926, -0.035797, -0.418868, 0.040177, 0.103939, 0.140668, -0.456693, -0.007948, 0.215908, -0.239994, -0.089222, 0.367511, -0.489804]), ([[0.589896], [1.24656], [0.795202], [0.84801], [1.374813], [1.569468], [-0.73401], [1.00288], [-1.523917], [-3.0239], [-0.123909], [-1.73551], [0.416893], [2.927867], [1.39967], [2.149822]], [-0.974535])])
# exp_r3_seq: GRU + head weights (research/diag/seq_r3.py export); holdout corr streaming 0.505 vs 0.494 for the MLP.
SEQ_LITE = True
SEQ_TM = [2.775071, -5.7e-05, 5.7e-05, 0.0, 0.053532, 0.053532, 0.0, 0.0, 0.0, 1.227041, 5.9946, 5.9946, 0.0]
SEQ_TSD = [1.082934, 0.123036, 0.123036, 0.093556, 1.494733, 1.494733, 0.651491, 0.202717, 0.16198, 0.582579, 1.642558, 1.642558, 0.645867]
SEQ_XM = [-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.220683, 0.0, 0.0, 6.026084, 6.025111, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000252, 4.0616]
SEQ_XS = [0.929959, 0.803688, 0.759501, 0.661356, 0.574299, 2.052154, 13.216879, 0.618244, 12.352522, 0.69158, 0.644442, 0.538965, 1.631655, 1.631465, 0.999997, 4.391726, 0.983446, 0.325461, 130.147293, 314.709808, 934.893738, 1.341869]
SEQ_YSC = 1.5323771238327026
SEQ_WI = [[0.388577, -0.074813, -0.329743, -0.978075, -0.06914, -0.080039, 0.711535, -1.054052, 0.069895, -1.120119, -0.841644, 0.306416, 0.614606, -0.738031, 0.430377, -0.923692, -0.085835, -0.793306, -0.004685, -0.378624, -0.048223, 0.109859, 0.038135, -0.251476, -0.206398, -0.054163, 0.011733, 0.184139, -0.132686, -0.14298, -0.418095, 0.018971, -0.057618, 0.108547, -0.405817, -0.1402, 0.104437, -0.355272, 0.130394, -0.083374, -0.406352, -0.124581, -0.165274, -0.181516, -0.130426, 0.081128, 0.099311, 0.397879], [-0.541715, 0.216434, 0.23493, -0.330484, 0.008911, 0.315605, 0.175539, -0.395798, -0.023114, -0.034818, -0.289839, -0.084804, -0.195842, 0.090994, -0.605473, 0.486734, 0.455588, 0.170114, 0.369857, -0.405417, -0.249269, 0.100091, 0.62865, 0.111063, -0.762097, -0.31773, 0.252493, 0.671141, 0.03268, -0.055619, 0.21991, 0.104111, 0.107313, 0.100918, -0.00854, -0.287696, 0.039977, -0.077616, -0.085946, 0.000623, -0.711687, 0.048575, 0.089065, 0.079716, -0.145566, 0.159861, 0.298872, -0.213048], [-0.306384, -0.092557, -0.342163, 0.521352, -0.089718, 0.215804, -0.178753, -0.133185, -0.361769, -0.148897, -0.492363, -0.20161, 0.232989, 0.061635, -0.067558, 0.098956, -0.131581, -0.650945, -0.575622, 0.185247, 0.306348, -0.256785, 0.005368, 0.248732, 0.164544, -0.0532, -0.083145, 0.104501, -0.314977, 0.056971, 0.264155, -0.42361, -0.13585, -0.25942, 0.348386, -0.211225, -0.545157, 0.354501, 0.574478, 0.003827, 0.257534, -0.221765, -0.062157, -0.251732, -0.027445, 0.240198, 0.186715, -0.016849], [-0.421231, -0.11055, 0.340144, 0.146312, -0.053538, 0.116763, -0.286905, 0.010781, -0.536294, -0.255819, -0.437524, -0.041527, 0.159305, 0.292766, 0.035917, 0.369896, 0.043172, -0.397949, 0.18336, 0.3014, 0.732441, -0.197699, 0.239024, 0.263143, -0.222597, -0.146672, -0.171425, 0.481901, -0.561911, -0.167583, -0.059348, 0.120013, -0.217721, -0.011901, 0.15498, 0.19147, -0.034899, 0.161722, -0.070522, -0.133754, -0.077987, 0.090644, -0.110365, -0.236491, -0.124044, 0.277575, -0.04201, -0.169327], [-0.188613, -0.142332, 0.631655, -1.085118, -1.099917, 0.318863, -0.810497, 0.023055, 0.385313, 0.237894, -0.066898, 0.173462, -0.03651, -2.172596, -0.121048, -0.673283, -0.252732, -0.180078, 0.064661, -0.285029, -0.149322, 0.004907, 0.000376, 0.320491, -0.273176, 0.133783, -0.076063, 0.528446, -0.146251, -2.250943, 0.345509, -0.169468, -0.625589, 0.055814, -0.353292, -1.234016, 0.326586, 0.20128, -0.257142, 0.053223, 0.21918, 0.18387, 0.254042, -0.015472, -0.546006, 2.368726, 0.473342, 0.25071], [0.059312, 1.218389, 1.039137, 0.340269, -1.848076, -0.292633, 0.074467, -0.058724, -1.099821, 0.783186, 0.286379, -0.783346, -0.768969, 0.293177, -0.114676, -0.11776, 0.773135, -0.714317, -0.223717, 0.250615, -0.930816, -0.270254, -0.109248, -0.33427, -0.242848, 0.116636, -0.19658, 0.068388, -0.014894, 0.287188, -0.493489, 0.231914, 0.236246, 0.383892, -0.566359, -0.214102, 0.920938, -0.619147, -0.002422, 0.159858, -0.888554, -0.415374, -0.471646, 0.372499, 0.18521, 0.135167, -0.229998, 0.127952], [0.015505, -0.097051, 0.10644, 0.41625, -0.040247, 0.364372, -0.506803, 0.125966, -0.199614, 0.074316, 0.183742, -0.038499, 0.470973, 0.756515, -0.221116, -0.495198, 0.353675, 0.692758, 0.279259, 0.498906, -0.459196, 0.302288, 0.517541, 0.213558, 0.178983, -0.322382, -0.233431, -0.210201, -0.287832, 0.000179, -0.008324, 0.336526, 0.156324, -0.185484, -0.009344, -0.306282, 0.285972, 0.190597, 0.114929, -0.269636, 0.059315, 0.668484, 0.051732, 0.059363, 0.180525, 0.087492, -0.022481, 0.520972], [-0.133577, -0.053334, -0.484889, 0.060971, 0.094059, 0.192064, -0.004165, -0.051828, 0.049998, 0.688969, 0.362068, -0.150595, 0.560111, 0.043655, -0.100695, -0.25751, 0.30604, 0.773653, 0.221244, 0.199719, -0.420007, -0.014126, 0.363933, -0.160219, 0.27059, -0.014708, -0.033926, 0.087448, -0.079522, -0.04473, -0.122714, -0.084044, 0.087535, 0.13291, -0.090552, 0.140086, 0.230628, -0.045577, -0.041663, -0.017819, 0.113794, 0.171169, -0.154358, -0.094938, 0.003762, -0.029018, -0.210887, 0.355852], [0.296583, -0.098183, -0.605188, 0.184618, 0.030146, -0.303268, 0.058175, 0.186745, -0.010186, 0.269339, 0.113089, 0.345481, 0.28525, -0.307313, 0.183523, -0.649253, 0.201419, 0.35642, 0.349774, 0.232897, -0.12511, 0.140824, 0.253717, 0.217536, -0.067843, -0.10906, -0.242288, -0.241461, 0.100759, 0.553727, 0.087538, 0.432122, -0.087244, -0.060409, 0.215776, 0.173006, -0.102946, -0.005648, -0.114233, -0.342249, -0.068316, -0.054778, -0.218667, 0.061993, 0.188467, -0.256039, -0.027653, 0.196877], [0.424106, 0.60628, -0.351762, -0.532323, 0.269879, 0.421439, 0.288542, 0.868228, 0.126926, -0.456796, -1.089362, 0.24621, 0.208913, -0.122529, 0.039277, 0.66061, -0.432059, -0.047709, -0.212045, 0.443287, -0.464542, 0.035855, -0.395094, 0.128534, 0.245299, 0.309622, 0.109277, -0.185592, 0.55894, -0.081313, -0.597462, 0.114722, 0.289526, 0.359843, 0.061607, -0.101725, 0.062736, -0.058723, 0.090317, -0.591014, -0.024435, -0.419209, 0.139259, 0.003125, -0.061531, -0.044478, 0.451325, 0.213197], [-0.084155, -0.054563, 0.060647, -0.277792, 0.295625, -0.328127, 0.205342, -0.163692, 0.011119, -0.360505, -0.377784, -0.07491, -0.04975, 0.267132, 0.339627, -0.802545, 0.06067, -0.511048, -0.389172, 0.057703, 0.091452, -0.118436, -0.338983, -0.010254, 0.059961, -0.007853, -0.148387, -0.634648, -0.298131, -0.208193, -0.108287, -0.338444, -0.087985, 0.284977, 0.235362, 0.180216, -0.054065, 0.062795, 0.062694, 0.001558, 0.046955, 0.077363, 0.040243, -0.100824, -0.1491, 0.108871, -0.1819, -0.110254], [0.05988, 0.346514, -0.00682, -0.468523, -0.25647, 0.343086, 0.52364, 0.347718, 0.289786, 0.114948, 0.083006, -0.62123, -0.089879, 0.213226, 0.085383, -0.774586, 0.05477, -0.167017, -0.25211, -0.116679, -0.048036, 0.118811, -0.307492, 0.03661, 0.064013, -0.017643, -0.048895, -0.152862, -0.490896, -0.258246, 0.088972, -0.306712, -0.179278, 0.103329, -0.035336, -0.014843, -0.181056, 0.126395, -0.088077, 0.056483, -0.009005, -0.056174, -0.075064, -0.007829, 0.115885, 0.041489, -0.065469, 0.225676], [0.074256, -0.242497, -0.005157, -0.255433, 0.598725, 0.021973, 0.099256, -0.22692, 0.084816, 0.04943, -0.205611, -0.320594, -0.475886, -0.177504, 0.217554, 0.203499, -0.443111, -0.164545, -0.111681, 0.199458, 0.139674, -0.037229, 0.174286, -0.027183, 0.210383, -0.162516, 0.039327, -0.106158, 0.108346, -0.269096, 0.158238, -0.033547, -0.00274, 0.244082, 0.115215, -0.041346, 0.102276, -0.127644, -0.137574, 0.083075, 0.19692, 0.053223, -0.330644, -0.106079, 0.02142, -0.117356, 0.039706, -0.105104]]
SEQ_BI = [-0.057507, -0.070911, -0.557988, 0.178164, -0.133919, -0.096847, -0.080217, -0.089456, 0.17174, 0.200108, 0.02801, -0.33647, -0.276063, -0.084761, 0.341655, 0.146087, 0.728111, 0.47494, 1.059938, 1.013857, 0.70508, 0.880328, 0.389854, 0.740348, 0.593999, 0.903363, 0.624339, 0.356595, 0.544322, 0.360466, 1.130273, 0.946961, -0.057824, 0.208777, -0.219722, 0.219314, 0.078969, 0.514201, -0.241058, -0.207729, 0.157368, -0.136563, 0.375025, -0.049124, 0.290121, -0.212977, 0.007818, -0.43845]
SEQ_WH = [[0.301651, -0.462521, 0.009481, -0.339047, -0.227215, 0.551741, -0.186802, 0.149614, 0.26284, -0.149906, -0.43363, 0.378908, -0.322455, 0.07002, -0.383687, -0.246189, 0.331007, -0.345937, 0.556009, 0.269263, 0.236211, 0.081723, 0.575204, 0.439703, -0.311196, 0.150916, 0.135377, 0.357897, 0.273918, -0.198169, 0.486245, 0.64403, 0.681012, -0.164465, -0.068016, 0.30163, 0.067312, 0.437048, 0.304292, -0.247541, 0.733787, -0.235705, -0.195394, -0.246791, -0.191042, -0.447337, 0.459534, 0.160092], [-0.204277, 0.633546, -0.088079, 0.213059, 0.005657, -0.550803, 0.207638, -0.284007, 0.703668, -0.24597, -0.079342, -0.300846, -0.176932, 0.023203, 0.130301, 0.568192, -0.006015, 0.056949, 0.328786, 0.009509, -0.384552, 0.128082, 0.238354, -0.120128, 0.171167, 0.099235, 0.247107, 0.031373, 0.752314, 0.514411, 0.479804, 0.5272, -0.0718, -0.07463, 0.121646, 0.26385, 0.341812, -0.283914, -0.175441, -0.540566, -0.118231, -0.370211, 0.478704, 0.411814, -0.022947, -0.041052, 0.067666, -0.338759], [-0.678328, 0.691025, -0.204478, 0.101073, 0.368631, -0.509452, 0.167861, 0.873728, -0.209932, -0.434538, -0.32501, -0.066703, 0.323403, 0.337081, -0.045372, 0.150885, -0.3491, -0.211255, 0.267432, -0.368676, -0.233478, -0.226789, 0.322967, 0.105171, 0.218447, -0.30608, -0.561805, -0.180488, 0.386427, -0.271123, 0.421958, -0.795898, -0.272277, -0.032314, 0.597195, -0.228506, 0.097305, 0.090098, 0.082868, 0.544054, -0.052996, -0.172874, 0.412558, 0.192628, -0.43859, -0.198729, -0.207955, 0.039484], [0.077678, 0.217045, 0.154653, 0.16745, 0.188719, 0.297257, -0.557031, 0.440058, 0.018135, -0.132918, -0.224701, 0.557335, -0.036023, -0.031392, -0.102237, -0.452881, 0.084261, -0.846226, 0.545145, -0.425835, -0.043825, -0.190607, 0.450023, 0.478384, 0.454262, -0.342022, 0.384274, 0.177109, 0.455375, 0.255126, 0.629385, 0.532025, 0.343416, -0.37076, 0.228862, 0.512125, 0.254358, -0.097178, -0.014387, 0.310495, 0.224376, -0.407205, -0.299345, 0.026433, 0.102392, -0.255176, -0.079593, 0.106739], [-0.23279, 0.991507, -0.023374, -0.292508, -0.388423, 0.406737, 0.164635, 0.213349, 0.431292, -0.629016, -0.056637, 0.471374, 0.034838, 0.174371, -0.048453, 0.6964, -0.424557, 0.100357, -0.07803, -0.116722, -0.24918, 0.208286, 0.39724, -0.025973, 1.282844, -0.64854, 0.595944, -0.104842, 0.032578, 0.551315, -0.112418, 0.301541, -0.445561, 0.573665, 0.206697, 0.089588, 0.474077, -0.213829, -0.258317, -0.007162, -0.443875, -0.050308, -0.090429, -0.235363, 0.155752, 0.120829, 0.44566, 0.191238], [0.421166, -0.97563, -0.658437, -0.282393, -0.339237, 0.221197, -1.086504, -0.611545, -0.383218, 0.202456, 0.039952, -0.375756, -0.799671, -0.769302, -0.576811, -0.069468, 0.490383, 0.92172, 0.143171, 0.592289, 0.763649, -0.266491, 0.173405, -0.068898, -0.010743, 0.265148, 0.908547, 0.498525, 0.317163, 0.326434, 0.528856, 0.125773, 0.684035, 0.201716, -0.234702, 0.006533, -0.207129, 1.002551, -0.180798, -0.394587, 0.22635, -0.078032, -0.010811, -0.028215, 0.157706, 0.120362, 0.220887, -0.365143], [0.522422, 0.008284, 0.282766, 0.329146, -0.006443, 0.895634, 0.070873, 0.439006, -0.001426, 0.679601, -0.357882, 0.456371, -0.704727, 0.389578, -0.300699, -0.187953, -0.15063, -0.551164, -0.036687, -0.704478, -0.089889, 0.473375, -0.104193, -0.331368, -0.625832, -0.273779, -0.083926, -0.730826, -0.390471, -0.160403, -0.497216, -0.182623, 0.320127, -0.519091, 0.245701, 0.364429, 0.054317, 0.007803, 0.595582, 0.224541, -0.061414, 0.003819, -0.141648, -0.455255, -0.407884, 0.004084, 0.370768, 0.720011], [-0.602368, 0.678916, 0.086602, 0.589775, -0.457569, 0.064751, 0.16748, 1.072729, -0.371946, 0.341449, 0.69433, 0.274326, 0.849228, 0.215484, -0.279286, 0.304306, -0.15934, -0.72007, 0.409414, 0.351704, 0.497524, -0.010915, 0.245035, 0.284813, -0.286491, -0.006602, -0.099191, 0.07436, -0.149871, -0.464668, 0.306319, 0.004623, -0.464699, -0.448209, 0.888394, 0.194097, 0.056532, 0.123929, -0.138005, 0.992059, -0.247193, 0.255136, 0.160372, -0.011617, 0.514496, -0.163156, -0.163484, 0.229957], [0.261965, -0.981558, -0.662286, 0.337163, -0.060824, 0.505161, -0.842723, 0.235057, -0.517163, -0.985812, -0.107878, -0.329076, -0.738482, 0.051951, -0.12773, -0.323891, -0.085849, 0.265996, 0.214816, 0.281527, 0.07846, 0.26997, 0.079466, 0.043775, -0.218405, 0.481784, -0.078405, -0.440152, 0.205493, -0.395114, 0.540099, -0.267408, 0.429666, -0.497537, 0.338006, 0.132919, -0.285457, 0.654299, 0.417921, -0.206827, 0.39423, 0.263239, 0.30533, -0.20696, 0.88132, -0.343044, 0.397242, -0.204482], [-0.074416, -0.537518, 0.0323, 0.322381, 0.336623, -0.576372, 0.259493, 0.103241, -0.061657, 0.821632, 0.445648, 0.03202, 0.040399, -0.414209, 0.568516, 0.452069, 0.49258, -0.189817, 0.33158, 0.343941, 0.725676, 0.364742, -0.020196, -0.334812, -0.90951, 0.260665, 0.298644, 0.394184, -0.234817, -0.395162, 0.811549, -0.02346, -0.290875, 0.266016, -0.046353, -0.468709, -0.761049, -0.092652, -0.094508, -0.296509, 0.099023, 0.7766, 0.734202, 0.218892, -0.100239, 0.160405, -0.205804, -0.586664], [0.146952, -0.513925, -0.478945, -0.068634, 0.383553, -0.466132, 0.262003, 0.023598, 0.151316, 0.318649, 0.258547, -0.630347, -0.218153, 0.074962, -0.04568, -0.092249, 0.370634, 0.874301, 0.935062, 0.369565, 0.364289, 0.753304, 0.513301, 0.40665, 0.317889, 0.623243, 1.001478, 1.18385, 0.23962, -0.218365, 0.890813, 1.102626, 0.10676, -0.25154, -0.448094, 0.066594, -0.270829, 0.529627, 0.262005, -0.102567, -0.008972, 0.195456, 0.411827, 0.611238, -0.568218, -0.093169, -0.133634, -0.285008], [0.00063, -0.067611, 0.515804, -0.492048, -0.217987, 0.038768, 0.716098, 0.487293, -0.068513, -0.276211, -0.254352, -0.565072, 0.92594, 0.048017, -0.216324, -0.675703, -0.153995, 0.090569, -0.351552, -0.395975, -1.151198, -0.362534, -0.302969, -0.360402, 0.130133, -0.629143, -0.928656, -0.052771, 0.394493, -0.753629, -0.71088, 0.259148, -0.09308, -0.027286, -0.165475, 0.423639, 0.107984, -0.375414, -0.388752, -0.128419, 0.066231, 0.021705, -0.143663, 0.735993, -0.131015, -0.090788, -0.183032, 0.140636], [0.002546, -0.058381, -0.283425, 0.147109, -0.734425, -0.799976, 0.2524, 0.145748, -0.275585, -0.036377, 0.874229, 0.005151, -0.259589, 0.112998, 0.372498, -0.301973, 0.913891, -0.466955, -0.016776, 0.713353, -0.104186, 0.58029, -0.347271, 0.933932, -0.293118, 0.535042, 0.354023, -0.927627, 0.222629, 0.995119, -0.152696, 0.061307, -0.169636, -0.088178, 0.359747, 0.373327, -0.283193, 0.546506, -0.302666, 0.210975, -0.287846, 0.567879, -0.058947, 0.033213, 0.515982, -0.204477, -0.426263, -0.099679], [-0.175707, 0.496465, -0.321963, -0.594767, -0.094107, -0.478712, 0.070279, -0.112932, 0.023558, -0.290654, -0.070003, 0.145057, 0.174738, -0.585438, -0.178254, 0.713536, -0.75322, -0.264903, -0.236174, -0.077567, 0.100038, -0.435794, -0.733235, -0.440556, 0.172327, -0.311122, -0.069525, 0.16725, -0.799282, 0.077449, -1.268853, -0.353649, -0.417441, 0.260599, 0.26305, -0.422064, 0.12797, -0.408384, -0.421171, 0.001358, -0.527271, 0.190566, 0.235413, 0.183906, 0.495785, 0.748829, -0.088357, -0.120856], [0.275511, 0.005625, 0.010538, 0.335295, -0.048363, 0.6377, 0.026038, 0.317244, 0.044641, 0.36124, -0.06806, 0.676957, -0.454256, 0.048744, -0.514916, 0.081671, 0.21297, 0.092845, -0.315121, -0.053154, 0.108006, 0.281296, 0.329629, 0.018881, -0.43995, -0.359743, 0.309954, 0.710103, -0.204688, -0.349407, 1.094175, -0.31638, -0.071494, -0.300457, 0.143111, -0.13406, 0.042245, 0.113475, 0.565078, -0.158816, 0.463278, 0.172019, -0.152563, -0.561448, -0.863928, -0.0512, 0.977419, 0.169899], [-0.40952, 0.024918, 0.68493, -0.116668, 0.027308, -0.013077, 0.362622, 0.007284, -0.284981, -0.240116, -0.214954, 0.523081, -0.203923, -0.190306, 0.044502, -0.625278, -0.947794, -0.41986, -0.78195, -0.420456, -0.919113, -1.082616, -0.131817, -0.539788, -0.380531, -0.727073, -0.457101, -0.220662, -0.745748, -0.467067, -0.854421, -0.582369, 0.031694, -0.084789, -0.120368, -0.01553, 0.239859, -0.104202, 0.272986, 0.147736, -0.19277, 0.49209, -0.413359, -0.381778, -0.127047, 0.134436, 0.277254, 0.579747]]
SEQ_BH = [0.191317, -0.250209, -0.200076, -0.150575, -0.157489, 0.138691, -0.13125, -0.009196, 0.065902, 0.236456, 0.138667, -0.039149, 0.034097, 0.04633, 0.036628, 0.257554, 1.058933, 0.097938, 0.889602, 0.608215, 0.984847, 1.085034, 0.703337, 1.065917, 0.384522, 0.688428, 0.441048, 0.565408, 0.3903, 0.348078, 0.978907, 0.863527, 0.137002, 0.098971, -0.026524, -0.127227, -0.085222, -0.005623, -0.422764, -0.07986, -0.08745, 0.052643, 0.400962, -0.192177, -0.004432, -0.186449, -0.275366, -0.527799]
SEQ_HEAD = [
    ([[-0.115063, 0.184301, -0.43094, -0.072562, 0.203897, -0.210599, 0.104258, 0.19257, -0.032028, -0.129855, 0.168719, -0.14204, 0.018031, 0.077378, -0.023815, 0.04672, 0.114715, -0.032683, 0.10549, -0.270748, -0.323411, 0.071871, -0.07461, 0.074447, -0.099678, 0.101002, 0.037864, -0.359961, -0.097648, -0.299097, 0.105443, -0.02517, -0.23381, 0.150482, 0.06139, -0.113884, -0.107971, 0.084681, -0.103693, 0.307741, 0.085745, -0.22937, 0.002227, -0.13916, -0.369413, 0.345574, 0.017955, 0.101085, -0.097924, -0.12593, 0.078567, 0.162052, 0.085637, 0.028904, -0.085623, -0.014992, 0.048979, -0.086204, -0.076391, 0.075322, 0.27161, -0.08047, -0.001521, -0.067363], [0.100216, 0.268727, -0.126236, 0.248774, 0.270978, -0.098927, 0.007112, -0.175765, 0.136874, -0.083184, -0.12611, 0.019682, -0.11368, -0.110245, -0.017558, -0.02953, -0.021466, 0.003091, -0.018234, -0.031686, -0.273788, 0.159433, -0.048989, -0.092812, 0.139366, -0.047745, -0.155287, -0.242535, 0.082093, -0.044101, -0.124449, 0.132016, 0.11111, -0.081653, 0.023973, 0.094927, 0.040074, -0.203401, 0.007758, 0.1304, 0.114348, 0.001503, -0.064506, -0.087969, -0.188943, -0.029693, 0.176892, 0.225559, -0.13515, 0.023854, -0.069944, -0.222152, -0.081022, 0.112756, 0.126562, 0.018207, -0.181921, 0.120694, 0.205272, -0.058002, -0.045677, -0.018061, -0.239059, -0.034151], [0.094444, 0.244788, 0.050319, 0.273296, 0.169318, -0.127691, 0.019598, -0.246413, -0.03047, -0.009296, -0.139638, -0.132501, -0.126574, -0.140146, -0.025682, -0.271762, -0.129654, -0.051582, 0.048975, 0.239978, 0.014866, 0.18262, 0.08219, -0.035329, 0.151114, -0.175218, -0.200553, 0.028528, 0.047415, 0.057476, 0.109975, 0.07009, -0.014496, -0.306206, -0.058265, 0.159912, 0.039506, -0.174179, 0.12484, 0.193389, -0.215447, 0.125056, 0.176538, -0.087892, 0.096615, -0.268535, 0.082035, 0.216184, -0.022134, 0.162142, 0.071497, -0.217268, -0.22551, 0.061884, 0.066326, -0.01915, 0.037167, -0.061751, 0.282471, -0.165194, 0.230366, -0.014287, -0.177505, 0.136935], [0.032927, -0.225688, 0.156536, 0.011043, -0.10737, 0.017141, -0.025103, -0.000433, -0.060857, 0.259079, -0.082733, 0.140653, -0.142365, -0.37475, 0.236769, -0.147423, -0.007324, -0.198517, -0.169971, 0.294838, 0.22229, -0.153572, -0.019592, 0.215016, 0.104835, 0.038227, -0.171311, 0.037772, 0.046741, -0.004975, 0.061864, -0.31004, 0.137066, -0.24289, 0.134302, 0.005042, 0.004214, 0.044922, 0.084504, -0.104484, -0.269749, 0.127512, 0.014427, -0.177991, 0.247538, -0.112995, -0.237558, -0.100469, 0.229762, -0.165666, 0.14484, -0.127286, -0.273101, 0.202299, 0.101677, 0.054377, 0.107275, 0.040703, 0.236962, -0.085271, -0.001591, 0.228659, 0.016803, 0.182217], [0.132996, -0.226398, 0.288914, 0.302024, -0.265158, 0.078753, 0.159455, -0.16118, 0.145477, -0.404343, -0.149807, -0.123695, 0.106448, 0.341961, -0.064884, -0.275285, -0.203447, 0.222482, -0.000533, 0.34451, 0.28341, -0.148879, -0.093983, 0.130871, -0.019716, -0.281457, 0.011776, 0.311622, 0.046707, -0.109265, 0.091581, 0.215479, 0.279163, 0.143947, 0.001051, 0.021296, -0.057949, 0.490181, 0.075041, -0.179001, -0.424416, 0.012331, -0.263133, -0.36775, 0.142168, -0.087788, -0.015118, -0.013227, -0.050673, -0.040335, 0.05437, 0.007138, 0.007676, 0.230297, -0.237932, -0.262051, 0.425002, 0.215998, 0.338154, -0.282112, 0.234344, -0.314222, 0.243203, 0.343], [0.032335, -0.238202, 0.089935, 0.101995, 0.042884, 0.248696, -0.022837, 0.174273, -0.064221, 0.081313, -0.018675, 0.081559, -0.05712, 0.146012, -0.127806, 0.13843, 0.189419, -0.288789, -0.030823, -0.114017, 0.066221, -0.033883, 0.24242, -0.019973, -0.04259, 0.039428, 0.19168, 0.319951, -0.140024, 0.229456, -0.105533, 0.013281, 0.250372, -0.071698, -0.023245, 0.2684, 0.299034, -0.089832, 0.151309, -0.087795, -0.005166, 0.140717, -0.033758, 0.00651, 0.012683, 0.003391, 0.015405, 0.039767, 0.214516, -0.144979, 0.118086, -0.103874, -0.139884, -0.109341, -0.10563, 0.047198, -0.288345, 0.084135, -0.18721, 0.106988, -0.011019, 0.362744, 0.03956, -0.096127], [-0.177456, 0.267737, -0.414816, 0.238096, -0.187504, -0.083304, -0.102194, 0.190406, 0.332375, 0.024015, -0.271262, 0.121193, -0.125038, 0.290244, 0.159345, 0.007006, -0.221964, 0.043074, 0.37402, -0.06741, -0.123332, -0.073461, 0.137497, 0.035389, 0.078689, -0.038712, -0.101703, -0.227541, 0.000703, -0.045276, 0.151505, -0.203816, 0.18875, 0.485543, -0.193127, -0.034107, -0.275022, -0.195372, 0.036516, 0.113175, -0.1187, -0.109998, -0.122541, -0.218729, 0.028058, -0.102847, 0.144128, 0.076788, -0.194384, -0.09206, 0.155203, -0.017949, -0.152744, 0.356092, -0.298509, -0.193311, 0.270335, -0.205315, 0.136264, -0.175507, 0.034727, -0.175801, -0.105199, 0.150858], [-0.079477, -0.065097, -0.091637, 0.005635, 0.136588, 0.061156, -0.122992, 0.023363, -0.009681, 0.103763, 0.092788, 0.081697, -0.14225, 0.128865, 0.022759, 0.12171, 0.271317, 0.197062, 0.125547, 0.140426, 0.083979, 0.077956, -0.009837, -0.039944, 0.071397, 0.089195, 0.075529, 0.02825, -0.123561, 0.102824, -0.081311, -0.194042, 0.118964, 0.044962, -0.131151, -0.223596, 0.117929, 0.058351, -0.033784, -0.236551, -0.177079, -0.025134, 0.253114, 0.073884, -0.090485, -0.05352, -0.135346, 0.087706, -0.22826, 0.136432, -0.069351, -0.106034, -0.09976, -0.082471, 0.293895, 0.070233, 0.008391, 0.074129, -0.009654, 0.049084, 0.014989, 0.029498, -0.103563, -0.156778], [0.234091, 0.004051, 0.204076, 0.366358, -0.098619, -0.196536, -0.048738, -0.300363, 0.025645, -0.010292, -0.128854, -0.288962, 0.028898, 0.08379, 0.037916, -0.200931, -0.041918, 0.176386, -0.150167, 0.136514, 0.175496, -0.006172, -0.036171, 0.014243, 0.162349, -0.007169, -0.316688, 0.060832, -0.031501, -0.013288, -0.175491, 0.223346, -0.342688, -0.202789, -0.267871, -0.027277, 0.04327, 0.327287, 0.318405, 0.110982, -0.169105, 0.11683, -0.243317, -0.03607, -0.402446, 0.252848, 0.009815, 0.193574, -0.26021, -0.077432, -0.233154, -0.280187, 0.276695, -0.14367, 0.071866, 0.084958, -0.190945, 0.101546, 0.219515, 0.128206, 0.019186, 0.105431, -0.176436, 0.477258], [-0.203426, -0.187643, -0.446771, -0.182924, -0.136348, -0.180799, 0.036924, 0.43979, 0.008451, -0.007476, 0.078888, -0.080484, 0.104207, 0.170767, 0.220951, 0.203454, -0.135737, -0.083971, -0.144277, 0.298221, -0.336892, 0.112437, -0.00883, 0.005018, 0.016543, -0.296843, -0.104505, -0.131664, -0.064944, -0.087938, 0.053549, -0.129922, -0.265088, 0.054573, -0.114468, -0.162743, -0.065731, 0.049201, -0.097928, 0.052311, -0.369799, 0.324969, -0.624142, -0.145264, -0.120098, 0.156954, 0.259443, -0.275863, 0.006932, -0.161391, -0.291106, -0.063382, -0.186355, -0.309388, 0.015001, 0.125696, 0.05855, 0.238759, 0.058731, -0.164615, -0.022684, -0.121202, -0.300326, -0.124233], [0.14417, 0.018672, -0.010954, -0.038149, -0.035319, -0.006126, -0.151621, 0.064351, -0.215918, -0.033289, 0.32775, -0.08188, -0.014484, 0.085046, -0.074247, 0.190996, -0.058941, -0.221024, -0.01853, -0.12724, -0.021277, 0.027448, -0.0049, 0.381393, -0.026474, 0.219387, 0.097014, -0.018658, 0.165747, 0.18905, 0.069591, 0.058231, -0.079913, -0.007358, 0.091054, 0.229974, -0.229701, 0.007424, -0.107144, -0.317733, 0.066149, 0.040721, -0.053697, -0.065637, 0.009405, -0.100007, -0.062888, 0.176218, -0.085136, 0.042844, -0.24088, 0.014577, -0.2291, 0.040333, 0.212827, -0.044442, 0.105062, -0.019667, 0.065575, -0.021035, -0.025887, -0.008216, -0.16198, -0.210516], [0.296097, 0.269595, 0.37159, 0.455276, -0.057248, -0.430058, 0.173629, -0.322007, 0.380405, -0.107647, -0.046064, -0.2412, 0.103944, 0.079012, 0.229246, -0.374668, 0.281071, 0.378064, -0.019679, 0.152455, -0.302179, 0.016768, 0.063517, -0.057908, 0.102744, -0.138584, -0.429799, -0.09437, 0.030734, -0.137397, -0.081487, 0.089143, -0.147165, -0.284979, -0.102385, -0.124917, 0.111541, -0.689992, 0.20561, -0.026402, -0.308605, 0.39606, 0.315125, 0.067021, 0.056944, 0.272516, 0.361402, 0.371749, -0.037299, -0.02465, 0.048434, -0.475642, 0.093271, -0.377086, -0.116704, 0.268372, 0.16445, 0.30536, 0.306889, 0.053978, 0.125724, -0.107368, -0.195166, -0.109826], [-0.141356, 0.058434, 0.14651, 0.287464, 0.008083, -0.121506, 0.050899, -0.287436, -0.208072, -0.039079, 0.189632, -0.10289, -0.077023, 0.040912, -0.055287, 0.20134, 0.133315, 0.131847, 0.167609, 0.070754, 0.149076, -0.004749, 0.190257, 0.241654, -0.125266, 0.013254, 0.196297, 0.024637, 0.19093, 0.046802, -0.020491, 0.010316, 0.125588, -0.023871, -0.149198, 0.355757, 0.144387, 0.016801, -0.115201, -0.060479, 0.003111, -0.132084, 0.63019, 0.064921, -0.00109, -0.13182, -0.138501, -0.047596, 0.06398, 0.029678, -0.327133, 0.006296, 0.100056, 0.080415, 0.163818, 0.017205, -0.024369, -0.169842, -0.073378, 0.059879, -0.069682, -0.019001, -0.092165, -0.115335], [-0.302648, 0.152404, 0.022367, 0.143721, -0.051998, 0.100991, -0.091132, -0.107271, 0.012271, -0.162755, 0.146989, -0.100001, -0.044243, 0.105369, -0.135953, -0.070091, 0.293119, 0.283283, -0.062417, -0.042467, -0.011413, -0.012104, 0.033974, 0.041039, -0.087927, -0.085041, 0.006707, -0.084959, -0.037071, -0.118463, -0.080238, 0.254515, 0.22005, 0.015791, 0.179806, 0.053142, 0.168219, -0.148268, 0.060637, 0.053845, -0.05885, -0.20022, -0.106716, -0.116896, -0.080793, 0.143821, -0.206144, -0.090248, 0.092742, 0.138381, 0.065386, 0.11703, 0.031776, 0.150803, -0.190372, 0.128434, 0.114036, 0.048284, -0.059128, 0.040479, -0.063887, 0.185733, 0.237458, 0.150439], [0.050932, 0.028863, 0.063262, -0.022674, 0.019407, -0.168275, -0.26956, -0.115592, -0.214228, -0.030525, 0.028568, -0.046983, 0.23522, -0.113433, 0.612077, -0.139475, 0.038555, -0.15503, 0.00472, 0.045863, -0.03858, -0.222522, 0.253219, 0.104919, 0.342808, -0.317831, -0.070165, 0.069882, -0.351263, 0.29489, -0.390367, -0.058317, -0.480327, -0.521432, -0.046409, 0.053759, 0.332719, -0.019626, -0.068462, 0.077688, -0.237773, 0.260402, -0.217406, 0.10523, -0.143183, 0.154479, -0.147717, 0.045933, -0.150386, 0.060347, -0.061064, -0.012223, 0.0808, 0.05563, 0.286107, -0.166509, -0.076976, -0.35048, -0.128378, 0.248731, -0.110611, 0.231781, 0.112951, -0.101847], [-0.132208, 0.189884, 0.005743, -0.070065, -0.256003, -0.231314, 0.211409, 0.164265, 0.058984, -0.044022, 0.005916, -0.113582, -0.076402, 0.160853, -0.237438, 0.179407, -0.246825, 0.006894, -0.039877, -0.207604, 0.016776, 0.247332, -0.273394, -0.002502, -0.204204, 0.083106, -0.263656, -0.23193, -0.033247, -0.333032, -0.117973, -0.032607, 0.117368, 0.373878, 0.039356, 0.096133, -0.278534, -0.099643, 0.006494, -0.004954, 0.158284, -0.244169, -0.020139, -0.133051, 0.338035, -0.182149, 0.022649, 0.055658, 0.128146, -0.127134, 0.009517, 0.132065, -0.256689, 0.381844, 0.065651, -0.287151, 0.266686, -0.251448, 0.119131, 0.079537, 0.021529, 0.023551, -0.030905, 0.043322], [0.024878, -0.028389, 0.384209, 0.015962, -0.07187, -0.285282, 0.235858, 0.060302, 0.099694, -0.096026, -0.104111, 0.074446, -0.292281, 0.031977, -0.427603, -0.204555, 0.109552, 0.146061, -0.035221, 0.241735, 0.250201, 0.188473, -0.421557, -0.030129, -0.010438, -0.128733, -0.068885, -0.093952, 0.20602, -0.073254, 0.284293, 0.300929, 0.059087, 0.20863, 0.236733, -0.104685, -0.028618, -0.017381, -0.276284, -0.123117, 0.026889, -0.172196, 0.12981, 0.099458, 0.463723, -0.168356, 0.201857, -0.176611, 0.034099, 0.003905, 0.078124, -0.284853, -0.205654, -0.081276, -0.056602, 0.416399, 0.093525, 0.266019, 0.149947, -0.180027, 0.36362, -0.022837, -0.021079, 0.103283], [0.393674, -0.002257, 0.251089, 0.0728, -0.165681, -0.192513, 0.002835, 0.040957, -0.088721, -0.003275, -0.048184, -0.029911, 0.204864, -0.079389, 0.065389, 0.135935, 0.12086, -0.024495, 0.005271, 0.012428, 0.135457, -0.262602, -0.111485, 0.170533, 0.13267, 0.526698, -0.092612, -0.18816, -0.1298, 0.120116, -0.101096, -0.028323, 0.139609, -0.12387, -0.115085, -0.079395, -0.029324, 0.011164, 0.064966, 0.153819, -0.156484, 0.201706, 0.18623, -0.166668, 0.077745, 0.020792, 0.126542, 0.20666, 0.000793, 0.21738, -0.406626, -0.022222, -0.097576, -0.071989, 0.167222, -0.106578, 0.129897, 0.006778, -0.256915, -0.031101, 0.09336, 0.067534, -0.264156, 0.162067], [0.072566, 0.012789, -0.002504, 0.030714, 0.015459, 0.002466, 0.148521, -0.019054, 0.094583, -0.008078, -0.08097, -0.091442, -0.050083, 0.158953, -0.065581, 0.026089, 0.116954, 0.036008, 0.02439, 0.041101, -0.017814, 0.170623, 0.013165, -0.014528, -0.020675, 0.020198, 0.052855, 0.036489, 0.079987, 0.021844, -0.026378, 0.033047, -0.004735, 0.079551, -0.101471, -0.036732, 0.018048, -0.19837, -0.125023, 0.131462, -0.081522, -0.042468, -0.071911, 0.139232, -0.096298, 0.022757, -0.090795, -0.093378, -0.129163, -0.065496, 0.028324, -0.002115, -0.051704, 0.043078, 0.16737, -0.174707, -0.022467, 0.064436, -0.001822, -0.060515, -0.057979, -0.122659, 0.169698, 0.057162], [0.172686, 0.165649, -0.073601, -0.020339, -0.206918, -0.004566, -0.04194, 0.06994, 0.141917, 0.069612, -0.306821, -0.065592, -0.343493, 0.253614, -0.627711, 0.011654, -0.363584, -0.027341, 0.03089, -0.0361, -0.027253, 0.0618, 0.06227, -0.43176, 0.348588, 0.092464, 0.351085, -0.241556, 0.507962, -0.268575, 0.219724, -0.026924, 0.092954, 0.058878, -0.438462, -0.230691, -0.284775, 0.081297, -0.304483, -0.443568, 0.062152, -0.173283, 0.102482, -0.265863, 0.327533, -0.17261, 0.199189, 0.115205, -0.348721, 0.456218, -0.011069, -0.00482, -0.217077, -0.34391, 0.258459, 0.305912, -0.487445, -0.120738, 0.196407, -0.538394, 0.218203, -0.005477, -0.168759, 0.081352], [0.010036, 0.07024, 0.285124, 0.067648, -0.119476, -0.15939, 0.040702, 0.083625, 0.060803, 0.071862, -0.316266, -0.035595, 0.304048, -0.070592, -0.103041, -0.014841, 0.241229, 0.077234, -0.378334, -0.237296, -0.190703, 0.030238, -0.003128, 0.088591, -0.015584, -0.072386, 0.191944, -0.059669, -0.175837, 0.224287, -0.018113, 0.243382, 0.09727, -0.085758, -0.082853, 0.057803, 0.322005, -0.175183, 0.384974, 0.04412, 0.201673, -0.049257, -0.106061, 0.34839, 0.135145, 0.218788, 0.001626, -0.026326, 0.382235, -0.007914, -0.075983, -0.020354, 0.020555, -0.294363, 0.042092, 0.195604, -0.328108, 0.100943, -0.119691, -0.042039, -0.161161, 0.09262, -0.060358, -0.102216], [0.061053, 0.1271, -0.088935, 0.104121, 0.106249, 0.17126, -0.241696, 0.008925, -0.272387, -0.198884, 0.159743, 0.251555, 0.100901, -0.020905, -0.130648, -0.016611, -0.191175, -0.254134, 0.093815, -0.048142, 0.073245, -0.230037, -0.402305, -0.117388, -0.358442, -0.208811, 0.269831, 0.014397, 0.123312, 0.288668, 0.273591, 0.00972, 0.196055, -0.236138, -0.120421, -0.265772, 0.185227, 0.098752, 0.405332, 0.114448, -0.058526, 0.203809, 0.120135, 0.176258, 0.402449, -0.032605, -0.100837, 0.002666, 0.186869, -0.096319, -0.023747, -0.01393, -0.01601, -0.248094, -0.089324, -0.330144, -0.064775, -0.110088, 0.011955, -0.150239, -0.039794, -0.078497, -0.110279, 0.235416], [0.068152, -0.031882, 0.094719, -0.150443, 0.055111, -0.034873, 0.112917, 0.062558, 0.121992, 0.218952, -0.010287, 0.091434, 0.114209, 0.207077, -0.18704, -0.2374, 0.111146, 0.209908, 0.012133, -0.09514, -0.060513, -0.089011, 0.050979, 0.214322, -0.514739, -0.281635, -0.566501, -0.101928, 0.143256, -0.101105, -0.08971, 0.2644, 0.409168, 0.226231, 0.156302, -0.067655, 0.158837, -0.020321, -0.300675, -0.01585, -0.306915, -0.082314, -0.145921, -0.09467, 0.1503, -0.116997, -0.059163, 0.056091, 0.076805, -0.006745, -0.21752, -0.368784, -0.278162, -0.161709, -0.284061, -0.288592, 0.079553, -0.206031, 0.150988, 0.082568, -0.049045, 0.227193, -0.028078, 0.130976], [-0.0373, -0.200911, -0.035193, -0.217259, -0.138182, 0.005025, -0.01633, -0.118169, -0.29081, 0.109886, -0.098004, -0.159356, 0.01142, 0.169741, -0.177327, 0.00966, -0.198395, 0.039271, -0.177172, 0.11453, -0.279699, -0.322596, 0.193044, -0.201336, 0.220259, -0.361872, 0.271598, -0.066937, -0.150471, -0.143919, -0.329033, -0.380914, -0.318728, -0.283978, -0.369003, 0.19341, -0.107595, 0.066697, -0.071093, -0.101084, -0.025007, -0.261119, 0.018796, 0.221764, -0.265966, -0.12857, 0.056659, -0.207702, 0.04032, -0.105337, -0.117478, -0.146265, -0.151832, 0.235562, -0.254039, -0.210203, -0.036809, -0.186534, -0.20493, 0.043606, -0.281058, -0.074152, -0.008477, 0.071054], [-0.079704, -0.491486, 0.934006, 0.174457, -0.073696, 0.485671, -0.07584, 0.257028, -0.103264, 0.251509, 0.051447, 0.031005, 0.398296, -0.251389, 0.204902, 0.238259, 0.138338, -0.116721, -0.0688, -0.0857, -0.076983, -0.293306, 0.508451, 0.311861, -0.277019, 0.088309, 0.09904, 0.479754, -0.132956, -0.120871, -0.099544, -0.266195, 0.073935, -0.473153, -0.016959, 0.612749, -0.216738, -0.127203, 0.210137, -0.145648, 0.298566, 0.685751, 0.114486, 0.32067, 0.442586, 0.348002, -0.164485, -0.034698, -0.243485, -0.049898, 0.312508, -0.004483, -0.123531, 0.183754, 0.234212, -0.171707, -0.073592, -0.406771, -0.228162, -0.139533, -0.015213, -0.092985, -0.034147, 0.090353], [-0.228334, 0.174842, -0.255554, 0.092438, 0.123942, 0.135007, -0.346891, 0.323347, -0.036077, 0.456021, 0.296737, 0.509662, 0.257696, -0.164481, 0.203761, 0.301558, 0.104328, -0.314855, -0.299857, -0.112279, 0.39466, 0.008748, 0.367735, 0.364256, 0.216896, -0.011848, -0.442676, -0.097036, -0.058752, 0.082548, -0.372088, -0.343464, 0.706463, 0.080252, 0.342399, 0.080926, 0.065422, -0.395403, -0.276676, -0.41856, -0.033918, 0.014446, 0.030964, -0.099544, -0.207155, 0.185491, -0.119823, -0.221681, 0.444079, -0.066063, 0.00776, -0.264249, -0.463423, 0.142525, 0.404445, -0.249422, -0.220608, 0.10779, -0.054581, -0.063042, -0.325704, 0.419949, -0.030214, -0.434695], [-0.387984, -0.49206, -0.393003, 0.11994, 0.01102, 0.04279, -0.943998, 0.072908, -0.086142, 0.173263, -0.046812, 0.165513, -0.281728, -0.194673, -0.298233, -0.011458, 0.038288, -0.315623, 0.063123, -0.049975, 0.041663, -0.621831, -0.05464, 0.014588, 0.581064, 0.094251, 0.294246, -0.274275, -0.122372, 0.092916, 0.010306, -0.516458, 0.171078, -0.12161, 0.064952, -0.014508, -0.238921, -0.475794, -0.005842, 0.013474, 0.001487, 0.00426, -0.133569, -0.055334, -0.247857, -0.012529, -0.528444, -0.354605, -0.018003, -0.656961, -0.082616, -0.08194, -0.266074, -0.096871, 0.145557, -0.118676, 0.239626, -0.162601, -0.494808, 0.160433, -0.352948, 0.313429, -0.129664, -0.320797], [0.176479, -0.41631, 0.049636, -0.216073, 0.131343, -0.107023, 0.392184, -0.277836, -0.277904, -0.034844, 0.23535, -0.007701, -0.215384, 0.407664, -0.510234, -0.257131, 0.575074, -0.154456, 0.255462, -0.395701, -0.469888, -0.724496, -0.156668, -0.305033, -0.342614, -0.182796, 0.199399, -0.521774, 0.251945, -1.096646, -0.405269, -0.117111, 0.185486, -0.397471, 0.116856, -0.443732, 0.325505, -0.146299, 0.162305, -0.200433, -0.0795, -0.668159, -0.399354, -0.270183, -0.054727, -0.825514, -0.334486, 0.01115, -0.120699, -0.224934, -0.356952, 0.142769, -0.515854, -0.220225, -0.715768, -0.020104, -0.35306, -0.0643, -0.346873, -0.096797, -0.420145, 0.393605, 0.264237, -0.103426], [0.125286, 0.150605, 0.215961, 0.230388, 0.309774, 0.771524, -0.182176, -0.198241, 0.299772, 0.483421, -0.105422, 0.304359, 0.126813, 0.370479, 0.02185, 0.297691, 0.045403, -0.112592, 0.177967, -0.291846, 0.255133, 0.086264, 0.033293, 0.582068, 0.011468, 0.236626, -0.362936, 0.406406, 0.278248, 0.557007, 0.132817, 0.171242, 0.150695, 0.159167, 0.257304, 0.190123, 0.886864, 0.109301, -0.052366, 0.271899, 0.14362, 0.038973, -0.246447, 0.317004, 0.662353, 0.152912, 0.105093, 0.181537, 0.165003, 0.035895, -0.258439, 0.142042, -0.27619, -0.500351, 0.133756, -0.258252, -0.104391, 0.053378, 0.02765, -0.081409, 0.360516, 0.098015, -0.214538, 0.209273], [0.203996, -0.112876, 0.377359, 0.197836, 0.561543, 0.643302, 0.070464, 0.477768, 0.030918, 0.097251, 0.290687, 0.687404, 0.832583, -0.102523, 0.132404, 0.293493, 0.076081, -0.142381, -0.205639, -0.40631, 0.559566, -0.293035, 0.417692, -0.279122, -0.168601, 0.288656, 0.120242, 0.271428, -0.074629, 0.318367, -0.147825, 0.0474, 0.185465, -0.439999, 0.117801, 0.491718, 0.240269, -0.331292, -0.181578, -0.097718, 0.566154, 0.09128, 0.157637, 0.565373, 0.534045, -0.082402, -0.224716, 0.360248, -0.175158, 0.056447, -0.045795, 0.554625, -0.468202, 0.162625, 0.05736, 0.146307, -0.485813, 0.183903, -0.164443, 0.023528, 0.323222, -0.152266, 0.287765, 0.351297], [0.142973, 0.025964, -0.213789, -0.000399, -0.002868, 0.174026, 0.176171, 0.029668, -0.132872, -0.052794, 0.158972, 0.306286, 0.099603, 0.352016, 0.127547, 0.104284, 0.342258, 0.383215, 0.410297, -0.031163, -0.194621, -0.080837, 0.264276, 0.190452, -0.478007, -0.215148, -0.057304, -0.006311, 0.519417, -0.30051, 0.232133, 0.375596, 0.224528, -0.03519, 0.136847, -0.150453, -0.107767, 0.222036, -0.366461, 0.084829, 0.005636, -0.094452, -0.147934, 0.055391, -0.12222, 0.171289, -0.070235, -0.019052, 0.266233, 0.55027, -0.446918, 0.076692, 0.053378, -0.11453, -0.661873, -0.141564, 0.063866, -0.049026, -0.032342, 0.273941, 0.10514, 0.139064, -0.013166, 0.112294], [0.125727, 0.776695, -0.049258, 0.124625, -0.039167, -0.242622, 0.562736, -0.481425, 0.432116, -0.287059, -0.339487, -0.146657, 0.261713, 0.369609, 0.257225, -0.312968, -0.031267, 0.499052, 0.100784, 0.323403, -0.2613, 0.327673, -0.103147, 0.055322, -0.58464, -0.137881, 0.063404, -0.155301, -0.224496, -0.087734, 0.33524, 0.214279, -0.785399, 0.19988, -0.018303, -0.092324, -0.078154, 0.318702, 0.153193, -0.144535, 0.04965, -0.122502, -0.340837, 0.197273, 0.309737, -0.240688, 0.309775, 0.329451, -0.301478, 0.595634, 0.022374, -0.113286, 0.490976, -0.228362, 0.025599, 0.022453, -0.069618, 0.480434, 0.245627, -0.030477, 0.518716, -0.875242, -0.374168, 0.584383], [0.059594, 0.205527, -0.321472, -0.442412, -0.842885, -0.128527, 0.22372, 0.181972, -0.015782, -0.405954, -0.478992, -0.301999, -0.163248, -0.055919, -0.452169, -0.270085, -0.169885, -0.078495, 0.412716, 0.063595, -0.191624, 0.325982, -0.240901, -0.276792, -0.072196, -0.270876, 0.116811, 0.001979, -0.106696, -0.579626, 0.179263, -0.421468, -0.466882, 0.258652, -0.234644, -0.442649, -0.088117, 0.246731, -0.164552, 0.066997, -0.211134, -0.050613, -0.282132, 0.297757, -0.151936, -0.058268, 0.082622, -0.164641, -0.411599, 0.238894, 0.097665, -0.429945, 0.078842, -0.157855, -0.430464, -0.204886, -0.179819, -0.239282, -0.125427, 0.116634, -0.146133, -0.390169, 0.042971, 0.192552], [-0.160972, -0.305716, 0.230795, 0.031064, 0.123844, -0.044737, 0.006268, 0.107754, -0.048252, -0.059411, -0.053347, 0.023486, 0.031092, -0.206984, 0.070607, -0.18676, 0.109313, 0.101226, -0.214943, 0.498149, -0.035632, 0.220439, -0.106376, -0.165722, 0.367091, 0.081739, 0.129837, 0.062968, -0.074925, -0.214992, 0.01384, -0.103413, 0.356879, 0.293649, -0.187492, 0.026057, 0.009839, 0.070272, -0.001371, -0.071029, 0.298293, -0.261066, -0.052872, 0.142515, -0.243565, 0.134658, -0.17435, -0.202926, -0.137763, -0.149798, 0.117554, 0.015088, -0.080592, 0.484374, 0.238445, 0.309412, 0.336955, 0.459541, -0.167267, -0.053925, -0.115388, -0.033491, 0.070401, -0.019278], [-0.175694, -0.184324, 0.160531, 0.216511, 0.066252, 0.057381, 0.179623, 0.215428, -0.491488, -0.133836, 0.739921, 0.153951, 0.030746, 0.101235, 0.357593, -0.025552, -0.124878, 0.137306, -0.48493, -0.067713, -0.317975, -0.279488, 0.370021, -0.01631, -0.332981, -0.196448, -0.102001, -0.599334, -0.150235, -0.747506, -0.215718, 0.154892, 0.275776, -0.015828, 0.387884, -0.373998, -0.496737, -0.082229, 0.027284, -0.486287, 0.218937, -0.23941, 0.144282, 0.027537, -0.546663, -0.608355, -0.058497, 0.071802, 0.32576, -0.043763, -0.262897, 0.007878, -0.487854, 0.098903, -0.535132, 0.261661, -0.210028, 0.351725, -0.117144, -0.071355, 0.417973, -0.157859, -0.023778, 0.435144], [0.007204, 0.055668, -0.004209, 0.153892, -0.052733, -0.109286, 0.032428, -0.280854, 0.136796, -0.238031, 0.161363, -0.681462, -0.067201, -0.149403, -0.23807, 0.007805, -0.024901, -0.144787, 0.062568, -0.341633, -0.070295, -0.109117, -0.102319, -0.308209, 0.144151, -0.206049, -0.01782, -0.191095, 0.052768, 0.222115, 0.095507, -0.135946, -0.134766, -0.113987, -0.106972, 0.032196, -0.115229, -0.210145, 0.01526, 0.109365, 0.047766, 0.142716, 0.030376, 0.130638, 0.035229, -0.088652, -0.016367, -0.055011, 0.113246, 0.02241, 0.192269, 0.033937, 0.236009, 0.078371, 0.098207, 0.420859, 0.021937, -0.150699, 0.152142, -0.206493, 0.045598, -0.059594, -0.027041, -0.006225], [0.14475, 0.29449, 0.045221, -0.077896, 0.540164, 0.278738, 0.040314, -0.233327, 0.500831, 0.297, -0.104577, -0.172357, -0.299665, 0.17824, 0.176557, -0.108276, 0.192696, 0.584434, 0.423642, 0.088222, -0.134931, 0.289356, -0.121958, -0.090346, -0.525616, -0.116021, -0.537958, 0.089034, 0.254825, 0.439798, 0.41701, 0.330921, -0.184835, 0.215169, 0.231157, -0.038851, 0.404389, -0.003117, -0.112993, -0.150775, 0.020401, -0.038744, -0.334287, 0.245891, 0.214117, 0.417013, 0.005133, 0.072149, 0.312828, 0.596351, 0.133065, -0.139879, 0.495196, -0.564632, -0.185628, -0.282912, -0.072776, 0.040329, 0.32045, 0.245861, 0.199267, 0.216026, -0.26163, 0.471585], [0.022749, 0.474588, 0.253346, 0.535383, 0.651837, 0.336125, -0.064024, 0.26714, -0.089985, 0.087374, 0.258905, 0.273063, 0.299836, -0.323766, 0.31425, 0.286301, -0.008428, -0.028379, 0.294616, 0.140891, 0.390472, 0.146874, 0.151079, 0.28966, 0.431503, 0.211202, 0.262846, 0.017882, 0.040731, 0.321686, 0.06099, -0.06805, 0.186802, -0.100581, 0.132068, 0.259117, 0.454613, -0.006606, 0.155553, 0.580401, 0.490209, 0.113321, -0.092047, 0.308861, 0.586433, 0.104362, -0.136259, 0.236128, 0.182288, 0.055676, -0.000133, 0.481366, -0.05396, 0.218934, 0.174164, 0.085386, 0.390548, 0.25231, 0.07844, 0.251609, 0.263275, -0.098934, 0.370252, 0.04622]], [0.109566, -0.256247, -0.246647, -0.37744, -0.465401, -0.318672, 0.046363, -0.154418, -0.296299, 0.135204, -0.091758, 0.148718, -0.325241, 0.047089, -0.250435, -0.254412, 0.018742, -0.191199, -0.075833, -0.249582, -0.260968, -0.279858, -0.082129, -0.238379, -0.478642, -0.224204, -0.049251, -0.218647, 0.027156, -0.263968, -0.177828, 0.002008, -0.263524, -0.298082, 0.304151, -0.404851, -0.069253, -0.095551, -0.224704, -0.368131, -0.373973, -0.038895, 0.034414, -0.28516, -0.160707, -0.196316, -0.074606, -0.274693, -0.171673, -0.276564, 0.065415, -0.486534, -0.522602, -0.500519, -0.298363, -0.192874, -0.456273, -0.254897, -0.16564, -0.044452, -0.345896, 0.01908, 0.00859, -0.345646]),
    ([[0.021758, -0.356038, -0.049844, 0.028943, 0.066358, -0.249135, -0.099347, -0.171439, 0.063956, 0.015164, -0.124234, -0.050349, -0.002277, -0.234978, 0.068061, -0.060288, -0.176032, -0.079137, 0.06687, -0.035414, 0.056802, -0.08913, -0.132575, -0.060292, 0.095966, 0.215126, 0.106462, -0.118296, -0.190603, -0.119261, -0.133292, 0.066314], [0.479857, 0.258309, 0.244214, -0.158295, -0.120032, 0.144033, 0.17784, 0.392412, -0.215578, 0.218432, -0.069488, 0.156255, 0.156753, 0.145631, 0.205227, 0.22306, 0.080049, -0.301756, 0.239285, 0.197675, -0.532904, 0.318268, 0.246414, -0.081195, 0.204368, 0.174117, 0.331037, 0.039013, 0.152015, -0.440243, -0.08931, 0.310355], [0.178709, -0.080526, 0.360348, 0.453392, 0.114035, -0.326603, 0.010619, 0.348956, -0.052982, 0.044111, 0.044645, 0.104172, -0.150905, -0.289103, 0.083762, 0.073318, 0.142244, -0.074934, 0.323866, -0.184492, 0.066191, 0.288432, -0.029173, 0.175952, -0.070207, 0.007638, -0.072495, -0.661941, 0.23691, 0.150479, 0.043193, 0.013429], [0.041818, 0.188498, 0.228558, 0.026658, -0.200917, 0.143213, -0.153062, 0.228444, -0.54284, -0.049139, 0.22957, -0.000566, -0.043841, -0.46661, 0.063844, 0.188698, -0.263443, 0.307239, 0.040069, -0.190173, -0.423443, 0.182811, -0.232337, -0.219708, -0.491753, -0.046203, 0.148829, -0.010605, 0.103145, 0.223338, -0.008624, 0.165897], [0.357762, 0.30852, -0.175899, 0.212441, -0.14473, -0.057351, 0.282658, 0.197109, 0.246238, -0.023898, 0.189037, 0.286156, -0.084404, -0.09203, 0.019992, 0.259626, 0.237504, 0.119052, 0.302263, 0.356709, 0.586734, 0.088343, 0.423913, -0.155906, 0.362348, 0.161835, 0.061186, 0.342724, 0.361995, 0.086337, 0.498722, 0.050521], [-0.151265, 0.221314, 0.102789, -0.028054, 0.515407, -0.171515, 0.20185, 0.017463, 0.095654, 0.075789, 0.137342, -0.022174, 0.263425, -0.261167, -0.13456, -0.1387, 0.082381, 0.090793, -0.18973, 0.002754, -0.503356, 0.013194, 0.180091, 0.225705, 0.337221, 0.339412, 0.221798, 0.045119, 0.016599, 0.185316, 0.13359, -0.297034], [0.006655, -0.209536, 0.012591, 0.007139, 0.045168, -0.038258, 0.008317, -0.028131, -0.070917, -0.041338, -0.126286, 0.006175, 0.028678, 0.158063, 0.002744, 0.081547, 0.034279, -0.131994, 0.045257, -0.072812, -0.125198, -0.252661, -0.211333, 0.13359, -0.131925, 0.263654, 0.140455, -0.505023, -0.046003, -0.15856, -0.141279, 0.003699], [0.149139, 0.191049, 0.021919, 0.15579, 0.009529, -0.081206, 0.234734, 0.176449, 0.233412, 0.151396, 0.049299, 0.111663, 0.234967, 0.030659, -0.299249, 0.070855, 0.015742, -0.037826, -0.0256, 0.052157, -0.113305, 0.187313, 0.100005, 0.37465, 0.155699, 0.086403, 0.133051, 0.256492, 0.196141, 0.022851, 0.243557, -0.19293], [-0.099589, -0.032674, 0.092861, 0.144624, 0.136738, 0.003211, 0.068138, -0.039424, 0.044088, 0.22363, -0.032018, -0.192989, 0.075057, 0.354357, 0.066238, -0.068135, 0.135667, 0.178186, -0.065162, 0.218995, -0.597599, 0.099514, -0.354363, -0.074905, -0.064505, 0.137984, 0.154143, 0.214994, -0.102563, 0.074557, -0.077273, -0.089328], [-0.197414, -0.043007, -0.331252, -0.050575, -0.255558, 0.24756, 0.172262, 0.02473, 0.138334, -0.162508, 0.020601, 0.02924, -0.058422, 0.08089, -0.192363, 0.172038, 0.084129, 0.196647, -0.066225, -0.009605, 0.159703, -0.095068, 0.231838, 0.066269, -0.058975, -0.052413, -0.092664, -0.0302, 0.112893, -0.006787, -0.070531, -0.134143], [0.041654, 0.111385, 0.213396, 0.011797, 0.279876, -0.271514, -0.11878, -0.232906, 0.167079, -0.220934, -0.172958, -0.087952, -0.394664, -0.107284, 0.142857, -0.115106, -0.016898, 0.091845, 0.109529, 0.019732, -0.069371, -0.255656, -0.073387, -0.393004, 0.069916, -0.180662, -0.136791, 0.253839, 0.081107, -0.251019, -0.263759, 0.162867], [-0.242034, -0.062851, 0.016434, 0.152271, -0.070125, 0.11792, 0.057633, 0.165739, 0.216247, -0.203122, 0.051828, 0.063403, 0.076805, -0.139766, 0.043091, -0.16261, 0.007872, -0.034595, -0.238102, -0.020912, -0.111445, -0.198827, 0.08446, -0.401868, 0.033643, 0.169191, -0.212228, -0.064733, 0.140127, 0.0388, 0.161949, -0.202963], [-0.171616, 0.237642, 0.362684, -0.283917, -0.055682, -0.044274, 0.179935, -0.380172, 0.203422, 0.194109, 0.053445, 0.062196, -0.168044, 0.007674, 0.134329, -0.40928, 0.155537, -0.038928, -0.19645, 0.029588, -0.222707, 0.157877, 0.117945, -0.062464, 0.059478, -0.305132, -0.101839, -0.408276, 0.226673, 0.15632, -0.028064, 0.20862], [-0.050648, 0.141286, -0.206753, -0.094787, -0.053929, -0.109893, -0.073164, -2.6e-05, -0.16625, -0.077992, 0.145525, -0.011835, 0.089336, -0.234573, -0.044164, -0.01296, -0.048813, -0.08052, 0.213813, -0.179, -0.047116, -0.241091, -0.12142, 0.200418, -0.238977, -0.097076, 0.212812, -0.080833, 0.011054, -0.232284, 0.186057, -0.340712], [-0.344284, 0.221611, 0.239856, -0.059731, 0.261749, 0.229436, 0.239543, -0.057331, 0.366452, 0.018407, 0.147996, 0.10043, -0.099392, -0.046134, -0.021229, -0.059645, 0.026368, 0.067238, -0.005223, 0.200501, -0.048141, 0.237196, 0.127329, -0.52641, 0.144267, -0.386114, -0.277339, 0.071722, 0.282046, 0.070767, -0.090575, 0.06873], [0.12141, 0.078509, -0.094528, -0.349645, -0.010656, -0.139157, -0.009588, -0.02554, 0.128334, -0.081079, 0.121439, -0.108457, 0.048478, 0.318294, -0.24996, 0.063615, -0.132092, 0.054381, -0.230507, -0.143245, -0.113171, 0.015587, 0.14252, 0.409906, 0.017526, 0.152649, 0.026482, 0.176972, 0.214143, 0.193837, -0.07697, -0.121424], [0.098011, 0.012333, -0.0578, -0.152887, -0.184253, 0.004955, 0.055829, -0.148862, -0.086969, -0.133989, -0.032593, 0.036569, 0.035093, 0.065775, -0.009929, 0.079572, 0.104954, -0.203361, -0.129577, 0.157694, 0.350629, -0.326475, 0.072065, -0.452414, -0.005712, 0.074667, 0.103721, -0.420327, 0.344999, -0.338679, 0.08924, 0.086849], [0.022841, 0.082518, 0.040834, 0.055024, -0.037716, 0.043435, 0.073276, 0.047216, -0.099408, 0.047909, 0.269296, 0.094968, -0.039711, 0.12603, 0.258037, -0.031433, -0.034672, -0.098143, 0.192377, -0.121575, -0.055366, 0.125298, -0.257844, 0.082305, -0.50228, 0.003612, 0.086053, -0.061374, 0.040967, 0.013957, 0.053175, -0.097192], [-0.192595, -0.100067, 0.073003, 0.01593, -0.287998, -0.15192, -0.216637, 0.070256, -0.211705, 0.052478, -0.069639, -0.057566, 0.143456, -0.388556, -0.095919, 0.032505, -0.07864, -0.026703, 0.049432, -0.154731, -0.019656, 0.158679, 0.183953, -0.095533, -0.327912, -0.033718, 0.101318, 0.101446, -0.009719, -0.261712, -0.047238, 0.007382], [0.074621, -0.208649, 0.208759, -0.023174, -0.013133, 0.174607, 0.286263, -0.133645, -0.07102, -0.058869, 0.257458, 0.016146, 0.192936, -0.414598, 0.06388, 0.001903, 0.078974, 0.197889, 0.055669, 0.173639, -0.004563, -0.059723, -0.213419, 0.038927, 0.213763, -0.028469, 0.358397, -0.231553, -0.117475, 0.203458, 0.045938, 0.227187], [-0.516041, 0.016268, -0.208652, -0.086817, 0.407924, -0.028942, 0.185667, -0.167799, 0.122674, -0.337467, 0.237951, 0.154937, 0.012461, -0.521274, -0.355684, -0.08759, -0.000306, 0.275901, -0.140425, 0.00772, 0.278946, -0.097429, 0.216057, -0.23286, 0.328036, -0.179254, -0.236929, -0.125582, 0.159078, 0.200361, 0.121272, -0.115558], [0.100947, -0.103031, 0.140627, 0.179525, 0.042299, 0.173259, 0.031882, 0.207989, -0.275074, 0.338974, -0.364995, -0.151373, 0.097645, 0.29087, 0.063698, 0.223288, 0.066409, 0.177609, 0.061859, 0.146278, -0.057972, 0.219419, -0.070604, 0.308045, -0.136211, 0.051493, 0.045136, 0.485627, -0.07493, -0.156229, -0.110782, -9e-06], [-0.089426, 0.036823, 0.025845, -0.421276, 0.15597, 0.080604, 0.13641, 0.013567, 0.131805, 0.11272, 0.115598, -0.121892, -0.057113, 0.009308, -0.369495, 0.142737, -0.029847, -0.026511, -0.184702, 0.014123, 0.141383, -0.3598, 0.125521, -0.197693, 0.126464, 0.00396, -0.078712, -0.495993, 0.105305, 0.176829, -0.166546, -0.101461], [0.003349, 0.098855, 0.210697, 0.069796, -0.313315, 0.096216, -0.03189, 0.101709, 0.198541, 0.126818, -0.030716, -0.091051, -0.110686, -0.053337, 0.167492, -0.003582, -0.011186, 0.077131, 0.122857, -0.004642, 0.121552, 0.138367, 0.089511, -0.511903, -0.175971, -0.078174, -0.380496, 0.083237, 0.087062, -0.266476, -0.211389, 0.108608], [-0.08643, 0.225135, 0.106911, -0.03743, -0.019974, 0.032223, 0.025906, -0.407592, 0.051526, -0.251908, -0.074293, -0.477044, -0.047245, 0.083344, -0.216742, -0.074841, 0.174828, 0.245246, -0.17649, 0.038093, 0.065395, -0.419395, -0.002136, -0.499197, -0.116955, -0.353403, 0.004869, -0.255537, 0.04065, 0.049172, -0.21947, 0.147323], [-0.00949, -0.170387, 0.080637, -0.50489, 0.023331, -0.475871, 0.218356, -0.120204, -0.052681, -0.127184, -0.076301, -0.015178, 0.138752, 0.121644, -0.195316, 0.068315, 0.007852, 0.11642, -0.439949, 0.064786, 0.13818, -0.398345, -0.072535, 0.016917, 0.047925, 0.360449, -0.252945, 0.194652, 0.159149, 0.091868, 0.065321, -0.009575], [-0.148555, 0.186604, -0.30033, -0.169608, -0.028314, -0.014176, -0.168933, -0.353923, -0.161896, -0.451589, 0.043427, -0.012692, -0.014115, -0.057552, -0.296436, -0.21439, 0.097225, 0.023285, -0.087461, -0.248499, 0.201401, -0.332718, 0.049182, -0.421079, 0.214717, -0.49171, 0.075873, -0.063981, 0.179272, 0.003906, -0.033725, -0.008068], [0.292466, 0.103533, 0.13711, 0.129005, 0.169243, 0.107429, 0.062654, -0.016538, 0.206587, 0.208311, 0.007565, 0.043004, -0.138675, -0.238102, 0.185147, 0.051005, -0.017319, -0.127682, -0.018345, 0.160832, -0.282857, 0.16942, 0.173781, 0.422713, 0.203527, 0.352181, 0.0676, -0.3976, 0.135883, 0.114465, -0.193621, -0.179631], [-0.237516, 0.081028, -0.064497, -0.099906, -0.160105, -0.075152, -0.050476, 0.092816, -0.098061, -0.034299, -0.015127, 0.112587, -0.045833, -0.427944, -0.117857, 0.00897, -0.110603, 0.105811, 0.010209, 0.013242, 0.083987, -0.049518, 0.057525, 0.192615, -0.289933, 0.120226, -0.071498, 0.295813, 0.033933, -0.349896, 0.020302, -0.416498], [-0.028501, 0.102216, -0.432343, -0.090277, 0.168311, -0.047201, 0.221336, 0.223966, 0.082236, -0.011559, 0.125408, 0.056879, 0.065649, -0.335947, 0.233888, 0.119076, 0.117208, 0.238769, 0.029096, 0.263585, 0.150294, 0.211234, 0.14174, -0.095763, 0.389642, 0.320132, 0.174806, -0.272, 0.030287, 0.318227, -0.045355, -0.290832], [0.008255, -0.043883, -0.044084, 0.044752, 0.192619, -0.119613, 0.080463, 0.115763, -0.14093, 0.257078, -0.315198, 0.089894, 0.046044, -0.247157, 0.137837, -0.051632, 0.068641, 0.006987, -0.192343, 0.138026, 0.005079, 0.221692, -0.161899, 0.100463, -0.072677, 0.186963, -0.085583, 0.37942, 0.096095, -0.243691, -0.003877, -0.169341], [-0.010658, -0.216034, -0.074556, 0.066398, 0.056689, -0.163661, -0.123744, -0.009344, -0.174449, 0.05095, 0.034969, -0.100699, 0.178151, -0.125292, 0.230807, 0.19704, -0.129769, -0.178505, 0.065541, -0.138598, 0.090035, -0.089424, -0.18755, -0.069222, -0.071345, 0.154861, 0.171883, 0.147166, -0.05607, -0.059535, -0.037363, -0.181689], [-0.322486, 0.028321, -0.20432, -0.048715, -0.080014, 0.075973, -0.129092, -0.349205, -0.026425, -0.330445, 0.02506, -0.099171, -0.180345, -0.355157, -0.1471, -0.257767, -0.064605, 0.025302, -0.192497, -0.351543, -0.162602, -0.192502, -0.189391, -0.093824, -0.440328, -0.205026, -0.155797, -0.6184, -0.167172, 0.217464, 0.007813, -0.039491], [-0.041524, 0.140969, 0.02544, 0.291561, -0.711289, -0.404987, -0.077523, 0.246439, 0.10534, 0.064133, -0.034886, 0.066448, 0.128599, 0.040962, 0.046101, -0.114359, 0.020594, 0.011695, -0.054137, -0.097547, -0.152406, 0.268882, -0.169988, 0.233241, -0.02937, 0.158287, 0.248254, 0.251647, 0.130121, -0.063798, 0.171233, -0.080384], [-0.470657, -0.127225, -0.06323, 0.119553, -0.338495, 0.070436, 0.079368, 0.084107, 0.112474, -0.176759, 0.088503, -0.007618, -0.110798, -0.127978, -0.166972, -0.193368, -0.168586, 0.130597, 0.032169, -0.053945, -0.01053, -0.079921, 0.064313, -0.354704, -0.120998, -0.219832, -0.088821, -0.305909, 0.123266, -0.117459, 0.029425, -0.088074], [-0.075504, 0.194588, -0.205095, -0.371343, 0.09776, -0.073926, 0.008606, -0.131713, -0.008323, -0.071234, 0.142611, -0.147775, -0.13582, -0.028688, -0.22574, 0.005565, -0.125355, 0.013463, -0.318353, -0.120391, 0.338229, -0.348102, 0.164753, -0.125004, 0.160426, -0.110568, -0.050259, -0.306491, -0.017648, 0.357646, 0.045038, 0.038911], [-0.053303, -0.090139, 0.057128, 0.05148, 0.014124, -0.003163, -0.153981, -0.048371, -0.287842, -0.080532, -0.110587, -0.043939, 0.13852, -0.380249, 0.101354, 0.03345, -0.184081, -0.133651, 0.125006, -0.160797, 0.094489, -0.194652, 0.103103, -0.176654, 0.265474, 0.252493, 0.203775, 0.021943, 0.154948, -0.046662, 0.081876, 0.244935], [0.161566, 0.178183, 0.174157, -0.340884, -0.414202, -0.107407, 0.025104, 0.066564, -0.000251, -0.06971, 0.273615, -0.052342, 0.044224, -0.023861, 0.019222, 0.081869, 0.070164, 0.101541, -0.059925, -0.098428, 0.009315, 0.090919, -0.117629, 0.085426, 0.253515, 0.104275, 0.216755, -0.026568, 0.19578, 0.172429, 0.215727, 0.020597], [0.082953, -0.016065, 0.104187, 0.0222, -0.030362, -0.169407, -0.36285, 0.112368, -0.038212, 0.040566, -0.309752, 0.117032, -0.147774, 0.347156, 0.166825, -0.072487, -0.204573, -0.103666, 0.141107, -0.116999, -0.149285, -0.090856, -0.159164, -0.101081, -0.635441, 0.150935, 0.036449, -0.24872, -0.111923, -0.211185, -0.09586, -0.039009], [-0.004069, 0.141801, 0.039101, 0.023095, 0.322881, -0.015761, 0.10802, -0.052484, 0.134742, -0.014479, 0.043962, 0.071843, -0.058226, 0.328337, 0.172089, -0.017661, 0.11323, 0.08091, 0.23876, 0.081898, 0.058695, 0.178197, -0.138141, -0.621998, 0.072993, -0.202666, -0.079845, -0.159934, 0.072226, 0.317406, 0.13232, 0.108747], [0.435938, 0.072488, -0.041332, -0.379113, -0.658574, -0.164013, 0.132312, -0.323063, 0.008372, -0.061642, -0.000314, 0.026156, -0.06939, 0.145892, -0.127298, -0.063014, -0.089516, -0.007082, -0.260516, -0.099971, 0.038306, -0.235563, 0.190124, -0.094056, 0.291614, -0.278654, -0.1742, 0.257919, 0.13337, 0.117377, -0.047198, 0.298618], [0.06814, -0.128149, 0.153458, 0.054986, 0.015204, -0.263032, -0.012441, 0.036843, 0.404066, -0.165545, -0.033962, -0.142699, -0.097333, -0.38174, 0.334469, -0.089213, -0.011205, 0.049879, 0.0284, 0.018889, -0.037711, 0.068296, -0.016545, 0.167676, 0.269722, 0.005971, 0.088051, -0.017095, 0.0206, 0.093575, -0.09142, 0.122125], [0.086163, -0.160547, 0.052759, -0.177541, 0.000968, 0.070131, -0.233946, -0.059915, -0.211255, -0.38346, -0.147919, 0.025625, -0.268243, 0.001781, 0.231711, 0.181145, -0.107937, -0.214553, -0.071826, -0.379715, 0.119284, -0.294024, -0.168502, -0.084254, -0.253393, 0.091408, -0.221976, -0.284518, -0.079885, -0.0521, 0.118491, 0.050805], [0.333766, -0.041138, -0.058151, -0.346983, 0.111428, 0.197225, 0.045153, -0.10594, 0.008901, -0.092967, 0.160908, 0.169239, -0.112152, 0.19081, -0.199337, 0.038016, -0.000473, 0.047906, 0.077054, 0.05146, 0.050148, -0.231685, 0.169147, -0.17041, 0.148639, -0.317341, -0.235901, -0.060636, 0.109715, 0.14586, 0.148279, 0.279802], [0.085239, 0.040545, 0.05565, 0.233602, 0.375195, -0.248854, 0.228895, 0.10171, 0.237256, 0.280982, 0.055547, 0.049876, -0.151676, -0.267906, 0.059745, 0.107046, 0.030753, 0.229451, 0.098735, 0.320783, 0.165411, 0.472225, 0.183717, 0.344845, 0.296547, -0.257737, -0.099742, 0.177384, 0.250129, 0.273013, 0.231285, -0.082035], [-0.039408, 0.026916, -0.026696, 0.2187, 0.153395, 0.048574, 0.024349, -0.011658, 0.226279, 0.171611, 0.08713, -0.022532, 0.208049, 0.216445, 0.098436, -0.049416, 0.038307, 0.124156, 0.022921, 0.074833, -0.324017, 0.305531, 0.094595, -0.049077, 0.273406, 0.072936, 0.06404, -0.274063, 0.076855, 0.029556, -0.098905, 0.021247], [-0.011675, -0.140084, -0.152156, 0.05359, 0.108629, -0.061518, 0.105025, 0.104891, 0.215738, 0.117103, 0.0087, -6e-05, 0.009915, 0.288482, 0.063337, 0.082591, -0.084918, -0.067157, 0.14649, 0.22203, 0.454568, 0.028984, -0.137142, 0.084881, 0.267147, 0.102895, 0.125487, 0.219375, -0.246448, -0.163225, -0.178251, 0.058482], [0.149656, 0.028202, 0.205217, -0.167435, -0.148609, -0.101795, -0.108251, -0.022025, 0.012629, 0.127952, 0.070425, -0.01369, 0.0774, -0.483421, 0.03528, 0.054694, -0.049375, -0.124566, 0.023624, -0.274015, -0.087036, 0.058358, 0.0183, -0.173157, -0.438394, 0.068278, 0.167714, -0.006935, 0.040334, -0.149174, -0.025828, 0.16523], [-0.248451, 0.142469, -0.335981, 0.039336, -0.411958, 0.099907, -0.052282, -0.287749, 0.046404, 0.013046, 0.026208, 0.13822, -0.144347, 0.042938, 0.056005, -0.084268, 0.006781, -0.091189, -0.440051, 0.108193, 0.110719, -0.152513, -0.097933, 0.037809, -0.082556, -0.000326, -0.132762, -0.372513, 0.089399, -0.115315, -0.020537, -0.005046], [0.236012, -0.013142, 0.097195, -0.109018, 0.117913, -0.125203, -0.17844, 0.020821, -0.140116, 0.015093, 0.038213, -0.035534, 0.043146, -0.195693, 0.127153, 0.035694, 0.105461, -0.201576, 0.081422, -0.056844, -0.086023, 0.159084, -3.3e-05, 0.216528, -0.32292, 0.122167, 0.042347, -0.4098, -0.064715, -0.044607, -0.045946, 0.016985], [0.088899, -0.008152, 0.062392, -0.193729, -0.05707, 0.176451, -0.197443, -0.030127, -0.196957, 0.097089, -0.07687, 0.05337, 0.144655, -0.329523, -0.140369, -0.125022, -0.118274, -0.201543, -0.2139, -0.406109, -0.217357, 0.010164, -0.443157, -0.01021, -0.443236, 0.053515, 0.021482, -0.201474, 0.178368, -0.005889, 0.240541, 0.05324], [0.003566, 0.183785, 0.380924, -0.536012, -0.055725, -0.338458, 0.102731, -0.125847, 0.198402, -0.015302, 0.033698, 0.003197, -0.325304, 0.246375, -0.113717, -0.084264, 0.042752, -0.043476, 0.038642, -0.130038, -0.448876, -0.125136, -0.076143, -0.144796, 0.290066, -0.150863, -0.177469, 0.217104, 0.175984, 0.105964, 0.067612, 0.21947], [0.189803, 0.048282, 0.022678, 0.207109, -0.13747, -0.132303, -0.081402, 0.055624, 0.091912, 0.105621, -0.069143, -0.116344, -0.086049, 0.181135, 0.043272, 0.119892, 0.041114, -0.172648, 0.201296, 0.011618, -0.09699, 0.152987, -0.106396, -0.34557, 0.038436, -0.06565, -0.080614, -0.23937, -0.081684, -0.036828, 0.020726, 0.145452], [-0.019622, 0.153961, 0.016314, -0.03834, 0.040695, -0.247943, -0.121852, -0.15331, -0.083086, -0.298053, -0.068641, -0.136053, -0.144278, -0.400745, -0.277421, -0.286131, -0.032522, 0.197294, -0.11966, -0.614763, 0.136195, -0.422371, -0.624307, -0.391623, -0.234957, -0.079856, -0.043337, -0.214333, -0.037953, 0.187763, -0.086071, 0.070983], [0.16304, -0.112644, -0.427216, -0.201081, 0.177207, 0.151765, 0.223749, -0.131456, 0.231578, -0.201439, -0.011074, -0.402036, -0.112908, -0.294329, -0.061446, 0.175475, 0.008814, 0.261126, 0.171297, 0.274817, 0.284263, -0.264514, 0.053275, 0.093663, 0.250996, -0.141563, 0.045017, -0.03085, 0.049017, 0.152436, -0.399603, -0.007928], [0.094651, 0.088215, -0.011315, 0.063672, 0.06668, -0.136202, -0.221455, -0.132457, -0.050346, -0.089708, -0.432901, 0.175532, 0.090407, -0.164069, -0.089888, 0.13342, 0.008159, -0.421477, 0.007668, -0.075458, 0.080037, 0.097867, -0.134344, -0.42979, -0.233728, -0.243142, 0.072989, 0.348643, 0.129185, -0.597605, -0.138294, 0.122718], [-0.599484, -0.167575, 0.09405, 0.239289, 0.294183, -0.159221, -0.202736, 0.186041, -0.054897, 0.263357, 0.043719, -0.354372, 0.137184, -0.258062, -0.441578, -0.058324, -0.301635, -0.064137, 0.194367, -0.118011, -0.091679, 0.264501, -0.376873, -0.236472, -0.147398, -0.520982, -0.168074, -0.159725, 0.013155, 0.04499, -0.263067, -0.272034], [-0.02267, -0.192409, -0.128955, 0.062569, -0.073163, 0.130261, 0.015149, -0.140634, 0.048842, -0.073164, 0.078397, 0.264905, 0.225271, -0.169907, -0.277187, 0.000807, -0.153543, -0.079128, -0.03276, -0.092433, -0.019611, -0.303374, -0.032475, -0.046606, -0.221061, 0.057391, 0.22981, -0.372539, 0.074288, 0.130352, 0.007115, 0.053644], [0.207838, -0.074193, 0.146787, -0.081078, 0.028647, 0.043208, -0.02105, 0.117871, 0.268103, 0.021486, -0.05222, -0.089813, 0.097628, -0.66058, -0.011347, 0.127185, -0.048337, 0.197707, 0.141046, 0.137751, -0.109027, 0.137792, -0.258199, 0.046827, 0.479515, 0.180806, 0.073578, 0.101719, -0.197475, 0.181352, -0.053326, 0.022273], [0.189451, 0.033582, 0.057065, 0.116962, -0.287199, -0.073548, -0.033464, 0.041521, 0.041933, 0.034312, -0.150838, -0.026565, -0.147507, 0.098798, 0.073744, 0.142731, 0.043159, 0.080804, 0.197313, 0.094397, 0.132009, 0.136382, 0.165201, -0.688325, -0.039814, -0.149681, 0.024983, -0.055635, 0.115859, -0.262097, 0.047613, 0.193744], [0.316393, -0.487227, 0.187679, -0.164554, -0.058558, -0.118948, -0.017802, 0.132177, -0.29751, 0.158485, 0.050479, -0.072505, 0.084718, 0.235457, 0.033028, -0.023492, -0.160009, 0.02503, -0.036786, 0.040043, -0.52391, 0.262433, 0.150748, 0.114776, 0.177989, 0.057059, 0.233201, -0.296428, -0.040982, 0.299983, -0.024771, -0.028187], [-0.419823, 0.066257, -0.173389, -0.108588, 0.055375, 0.172308, 0.127994, -0.117232, -0.003371, -0.488948, -0.134336, 0.030786, -0.077467, -0.109091, -0.024905, 0.007857, -0.018983, 0.036463, -0.042261, 0.136704, -0.111799, -0.527526, 0.067991, -0.144395, 0.083951, -0.151944, 0.005915, -0.242875, 0.035575, -0.349388, -0.075727, -0.107558], [-0.08029, 0.132462, 0.027749, 0.012422, -0.048843, 0.083896, 0.17462, 0.005249, 0.050833, -0.199553, 0.088061, 0.088394, -0.145263, -0.030455, -0.067867, -0.058484, 0.100833, -0.057844, -0.006665, 0.035122, 0.091194, 0.080313, -0.006268, -0.669436, -0.012488, -0.12583, -0.148519, -0.142605, 0.06926, 0.060686, 0.138702, 0.019219], [0.022586, -0.108496, 0.10919, -0.096812, -0.18011, -0.189072, -0.255942, 0.017217, -0.624383, 0.080264, 0.097296, 0.1638, 0.007745, -0.000708, -0.009495, 0.036497, -0.179254, -0.141922, -0.058841, -0.413664, -0.07653, 0.258225, -0.459529, 0.255594, -0.644088, -0.017168, 0.11293, -0.027525, 0.016389, 0.116305, -0.000566, -0.176506]], [-0.379777, 0.133676, -0.35377, -0.219438, 0.069765, 0.133636, 0.095973, -0.097587, 0.193028, -0.255775, -0.13285, 0.073031, 0.095724, -0.360771, -0.075732, 0.022375, 0.07245, -0.36474, 0.115514, 0.033088, -0.230079, -0.442206, -0.152935, -0.244192, -0.286644, 0.061339, 0.083186, -0.099624, 0.179141, -0.468972, 0.056268, -0.067069]),
    ([[0.211321], [-0.082918], [0.17465], [0.134371], [-0.141578], [-0.094338], [-0.071013], [0.108479], [-0.138153], [0.149075], [-0.031809], [-0.037295], [0.074098], [0.235346], [0.090879], [0.029428], [-0.040735], [-0.053789], [0.087886], [-0.077456], [0.113791], [0.487394], [-0.192405], [0.252758], [-0.247159], [0.129823], [0.146624], [-0.205429], [-0.096013], [-0.231048], [-0.083804], [0.082875]], [0.071492]),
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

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
SEQ_WI = [[-0.937752, 0.148468, 0.428418, -0.51051, 0.995292, 0.112561, -0.734862, 0.061823, -0.583775, -0.33334, -1.366085, -0.187654, -0.468025, 0.033591, -0.403873, 0.27121, -0.065636, -0.372354, -0.190932, 0.166691, -0.045946, -0.131206, -0.006771, 0.382328, -0.289132, -0.075505, -0.417807, 0.123148, -0.288609, -0.119004, 0.113228, -0.328658, 0.052341, 0.035933, -0.039619, -0.045072, -0.049899, -0.288874, -0.135232, -0.161431, 0.103552, 0.348565, 0.423675, -0.070221, 0.087179, -0.169004, -0.308544, 0.031861], [-0.108401, 0.25153, 0.3331, -0.185345, -0.001569, 0.351738, -0.099155, 0.879635, -0.485933, -0.014906, -0.203453, 0.408517, 0.098612, 0.018354, 0.322416, 0.07175, -0.406029, 0.496014, 0.251968, -0.034979, -0.010758, -0.239255, 0.128656, -0.026853, -0.519089, -0.103249, 0.017185, 0.056662, -0.275734, 0.059713, 0.336855, -0.692331, 0.205689, -0.294051, 0.111231, -0.047111, 0.11035, 0.078256, -0.109729, -0.019601, -0.147584, 0.058136, -0.028478, -0.146117, 0.159267, 0.139131, 0.538458, 0.307074], [-0.135599, -0.037709, 0.468524, -0.070191, -0.26806, -0.181148, -0.01818, 0.44414, 0.167429, -0.232359, -0.274676, 0.297885, 0.951578, -0.081233, 0.707268, -0.330247, -0.179625, 0.158882, -0.143911, -0.470025, 0.836078, -0.058006, 0.178074, -0.632708, 0.153101, -0.596173, -0.177483, 0.414301, -0.023323, -0.129329, -0.38267, 0.350186, -0.212882, 0.533954, -0.488686, 0.002473, -0.371616, 0.480206, -0.045162, 0.019608, 0.083616, 0.211856, 0.38006, 0.240104, 0.114592, -0.020272, 0.004592, -0.009266], [-0.13952, 0.228138, 0.622387, 0.189649, -0.080155, 0.156013, -0.272234, 0.979418, 0.130204, 0.108985, -0.49274, -0.123067, 0.179352, -0.024605, 0.843166, -0.019879, -0.069311, -0.088158, 0.217075, -0.041947, 0.422955, 0.281392, -0.088576, -0.02773, 0.466071, -0.546198, -0.434137, 0.653769, -0.428676, 0.093375, -0.065996, -0.192236, -0.16336, 0.306657, 0.079481, -0.03604, 0.036995, -0.069047, -0.221408, 0.464408, -0.072939, -0.322628, 0.083445, 0.265348, 0.003339, 0.054901, 0.252719, 0.072292], [-1.259692, 0.626889, 0.140749, -0.450963, -0.734712, 0.32501, 0.606173, 0.493319, -0.518797, 0.707939, -0.589996, 0.212733, -0.096731, -0.695476, -0.373127, -0.307571, -0.585255, 0.236999, 0.077074, -0.031808, -0.066987, -0.388837, -0.174071, 0.266448, -0.190092, -0.23483, 0.24996, 0.045464, -0.15472, -0.262785, 0.307594, -0.92236, 1.290716, -0.258902, -0.348194, 0.426959, 0.164385, 0.125233, -0.561817, -0.3414, -0.594412, 0.563169, 0.454429, -0.257836, 0.171303, -0.971689, -0.1453, 0.655389], [-0.223361, -1.435182, 0.169344, -0.604592, -0.346785, -0.049053, 0.732661, -3.268256, -0.347835, -0.156843, 0.212477, -0.180331, 0.11931, -0.16006, 0.573426, 1.03984, 0.093375, -0.939033, 0.049011, 0.311839, 0.426927, 0.24426, -0.581355, -0.206433, 0.098563, -1.102486, 0.471335, -0.203208, 0.304842, -0.259324, -0.643514, 0.400526, 0.117976, 1.678807, 0.110674, -0.121797, -0.008793, -0.407846, -1.037398, 2.008856, 0.259473, -0.016587, 0.124213, -0.385443, 0.534654, -0.083212, 0.046868, -0.365671], [0.006325, -0.288348, 0.374464, -0.818603, -0.014391, 0.67588, -0.541708, 0.016698, -0.044263, 0.527853, 0.667119, 0.13902, 0.287349, 0.041829, 0.260177, 0.043063, -0.461151, 0.41385, -0.324093, -0.527362, -0.111414, -0.198386, 0.461254, 0.396695, 0.352069, 0.07005, -0.083698, -0.171383, -0.230094, 0.223857, 0.167407, 0.690882, 0.400078, -0.013919, -0.715288, 0.49577, -0.24886, 0.168454, 0.404379, -0.236159, -0.462104, -0.076773, 0.462387, -0.211272, -0.339983, 0.212843, 0.236156, -0.250445], [-0.081303, -0.739171, 0.040355, -0.573021, -0.030685, 0.429752, -0.282478, -0.241922, -0.280832, 0.635289, 0.014797, 0.432758, 0.327439, -0.377122, 0.267473, -0.017491, -0.201721, -0.066726, -0.048605, -0.414308, 0.065335, 0.078307, 0.19204, 0.175126, 0.402153, 0.094591, -0.311722, 0.030672, -0.096991, -0.049473, 0.037267, 0.15572, -0.016595, 0.152898, -0.545091, -0.240218, -0.135774, -0.219985, 0.171392, 0.009796, -0.131403, 0.279833, 0.178851, -0.221026, 0.018417, -0.054615, -0.044147, 0.070314], [0.311739, -0.544096, -0.129627, -0.611461, -0.158032, 0.677108, 0.050016, -0.101937, -0.363268, 0.357856, 0.813897, 0.239689, 0.521827, -0.033116, 0.204994, -0.110254, -0.223798, 0.306937, -0.346342, -0.166201, 0.188339, -0.18629, 0.418901, -0.117021, 0.000342, 0.11901, -0.349286, -0.240083, 0.137325, 0.143299, 0.122029, 0.359349, 0.063064, -0.140569, -0.313059, 0.013676, 0.06156, 0.133876, -0.119264, -0.053906, 0.2823, 0.2809, -0.089282, 0.056223, -0.001259, 0.329985, 0.104145, -0.166102], [-0.477864, 0.059392, -0.060377, -0.455396, -0.234338, 0.40477, -0.29209, 0.105549, -0.674968, 0.364053, -0.559606, 0.141172, -0.347367, 0.587136, -0.076769, 0.648509, 0.200376, 0.101941, -0.303139, 0.06087, -0.316181, -0.095827, -0.825259, -0.261381, 0.054413, 0.43548, -0.127552, 0.571966, 0.524634, 0.266894, 0.447358, -0.157049, -0.106758, -0.047108, 0.272988, 0.438263, -0.235241, -0.293824, 0.046251, 0.17618, -0.43399, -0.286095, -0.314723, -0.06554, 0.19399, 0.331244, -0.201094, -0.200224], [-0.084946, 0.096363, -0.114202, 0.170681, 0.319751, -0.098225, -0.280719, -0.445423, -0.343614, -0.328128, -0.276659, -0.311698, -0.128789, -0.941495, 0.687809, 0.020572, 0.087698, -0.10925, 0.157123, -0.081486, 0.017234, -0.066863, -0.034401, -0.216244, 0.096034, 0.151121, -0.148796, -0.561957, -0.220925, 0.072895, -0.292292, -0.232946, -0.029187, 0.055381, 0.005908, 0.094116, 0.209571, 0.07479, -0.034499, 0.129786, 0.03823, -0.16058, 0.095816, 0.062504, -0.105344, 0.024576, -0.038823, -0.06678], [-0.208294, -0.230332, -0.148909, 0.341019, 0.076301, -0.306616, -0.414793, -0.115857, -0.614438, -0.083855, -0.130097, -0.452549, -0.103461, -0.283242, -0.297345, 0.024272, 0.388663, -0.218981, -0.372277, 0.132237, 0.059549, 0.189474, -0.16578, 0.280325, -0.050379, -0.128909, -0.009168, -0.318382, -0.198073, -0.065472, -0.104677, -0.27685, 0.08953, -0.011652, -0.03398, 0.156351, 0.043519, -0.136559, 0.441444, -0.059891, 0.13145, 0.010978, 0.175165, -0.328092, -0.022146, 0.221991, 0.088781, 0.126081], [-0.032005, 0.190056, 0.141912, 0.097585, 0.179661, -0.051453, -0.079044, 0.235811, 0.306993, -0.825511, -0.155768, -0.077263, 0.280786, -0.40908, 0.831182, -0.004145, 0.024272, 0.242894, 0.777281, -0.029712, -0.030493, 0.034838, 0.278244, -0.321734, 0.04866, 0.305016, -0.05167, -0.328434, -0.0229, -0.118136, -0.129624, -0.191956, -0.006874, 0.054111, -0.06361, -0.120088, 0.022561, -0.253994, -0.0821, 0.166618, 0.063893, 0.022661, -0.028775, 0.007247, 0.240638, -0.005372, -0.173659, 0.064401]]
SEQ_BI = [0.222744, 0.125332, 0.190475, 0.294829, 0.523146, 0.460902, 0.076673, 0.129129, -0.337237, 0.142277, -0.331084, 0.255808, 0.307994, 0.292712, 0.327974, 0.009389, 0.511778, 0.655409, 0.406729, 0.478751, 0.728798, 0.755238, 0.979923, 0.757886, 0.746817, 0.916119, 0.286937, 0.319254, 0.364202, 0.802708, 0.306924, 0.893582, 0.069907, 0.156602, 0.235779, -0.011277, 0.045472, -0.352351, 0.092787, -0.412784, -0.149752, -0.074692, -0.390505, 0.017498, -0.552603, 0.325505, 0.468798, 0.158221]
SEQ_WH = [[-0.41561, -0.373531, -0.266509, -0.222171, 0.739312, -0.041364, 0.203475, 0.130508, -0.488232, -0.595519, -0.335597, -0.201331, 0.10832, -0.586421, -0.1271, 0.191481, 0.442144, -0.379145, 0.637257, 0.201214, 0.723141, 0.734635, 0.434089, -0.631895, -0.54881, -0.342194, 0.472407, 0.608186, -0.464663, -0.300725, 0.017755, -0.219737, 0.389117, -0.202809, 0.34902, 0.044762, 0.015588, 0.157515, 0.007884, -0.306431, -0.390615, 0.299186, 0.534515, -0.189812, -0.415325, -0.275527, -0.298459, 0.587362], [-0.541561, 0.217884, 0.32148, -0.288786, 0.416549, -0.233218, -0.330914, 0.161011, -0.179562, -0.135739, -0.502337, 0.14615, 0.245993, -0.675963, 0.9021, -0.345388, 0.220997, -0.189494, -0.608061, -0.069243, -0.678542, 0.095997, -0.013598, 0.238108, 0.051398, -0.454034, -0.231782, 0.673325, -0.182675, -0.354133, -0.291975, -0.04349, -0.269081, 0.564352, 0.223155, -0.379998, 0.640135, 0.079663, 0.316206, 0.386637, 0.213217, 0.542996, 0.087669, -0.932869, 0.023963, -0.610391, 0.112602, 0.267191], [-1.01045, -0.819877, -0.141297, 0.561897, 0.260661, -0.14132, 0.518962, -1.24605, -0.404262, 0.619901, 0.215725, -0.324729, -0.940081, 0.179753, -0.836773, -0.43374, 0.096775, 0.317008, -0.313778, 0.707658, 0.539286, -0.718308, 0.220503, 0.761299, 0.618058, 0.383064, 0.036124, 0.343973, 0.076091, 0.270438, -0.223597, -0.105988, 0.372383, -0.57439, 0.218485, 0.497391, 0.161763, -0.043624, -0.910807, 0.029122, -0.156651, -0.086, -0.2598, 0.183484, -0.157162, -0.002576, 0.578777, 0.099845], [0.407522, -0.24028, 0.19395, 0.297139, -0.244761, 0.405149, 0.16299, -0.080928, -0.471727, 0.042579, -0.106101, 0.023929, -0.469089, 0.361329, -0.198297, 0.068308, -0.15167, 0.353191, 0.277122, 0.359431, 0.402118, -0.604239, 0.008491, 0.131502, 0.137491, 0.750582, 0.214626, 0.11651, 0.025819, 0.452259, 0.651927, 0.365374, -0.059814, -0.319163, -0.071246, -0.010991, 0.198201, -0.186011, -0.110419, -0.388567, -0.083586, -0.072253, 0.277232, 0.148345, 0.011546, -0.006265, 0.625344, -0.298914], [0.029597, -0.127519, 0.192489, -0.107422, 0.554502, -0.222708, -0.140984, -0.216852, 0.104388, -0.013935, -0.268426, -0.363217, 0.175065, -0.767517, -0.492297, 0.380094, -0.166713, -0.325688, -0.477903, 0.002969, -0.295234, 0.015575, 0.107995, -0.115009, 0.082074, -0.317279, -0.264398, -0.179051, -0.088291, -0.158046, 0.346782, 0.387893, -0.397009, 0.835947, 0.099756, -0.643171, 0.206777, -0.615837, -0.171512, 0.055385, -0.260172, 0.289278, -0.112193, -0.388332, -0.101905, -0.286883, 0.735933, 0.596979], [0.196986, -0.475994, 0.093443, -0.211661, 0.152701, -0.52822, 0.084363, -0.162797, 0.193834, -0.300945, 0.097092, 0.061587, 0.441202, -0.07859, 0.264266, -0.354791, 0.155505, -0.769265, -0.926252, -1.055124, -0.48566, -0.205156, -0.629787, -0.763298, -0.970652, -0.223323, -0.025433, -0.326138, -0.496288, -0.329784, -0.145258, -0.348701, 0.266464, 0.166941, 0.173705, -0.239401, -0.118857, 0.404181, 0.630737, 0.51368, -0.122896, -0.241292, 0.148261, -0.031837, -0.032354, -0.579505, -0.354444, 0.318238], [0.159417, -0.397517, -0.190068, -0.18778, 0.104969, -0.189244, -0.298167, -0.271839, -0.229805, 0.673088, 0.05018, 0.89258, 0.353906, 0.172873, 0.104273, -0.30729, -0.144243, -0.256046, -1.388185, -0.99039, 0.012486, 0.249593, -0.064648, -0.920295, 0.182283, -0.319487, -0.343547, -0.459651, -0.731569, 0.20531, 0.688895, -0.296658, -0.127743, -0.230606, -0.175763, -0.55582, 0.439765, 0.506495, 0.347275, 0.154557, -0.278991, 0.123997, -0.396962, 0.525252, 0.173916, 0.199388, -0.235713, 0.329341], [0.505605, -0.024936, 0.741645, -0.449837, 0.1498, -0.238844, -0.621117, -0.436277, 0.205414, -0.286128, 0.038013, 0.290944, 0.393121, -0.039602, 0.222129, -0.002369, -1.261512, -0.63377, -0.688765, -0.498688, -0.736939, -1.175812, -0.229832, 0.713612, 0.073414, -0.492368, -0.144542, -0.03522, -0.226012, -0.926159, -0.544446, -0.100233, -0.296427, 0.663112, -0.098538, -0.057619, 0.37382, 0.000184, 0.107975, 0.831058, 0.071383, -0.317566, -0.04959, -0.322265, 0.200361, -0.491642, -0.308404, 0.11288], [0.251885, -0.082977, 0.21593, 0.557777, 0.494853, -0.051701, -0.141216, 0.355925, 0.558884, -0.58086, 0.470641, -0.064767, 0.245976, -0.353241, -0.254349, -0.298511, -0.56004, 0.41581, -0.335974, 0.057547, 0.635814, 0.073648, -0.184418, -0.132279, 0.253721, 0.254462, 0.103377, -0.705208, 0.264056, -0.425595, -0.713735, 0.837743, -0.726054, 0.406883, -0.094165, -0.028838, 0.28801, -0.171089, 0.033691, 0.093273, 0.855148, 0.238232, -0.294099, -0.181334, 0.076099, 0.335113, 0.084828, -0.272118], [-0.09545, -0.060559, 0.066412, 0.011113, 0.316503, -0.209028, -0.601046, -0.147061, 0.336281, -0.114971, -0.002587, -0.507621, -0.308933, -0.352972, 0.327785, 0.054817, 0.334498, -0.100503, 0.097117, 0.462781, -1.207987, -0.547928, -0.40259, -0.364811, 0.466482, -0.316921, 0.063963, -0.26052, 0.412686, 0.446321, 0.164986, 0.011541, 0.08184, 0.265162, 0.058388, -0.493084, 0.256252, -0.194441, -0.002116, 0.441136, 0.492316, 0.190862, 0.222864, 0.0922, -0.597505, 0.038917, 0.712919, 0.262737], [-0.127376, 0.270844, -0.355398, -0.292209, 0.063804, 0.009831, -0.360495, 0.192708, -0.108288, -0.273749, 0.003393, -0.165404, 0.03422, -0.462734, 0.116273, 0.033152, -0.251981, -0.603989, 0.222809, -0.714971, 0.010786, -0.654489, -0.809581, -0.915756, -0.529718, -0.325545, 0.125271, -0.060505, -0.640343, -0.285614, -0.128218, -0.094469, 0.189113, 0.129064, 0.126937, 0.000662, 0.027364, 0.816391, 0.120778, 0.314554, -0.043791, -0.353163, 0.87902, -0.421961, 0.210561, -0.485512, -0.50939, -0.020401], [-0.326221, -0.054455, -0.162155, 0.077179, -1.092954, -0.102283, -0.100477, -0.247019, 0.771599, -0.149741, 0.181579, -0.307571, 0.31403, -0.007881, 0.208217, -0.179962, 0.165642, 0.001742, -1.118371, 0.12265, -0.265231, -0.022012, 0.2055, -0.084391, 0.637995, -0.127468, -0.559458, -1.062714, 0.597578, -0.742422, -0.290227, -0.298562, -0.016499, -0.043298, 0.223132, 0.363866, 0.284105, 0.07433, 0.206354, -0.026046, -0.142099, 0.191058, -0.607185, 0.648306, 0.097044, -0.147768, 0.802941, -0.154008], [-0.325467, 0.021365, 0.5651, -0.063425, -0.454159, -0.636578, 0.039747, -0.433726, 0.221188, 0.23635, -0.656985, 0.242356, -0.020342, 0.487711, -0.151996, -0.020718, -0.540144, -0.592198, -0.099029, -0.224459, -0.919989, -1.110012, -0.604386, -0.001734, -0.770975, -0.708154, -1.029739, -0.716515, -0.141582, -0.892367, 0.023376, -0.548873, -0.109874, 0.045692, 0.022678, 0.159815, -0.260046, -0.321567, -0.249647, 0.327911, -0.234519, 0.050299, 0.15355, -0.291586, 1.120207, 0.102017, -0.686192, -0.131523], [-0.006968, -0.166082, -0.090837, 0.640611, 0.048681, 0.686933, 0.068905, 0.106459, -0.542355, 0.300518, 0.13913, -0.387828, -0.210111, 0.802266, -0.267356, -0.113193, 0.434537, 0.735099, 0.760707, 0.828995, -0.033278, 0.484049, 0.297902, 0.737752, -0.046112, 0.586064, -0.210839, -0.299763, -0.494984, -0.098485, 1.084034, 0.88652, -0.072148, -0.538074, -0.420061, 0.265962, -0.359027, -0.578934, -0.124187, -0.636255, -0.237508, 0.031342, -0.252849, 0.058701, 0.199508, 0.865534, -0.116677, -0.406124], [-0.279653, -0.125965, -0.536385, 0.377301, 0.192363, 0.349235, 0.008686, 0.193339, -0.654575, 0.047952, -0.384597, -0.59245, -0.326204, -0.154578, -0.005793, -0.18975, 0.739611, 0.075948, -1.052461, 0.69202, 0.243727, 0.190916, 0.26299, 0.006385, -0.205286, 0.566307, 0.210719, 0.383313, 0.093477, 0.255667, 0.492272, 0.465437, 0.291346, -0.536024, 0.44813, -0.100814, 0.04143, -0.272182, 0.225537, -0.530262, -0.298109, 0.313437, -0.002283, 0.277492, -0.383362, -0.070323, 0.580904, 0.024678], [-0.802736, -0.095053, -0.00044, -0.235108, 0.868358, -0.023195, 0.397613, 0.168393, -0.070109, -0.005212, -0.900971, -0.205718, 0.193438, -1.040368, -0.060432, 0.180287, 1.011165, 0.256384, -0.570231, 0.383929, 0.576218, -0.118453, 0.557347, -0.681964, -0.475212, 0.22659, 0.384191, 0.760601, -0.066247, -0.284115, -0.705663, -0.529792, 0.254674, 0.3967, 0.640009, 0.374413, 0.884311, -0.256454, -0.44434, -0.308708, -0.100187, 0.233306, 0.08953, -0.145268, -0.355137, -0.861392, 0.127104, 0.353878]]
SEQ_BH = [-0.029957, 0.369, 0.059609, 0.094808, 0.30933, 0.74003, 0.096211, 0.235928, -0.114182, 0.160861, 0.018894, 0.256941, 0.380384, 0.170906, 0.478279, -0.006892, 0.678603, 0.57561, 0.641151, 0.722419, 0.816943, 0.641741, 0.534291, 0.512183, 0.592436, 0.92261, 0.128831, 0.482284, 0.383681, 0.428705, 0.245948, 0.774077, -0.184983, 0.006619, -0.189029, 0.070009, 0.174333, -0.538858, 0.115295, -0.439575, 0.298299, 0.00952, -0.13643, -0.150898, -0.141481, 0.234665, 0.405104, -0.076784]
SEQ_HEAD = [
    ([[0.068735, -0.182053, -0.352106, -0.236018, -0.205883, 0.160895, -0.105332, 0.066024, 0.158452, 0.269932, 0.037936, -0.234121, -0.169701, 0.095949, -0.194634, 0.168886, -0.13341, 0.174941, 0.13787, 0.076618, 0.118739, 0.042119, -0.243063, 0.250588, -0.178999, -0.061225, 0.022165, 0.598699, 0.000428, 0.028506, -0.245674, 0.036112, 0.052779, 0.160808, -0.115744, -0.057434, -0.220782, 0.007059, 0.141704, 0.289914, -0.154869, 0.181266, -0.013107, 0.036208, 0.111557, -0.04166, -0.009601, 0.170872, 0.110639, 0.12683, 0.23052, -0.200726, 0.108843, 0.046401, 0.050114, -0.198371, 0.0605, 0.07804, 0.022245, 0.136636, 0.013535, 0.104156, 0.169979, 0.028022], [-0.220237, 0.0787, 0.005393, 0.087145, -0.260044, -0.066941, -0.327313, 0.118268, -0.0234, 0.01744, 0.215727, 0.101251, -0.101542, 0.230401, -0.1216, 0.188027, 0.215914, 0.056352, -0.008139, 0.250978, -0.085336, 0.065058, -0.080785, 0.222869, -0.089392, 0.077281, 0.122495, 0.067462, 0.243188, 0.101247, -0.235029, 0.025067, -0.121429, -0.120223, 0.093266, -0.154537, -0.08902, -0.125026, 0.0714, 0.388179, -0.062004, -0.139992, 0.082651, 0.01902, -0.16084, -0.093192, 0.055829, 0.055704, 0.010908, 0.00479, -0.009693, 0.074534, -0.043978, -0.045703, 0.239637, -0.08856, -0.03547, -0.033204, -0.136014, 0.018061, -0.19577, -0.171254, -0.137874, 0.096302], [0.077344, -0.039689, 0.078942, 0.04519, -0.075594, -0.069122, -0.254233, 0.026444, 0.163726, 0.161413, 0.231124, 0.045081, -0.017784, 0.242307, -0.06063, -0.014722, 0.302152, -0.012169, 0.108921, 0.049528, -0.196187, 0.231691, 0.217333, 0.004796, -0.196461, 0.131593, -0.144986, 0.082358, 0.177893, 0.07928, -0.098077, -0.211412, 0.014571, -0.001887, 0.172068, 0.0445, 0.008826, 0.092499, -0.012805, 0.271343, -0.101165, -0.069249, 0.15119, 0.065397, -0.070693, -0.033808, 0.125985, 0.079146, -0.038044, 0.033741, 0.105057, 0.11035, 0.153126, -0.150752, 0.059071, 0.010777, -0.187648, -0.251608, -0.12592, 0.12651, -0.095416, -0.277513, 0.016013, -0.108605], [0.270491, 0.247854, 0.454471, 0.130294, 0.138461, -0.147736, 0.036707, 0.057515, -0.130194, 0.117545, 0.07574, 0.208452, 0.134244, 0.185489, 0.003434, 0.110115, 0.051504, -0.027373, -0.213887, 0.150851, 0.167157, -0.004672, 0.061353, -0.098183, -0.015077, 0.029364, 0.043846, -0.108872, -0.148536, -0.116296, 0.237618, -0.077317, -0.095454, -0.245157, 0.037787, 0.245784, 0.14902, 0.072119, -0.03278, -0.195932, -0.204385, -0.21836, 0.133409, 0.078424, 0.0126, -0.184784, 0.135762, -0.174148, -0.088233, -0.103717, -0.1757, -0.219957, 0.050964, -0.059605, -0.201853, 0.115454, -0.065423, -0.258696, 0.237544, 0.258954, 0.101898, -0.285337, -0.212039, -0.254467], [-0.214231, 0.000718, 0.336233, 0.292951, 0.115557, 0.067476, 0.144778, -0.301496, -0.069763, -0.152026, 0.072522, 0.209217, -0.131663, 0.124231, -0.063146, -0.053329, 0.355091, -0.185845, -0.539517, -0.200334, 0.21138, 0.064617, -0.137611, 0.257872, 0.143767, 0.298163, -0.143955, -0.328893, -0.342898, -0.069895, 0.322236, -0.33481, 0.187954, -0.009893, -0.23584, 0.078292, -0.034968, 0.009158, -0.322083, -0.337947, -0.22976, 0.106378, 0.339432, 0.237652, 0.241909, 0.212118, 0.189624, -0.233874, 0.202427, 0.135131, 0.0655, -0.24403, -0.208582, -0.324523, -0.273019, -0.113083, -0.199709, -0.301523, 0.265594, -0.05797, -0.223144, -0.134333, -0.2943, 0.166821], [-0.01469, 0.023384, 0.131618, 0.086341, 0.275464, -0.222205, 0.100953, -0.025983, -0.195419, 0.058551, -0.180329, 0.077319, 0.193731, 0.006279, 0.076717, 0.136036, 0.05687, -0.043149, -0.050158, 0.004687, 0.036387, -0.306747, 0.099508, -0.17369, 0.116052, 0.073327, -0.209088, -0.252765, -0.169182, -0.041843, 0.123933, 0.105956, -0.156981, -0.105779, 0.413622, 0.039864, 0.192191, -0.13703, -0.024305, -0.205095, 0.188361, -0.05201, -0.065081, -0.051837, -0.234902, -0.005559, 0.011567, 0.098958, -0.062964, -0.115425, -0.232201, 0.242113, 0.232219, 0.118821, 0.226199, -0.06806, 0.156535, -0.081969, -0.106783, -0.16334, -0.089059, -0.119776, 0.091293, -0.085914], [-0.017658, 0.038278, 0.062155, 0.018055, -0.361231, 0.223899, -0.025596, 0.326143, -0.089878, 0.345705, -0.078191, 0.137228, -0.19655, 0.139743, -0.206516, 0.068124, 0.30683, 0.080691, -0.278847, -0.40647, -0.107748, 0.130421, -0.268359, 0.110372, -0.2462, 0.0921, -0.133083, 0.163223, -0.296991, -0.284437, 0.394165, 0.020684, 0.029446, -0.118773, -0.045799, -0.087942, -0.323281, -0.166768, -0.25376, 0.021204, -0.015179, -0.182792, -0.169297, 0.225375, 0.003317, 0.068198, 0.219908, 0.055056, -0.180018, -0.010623, -0.020109, 0.226235, 0.020702, -0.006405, 0.216638, 0.099792, 0.00705, 0.021066, 0.176579, 0.007496, 0.035165, 0.673301, -0.474664, 0.025669], [0.086345, -0.127731, -0.112515, -0.134212, -0.009991, -0.001243, 0.098202, 0.174426, -0.159236, -0.234677, -0.056919, -0.111587, 0.060059, 0.212516, -0.058834, 0.040989, 0.010346, -0.053947, 0.14025, 0.027823, -0.275488, -0.01133, 0.093843, 0.048741, -0.055498, 0.020919, 0.061652, -0.032031, 0.045207, 0.057705, 0.004647, -0.026459, 0.040686, 0.084619, 0.241609, -0.033167, 0.087145, -0.13494, -0.023331, -0.165538, -0.012234, -0.004197, -0.052793, 0.105105, 0.198028, 0.035391, 0.03165, 0.099992, 0.051925, 0.196069, -0.351101, 0.528622, -0.081323, 0.172004, 0.125459, -0.076057, -0.002372, -0.099201, -0.31257, -0.022946, 0.145854, -0.146176, -0.102814, -0.008374], [-0.287089, 0.026708, -0.013801, 0.458969, -0.030109, 0.341401, -0.132195, -0.016253, 0.229907, 0.080119, 0.262315, 0.202945, -0.2957, 0.235922, -0.220468, 0.276093, -0.070486, 0.371368, 0.019509, -0.084051, -0.244552, 0.167491, 0.282565, 0.248121, 0.253042, 0.094206, 0.032915, 0.187506, -0.269943, 0.113726, 0.249742, -0.044389, -0.464627, -0.02122, 0.438809, -0.119358, 0.249373, 0.053521, 0.133204, -0.181243, -0.319961, 0.029194, 9.4e-05, -0.136251, 0.254951, -0.261941, -0.274688, -0.00043, -0.544886, 0.341065, -0.129448, 0.24012, -0.037416, -0.013159, 0.00578, -0.144322, -0.388995, -0.27219, -0.08761, 0.216531, -0.296032, -0.07406, -0.065397, 0.399381], [-0.029786, 0.169308, -0.072604, 0.076442, -0.239169, -0.205091, -0.186681, 0.032095, -0.510184, -0.384289, -0.003767, 0.105414, 0.182629, -0.122138, -0.05162, 0.150601, -0.09086, -0.094863, -0.531412, 0.24577, 0.06937, -0.588283, 0.021823, -0.049368, -0.081763, 0.216072, -0.136911, -0.474317, -0.429247, 0.057949, -0.562285, 0.040373, 0.117975, 0.141426, -0.039635, -0.24071, -0.470126, -0.168542, -0.116254, -0.334447, -0.287546, -0.129283, 0.074256, -0.12696, -0.01908, 0.113693, -0.158797, 0.152271, 0.411335, 0.107019, 0.211982, -0.002425, -0.07706, 0.007226, -0.036302, -0.198527, -0.210555, -0.19107, -0.106233, 0.02436, -0.010568, 0.179142, -0.188793, 0.100444], [-0.122106, 0.138314, 0.117396, -0.142738, -0.172288, -0.004893, -0.068238, 0.23768, 0.045433, -0.054988, 0.090543, 0.095983, -0.134119, 0.089223, 0.043456, -0.04827, -0.04548, -0.049516, 0.081014, 0.16943, 0.337865, 0.261845, -0.015097, -0.041969, 0.030399, -0.092026, -0.067382, 0.029397, -0.083316, -0.002556, -0.021361, -0.037241, 0.073155, -0.032434, -0.135133, -0.11834, 0.061769, 0.086472, 0.180278, 0.078383, 0.068499, 0.100147, 0.074758, 0.41497, -0.088915, -0.210124, -0.312226, -0.116787, 0.073554, -0.352753, 0.001122, -0.292273, 0.077856, -0.048558, 0.058287, 0.255475, 0.137783, 0.144886, 0.002453, -0.16497, 0.209437, -0.122629, 0.034, 0.110484], [-0.319298, -0.084889, 0.161204, 0.280765, 0.255293, 0.080273, -0.696655, -0.183669, 0.291781, -0.108588, 0.15967, 0.043664, 0.299304, 0.403299, 0.091115, 0.468847, 0.085087, 0.174265, 0.248826, 0.378907, -0.13613, -0.160451, -0.04275, 0.021367, 0.02344, -0.01827, 0.302237, -0.067467, 0.064778, 0.052095, -0.446978, -0.321441, -0.294928, -0.246071, 0.214443, 0.113972, -0.166442, 0.270315, 0.230811, 0.62488, -0.500765, 0.039074, 0.378557, -0.095123, -0.468668, 0.210999, 0.030189, 0.025676, -0.300967, 0.210731, 0.136426, 0.046877, -0.209097, -0.261887, -0.059666, -0.258546, -0.228013, -0.266783, -0.161702, -0.20973, 0.107581, -0.352565, 0.014318, 0.36385], [0.138212, 0.141715, 0.050973, -0.097172, -0.053614, -0.033185, 0.049344, -0.077779, 0.328312, 0.144759, 0.120219, -0.121215, -0.145085, -0.12504, 0.056274, 0.057015, -0.037988, 0.155542, 0.095842, 0.021211, -0.085709, -0.208052, 0.009813, -0.052204, 0.072181, 0.054329, 0.206957, 0.066309, -0.075526, -0.018455, 0.151754, -0.116126, -0.119908, -0.033735, 0.236829, -0.087333, 0.018376, 0.127533, -0.076851, -0.20269, -0.122346, 0.114599, -0.181586, 0.307196, -0.332419, -0.093459, 0.030445, -0.223121, 0.253503, -0.303916, 0.13238, 0.148627, 0.253207, -0.430646, -0.197145, 0.00661, 0.097, 0.025465, 0.136555, -0.060582, 0.227975, -0.195019, 0.065988, -0.010992], [-0.026225, -0.042076, 0.009592, 0.108966, -0.002615, -0.227689, -0.018415, -0.200068, -0.092686, 0.223085, -0.094334, -0.130465, -0.18892, -0.035447, 0.119442, 0.099273, 0.023517, 0.170874, -0.006594, -0.0281, 0.12278, -0.161386, -0.240126, 0.03822, 0.03809, 0.158462, 0.264279, 0.099541, 0.165608, 0.153527, 0.099929, -0.130915, 0.00092, 0.010465, -0.016436, -0.062927, -0.078304, 0.054319, -0.316348, 0.169601, -0.058037, 0.22898, -0.212117, -0.179254, 0.128703, 0.110376, 0.418473, 0.014367, 0.596972, -0.069713, 0.08367, 0.014736, 0.182677, -0.11757, -0.016874, -0.175027, 0.021014, -0.103378, 0.05383, -0.106583, -0.003898, 0.011053, 0.201257, -0.268849], [0.064517, 0.613924, 0.125584, -0.053672, 0.313716, 0.346049, -0.194417, -0.168245, 0.243478, -0.038994, 0.056298, -0.046891, 0.486286, 0.082622, 0.177476, -0.076987, -0.249934, 0.137571, 0.088664, 0.26834, -0.159087, -0.147648, 0.193631, -0.155167, 0.019354, -0.112467, -0.071585, -0.132708, 0.060907, 0.148645, -0.078886, 0.084017, -0.216996, -0.350552, 0.025117, -0.221217, -0.00073, 0.112473, 0.076463, 0.030154, -0.021289, 0.39136, 0.119559, -0.016748, 0.066605, -0.27749, -0.333048, 0.241216, 0.19133, -0.236509, 0.04308, -0.131029, 0.185496, 0.153111, 0.024804, -0.148364, 0.110168, 0.008128, 0.143945, -0.120516, -0.022583, -0.395387, 0.19667, -0.001896], [-0.091704, -0.336374, 0.216485, -0.161144, -0.16881, -0.048234, -0.143485, 0.034856, -0.078318, 0.132004, -0.070228, 0.199011, -0.276682, -0.219862, 0.250029, 0.042155, 0.241452, -0.091126, -0.155732, 0.046439, 0.289343, 0.095539, 0.086185, 0.058615, -0.264837, 0.121192, -0.183428, 0.130967, 0.147554, 0.013741, 0.268283, -0.07689, 0.617912, 0.384977, 0.094376, 0.014467, -0.152236, 0.35463, -0.043371, 0.11943, 0.069926, 0.091773, -0.140215, 0.043775, 0.069653, 0.264579, 0.034095, -0.167006, 0.107535, -0.248617, 0.089761, -0.338621, -0.00566, -0.046832, -0.354671, 0.315808, -0.206851, 0.361581, 0.139401, -0.168359, -0.013212, -0.154104, -0.02863, 0.016041], [0.09148, -0.322335, -0.234682, 0.243201, -0.260253, -0.250735, -0.013951, -0.368512, 0.173046, 0.112636, 0.064053, 0.181146, -0.263404, 0.274812, 0.37013, 0.210899, -0.188455, -0.053554, 0.022896, -0.319832, -0.008986, -0.213603, 0.089749, -0.024222, -0.230519, 0.275352, 0.313463, 0.028577, 0.107136, -0.331449, -0.159358, -0.024289, -0.011229, 0.280843, -0.041153, 0.207264, -0.123582, 0.397269, -0.054054, -0.192657, -0.360837, 0.130745, -0.05273, 0.323553, -0.142774, 0.036385, -0.023308, -0.233389, -0.271128, 0.237584, 0.348531, 0.147708, -0.397625, -0.076416, -0.147523, -0.228299, 0.089641, -0.126885, -0.183115, 0.428786, 0.048225, 0.184193, -0.187757, 0.061979], [0.062994, 0.140567, 0.227232, 0.068634, -0.110225, 0.009305, 0.441543, -0.086858, -0.060552, 0.065393, -0.012894, -0.197527, 0.044732, -0.11135, -0.323703, 0.04279, 0.028963, 0.074012, -0.1066, 0.242809, 0.135822, 0.300328, 0.028923, 0.198734, -0.075877, 0.064761, 0.008008, 0.291353, 0.433722, 0.292996, 0.131438, 0.161278, -0.099511, -0.064436, 0.007008, 0.07407, -0.079429, 0.110373, 0.054193, -0.416477, 0.033654, -0.187608, -0.31053, -0.168723, 0.29058, -0.082518, 0.107912, 0.090684, -0.059357, 0.082268, -0.033177, -0.021899, 0.009281, 0.061969, -0.233062, -0.233764, -0.090413, -0.020339, -0.030619, 0.279697, -0.055345, -0.131737, -0.083612, -0.112304], [-0.025521, -0.163528, -0.096926, 0.011666, 0.201088, 0.003417, -0.04152, 0.022327, -0.054953, 0.113993, -0.017616, -0.355417, -0.114608, 0.075339, 0.102337, -0.233736, 0.010264, -0.132261, -0.178497, 0.067853, -0.076039, -0.08231, -0.153171, 0.10362, -0.082198, 0.062278, -0.033339, -0.103826, -0.017521, -0.005948, 0.09823, 0.023679, 0.088844, 0.071019, -0.251449, -0.175616, 0.028094, 0.186907, -0.010734, 0.014932, 0.063241, 0.153619, -0.060311, -0.135364, 0.045551, 0.104408, 0.107303, -0.066891, 0.027529, 0.09673, 0.024974, 0.232903, 0.085901, -0.045171, -0.077148, 0.097342, -0.008315, -0.079938, -0.076651, -0.102598, 0.08054, -0.023883, 0.068601, 0.058068], [-0.589547, -0.27267, 0.131996, 0.116932, -0.323329, -0.043752, 0.243325, -0.132699, 0.111452, 0.101209, 0.268046, 0.469965, -0.429758, -0.025516, -0.018675, 0.002737, -0.244303, 0.272608, -0.092318, 0.163818, -0.504058, 0.083119, 0.377785, 0.157869, -0.211555, 0.149407, -0.269315, -0.074394, -0.206113, -0.142922, 0.311954, -0.097925, 0.270107, 0.261017, -0.207935, 0.113747, -0.188533, 0.288508, -0.04547, 0.021558, -0.164362, -0.231589, 0.066109, -0.083679, -0.44898, -0.268749, 0.095774, -0.312695, -0.109219, 0.402816, -0.106117, 0.421734, -0.059433, -0.171489, -0.33528, 0.39475, 0.319513, -0.110264, -0.177128, 0.038938, -0.042852, -0.238087, 0.060216, 0.150352], [0.047347, -0.019842, -0.040933, 0.116093, 0.50641, -0.217348, -0.115316, -0.220153, -0.102688, 0.216704, -0.161099, 0.054414, -0.064244, -0.165726, 0.122932, 0.33765, -0.309772, -0.304383, 0.340823, 0.211933, -0.080433, 0.044831, 0.152478, -0.159273, 0.103126, -0.181007, 0.053061, -0.229501, -0.015287, -0.070522, -0.308999, 0.076558, -0.225207, -0.096724, 0.276196, 0.109768, -0.195782, 0.085521, -0.033424, 0.339068, 0.006545, -0.197138, -0.017359, -0.019134, 0.093998, -0.246732, 0.141466, 0.305695, -0.044294, 0.022691, -0.286491, 0.146534, 0.053434, -0.175464, -0.046575, 0.054878, 0.215577, 0.342377, -0.094472, -0.16829, -0.251173, -0.035899, 0.126862, 0.164507], [-0.004777, -0.250844, 0.090787, -0.101721, -0.007495, 0.318257, 0.104946, 0.486689, -0.057229, 0.337502, 0.017456, -0.053667, -0.036667, 0.083125, 0.530864, 0.008408, 0.13812, 0.424675, 0.033066, 0.056952, -0.257281, -0.002016, -0.045385, -0.028426, 0.062973, -0.248377, -0.253964, -0.022021, -0.148496, -0.173869, 0.003289, 0.058444, 0.242952, -0.224361, 0.711261, -0.02342, 0.079822, 0.016529, -0.030986, 0.070186, -0.020442, 0.484491, -0.043068, 0.376576, 0.110874, -0.101172, 0.460759, 0.097853, 0.183648, -0.130002, 0.201593, -0.255924, -0.509158, 0.04616, 0.207919, 0.103462, 0.16044, 0.092181, -0.266917, 0.422417, 0.189882, -0.166929, -0.016425, -0.085683], [-0.17809, 0.202234, -0.394667, 0.114167, -0.006482, 0.415282, -0.245752, 0.043763, 0.126825, 0.014853, 0.059389, -0.004567, 0.109701, -0.038951, -0.427737, -0.191144, 0.148265, 0.566185, 0.555699, 0.504602, -0.082658, 0.069174, -0.171454, 0.225491, -0.062439, 0.405242, 0.323568, -0.17205, 0.014093, -0.360045, -0.344452, -0.349289, 0.124372, 0.273381, -0.09296, -0.004155, -0.09199, 0.246875, 0.170546, 0.154894, -0.32235, -0.185054, 0.152865, -0.163758, -0.294993, 0.209404, -0.159778, -0.26241, -0.14005, 0.241993, -0.055338, -0.409657, -0.508157, -0.427929, -0.277576, -0.06827, 0.103482, -0.014336, -0.28182, 0.459771, -0.497709, -0.558281, 0.252985, 0.335378], [-0.173016, -0.060904, 0.742072, -0.26699, -0.046524, -0.170555, -0.079436, 0.148275, -0.130786, 0.174255, 0.094353, -0.425354, 0.203099, 0.251903, 0.603975, 0.52033, 0.920258, -0.496987, -0.166442, -0.08113, -0.066243, -0.233251, 0.430927, -0.494159, 0.44115, -0.008267, 0.165243, 0.021449, 0.07037, 0.626095, 0.409669, 0.109627, -0.234082, -0.147813, 0.10208, -0.160635, 0.091786, -0.178107, 0.091808, -0.022303, 0.298942, -0.098765, 0.134269, -0.005572, 0.256209, 0.170844, 0.185608, 0.005478, 0.449061, -0.142492, -0.023603, 0.324111, 0.082531, -0.157206, -0.047689, 0.169816, 0.542974, 0.217315, 0.149302, -0.007937, 0.127753, 0.057727, -0.132255, -0.614127], [0.015773, -0.288855, -0.107844, 0.19903, 0.149595, 0.414719, -0.050901, 0.128729, -0.066761, -0.185876, 0.211616, 0.212732, -0.10565, -0.218941, 0.049784, 0.122568, 0.253009, 0.100765, 0.074856, -0.085413, 0.077781, 0.136527, -0.547221, -0.103673, -0.070111, 0.144646, 0.346094, -0.238006, 0.088348, -0.076439, 0.100677, 0.003604, -0.008561, 0.032166, -0.15445, -0.191162, -0.426293, -0.193848, 0.118639, -0.315718, 0.076615, -0.101723, 0.288211, -0.181709, 0.089602, -0.417111, -0.064962, 0.121874, 0.187644, -0.089557, 0.270328, 0.119758, 0.208353, -0.000552, -0.019857, -0.094554, 0.119591, 0.236935, 0.036474, 0.079649, -0.038419, -0.220586, 0.282689, -0.090155], [0.071936, -0.094882, -0.692322, -0.117214, 0.255703, 0.157291, 0.069977, -0.413585, -0.007165, -0.242263, -0.248521, -0.09882, -0.00955, -0.316935, -0.106767, -0.462475, -0.421634, 0.093406, -0.299615, -0.18122, -0.17548, 0.093514, -0.172383, 0.09273, 0.064659, -0.268246, -0.298711, -0.566746, -0.639172, -0.183647, -0.184382, -0.219515, -0.092125, -0.088277, -0.073551, 0.119987, 0.087057, -0.34846, -0.223929, -0.193748, -0.235542, -0.034887, -0.224452, 0.029834, -0.281531, -0.109792, 0.347836, 0.068697, -0.145142, 0.257327, -0.311134, -0.17748, 0.057068, -0.13959, 0.026112, -0.228728, 0.004936, -0.224855, -0.067905, -0.065039, -0.298574, -0.369538, 0.020885, -0.06998], [-0.240646, -0.355106, 0.223618, -0.14872, -0.182624, -0.412575, 0.02676, -0.081745, 0.175323, -0.727043, -0.420907, -0.582652, -0.091882, -0.084737, 0.161612, -0.064297, -0.173786, -0.421348, -0.357014, -0.533174, 0.037531, -0.038894, -0.012799, -0.561194, -0.056359, 0.018521, 0.058466, -0.354568, 0.026602, 0.239183, 0.459124, 0.222018, -0.338512, -0.472333, 0.07188, 0.391111, -0.138148, -0.345974, 0.049154, -0.171763, -0.013509, -0.292939, -0.141965, -0.009454, 0.090193, -0.035483, 0.071183, 0.042988, 0.117487, -0.299547, -0.211791, 0.365911, 0.294991, -0.005437, -0.155316, -0.20832, 0.596506, -0.148131, 0.299384, -0.41255, -0.038961, 0.135266, 0.254674, -0.15513], [-0.014541, 0.05115, 0.415145, 0.172958, 0.136421, 0.400015, 0.381833, 0.053247, 0.009932, 0.626375, 0.503926, 0.406521, 0.220757, 0.635378, 0.162334, 0.288981, -0.015088, 0.326712, 0.386889, 0.121986, 0.234907, 0.186107, 0.199456, 0.58285, 0.312093, 0.371771, 0.174725, 0.528146, 0.034682, -0.037928, 0.035839, 0.145146, 0.501264, 0.469056, 0.044283, -0.069551, 0.304957, 0.532475, -0.025699, 0.531114, 0.492318, 0.23639, 0.349927, 0.229693, -0.051427, 0.292275, -0.175298, 0.136938, 0.079781, 0.259459, 0.029943, -0.059534, -0.162245, -0.223324, 0.23133, 0.288638, 0.112218, 0.337624, 0.046444, 0.896636, 0.08364, 0.321323, 0.463026, 0.224139], [0.207578, -0.081219, 0.12934, 0.437128, -0.040586, 0.270357, 0.107295, -0.344272, 0.19676, 0.22226, 0.197278, 0.32661, 0.153712, 0.476909, -0.019567, 0.275993, 0.013935, 0.276899, -0.090026, 0.316692, 0.063506, 0.323502, 0.142272, 0.032739, -0.100363, 0.220459, -0.079093, 0.725744, -0.126541, 0.298284, -0.070697, 0.200998, 0.055036, 0.024167, -0.163663, -0.074942, -0.036356, 0.470837, -0.148455, 0.184839, 0.277731, -0.061075, 0.266526, 0.256029, 0.356988, 0.099605, -0.403759, 0.278088, 0.133845, 0.144435, 0.034496, 0.210084, 0.188399, -0.000885, 0.115388, -0.296, -0.142062, -0.06375, 0.388351, 0.695867, 0.225974, 0.204745, 0.021739, -0.10269], [-0.010282, 0.284224, 0.254029, -0.024715, 0.57862, -0.250624, -0.01166, 0.353978, -0.163659, 0.261456, -0.034776, 0.285606, 0.384188, 0.013438, 0.855303, 0.314839, 0.337931, -0.179776, 0.054233, 0.013438, 0.005523, -0.066323, 0.224023, -0.191702, 0.806729, -0.011967, 0.198588, 0.099251, 0.129953, -0.293848, -0.065762, -0.066881, -0.286495, -0.29372, 0.223906, 0.163962, 0.171182, 0.170972, 0.036397, 0.100316, 0.374901, -0.354152, -0.08143, 0.215862, -0.031844, 0.04054, 0.110772, 0.401683, 0.310327, 0.027583, 0.068364, 0.542957, 0.232956, -0.03307, 0.406091, 0.294204, 0.154721, 0.124039, -0.044248, 0.132858, -0.071095, 0.339243, 0.050831, -0.207207], [0.279153, 0.305616, -0.024986, 0.159846, 0.285836, -0.528622, 0.214439, -0.403283, 0.163779, -0.074131, 0.093276, 0.11546, 0.42158, 0.243411, 0.187525, -0.001039, 0.025691, 0.074881, 0.045583, -0.104324, -0.618526, 0.060207, 0.288908, -0.022061, 0.532196, 0.157364, -0.01102, 0.220097, -0.090628, 0.321505, 0.103846, 0.234381, -0.140646, -0.038355, 0.311447, 0.28509, 0.457535, 0.001093, -0.153432, 0.223619, 0.370645, -0.201369, -0.14279, 0.045241, -0.261564, -0.32763, 0.183938, 0.139807, -0.178405, -0.270991, -0.240711, -0.202878, 0.107996, 0.339198, 0.537227, 0.226988, -0.135356, 0.352687, 0.481196, -0.06093, 0.231295, -0.31972, -0.164949, -0.256354], [0.061064, 0.391045, 0.189568, 0.179949, -0.347228, -0.408257, -0.272868, -0.154678, 0.041092, -0.284066, 0.503954, -0.281264, 0.401267, 0.371527, -0.162485, 0.034701, 0.128838, -0.173773, -0.080985, 0.232864, -0.565123, 0.218341, -0.190271, 0.004224, -0.250053, 0.200747, -0.125259, 0.258829, 0.139951, 0.169251, 0.399541, 0.081887, -0.01086, -0.033946, -0.211279, 0.215581, -0.087924, 0.249874, -0.287503, -0.314338, 0.082985, 0.177628, -0.246066, -0.26989, -0.157965, -0.551577, 0.077881, 0.149249, 0.269651, -0.592481, 0.196811, -0.210714, -0.066176, 0.06706, 0.116443, -0.081389, 0.693198, 0.056872, 0.343535, -0.232214, 0.275216, 0.020755, 0.259865, -0.201647], [-0.039492, 0.04723, -0.070647, -0.06126, -0.047209, 0.15039, 0.090337, -0.016062, -0.015384, 0.38214, -0.215468, 0.120893, 0.074818, 0.038602, -0.078341, -0.136776, 0.19377, 0.142863, -0.039741, 0.11713, 0.149669, 0.109523, 0.132558, 0.032798, 0.030864, 0.031444, 0.042932, 0.077453, -0.131475, 0.115969, -0.094187, -0.033761, -0.254549, -0.088252, -0.033185, -0.190681, -0.040667, 0.129355, 0.189098, 0.503064, 0.065858, -0.015381, 0.018617, 0.126996, 0.172042, 0.481451, -0.166265, -0.144279, 0.159734, 0.130278, 0.045973, -0.146107, -0.299564, 0.072925, -0.002735, 0.022589, 0.111146, -0.033339, -0.03898, 0.410063, -0.027875, 0.421346, 0.273098, -0.045722], [0.279366, 0.150262, 0.325793, 0.795706, 0.102162, 0.263024, -0.058619, -0.301926, 0.310277, -0.395297, 0.110027, 0.268819, 0.043664, -0.220496, -0.176711, -0.043099, -0.184262, 0.200094, 0.238259, -0.178851, -0.356619, 0.293719, -0.202203, 0.345091, 0.098088, 0.12097, 0.088886, -0.21968, 0.041366, -0.22927, -0.400244, 0.103108, -0.377907, -0.287277, 0.070145, -0.014419, -0.150738, 0.536509, -0.266798, -0.165526, -0.077534, 0.087798, -0.054324, -0.307, 0.254159, -0.495533, 0.034571, -0.108786, 0.238113, -0.238456, -0.156809, 0.122035, 0.575378, 0.069916, -0.06672, 0.052572, -0.058813, -0.050082, 0.010037, -0.280121, 0.230297, -0.516984, 0.432043, 0.104813], [-0.020462, 0.446822, 0.438119, -0.337228, 0.473581, -0.18395, 0.249663, -0.050653, -0.185346, 0.265201, -0.222718, 0.416418, 0.032285, 0.073863, 0.657371, -0.065233, -0.20172, -0.248235, 0.190671, 0.592967, 0.269201, 0.349201, 1.488991, -0.192302, 0.387807, -0.453538, -0.231923, 0.083411, -0.375722, 0.313126, -0.150671, 0.091581, -0.223256, -0.25068, 0.083378, 0.607502, 0.344502, -0.260835, 0.037459, 0.324688, 0.32375, -0.058722, 0.243274, 0.508231, 0.120101, 0.330083, 0.251447, 0.501868, -0.057885, -0.014705, 0.086709, 0.738983, -0.103766, -0.037242, 0.369025, -0.015821, -0.109661, 0.154396, -0.386337, 0.321, -0.283554, 0.021573, -0.01072, -0.095798], [0.384974, -0.079732, -0.307098, -0.472613, -0.194286, -0.158953, -0.205877, -0.246001, -0.016214, -0.182444, -0.185302, -0.04803, -0.205779, -0.437093, 0.074672, -0.20509, -0.191362, -0.027706, -0.476638, 0.214159, -0.207352, 0.270942, -0.030028, -0.078066, -0.159151, -0.293024, -0.513325, 0.116021, -0.306852, -0.179005, 0.036266, 0.057663, -0.257912, -0.14207, 0.201281, 0.556713, 0.135281, -0.3671, 0.15395, -0.122822, -0.002488, -0.222101, -0.641913, 0.137554, 0.056053, -0.16906, 0.418477, 0.17605, -0.400195, 0.098609, -0.261685, -0.252065, -0.026397, 0.216341, 0.111352, -0.00167, -0.807562, -0.094165, 0.150863, -0.021923, -0.0932, -0.33469, -0.989845, -0.00777], [0.051438, -0.248708, -0.116073, 0.167222, 0.14947, -0.069517, -0.354217, -0.284712, -0.091783, -0.347973, -0.112987, -0.501623, 0.021141, -0.24412, -0.616282, -0.040541, -0.052397, -0.029618, -0.22245, -0.219023, -0.365304, -0.116913, -0.664646, -0.097346, -0.147087, 0.139003, -0.101576, -0.301684, 0.14881, -0.003736, -0.010893, -0.011579, -0.40205, -0.537559, 0.197215, 0.033991, -0.17125, 0.046317, 0.127207, -0.122532, -0.190508, -0.044072, -0.253547, -0.678605, -0.051225, -0.361852, 0.041415, -0.030079, 0.172327, -0.193956, -0.199175, -0.244167, 0.045408, 0.039266, -0.51302, -0.259108, -0.002555, -0.138977, 0.203269, -0.536873, -0.030999, -0.382975, 0.036043, -0.174307], [-0.398664, -0.266429, -0.073869, -0.023683, -0.258945, 0.145655, 0.011736, 0.461771, 0.345705, -0.038148, 0.088033, -0.154593, -0.118835, 0.256601, -0.349707, -0.211945, 0.485086, -0.000749, 0.653473, 0.383092, 0.637331, 0.373405, -0.21436, -0.220234, -0.253217, -0.04791, 0.876142, -0.318423, 0.514785, 0.404729, -0.174321, -0.394249, -0.363203, -0.230416, 0.018936, -0.687994, -0.267014, -0.087004, 0.096786, 0.089276, 0.083544, -0.023685, 0.035458, -0.219584, -0.186146, -0.036558, -0.185133, -0.431622, 0.043484, -0.086091, 0.265564, -0.0156, -0.087068, -0.161441, -0.391698, -0.347372, 0.187405, -0.267019, -0.406859, 0.210808, -0.141685, 0.130059, 0.668349, 0.052767]], [0.264633, -0.124378, -0.246734, 0.098673, 0.070335, -0.099737, -0.478415, -0.067103, 0.158547, -0.220841, -0.286617, -0.203401, -0.2419, -0.359089, -0.208691, -0.359027, 0.205261, -0.135626, -0.371569, -0.193586, -0.393787, 0.00266, -0.260386, -0.200929, -0.308, -0.00578, -0.266543, -0.281754, -0.177273, -0.051023, -0.164899, -0.044157, -0.175965, -0.1987, 0.11616, -0.108605, -0.272312, -0.189358, -0.005586, -0.072795, -0.432547, 0.078305, -0.159499, -0.335895, -0.171854, -0.410026, 0.071043, -0.202522, -0.304548, -0.055559, -0.238739, -0.311229, -0.00643, 0.206138, -0.221852, -0.328479, -0.023427, -0.29568, 0.128906, -0.323232, 0.046894, -0.404211, -0.194449, 0.039263]),
    ([[0.235631, -0.048131, -0.191417, 0.204869, -0.182919, -0.130682, -0.005588, -0.256537, -0.211207, -0.060601, 0.037852, -0.095097, -0.280731, 0.11439, -0.10149, -0.042607, -0.135496, -0.42444, -0.246535, 0.127375, -0.109482, -0.031993, -0.284932, 0.234898, -0.290711, 0.032185, 0.041689, 0.016114, -0.319693, -0.285259, -0.240509, 0.23068], [-0.201244, -0.261564, 0.110284, 0.188145, 0.15253, -0.310781, -0.088008, -0.192973, -0.07214, 0.221851, 0.033581, -0.351177, -0.188692, 0.147683, -0.113971, -0.256004, -0.194286, -0.319052, 0.045242, 0.150413, -0.016173, -0.012954, -0.124618, 0.043499, 0.329524, -0.129587, 0.1319, -0.061209, -0.051103, 0.235362, 0.106284, 0.143436], [0.118478, 0.362528, 0.223514, -0.001162, -0.10796, -0.046634, 0.029385, 0.20079, -0.109207, -0.020872, 0.174243, -0.290444, -0.440309, -0.212112, -0.118575, 0.227417, -0.212612, 0.023236, 0.242147, 0.483159, -0.091921, -0.046117, 0.043691, 0.041486, 0.081481, -0.054198, 0.060345, -0.033374, -0.298266, 0.51147, 0.081455, -0.110135], [0.076735, -0.083529, -0.279082, -0.181267, 0.014518, -0.00824, -0.103236, 0.175535, -0.129135, -0.142705, -0.110364, 0.043887, -0.253943, -0.075481, -0.048531, 0.233388, -0.253193, -0.024874, 0.163341, -0.054839, 0.005732, 0.008729, 0.157715, -0.043325, -0.086116, 0.119682, -0.127495, -0.103447, -0.287732, 0.233315, -0.250109, -0.221893], [-0.008156, -0.086959, 0.100396, -0.217265, -0.075536, 0.234504, 0.076368, 0.323589, 0.196587, 0.216484, 0.389059, 0.037473, -0.248238, 0.024781, -0.016872, 0.058084, 0.164429, 0.005915, 0.148392, 0.050716, 0.318784, -0.113374, -0.183224, 0.201737, -0.179447, 0.057534, -0.074413, 0.162009, -0.167794, 0.185656, -0.188893, 0.284115], [0.201393, -0.332832, 0.092213, -0.141185, 0.103822, 0.158613, -0.339084, 0.11892, -0.026062, -0.140481, -0.175286, -0.074037, 0.013362, 0.110162, 0.034696, 0.1694, 0.082866, -0.1093, -0.04816, -0.491185, -0.075954, 0.152803, -0.020606, -0.49943, 0.118208, 0.09472, -0.229686, -0.282967, -0.149949, 0.246284, -0.224984, -0.20267], [-0.200582, 0.269519, -0.410407, -0.101352, 0.08179, 0.122505, 0.027431, -0.233276, 0.049746, -0.079356, -0.027985, 0.205515, 0.302577, 0.178822, 0.000583, -0.146131, 0.077701, -0.235962, 0.550338, -0.043813, 0.307916, 0.208813, 0.351791, 0.463323, 0.026553, 0.345, 0.03241, 0.141774, -0.159679, -0.222766, -0.039627, -0.013764], [-0.13262, -0.108439, 0.225701, -0.14411, -0.208786, 0.03987, -0.021859, 0.20172, 0.113812, 0.065451, -0.122709, 0.147989, 0.192409, -0.127034, 0.043375, -0.075422, -0.097289, 0.185866, 0.063016, -0.367447, 0.23655, -0.137834, -0.043345, -0.078553, 0.099984, -0.165912, -0.060991, -0.08204, 0.342629, -0.075606, -0.057376, -0.224726], [0.010284, -0.202938, -0.321403, -0.162511, -0.015911, -0.219842, -0.274487, -0.022053, -0.157049, -0.019407, -0.05891, 0.11314, -0.292976, 0.004709, 0.031891, 0.157365, 0.056503, -0.127943, 0.140023, -0.258069, -0.147739, 0.023561, 0.076383, -0.254951, -0.192259, 0.158656, -0.031462, -0.007468, -0.1294, 0.013544, -0.227057, -0.012546], [0.003123, 0.035334, -0.020162, -0.155537, 0.026218, 0.04994, 0.097051, 0.035092, -0.168661, -0.157591, -0.197634, 0.192715, 0.373424, 0.009241, -0.185051, -0.083744, -0.270081, 0.509207, 0.04398, 0.202961, -0.119169, 0.083236, 0.046537, -0.251575, -0.28775, 0.051887, 0.200846, 0.322097, -0.426721, -0.040939, 0.009394, 0.005753], [0.08329, 0.229511, -0.029804, -0.13592, 0.071142, -0.023673, 0.089799, 0.154427, -0.135153, -0.140008, 0.291469, -0.115165, 0.053368, 0.170664, 0.029304, 0.073899, 0.112343, 0.040375, -0.00727, 0.140194, 0.082058, -0.137295, 0.17844, 0.036682, -0.008146, 0.077437, 0.000738, -0.082468, -0.022428, 0.155935, -0.121581, -0.424042], [0.115719, -0.034232, -0.242119, 0.27004, -0.050736, 0.048789, 0.266093, 0.08755, -0.141002, 0.1624, 0.11423, -0.251024, 0.147622, -0.110691, 0.006683, 0.135139, -0.305142, 0.172254, -0.077033, 0.068238, -0.295931, -0.349635, 0.046009, 0.175566, 0.064648, -0.037137, 0.018059, 0.133015, -0.543004, 0.153136, -0.113692, -0.396615], [-0.043707, -0.33997, 0.120285, 0.057193, 0.037627, 0.091517, -0.003756, -0.196488, 0.045038, 0.168232, 0.113108, 0.012473, 0.209548, 0.021961, -0.149685, -0.229244, -0.102695, 0.103554, -0.380988, 0.081313, 0.013535, -0.021242, -0.267383, 0.157554, -0.011099, 0.042253, -0.029026, 0.148219, 0.20472, -0.338319, 0.042514, 0.186166], [0.145123, 0.289189, -0.031079, -0.179408, -0.204804, 0.220201, 0.118198, 0.064817, -0.058087, -0.21476, 0.387112, 0.062488, 0.156084, -0.211938, -0.137043, 0.066204, -0.072075, -0.060953, 0.280917, 0.285049, -0.026266, 0.124371, 0.186331, 0.145381, -0.253858, -0.021927, 0.1314, -0.18032, -0.199946, -0.250642, 0.001317, -0.158257], [-0.01447, 0.124665, -0.027537, -0.008239, -0.031338, 0.309367, 0.035294, 0.072593, 0.425961, -0.066301, 0.202012, 0.238092, 0.024957, 0.047246, -0.172928, 0.083766, 0.376927, 0.148424, -0.677647, -0.087077, 0.208628, 0.192186, 0.274552, 0.013128, 0.126689, 0.046173, 0.095228, -0.009818, 0.24619, 0.155707, -0.153002, 0.225327], [0.158461, 0.148162, -0.102227, -0.148633, -0.315842, 0.054874, 0.123635, -0.01058, -0.21067, -0.231244, 0.070773, 0.159703, -0.019013, -0.250176, 0.048459, 0.235115, 0.177505, -0.139486, 0.142504, 0.2207, 0.005278, -0.350299, 0.186478, -0.021377, -0.370006, 0.122006, -0.115456, 0.075324, 0.022957, 0.020122, -0.266448, -0.406145], [-0.163315, 0.0856, -0.050559, -0.25765, 0.059375, 0.070976, 0.02177, 0.136004, -0.228481, -0.460537, -0.044988, -0.020826, 0.092149, -0.091706, -0.12995, 0.124218, -0.337538, 0.007824, 0.096501, 0.16929, -0.348542, -0.482056, 0.1461, -0.148689, -0.248283, 0.066895, 0.045927, 0.045699, -0.307901, -0.207279, -0.09151, -0.918561], [0.105786, -0.329317, 0.286718, -0.143371, 0.268035, 0.01036, -0.36246, -0.000519, -0.291547, -0.230193, -0.098846, 0.206057, 0.210965, 0.077538, -0.100983, 0.075917, 0.286897, -0.006468, 0.068426, -0.388632, -0.323828, -0.094013, 0.122713, -0.055313, -0.137454, 0.00533, -0.004035, -0.131102, -0.143427, -0.070071, -0.096464, -0.105387], [-0.008259, -0.085746, -0.00029, 0.058315, -0.215358, -0.197938, 0.060351, 0.00015, -0.124797, -0.011461, -0.0721, -0.265489, -0.119678, -0.267069, -0.038188, 0.182142, 0.196557, -0.129561, -0.021495, 0.159687, -0.064455, -0.062418, 0.049771, -0.094526, -0.075845, 0.260875, -0.093618, -0.023692, -0.695966, -0.678529, -0.188177, -0.630028], [0.037126, -0.036835, 0.075407, 0.244751, 0.24133, 0.043275, -0.19464, -0.222839, 0.054142, 0.286752, -0.21645, -0.475449, 0.068018, 0.298647, -0.073927, 0.168598, -0.075141, -0.061716, 0.162953, -0.06724, 0.187197, -0.014761, 0.235678, 0.244567, 0.379362, -0.017505, -0.145741, 0.210382, -0.265769, -0.180273, 0.113945, -0.172714], [0.267848, 0.209327, -0.174919, -0.121013, 0.051254, 0.032273, 0.02292, 0.090721, -0.409792, -0.284174, -0.509646, 0.264997, -0.155581, -0.011856, -0.095005, -0.148725, -0.234153, -0.170367, -0.610297, 0.018443, -0.378309, -0.133443, -0.348824, -0.007656, -0.23143, 0.181, 0.098274, 0.161539, -0.706713, 0.0715, 0.195644, -0.467399], [0.015166, 0.131558, -0.294316, -0.346353, -0.213543, -0.174222, 0.202483, -0.057324, -0.153034, -0.193778, 0.109487, -0.336906, 0.244123, -0.104097, -0.136421, 0.085268, 0.024255, 0.038234, 0.030354, 0.025147, -0.319494, 0.077403, 0.207264, -0.198203, -0.232864, -0.109732, -0.127499, -0.199375, 0.494645, -0.044114, -0.147572, -0.092557], [-0.246386, -0.214334, 0.555441, 0.23551, 0.127102, -0.122261, 0.089884, -0.325044, 0.1555, 0.291764, 0.176882, -0.362397, -0.185327, -0.161603, 0.003645, -0.118839, -0.315663, -0.358944, -0.240991, 0.146307, -0.139825, 0.046072, 0.028465, 0.222184, 0.425589, 0.03605, -0.068485, 0.29119, -0.169917, -0.37306, 0.133515, 0.16088], [0.040344, 0.149618, -0.164016, -0.242309, -0.294013, 0.15739, 0.13349, 0.09426, -0.013726, -0.264614, 0.076098, 0.074468, 0.199828, -0.126372, -0.016838, 0.219643, 0.212968, 0.020618, 0.219194, 0.007093, -0.079611, 0.357531, 0.210971, 0.045609, 0.204692, 0.071854, 0.058893, -0.026435, 0.011756, -0.157953, 0.003923, 0.362991], [-0.09537, -0.065133, 0.045554, 0.230299, -0.015784, 0.159909, 0.01956, -0.176968, 0.143456, 0.101772, 0.258584, 0.142364, 0.027042, -0.03098, -0.19056, -0.265571, 0.011266, 0.191695, -0.096012, 0.187897, 0.012451, 0.154505, 0.025066, 0.199957, 0.091991, 0.09407, -0.067075, 0.077237, -0.587308, -0.246889, 0.019294, 0.255732], [0.033892, -0.005137, -0.242756, -0.008011, -0.029873, 0.121489, -0.095802, 0.235194, -0.112663, -0.21182, 0.162155, 0.036373, 0.004496, -0.177559, -0.124935, 0.139639, -0.423061, 0.017853, 0.024319, 0.0659, -0.072279, -0.185616, 0.159327, 0.017508, -0.063318, 0.144061, -0.011325, -0.097668, -0.166806, 0.096586, 0.029181, -0.496036], [0.094351, -0.242286, 0.099782, -0.27455, -0.089972, -0.011964, -0.184218, -0.076406, -0.625082, -0.301662, -0.589322, 0.179286, 0.061705, -0.231217, -0.177949, -0.201491, -0.177363, -0.279589, 0.036002, -0.362652, -0.199834, -0.050365, -0.184795, -0.228356, -0.21088, 0.037115, -0.057262, -0.056728, -0.025328, 0.359455, -0.215088, -0.281393], [0.099941, -0.222269, -0.351618, -0.011425, -0.091012, -0.07423, 0.119044, 0.103899, 0.384777, 0.300126, -0.051239, -0.344594, 0.149195, 0.0485, -0.041887, 0.24175, 0.072823, 0.258142, 0.085266, -0.016634, 0.246798, 0.18865, 0.118091, 0.19297, -0.055297, 0.048922, -0.131724, -0.005066, 0.366742, -0.089488, -0.067409, 0.527096], [0.083443, -0.101234, -0.253756, -0.671674, 0.002203, -0.061672, -0.134756, -0.284534, 0.106538, 0.125728, -0.183688, 0.133986, 0.2411, -0.149494, -0.155982, -0.137444, -0.256137, -0.084412, 0.207059, -0.72264, 0.016519, 0.051948, 0.066575, -0.193715, -0.063848, 0.055208, -0.056777, 0.069105, 0.146651, -0.566283, -0.047501, 0.117608], [-0.042415, -0.158966, 0.444196, 0.250092, -0.073469, -0.136055, -0.053571, 0.061713, 0.144709, 0.105271, 0.098614, -0.14049, 0.025002, 0.185685, 0.064114, -0.060089, -0.083332, 0.047573, 0.070361, -0.213694, 0.044673, -0.065453, -0.193245, -0.086014, 0.242925, -0.052629, -0.054947, 0.061335, 0.03677, 0.040529, -0.001413, -0.12019], [-0.564691, 0.307585, -0.414175, 0.064797, -0.301252, -0.505294, 0.005125, -0.008893, -0.092323, -0.127863, -0.114937, 0.077985, -0.467259, -0.034363, 0.04221, -0.180087, 0.007594, -0.363313, -0.211033, 0.434158, -0.209421, 0.127578, -0.250781, 0.278374, -0.003453, -0.240291, 0.085416, 0.024674, -0.675207, 0.103275, 0.15874, -0.067075], [-0.134847, 0.110473, 0.045115, 0.035727, 0.028102, 0.08974, 0.002203, 0.170326, 0.088884, 0.009824, -0.013622, 0.105119, 0.016094, 0.122628, -0.003907, 0.177272, -0.169058, 0.273729, 0.251318, 0.025532, 0.137443, 0.181842, -0.113365, -0.034001, -0.073327, -0.070398, 0.072399, 0.218233, 0.074066, 0.052014, -0.104342, 0.01526], [0.155827, 0.111583, -0.099152, -0.129382, -0.205743, 0.312983, 0.064621, -0.01481, -0.013103, -0.102034, -0.161879, 0.309474, 0.080775, 0.062983, -0.007824, 0.008929, 0.33135, 0.276807, 0.461508, 0.068196, -0.056273, 0.284695, -0.047579, -0.104311, -0.387453, -0.067504, 0.122376, -0.173746, 0.258948, -0.305711, 0.002392, -0.006366], [0.027362, -0.325496, -0.085183, 0.03154, -0.341471, 0.131214, -0.07476, 0.226284, -0.211404, 0.053912, -0.352554, -0.071373, 0.283164, -0.026817, -0.188691, 0.174858, -0.006206, 0.23413, 0.194238, -0.023714, 0.172848, 0.144673, 0.328539, -0.123917, -0.271271, 0.184091, -0.01308, -0.245058, 0.350898, -0.431215, -0.121794, 0.070326], [-0.039216, -0.268906, -0.015428, -0.017956, 0.090857, -0.22711, -0.008762, -0.256134, 0.047831, 0.242681, -0.154751, 0.062354, -0.033711, -0.042852, -0.181558, 0.122812, -0.184152, -0.214187, 0.153201, -0.27812, -0.278973, -0.192324, -0.017283, -0.44819, -0.714668, -0.148096, -0.127443, -0.077615, -0.457467, -0.101926, -0.298764, -0.02124], [-0.436434, -0.02641, -0.070791, -0.005713, -0.016783, -0.167984, 0.126806, -0.003564, 0.123953, 0.211203, 0.078563, 0.035145, -0.181178, 0.158043, -0.135748, 0.021873, 0.195435, -0.005221, -0.23829, -0.102544, -0.115998, 0.274869, -0.185892, 0.074861, 0.211744, -0.183345, 0.012669, 0.038511, -0.645582, 0.074902, -0.054587, -0.124411], [-0.187244, -0.068255, 0.046848, 0.150196, 0.154349, 0.054556, 0.124054, 0.04227, 0.025793, 0.140329, 0.115204, 0.139528, -0.124529, 0.132578, 0.031826, 0.170228, -0.058235, -0.045344, 0.256328, 0.171294, -0.01667, 0.144868, -0.196052, 0.132702, -0.040304, -0.123576, -0.011705, 0.177769, 0.113585, 0.112116, 0.016333, 0.045629], [-0.008136, -0.341029, 0.125612, -0.073093, -0.09916, -0.024706, -0.126185, 0.203326, -0.18443, -0.086606, -0.083398, 0.264049, 0.180955, 0.027764, 0.047093, 0.14805, -0.370218, 0.220415, 0.050547, -0.305566, -0.066867, -0.209179, 0.101365, -0.002895, -0.109465, -0.000266, 0.068656, -0.033317, -0.05449, 0.309386, 0.001922, 0.164043], [0.121623, -0.118358, -0.054081, 0.102526, -0.025698, -0.050391, 0.10956, -0.1414, 0.0097, -0.019515, 0.20889, -0.485733, 0.071057, 0.088446, -0.067972, 0.042969, -0.073384, -0.156755, -0.152141, -0.079044, 0.003145, 0.154544, -0.026173, -0.077237, -0.054024, 0.26155, -0.038529, -0.026693, -0.011834, -0.436583, -0.159745, 0.148177], [0.323989, -0.007284, 0.078125, 0.284311, 0.00613, 0.153058, 0.022976, 0.168149, -0.287151, 0.010408, -0.092937, -0.141203, 0.090192, -0.476013, 0.116376, 0.231808, 0.250199, 0.197418, 0.123104, 0.451717, -0.30848, -0.518412, 0.197894, 0.110221, -0.078123, 0.152829, -0.082869, 0.151875, -0.383141, -0.579161, 0.142886, -0.504378], [-0.251639, 0.131066, -0.105335, -0.092683, 0.076517, -0.404813, -0.011973, -0.337313, 0.297938, -0.014793, -0.059915, 0.108611, 0.377399, 0.018317, -0.113515, -0.297661, -0.049331, 0.013188, -0.001748, 0.050355, 0.137635, 0.119702, -0.14078, 0.231925, -0.060304, 0.170831, 0.066675, 0.229396, 0.108019, 0.346089, 0.006409, 0.198794], [0.273888, 0.164682, 0.17954, -0.020339, -0.080656, -0.031709, -0.057888, -0.362316, -0.024452, 0.031439, 0.36526, 0.117348, 0.009656, -0.210975, -0.165704, -0.180508, -0.05391, -0.356806, -0.042527, 0.079453, -0.077811, -0.024933, -0.217237, -0.153618, -0.221566, -0.271637, 0.01248, -0.055911, -0.247647, -0.077461, -0.144904, -0.017839], [-0.06623, -0.003448, 0.15747, -0.026723, 0.195521, 0.146701, 0.034236, 0.268143, -0.074564, 0.21317, -0.014213, -0.201814, -0.181815, 0.465421, 0.054417, 0.05167, 0.065043, 0.062596, 0.105173, 0.207193, -0.086246, -0.494614, 0.096917, -0.065572, 0.030336, 0.06606, -0.078789, -0.050259, -0.140269, -0.003763, -0.142449, 0.065485], [0.149048, 0.000476, 0.12425, 0.077376, 0.144631, 0.085376, -0.041983, 0.075653, 0.354775, 0.146913, -8.9e-05, 0.03912, 0.474456, 0.006463, 0.061719, 0.141513, -0.114662, 0.148986, -0.18526, 0.131756, -0.353711, -0.195457, 0.144086, 0.118486, 0.171471, 0.089052, 0.066535, -0.092564, -0.20902, -0.243709, -0.006898, 0.171396], [-0.086229, 0.218432, -0.265124, -0.123492, -0.063712, -0.169248, 0.031895, 0.007059, 0.157783, -0.286121, -0.215488, 0.110701, -0.058596, -0.037536, 0.008717, -0.056208, 0.064141, -0.237913, 0.014519, -0.134792, -0.112354, 0.074124, -0.175057, 0.069418, 0.115863, -0.114568, 0.01719, 0.140756, 0.242246, 0.252881, 0.078324, -0.270099], [0.345405, -0.139295, -0.047198, -0.158234, -0.199412, 0.285598, 0.06475, 0.334316, -0.123609, -0.142234, -0.155647, 0.019247, 0.023199, 0.025965, 0.005124, 0.338093, 0.302024, 0.172016, -0.248627, -0.396183, -0.10958, -0.002678, -0.114583, -0.222963, -0.334461, 0.148115, 0.046749, -0.285254, 0.184842, -0.26784, -0.291317, -0.141859], [-0.289401, 0.133727, -0.224243, 0.125205, -0.12149, 0.001243, 0.123534, 0.163492, -0.017271, 0.274568, -0.271721, -0.18163, 0.068979, -0.177366, 0.015559, 0.042279, -0.10121, -0.131831, -0.206397, 0.004627, -0.165492, 0.054152, -0.110488, -0.273928, -0.183685, 0.016811, 0.017087, 0.165813, -0.133491, -0.095341, 0.011613, -0.227998], [0.12004, -0.197748, -0.19278, 0.196898, -0.079489, -0.022738, 0.04709, 0.241276, -0.005821, 0.227652, 0.147743, -0.086988, -0.066265, 0.106121, 0.067389, -0.128286, -0.036006, 0.228842, -0.044885, 0.136813, -0.009096, 0.115513, -0.009729, 0.04247, 0.096807, 0.294819, 0.160771, 0.070769, 0.078684, 0.574181, 0.030509, 0.192353], [-0.482182, -0.154367, 0.260968, -0.488976, -0.054043, -0.002101, -0.203413, -0.226179, 0.237458, -0.419551, -0.156641, 0.104136, -0.138727, 0.107063, 0.031847, 0.117544, 0.042644, 0.039979, -0.003206, -0.005373, 0.342381, 0.142831, 0.154317, 0.133499, -0.107118, -0.436155, -0.034064, -0.105359, -0.102038, 0.150892, 0.078452, -0.035348], [-0.015295, 0.009366, -0.444318, 0.10341, -0.041246, 0.168605, 0.134615, 0.018786, -0.354529, 0.034943, 0.021986, 0.097981, -0.0681, -0.324895, -0.197383, 0.142527, 0.062684, 0.055775, -0.033536, -0.320264, -0.425853, -0.174388, 0.094745, -0.032407, 0.098099, 0.040751, -0.05806, 0.007739, -0.37935, -0.089944, 0.070375, -0.45025], [0.083764, -0.14669, 0.327363, -0.090246, -0.134008, 0.002562, -0.08598, 0.183785, -0.353378, 0.007836, -0.471932, -0.32676, -0.142498, -0.110187, -0.032742, -0.139375, -0.336596, -0.161851, -0.074243, 0.060087, 0.019517, -0.169536, -0.376158, -0.096945, -0.047538, 0.024434, -0.041157, 0.097807, 0.249939, -0.126487, -0.127788, -0.081575], [-0.193682, -0.116185, 0.23044, 0.17447, 0.012807, -0.082574, 0.12398, -0.115407, -0.193259, 0.22823, 0.106389, -0.306022, -0.309051, -0.364056, -0.006417, -0.139619, -0.482595, -0.290657, -0.011686, 0.225123, -0.402689, -0.87436, 0.043491, 0.020089, -0.151774, 0.117709, -0.100275, -0.149244, -0.243579, 0.05433, 0.070912, -0.463255], [0.009966, -0.192095, 0.186725, -0.01994, -0.105834, -0.206267, 0.098756, -0.244334, -0.139761, 0.0722, -0.142529, -0.034808, -0.64416, 0.033061, -0.031005, -0.197037, -0.001743, -0.303965, -0.092246, 0.0456, 0.004743, -0.014258, -0.04224, -0.03276, -0.017525, 0.112643, -0.118651, 0.121629, -0.116432, -0.098333, -0.04227, 0.21964], [-0.035438, -0.010168, -0.15731, -0.083275, 0.010806, -0.191722, -0.024145, -0.041324, 0.055413, 0.173308, -0.044517, 0.025028, -0.157934, 0.250944, -0.142698, 0.008828, 0.062314, -0.220987, -0.142754, 0.040794, 0.037993, 0.113344, -0.05682, 0.051536, -0.15905, -0.197151, 0.130765, 0.267446, 0.060461, -0.22884, -0.009313, 0.060557], [0.230702, -0.377111, 0.116838, 0.138001, 0.048515, 0.170378, 0.007521, 0.115021, 0.162294, 0.201525, 0.067279, -0.032853, 0.133046, -0.150554, 0.023925, 0.242991, -0.137356, 0.273011, -0.138012, 0.274996, -0.142779, -0.069484, -0.094159, -0.033754, -0.027866, 0.029845, -0.07299, 0.015714, 0.367862, -0.169683, 0.008226, 0.298825], [0.11429, 0.208337, -0.165324, -0.438844, -0.022319, 0.189661, 0.007454, -0.07246, 0.130301, -0.076441, -0.032111, 0.298435, 0.163375, 0.123645, -0.001171, 0.102882, 0.074802, 0.329327, 0.109668, -0.296309, 0.068123, 0.163265, 0.093756, -0.071256, 0.022944, -0.273291, 0.134705, 0.086691, 0.093452, -0.14119, 0.047289, 0.118892], [-0.402709, -0.002244, -0.128174, -0.049133, -0.069498, -0.890351, 0.026035, -0.452174, -0.155286, -0.067671, -0.206657, -0.082832, -0.162919, -0.012197, -0.054367, -0.506405, -0.099047, -0.899193, -0.574003, -0.286774, 0.06586, -0.089094, -0.074398, -0.016354, -0.194463, -0.060575, 0.0533, 0.110779, 0.019417, 0.09678, -0.190544, 0.035796], [-0.182702, 0.108606, 0.036727, 0.133497, 0.057357, 0.05912, 0.162162, -0.179227, 0.153352, -0.023381, 0.253916, 0.202848, 0.207374, 0.153926, -0.146277, -0.304974, 0.088072, -0.069998, -0.196012, 0.041149, 0.153987, 0.171798, 0.037038, -0.010034, 0.188957, 0.030813, -0.053573, 0.113904, 0.103702, 0.267059, 0.079013, 0.136289], [-0.225464, -0.097324, -0.078276, -0.056201, 0.065911, -0.334896, 0.089649, -0.126929, -0.438124, 0.022374, -0.118182, -0.318383, -0.187354, 0.188973, -0.102527, -0.08429, -0.20377, -0.563972, -0.366555, 0.108429, 0.095588, -0.069803, 0.022873, 0.11672, -0.301871, 0.061154, 0.017332, 0.13198, -0.085431, -0.205602, -0.072804, -0.080659], [-0.105054, 0.035275, -0.245491, 0.267286, -0.098586, 0.229681, -0.086576, -0.045684, 0.263782, 0.162215, -0.157216, -0.383, 0.416277, 0.231304, 0.024519, 0.08946, -0.136303, 0.276682, 0.186119, -0.086354, -0.351929, 0.277986, 0.107717, 0.193186, 0.478672, 0.199009, 0.117118, 0.076567, 0.122014, -0.134403, 0.121795, -0.466671], [-0.13771, -0.097088, 0.086669, 0.09015, -0.07892, -0.560272, -0.128153, -0.709505, -0.078589, -0.059679, -0.081466, -0.15389, -0.1426, -0.019524, 0.050832, -0.222357, -0.079024, -0.368735, -0.14863, -0.036318, 0.092679, -0.000268, 0.08406, 0.103879, -0.21938, 0.164787, -0.046674, 0.09434, 0.043722, -0.14457, -0.043145, -0.052468], [0.063106, 0.049612, -0.02462, -0.446653, -0.040158, 0.314022, -0.132876, 0.517371, -0.082043, -0.167575, -0.24729, -0.006166, 0.118458, 0.066162, -0.260159, 0.295003, 0.032029, 0.132641, 0.066758, -0.14448, 0.211195, 0.197811, -0.067935, -0.069242, -0.173412, 0.227295, -0.056935, 0.12144, 0.12705, 0.152868, -0.121998, 0.067942], [-0.009283, -0.266176, -0.294697, -0.246976, -0.082641, -0.230191, -0.04534, -0.314062, -0.269115, -0.292132, 0.159154, 0.247713, 0.147727, -0.080157, -0.139828, -0.13512, -0.167051, 0.077522, -0.12965, -0.617726, 0.045397, -0.023091, 0.008944, 0.013441, -0.101972, -0.109538, 0.158719, -0.034221, -0.405424, -0.448367, -0.141969, -0.32344], [0.127669, -0.258472, 0.053387, 0.040833, 0.005796, 0.225835, -0.081467, -0.11042, -0.433731, 0.084794, -0.112175, -0.052272, -0.076212, 0.021479, -0.033426, 0.138989, -0.128577, 0.135005, -0.154895, -0.318311, 0.055823, -0.16655, 0.327721, -0.065271, -0.197436, 0.131136, -0.080985, -0.123636, 0.18958, -0.026481, -0.171458, -0.053858]], [0.024312, -0.156445, -0.018338, 0.132217, 0.206814, -0.150994, 0.038475, -0.130058, -0.260234, 0.030613, -0.302355, -0.051929, -0.446535, 0.16025, -0.176811, 0.053864, -0.049064, -0.02747, -0.09697, -0.346445, 0.053991, -0.050001, 0.094718, -0.041146, -0.361245, -0.185012, -0.041611, 0.256001, -0.277938, -0.144173, -0.205243, -0.064463]),
    ([[0.109067], [-0.085384], [-0.220672], [-0.164674], [-0.082498], [0.097751], [-0.036291], [0.208117], [-0.479258], [-0.117894], [-0.154601], [-0.07619], [0.343732], [-0.114068], [0.007601], [0.112889], [-0.173965], [0.215133], [0.207426], [-0.260358], [-0.153827], [-0.14112], [0.136317], [-0.14927], [-0.275148], [0.031466], [-0.011503], [-0.130572], [-0.261612], [0.404841], [-0.011928], [-0.228298]], [0.088609]),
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

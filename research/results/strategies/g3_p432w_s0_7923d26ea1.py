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
SEQ_WI = [[-0.288003, 0.253517, -0.391884, -0.04438, -0.495892, -0.161651, 0.130612, 0.103592, 0.497537, 0.200682, -0.772556, -0.308076, -1.072789, -0.060746, -0.624851, 0.391432, 0.433325, 0.152126, -0.81, -0.524806, -0.430507, 0.017424, -0.35498, 0.106959, -0.25397, -0.110312, 0.008768, 0.369767, -0.137851, -0.352113, -0.512176, -0.049224, 0.070679, -0.123854, -0.04536, 0.200648, 0.075289, -0.204239, 0.358996, -0.086984, -0.180276, -0.21749, -0.136431, 0.144163, -0.092727, -0.126285, 0.141021, -0.395612], [0.07768, -0.338685, 0.052687, 0.56759, 0.226716, 0.261324, 0.383228, 0.444118, 0.256784, -0.306198, -0.328555, -1.1547, 0.003626, -0.403347, 0.198227, -0.006467, -0.603567, 0.185837, -0.430403, -0.207613, -0.203474, -0.242092, 0.003348, -0.032019, 0.342954, -0.622755, 0.162971, -0.143764, -0.016218, -0.006657, -0.727121, -0.037579, -0.009428, -0.21215, 0.995114, 0.042823, 0.10173, -0.441785, 0.120825, -0.299627, -0.076099, -0.804249, -0.163921, 0.112006, -0.086303, -0.003717, -0.295832, 0.657397], [0.891689, -0.003313, -0.079395, -0.361858, 0.326073, -0.631391, 0.134418, 0.372305, 0.030293, -0.00929, 0.320666, -0.467516, 0.204178, -0.705878, 0.212271, 0.167764, 0.192002, 0.085686, -0.298744, 0.307757, 0.51695, -0.302075, -0.363632, -0.105341, -0.077331, 0.259895, -0.534702, 0.698133, 0.493316, 0.413881, -0.378936, 0.063207, 0.017597, 0.0626, -0.292677, -0.067033, 0.496635, 0.223269, -0.164107, 0.239631, 0.205302, 0.135427, -0.058449, -0.470097, 0.595098, -0.036109, 0.260622, -0.129228], [-0.334748, -0.140457, -0.199963, 0.561611, 0.197604, 0.126095, 0.861087, -0.095542, 0.059938, -0.104526, -0.132979, -0.213202, 0.03557, -0.603644, 0.066715, -0.214675, -0.075771, -0.226609, -0.480529, 0.015307, 0.651763, 0.41394, -0.272238, -0.036408, -0.270073, -0.40164, -0.157808, 0.415747, 0.091913, 0.466697, -0.766324, 0.628944, 0.009485, 0.248412, 0.155997, -0.198535, 0.564548, -0.21148, 0.096173, -0.024204, -0.151837, -0.148447, 0.390869, 0.025444, 0.315759, 0.20817, -0.326296, 0.070075], [-0.104953, 0.369368, -0.51479, -0.027282, 0.213475, 0.664559, 0.042539, -0.687948, -0.315507, -0.908611, 0.624008, -0.593433, -0.274168, 0.131811, 0.685074, 0.480354, -0.011054, 0.548415, -0.072634, 0.19443, 1.233973, -0.206729, -0.641119, 0.810704, 0.523757, -1.334613, 0.343495, -1.07349, 0.083253, -0.310101, -0.871072, -0.236127, 0.191362, -0.096575, -0.014874, -0.298256, 0.307536, -0.400641, -0.279207, 0.16578, -0.278629, -0.99883, -0.791375, 0.454276, -0.164376, -0.102291, -0.796514, 0.098517], [-0.218228, -0.088546, -0.387209, -0.364475, -0.955245, -0.670034, 0.495928, 0.425135, -0.352601, -0.40037, 0.065788, 0.040333, -0.315984, 0.889278, 0.157885, -1.099804, -0.146645, -1.72147, 0.225877, 0.708086, -0.430312, 0.068949, 0.276686, -0.279004, 0.586143, -0.059737, -0.235133, 0.456661, -0.461115, -0.383015, -0.089355, -0.462301, -0.257523, -1.667915, 0.043908, 0.048037, -0.430327, -0.175563, 0.426346, 0.388527, -0.437674, -0.040264, -0.034099, -0.12839, -0.857298, -0.276663, 0.672988, 0.455363], [-0.240428, 0.146617, 0.006822, 0.537679, 0.245762, -0.225356, 0.324803, -0.034693, -0.626094, 0.444587, -0.065429, 0.258115, -0.161573, 0.243801, -0.288258, 0.443643, 0.071116, 0.027256, -0.043263, -0.175314, -0.414012, -0.129532, -0.032432, -0.451177, 0.165562, 0.366025, 0.249098, 0.257082, -0.466553, 0.421935, -0.293402, -0.254486, 0.051141, -0.152685, -0.204137, -0.095592, 0.084283, 0.44876, -0.443363, -0.029035, 0.266459, 0.371732, 0.20534, -0.005399, -0.182684, -0.488373, -0.208586, 0.160663], [-0.019049, 0.160378, -0.059325, 0.371898, 0.244129, 0.254446, 0.461622, -0.088904, -0.916221, -0.247284, -0.423569, 0.043365, 0.1062, -0.094548, 0.023512, -0.133871, 0.214772, 0.104594, -0.01871, -0.192905, 0.067578, 0.034223, -0.170107, -0.154766, -0.061558, 0.423056, 0.157409, -0.122644, 0.20777, 0.272926, -0.310553, -0.306406, 0.180131, 0.030038, -0.570995, -0.01912, -0.216006, -0.026041, 0.206918, 0.138119, -0.052799, -0.048761, -0.062609, -0.047503, 0.052835, -0.218275, 0.011838, 0.077766], [-0.179317, 0.174124, -0.105403, 0.385062, 0.621759, 0.429603, 0.190542, 0.059637, -1.555827, -0.080176, -0.420264, 0.406106, 0.30346, -0.12008, -0.24689, -0.169762, -0.175828, -0.30679, -0.058555, -0.368925, 0.058048, -0.111322, -0.183264, 0.050332, 0.26575, 0.603418, 0.256145, 0.127255, -0.419758, 0.240683, -0.465079, -0.334544, 0.232339, -0.151875, -0.24272, -0.365388, -0.34764, -0.017908, 0.11299, 0.121853, -0.051114, 0.112137, -0.013348, -0.346388, -0.226389, 0.301704, 0.074103, -0.127205], [0.539344, -0.625719, -0.239007, 0.321561, 0.213452, 0.018192, 0.044259, -0.161203, -0.325214, -0.021449, -0.080877, 0.106823, -0.095277, 0.097492, -0.41208, -0.173446, 0.000894, -0.773025, 0.161767, 0.23851, -0.261224, -0.360543, 0.634439, 0.01659, 0.043666, 0.042628, -0.041598, -0.001677, -0.015818, 0.233784, 0.361408, 0.445539, -0.522732, 0.267631, -0.038561, 0.112077, 0.102945, 0.006493, 0.306895, -0.198583, -0.358859, -0.116096, -0.06167, 0.190603, -0.219583, 0.151883, -0.27486, -0.508379], [-0.361583, 0.293013, 0.029683, -0.184197, -0.149749, -0.282278, 0.290421, 0.072029, 0.40112, 0.162386, -0.45457, 0.027745, -0.059975, 0.116349, -0.1853, 0.370158, 0.297624, 0.19453, -0.243752, -0.25383, -0.359009, 0.482789, 0.352607, 0.361052, -0.560766, -0.437792, -0.109651, -0.575002, -0.107961, -0.581976, 0.100243, -0.134352, 0.061897, -0.236616, 0.429766, -0.127837, -0.092114, 0.181304, 0.302025, -0.100387, 0.022968, -0.016761, 0.017853, 0.276597, -0.173262, -0.083448, -0.121136, 0.186496], [-0.380416, 0.052122, -0.885625, 0.045728, -0.101938, -0.238868, 0.182557, -0.452399, 0.566627, 0.073481, -0.315771, 0.416053, 0.298545, -0.165139, 0.112672, -0.062137, -0.169758, 0.095817, -0.747377, -0.397896, -0.232514, -0.051705, -0.077694, -0.385941, -0.266098, 0.029983, -0.130613, -0.089115, -0.184299, -0.391316, -0.11499, -0.214532, -0.259677, -0.137604, 0.16481, -0.071442, 0.056376, 0.465214, -0.102541, 0.006113, 0.108099, 0.072346, -0.270386, 0.04739, 0.005924, -0.090439, -0.121228, 0.030672], [-0.337797, 0.159958, 0.643695, 0.394936, 0.099218, -0.357172, 0.16656, 0.034139, -0.198826, -0.330506, -0.108689, -0.418715, -0.198212, 0.056326, 0.001967, 0.334689, 0.376266, 0.459111, 0.238424, -0.365952, -0.603459, 0.261719, 0.247734, 0.236155, -0.122936, -0.15763, 0.11782, -0.167597, 0.472211, 0.378382, -0.029784, -0.020116, -0.132802, -0.239567, -0.081969, -0.202075, -0.205196, -0.09951, 0.003249, -0.017901, -0.027037, 0.063151, 0.111813, 0.123518, 0.075201, -0.081034, -0.073283, -0.206718]]
SEQ_BI = [0.017998, 0.39747, 0.325551, -0.393266, 0.081466, 0.216506, -0.020061, 0.192542, -0.53711, -0.120355, -0.255655, 0.167757, 0.19405, 0.034306, 0.234489, -0.160261, 0.48047, 0.80958, 0.544579, 0.338645, 0.740177, 1.236156, 1.01518, 0.815246, 1.273662, 0.517516, 0.565123, 0.388607, 0.673356, 0.414968, 0.467926, 0.539949, -0.422421, -0.017325, 0.172059, 0.249968, -0.22111, -0.374932, -0.363097, 0.140409, 0.384103, 0.039009, -0.193634, -0.336251, 0.114316, -0.336691, -0.404898, 0.264731]
SEQ_WH = [[0.085134, -0.019051, 0.243891, 0.068522, 0.317307, -0.25182, 0.414713, 0.628422, 1.208938, -0.221789, 0.205889, 0.152046, 0.148806, 0.658569, -0.06783, 0.5348, 0.520816, 0.053883, -0.378124, 0.951975, -0.596891, -0.433483, -0.653003, -0.070448, -0.503736, -0.044043, -0.426552, 0.020897, -0.084565, -0.242567, -0.659172, -0.961155, 0.645058, -0.292412, 0.236543, 0.023887, 0.569605, 0.367812, -0.526971, 0.203993, 0.311677, -0.281382, 0.208492, -0.035181, 0.247617, -0.260624, 0.299686, -0.372812], [0.377799, -0.341049, 0.862756, -0.123517, 0.302168, 0.409043, -0.707059, -0.134013, -0.994074, 0.339944, 0.073306, 0.756679, 0.587927, -0.569128, -0.176774, -0.047331, -0.303686, 0.417476, 0.432314, 0.577147, 0.303697, 0.081627, 0.842462, -0.200973, 0.524372, -0.347867, 0.558121, 0.152399, -0.493336, -0.067886, -0.053942, 0.384306, -0.149935, 0.527805, 0.194732, -0.625352, 0.044148, -0.065528, 0.313778, -0.224482, -0.32863, 0.519803, -0.133102, -0.576182, -0.118263, -0.704908, 0.103274, -0.086408], [-0.036758, -0.077957, 0.055769, -0.434374, -0.013968, 0.348187, 0.022429, 0.020612, 0.240386, 0.525027, -0.668024, 0.302715, 0.261323, -0.602195, 0.34692, -0.401908, -0.854789, 0.417508, 0.519316, 0.311306, -0.640151, 0.059221, -0.400669, 0.729307, 0.759109, 0.192756, 0.841527, 1.01994, 0.079907, 0.233859, -0.462603, 0.373961, -0.12145, 1.006841, 0.515206, 0.323442, 0.742652, -0.357462, 0.766609, 0.92244, 0.370365, 0.011111, 0.070153, -0.009273, -0.627686, -0.170571, -0.30589, -0.067235], [-0.534166, -0.146169, -0.252617, 0.082472, -0.695002, -0.514087, -0.192856, -0.913163, 0.074676, -0.357753, -1.151075, -0.846899, -0.492735, -0.029969, -0.311206, -0.295866, 0.274422, 0.067855, -0.028939, -0.072324, -0.482378, -0.295305, 0.568125, -0.281434, -0.109668, -0.180478, 0.380782, -0.112956, -0.442413, 0.754036, -0.369817, 0.228775, -0.29378, -0.49846, 0.974851, 0.704002, -0.34963, -0.518392, -0.384766, 0.362881, 0.43973, -0.010172, -0.525701, -0.01298, -0.618258, -0.357307, -0.007443, 0.075267], [0.293185, -0.054984, -0.007135, 0.251712, -0.297385, 0.409269, 0.059265, -0.107022, 0.350825, 0.358585, -0.575959, 0.267437, 0.532409, 0.221172, 0.05434, 0.693416, 0.531088, 0.398037, 0.192925, 0.300653, -0.469294, 0.2686, -0.209976, -0.682314, -0.353826, -0.69402, -0.686224, -0.31667, -0.580822, -0.111577, 0.250312, -0.591978, 0.255335, 0.153381, -0.310989, 0.053195, 0.138823, 0.692225, 0.407749, -0.080398, 0.112029, 0.168466, 0.050682, -0.25627, 0.289021, 0.008524, -0.099096, 0.345237], [0.167939, 0.333774, -0.037309, 0.027573, 0.161713, 0.230735, 0.269365, 0.169628, 0.727006, 0.256609, 0.065147, 0.339663, -0.235616, -0.099016, 0.067986, 0.129155, -0.603789, -0.135838, -0.658552, 0.053911, -1.040021, 0.2199, -0.488846, -0.265214, -0.974427, -0.566314, -0.611643, 0.189959, -0.809652, -0.975271, -0.71192, -0.899098, 0.418339, 0.115466, -0.036073, -0.420598, 0.147628, 0.704362, -0.009463, -0.321835, 0.572972, -0.073917, -0.011797, 0.065071, 0.004156, 0.592503, 0.254704, -0.063399], [-0.194178, -1.060007, -0.027143, 0.584628, 0.223604, -0.773117, 0.661148, -0.467386, -0.290456, -0.164943, -0.343235, 0.611518, -0.057093, -1.034877, -0.333466, -0.112479, -1.346974, -0.284472, 0.148783, -0.21534, -0.591913, -0.650476, 0.276906, -0.49148, 0.565929, 0.446944, 0.445539, 0.107961, 0.094041, -0.303873, -0.862413, -0.554684, -0.167532, 0.149459, -0.7417, -0.242146, -0.402964, -0.227705, 0.233926, -0.007745, -0.404151, -0.307751, -0.089962, 0.145105, -0.168236, -0.382035, 0.051179, 0.023937], [0.326823, 0.275295, -0.257337, 0.406369, -0.486228, -0.3502, -0.081156, 0.221568, -0.014823, 0.030028, 0.412622, -1.135558, -0.554214, 0.76728, 0.039846, -0.172999, -0.535039, 0.774006, -0.120309, 0.364797, -0.204732, -0.350118, -0.334649, 0.225559, 0.345684, 0.57428, 0.440367, 0.518713, 0.480585, -0.117504, 0.532247, -0.227001, -0.286725, 0.023565, -0.194892, -0.02551, 0.59654, -0.167644, -0.641758, 0.43988, 0.639125, 0.248373, 0.2578, -0.308806, -0.640262, 0.572196, 0.065629, -0.353849], [0.093952, 0.078391, -0.746516, -0.211259, -0.718756, -0.439448, 0.382458, 0.921605, 0.598791, -0.147571, -0.382103, -0.797672, -0.828672, 1.179847, 0.503845, 0.68697, 0.780287, 0.850524, -0.074664, -0.303521, 0.033232, 0.513264, -0.053377, 0.17255, 0.398134, -0.446904, -0.088213, 0.277741, -0.079901, 0.271224, 0.701262, 0.95016, 0.55192, -0.549244, -0.227635, 0.678537, -0.309633, -0.422688, -0.714115, 0.151272, 0.568556, -0.447744, 0.301185, -0.312905, 0.114984, 0.692362, -0.17248, -0.277154], [0.796546, -0.369173, 0.042075, 0.250954, -0.061184, 0.249265, -0.217484, -0.219134, -0.410176, 0.627706, 0.322763, 0.677503, 0.259424, -0.466853, 0.238347, -0.218525, 0.294873, -0.284729, -0.436508, -0.265227, -0.028479, 0.615372, 0.309423, -0.692875, 1.14212, -0.436969, 0.083534, -0.106146, -0.32032, -0.063088, 0.261519, 0.396486, -0.515782, 0.607645, 0.330287, -0.218605, -0.043682, 0.200796, 0.524535, -0.496791, 0.126647, 0.659676, 0.540809, 0.789505, -0.050112, -0.263182, 0.478508, 0.142915], [0.525375, -0.05612, -0.918999, 0.116793, 0.976236, 0.498926, 0.699852, 0.669511, -0.84576, 0.594848, 0.485544, 0.362966, -0.208703, 0.364176, 0.500093, -0.26254, -0.212068, -0.331086, 0.501386, 0.111584, 0.636692, -0.167492, 0.382464, -0.185361, -0.243342, -0.505584, 0.815319, 0.468908, 0.021714, -0.768003, 0.810345, -0.264562, 0.163465, 0.044054, -0.337084, -0.080303, -0.464714, -0.221688, 0.552055, 0.301123, -0.20132, 0.596059, 0.346838, 0.210976, -0.114023, -0.060566, 0.208349, -0.362191], [-0.169614, -0.235783, 0.279355, 0.896173, 0.276223, -0.632437, 0.554823, 0.002031, 0.770634, 0.501967, 0.390495, 0.367568, 0.101172, 0.228936, -0.371949, 0.383942, 0.152651, -0.879701, 0.347888, -0.609043, -0.689664, -0.435277, 0.056104, -1.011201, -0.44956, -0.364322, -0.587693, -0.144524, 0.110014, -0.591741, -1.152563, -0.719896, 0.095225, 0.163278, -0.021994, -0.513325, 0.063611, 0.232839, -0.031547, 0.250141, 0.244689, 0.201059, -0.004564, 0.641795, -0.115652, 0.199397, 0.37337, -0.005405], [0.064658, 0.21012, -0.110787, -0.694503, -0.294238, -0.382693, -0.131959, 0.20227, 0.204994, -0.234509, 0.259241, 0.064898, 0.325132, 0.125809, 0.183918, 0.176296, 1.079584, 0.916016, -0.232035, 0.508788, -0.057981, 1.274157, 0.021903, 0.748226, 0.342673, -0.402158, 0.216309, -0.094851, 0.047669, -0.053196, 0.048798, -0.138401, 0.267211, 0.233456, -0.018013, 0.185108, 0.191659, 0.548334, -0.311378, -0.336784, -0.190648, -0.02435, -0.350821, -0.325193, 0.079476, -0.239529, -0.127846, -0.542061], [-0.611805, 0.216843, -0.199495, 0.981377, -0.462922, 0.473308, 0.536271, 0.255302, 0.743923, 0.704192, -0.731088, -0.390728, -0.063955, 0.490634, 1.164282, 0.132289, -0.023689, 0.800279, 0.180064, -1.17154, -0.323991, 0.551143, 0.186952, 0.290493, -0.976952, 0.064884, 0.427266, 0.194633, -0.169403, 0.245573, 0.625337, -0.147051, -0.292175, -0.309405, -0.008147, 0.145439, -0.128441, 0.359316, 0.06718, 0.153034, 0.787222, 0.342643, 0.275548, 0.583408, -0.04855, 0.487288, -0.209733, 0.859949], [-1e-05, -0.487575, -0.444939, 0.188208, -0.136525, 0.192393, -0.04991, -0.206378, 0.214655, 0.379395, 0.170387, 0.190179, 0.053725, 0.00836, 0.295055, -0.22744, -0.049272, -0.577246, -0.320973, -0.144975, 0.113151, -0.581974, -0.407385, -0.712872, -0.779095, -0.579599, -1.216783, 0.057859, -0.225965, 0.200208, -0.562209, 0.223661, 0.155773, 0.067228, 0.319685, 0.183285, -0.328712, 0.170881, 0.034878, 0.190275, 0.283472, -0.031387, 0.701099, 0.264982, -0.246532, 0.169355, 1.019038, 0.023867], [0.333164, -0.328586, -0.397809, -0.446076, -0.619703, 0.184369, 0.411636, 0.394193, 0.509854, 0.013196, 0.365373, -0.174877, 0.058863, 0.369438, 0.628635, -0.1997, 0.239114, 0.333988, -0.015923, 0.184592, 0.52453, -0.86571, 0.019672, 0.401077, 0.503481, 1.047858, 0.09499, 0.521432, 0.216036, 0.850882, 0.101093, 0.949501, -0.671681, 0.348182, 0.385465, -0.055807, -0.34565, 0.262101, -0.06358, -0.505256, 0.511849, -0.002155, 0.150731, -0.069994, 0.042557, 0.444452, 0.232316, 0.408413]]
SEQ_BH = [-0.239219, 0.138167, 0.065553, -0.449434, -0.033732, 0.393557, -0.243043, 0.20416, -0.559557, -0.195006, 0.142359, 0.273666, 0.304446, -0.067692, 0.196015, -0.287826, 0.332524, 0.89489, 0.40695, 0.497873, 0.456221, 0.992865, 0.731016, 0.573527, 1.088231, 0.554781, 0.852454, 0.475982, 0.902102, 0.525304, 0.589152, 0.702794, 0.038674, 0.19533, -0.037085, -0.128568, -0.325832, -0.290351, 0.141457, 0.210802, 0.274953, 0.324457, -0.077229, -0.312342, 0.341013, 0.101041, -0.026583, -0.08557]
SEQ_HEAD = [
    ([[0.100249, -0.712426, 0.233518, -0.001344, 0.182289, -0.292292, 0.230497, -0.014703, -0.021694, -0.245911, 0.273894, -0.007117, -0.046486, 0.102724, -0.227955, -0.075478, 0.082835, -0.048742, 0.151301, 0.242786, -0.10407, -0.080182, -0.110532, 0.276361, 0.05683, -0.221824, 0.322928, -0.140841, 0.002921, -0.127785, -0.026348, -0.154638, -0.191092, -0.095301, -0.15773, 0.05844, -0.046486, -0.087002, 0.101745, 0.075427, 0.225789, 0.09195, -0.081646, -0.126701, 0.112236, 0.01649, -0.012955, -0.118633, 0.042753, -0.063593, 0.305351, -0.022932, -0.210753, 0.068399, -0.060126, 0.212599, -0.262612, -0.126199, -0.041762, 0.149292, 0.295713, -0.095985, -0.081825, -0.101842], [0.039967, -0.275828, 0.083237, -0.013503, -0.081423, -0.211886, 0.175821, -0.079163, 0.089039, -0.183506, 0.234125, -0.003213, 0.121306, -0.042956, -0.117638, 0.020505, -0.008201, 0.139213, 0.040169, -0.065742, -0.071238, 0.020535, 0.10185, -0.072397, -0.086843, -0.085094, -0.007336, 0.090548, -0.082312, -0.094132, -0.007036, -0.243232, 0.063805, -0.182763, 0.160138, -0.186925, -0.212938, 0.127761, -0.079036, 0.052491, 0.094158, 0.032935, 0.136122, -0.127852, -0.080862, -0.167848, 0.093402, -0.169579, 0.081568, 0.041275, 0.327452, 0.371883, -0.18047, -0.126081, 0.277211, -0.018024, 0.010128, -0.105371, -0.056484, 0.280027, -0.094282, 0.035462, -0.068362, -0.057284], [0.1515, -0.118197, 0.012586, 0.014272, -0.074042, -0.194808, 0.22904, -0.079804, 0.118035, -0.133956, 0.214263, -0.151818, 0.137832, 0.012479, -0.002642, 0.026779, -0.184224, 0.192072, 0.024366, 0.07233, 0.07869, -0.138954, 0.121924, -0.13758, -0.128268, 0.015997, -0.141988, 0.194607, 0.017177, -0.189344, -0.143009, -0.175075, 0.111378, 0.001045, 0.024698, -0.295214, 0.023841, 0.034253, -0.07842, -0.197526, 0.217902, -0.085909, 0.085382, 0.095417, -0.16248, -0.137159, 0.039024, -0.139196, -0.038836, -0.140939, 0.00344, 0.224441, -0.175746, -0.193616, 0.065113, -0.262726, 0.05822, 0.122064, -0.110994, 0.064331, -0.181479, 0.043638, -0.081448, -0.031316], [0.025582, 0.009345, -0.363388, -0.02775, -0.296998, 0.418179, -0.187852, 0.106044, 0.005956, 0.060254, -0.138213, 0.08288, 0.208857, 0.08745, -0.013134, 0.140935, 0.271505, -0.24768, 0.190449, -0.243437, 0.202961, -0.057599, 0.084771, -0.1398, 0.367669, 0.104108, 0.041627, -0.143106, 0.167513, 0.110438, -0.234717, 0.171179, 0.250826, -0.081957, 0.093926, 0.07733, 0.296865, -0.099445, -0.050931, -0.084688, -0.034021, -0.230542, -0.298498, -0.052106, 0.025978, 0.010956, -0.192769, -0.014668, -0.009279, 0.074725, -0.182911, -0.140127, -0.163677, -0.052182, -0.014024, 0.055968, 0.243362, 0.025166, 0.283759, -0.097478, -0.245951, 0.250786, 0.180953, 0.32264], [0.072578, 0.219156, -0.366683, -0.088397, 0.175522, 0.079605, 0.109811, 0.197238, 0.343266, 0.151133, -0.126383, 0.121012, 0.371859, 0.408205, 0.084771, -0.032149, -0.067309, 0.062289, 0.417746, 0.172951, 0.388758, -0.117938, 0.059774, -0.023439, 0.126948, -0.045777, -0.172553, -0.323434, -0.063226, -0.322547, -0.591152, 0.278967, 0.151257, -0.064244, 0.016165, 0.099109, -0.031815, 0.458269, 0.228205, 0.18823, -0.115668, -0.262292, -0.158813, 0.104219, -0.239027, -0.121551, 0.124232, 0.080064, 0.2079, 0.005233, -0.256218, -0.343627, -0.22225, 0.106399, -0.523186, -0.169595, -0.125172, 0.268972, -0.082767, -0.107584, -0.503667, 0.274889, 0.110269, 0.248681], [-0.267977, 0.115937, 0.078109, 0.067708, -0.086978, -0.005945, -0.173551, 0.171677, -0.002438, 0.032982, -0.02475, -0.145778, -0.128852, -0.315984, 0.099099, 0.083818, -0.026211, 0.07981, -0.236745, 0.002411, 0.124533, -0.035509, -0.0667, -0.194333, -0.026553, 0.095914, 0.049737, 0.076019, -0.036668, 0.16358, 0.008728, -0.05798, 0.221038, 0.09017, 0.117378, -0.025634, 0.21721, -0.025038, -0.067732, -0.196636, -0.012325, 0.029442, 0.221063, 0.099515, 0.012136, -0.06975, -0.223744, 0.153454, 0.105388, 0.068207, -0.198877, 0.113053, 0.140969, 0.04798, 0.261489, -0.1796, 0.011541, -0.034497, -0.057861, 0.021252, -0.07566, 0.00134, -0.026222, 0.080865], [-0.171922, 0.121762, 0.148158, -0.251543, 0.075024, -0.162141, 0.051708, 0.302096, 0.00436, 0.086492, 0.09174, 0.219958, -0.052402, 0.288253, -0.060417, 0.251272, 0.159041, -0.326495, -0.105388, 0.509753, -0.077733, -0.15508, 0.144792, 0.222481, 0.036513, 0.005465, -0.223988, 0.10798, -0.172868, -0.053945, 0.059287, -0.025806, 0.019322, -0.075125, -0.175876, 0.032436, -0.41356, 0.124482, 0.299132, 0.024713, -0.153926, -0.268692, 0.037425, -0.134611, 0.095887, 0.031107, 0.212887, -0.381461, 0.129761, 0.246785, 0.245801, -0.028843, -0.233328, 0.010908, -0.126413, -0.367175, -0.288635, -0.124014, -0.024885, 0.100429, 0.119021, -0.232261, -0.267708, -0.342704], [-0.025875, 0.008096, -0.151172, 0.133543, 0.119522, 0.05312, 0.041195, 0.007956, -0.059654, 0.173822, -0.097687, -0.063512, -0.118696, 0.119688, -0.033321, 0.044895, 0.078034, 0.084789, -0.037463, -0.084587, -0.084668, -0.014341, -0.213509, -0.075356, -0.18252, 0.113642, 0.040777, 0.168544, -0.195857, 0.119201, 0.190695, -0.06687, 0.076162, 0.157698, 0.09899, -0.114813, -0.077812, 0.011544, 0.002372, -0.186099, 0.034632, 0.031675, 0.04288, -0.101244, -0.093502, -0.157217, 0.075535, 0.026053, -0.378732, -0.016888, 0.012715, 0.159871, -0.042143, -0.150543, 0.181174, -0.085607, -0.142991, -0.121171, -0.173628, 0.044716, 0.0462, -0.195819, -0.088961, -0.054168], [-0.044463, 0.21956, -0.153284, -0.708496, -0.038906, -0.135355, 0.141165, -0.046423, 0.181442, -0.274488, 0.079317, 0.47295, 0.333276, -0.113415, -0.220534, 0.13601, -0.217507, -0.043189, 0.108403, -0.111892, 0.194446, 0.041942, 0.15542, -0.067055, -0.264412, 0.13458, -0.198398, 0.252454, -0.545077, -0.129989, -0.050268, -0.168424, -0.187052, -0.139466, 0.239857, -0.238852, 0.514802, 0.196072, 0.223, -0.148084, 0.17401, 0.048392, 0.22522, -0.221169, -0.228562, -0.291682, -0.179925, 0.297397, -0.024402, -0.041787, 0.048922, -0.163159, -0.156049, -0.050824, -0.040854, 0.283709, -0.051345, 0.035415, 0.136854, -0.162869, -0.190249, -0.380392, 0.245687, 0.40443], [-0.515488, -0.263628, -0.014549, 0.06983, -0.154953, 0.00607, 0.049409, -0.304601, -0.132306, 0.073457, -0.068732, 0.125375, -0.156308, -0.034888, 0.007978, -0.357005, 0.311643, -0.110584, -0.159085, -0.020825, 0.248593, -0.194263, -0.247549, -0.12358, -0.112507, -0.173107, -0.180282, 0.034844, -0.118639, 0.069839, 0.273577, -0.121543, 0.004984, -0.064467, -0.226386, -0.420786, 0.058966, 0.144929, -0.018613, 0.006279, -0.322495, -0.33836, -0.023559, -0.042357, 0.243113, 0.01318, -0.176539, 0.333942, 0.153867, -0.168178, -0.029296, 0.245247, -0.205871, 0.152592, 0.03065, 0.011931, -0.051751, 0.018905, -0.026695, 0.107955, -0.287453, 0.049407, 0.138483, -0.015152], [0.159387, -0.013711, 0.119921, -0.005719, 0.134772, -0.383033, 0.161746, 0.183267, -0.216431, -0.087098, -0.190456, 0.20103, -0.205693, -0.05492, -0.034203, -0.019599, 0.297888, -0.066769, 0.072674, -0.004067, 0.044667, -0.092632, 0.130125, 0.017039, 0.04024, 0.008202, 0.131939, -0.14281, 0.032739, 0.292961, 0.027649, 0.074614, 0.006716, 0.214196, 0.050367, -0.107542, -0.113765, 0.108628, 0.004356, -0.001284, -0.077213, 0.15101, 0.034391, -0.036463, 0.005088, 0.043751, -0.216174, -0.027117, 0.20275, -0.165232, -0.099044, 0.34383, -0.035947, -0.028339, 0.063272, 0.078348, 0.074494, -0.302148, 0.097229, -0.022175, 0.005542, -0.019956, -0.015677, -0.056299], [0.403966, 0.089634, 0.07875, -0.279339, 0.032091, 0.025496, 0.23942, -0.215245, 0.135003, -0.518873, 0.019106, 0.344025, 0.042364, -0.168062, 0.25199, -0.652128, -0.175173, 0.180997, 0.055918, 0.345065, 0.45509, 0.472269, 0.097114, -0.237065, 0.006191, 0.097246, -0.015139, 0.091096, -0.020314, -0.040452, -0.264713, -0.564221, 0.02002, -0.400193, 0.006203, -0.202033, 0.132443, 0.083924, 0.10014, 0.13007, 0.682971, 0.374828, 0.052605, -0.129694, -0.308362, 0.214011, 0.391823, -0.143862, 0.063266, -0.320239, 0.109919, -0.368793, -0.457869, -0.197762, 0.047322, -0.060002, 0.004627, 0.145894, -0.108919, 0.480546, -0.141308, -0.359989, 0.039172, 0.272902], [0.075429, 0.100964, 0.019899, -0.02334, 0.084564, 0.071585, 0.097559, 0.217232, -0.168405, -0.033746, 0.242953, 0.680975, 0.13626, -0.131944, 0.005939, 0.157424, 0.305093, 0.109285, -0.158411, -0.220655, -0.113633, -0.039403, 0.021507, -0.057108, -0.161739, 0.157478, -0.0579, 0.140045, -0.023988, -0.02907, -0.085302, 0.01129, 0.123185, 0.019261, -0.263338, -0.054585, -0.269818, -0.057492, 0.094183, -0.090145, -0.035973, 0.177804, 0.121979, 0.182338, -0.022921, 0.216486, 0.001896, 0.189935, 0.199828, -0.045883, -0.003143, 0.016786, 0.124113, -0.04946, -0.075179, 0.122842, -0.051795, 0.03718, 0.03044, 0.302854, -0.122505, 0.272137, 0.03504, -0.058032], [-0.312632, -0.029698, -0.115822, 0.315177, -0.156675, -0.004281, -0.056489, 0.1339, 0.123999, -0.119109, 0.118828, 0.166854, 0.084408, 0.51689, 0.109162, 0.23072, 0.031967, 0.026803, 0.01602, 0.039396, -0.268912, -0.236312, -0.018022, 0.161698, -0.067204, -0.035294, -0.004158, -0.111249, -0.022617, -0.273176, -0.183483, 0.00047, -0.069204, 0.098427, 0.095242, 0.043456, -0.023456, -0.144017, -0.159631, -0.21916, 0.129115, 0.229478, -0.10804, 0.242959, -0.124986, 0.224017, 0.219393, 0.100536, 0.117693, 0.171387, -0.022836, -0.143294, -0.033981, -0.00517, -0.028052, 0.082633, -0.062496, 0.080763, -0.168473, 0.600045, -0.022282, 0.282771, -0.176479, -0.11065], [0.050366, 0.112879, -0.017548, 0.137021, 0.173901, 0.122487, -0.179036, 0.083795, 0.038958, -0.316879, -0.058028, -0.150799, -0.164905, 0.073415, 0.092183, -0.098482, 0.195206, -0.51211, -0.181419, -0.302486, 0.213528, -0.35309, 0.062106, -0.269817, 0.126353, -0.026797, -0.214385, 0.036636, -0.564565, 0.049527, 0.04904, -0.041625, -0.054515, -0.013744, 0.052427, 0.19701, 0.256635, -0.134398, 0.267953, -0.363889, 0.102436, -0.016438, 0.073975, -0.040116, 0.169771, -0.110498, -0.124787, 0.015847, 0.259806, 0.082585, -0.052991, -0.154471, 0.019778, -0.419226, 0.104151, 0.546739, 0.12189, -0.230837, 0.424195, 0.129892, -0.027331, 0.018307, 0.094165, 0.063667], [-0.145196, -0.098723, 0.352896, 0.060152, 0.084633, -0.102057, 0.234442, 0.119035, 0.070418, -0.219475, -0.357045, -0.230311, 0.072285, -0.011235, -0.073408, 0.267008, -0.249791, -0.071622, 0.061544, -0.061992, 0.091299, -0.392579, -0.231844, 0.195442, -0.068747, -0.510976, 0.11656, -0.085749, -0.431882, -0.02015, -0.006109, -0.065386, -0.175286, 0.187957, 0.173398, 0.152726, -0.354752, -0.224085, -0.145234, -0.019107, -0.060337, -0.125205, -0.056939, -0.192024, -0.163138, -0.19291, -0.123294, -0.011291, -0.156024, -0.100579, 0.178345, 0.317267, 0.07121, 0.288488, 0.040244, 0.076429, 0.231957, 0.139716, 0.092444, -0.260873, 0.194409, 0.357718, 0.048184, -0.085938], [-0.14168, 0.059025, -0.250911, -0.411042, -0.124087, 0.073101, 0.280608, -0.199732, -0.109676, -0.229338, -0.031884, -0.031484, 0.329449, -0.025619, -0.049537, -0.08378, -0.047917, 0.608594, 0.08867, 0.122593, 0.249547, 0.253441, -0.22656, 0.419729, 0.038542, -0.34514, 0.185397, 0.021116, 0.161298, -0.139012, -0.03851, -0.215088, 0.240344, -0.17888, -0.400804, 0.176001, -0.153177, 0.048036, -0.488057, 0.150172, 0.083617, 0.247243, -0.143104, 0.168149, 0.136916, 0.026486, -0.143174, 0.053463, -0.387027, -0.271027, -0.027455, 0.005759, 0.024372, 0.364274, 0.008055, -0.043232, -0.038417, 0.007621, -0.319257, -0.17634, -0.246627, -0.152716, 0.06378, 0.121847], [0.190981, 0.279732, -0.157105, 0.029965, -0.15937, 0.071461, 0.244037, -0.083322, 0.102223, -0.217666, -0.246357, 0.020594, -0.000115, 0.00277, -0.195435, -0.054662, 0.140049, 0.221845, -0.011287, -0.136127, -0.197344, -0.058417, 0.103934, 0.366668, 0.090467, -0.229201, 0.488317, 0.008641, -0.108133, -0.098507, 0.168636, -0.068286, 0.007828, -0.299361, 0.215581, -0.280282, 0.153318, -0.085834, 0.293472, -0.096096, 0.061505, -0.014952, -0.024655, 0.054922, 0.04959, -0.233068, -0.165148, -0.018347, -0.068945, 0.066906, 0.072946, -0.146871, -0.105369, -0.113678, 0.061013, -0.011311, 0.209483, -0.136775, 0.133267, -0.063512, 0.006274, 0.187587, 0.070137, 0.280369], [0.001161, -0.135893, -0.070548, 0.079534, -0.000857, -0.130545, 0.049442, 0.183325, -0.09914, 0.224097, 0.071268, -0.124793, -0.025154, 0.149524, 0.11992, -0.005851, -0.106029, 0.04515, -0.019836, 0.095537, -0.019929, -0.313438, -0.018923, 0.141102, -0.115585, -0.169784, 0.185352, -0.010419, 0.106501, -0.157944, 0.019639, -0.155446, -0.090403, 0.06303, -0.038285, 0.054108, -0.069917, 0.049606, -0.314374, -0.029866, 0.238777, -0.22892, -0.019136, -0.030775, -0.051775, 0.217484, 0.062727, -0.107936, -0.02746, -0.058852, -0.103788, -0.173296, 0.067751, 0.183432, 0.01652, -0.188196, 0.198171, -0.180623, -0.044993, -0.099016, -0.065677, -0.219969, -0.070337, -0.022709], [0.11961, 0.119581, -0.030563, 0.024862, 0.073647, 0.220024, 0.132576, 0.298986, -0.054224, 0.12408, -0.323435, 0.581632, 0.047011, -0.046402, -0.370362, -0.315089, -0.17781, -0.083365, 0.269601, -0.350236, 0.097019, -0.024578, 0.068503, 0.128477, -0.053981, -0.235877, -0.187294, 0.064445, 0.130564, -0.218823, -0.011558, 0.102191, 0.28276, -0.086543, -0.252868, 0.140782, -0.203149, -0.122082, 0.141305, 0.134209, -0.165057, -0.302957, 0.542281, 0.162671, -0.42363, -0.250982, 0.383597, 0.10043, 0.196609, -0.069014, 0.296609, 0.175973, -0.259883, 0.395325, -0.190273, -0.512322, -0.178061, 0.286098, -0.010221, -0.219884, -0.282605, -0.294196, 0.171199, 0.097601], [-0.075294, 0.055524, 0.386522, -0.082261, -0.214827, -0.2162, -0.083271, -0.223507, 0.365648, -0.052405, -0.107547, -0.403245, -0.29419, -0.079082, 0.051168, -0.025755, -0.279928, 0.026987, -0.240203, -0.108732, -0.071312, 0.171108, -0.078532, -0.136184, -0.142339, 0.220344, -0.054066, 0.412709, 0.107826, 0.157566, 0.147504, -0.295026, -0.194455, 0.110866, -0.060118, 0.070471, 0.371992, -0.080819, 0.037822, 0.369012, 0.092959, 0.249849, -0.17674, 0.521438, -0.009425, 0.22527, 0.010387, 0.334471, 0.0292, -0.109141, -0.251646, -0.182548, 0.081171, -0.14877, -0.064212, -0.144904, -0.354342, -0.222414, -0.317442, -0.152053, 0.334131, -0.263568, 0.302188, 0.078242], [0.049407, 0.005003, 0.090491, 0.336792, -0.058873, -0.115003, -0.077708, -0.10122, 0.307504, 0.078868, -0.217622, 0.191619, -0.122807, 0.025532, 0.113604, -0.056738, -0.066144, -0.358001, 0.374106, -0.038377, -0.063855, 0.202377, 0.874231, 0.096214, -0.205541, 0.022738, 0.274112, -0.008696, 0.315657, -0.027104, 0.018546, -0.032292, -0.132178, 0.286863, -0.114417, 0.046014, -0.196915, 0.018579, 0.020981, -0.191175, 0.09975, -0.054875, -0.030926, 0.655077, 0.124218, 0.110368, -0.200632, 0.315722, -0.564145, -0.442623, -0.058584, 0.045443, 0.22652, -0.173113, -0.073645, -0.050506, 0.131817, 0.092516, -0.322529, 0.153702, -0.047608, 0.122162, 0.085841, 0.280915], [0.406047, 0.206914, -0.167547, 0.345097, 0.066598, 0.151411, 0.25596, -0.032555, 0.179506, 0.292956, 0.148899, -0.004809, 0.017948, 0.010103, 0.210016, -0.072744, 0.198112, -0.064247, 0.333122, 0.40546, 0.139505, 0.532458, 0.118524, -0.001339, -0.331413, 0.131356, 0.08527, -0.121982, -0.08463, -0.181253, 0.13846, 0.35397, -0.114652, 0.252484, 0.430145, 0.086459, -0.053837, -0.049237, 0.492092, 0.083465, 0.478085, 0.31104, -0.054654, -0.320066, -0.146927, 0.015561, -0.076076, 0.075028, -0.248198, -0.153301, 0.166342, -0.015532, 0.201457, 0.050537, 0.018523, -0.036845, -0.065256, 0.524953, 0.045858, 0.027986, 0.469525, -0.215512, 0.755423, 0.151375], [-0.102721, 0.071992, 0.11668, 0.169197, 0.083876, -0.14095, 0.058178, -0.553193, 0.151484, -0.016534, 0.02351, -0.034597, -0.170167, -0.482078, 0.173217, -0.153424, 0.124819, 0.004574, -0.091891, -0.113653, 0.000514, -0.033618, 0.156756, -0.065282, 0.014081, -0.115398, -0.081136, -0.233187, 0.041631, 0.139328, -0.033251, -0.062499, -0.25661, -0.27355, -0.465364, -0.222404, -0.109697, 0.302558, 0.491245, -0.007964, -0.203527, -0.342631, 0.51713, -0.077934, 0.089763, 0.100799, 0.155179, -0.483606, -0.149368, 0.05375, 0.172065, 0.136491, -0.127886, 0.042198, 0.284621, 0.003059, 0.000962, 0.074204, 0.2091, 0.254226, -0.17522, -0.081144, 0.182852, -0.290392], [0.176518, 0.187725, 0.020878, -0.085423, 0.094261, 0.207516, -0.096884, -0.120348, -0.016428, -0.160456, -0.057024, -0.530571, -0.17966, -0.04748, -0.42118, -0.266891, -0.028646, -0.065448, -0.180423, 0.014557, 0.104965, 0.248846, 0.279847, -0.251814, -0.050557, -0.51377, 0.173421, -0.197648, -0.132551, 0.21074, 0.197575, 0.013599, 0.142597, -0.164397, -0.193333, -0.411249, -0.161966, -0.143244, 0.247186, -0.071087, -0.084654, 0.179118, -0.10465, -0.178059, -0.216478, -0.053774, 0.169542, -0.53369, -0.01606, 0.098261, -0.216428, 0.386481, -0.547832, -0.062609, 0.117625, -0.054036, 0.192653, 0.026156, 0.255599, 0.004057, -0.357986, -0.15778, 0.08844, 0.432156], [-0.308791, 0.035967, 0.069741, 0.226063, 0.09678, 0.003882, -0.120521, 0.090581, -0.194212, 0.041204, -0.179268, -0.315165, -0.03071, 0.057185, -0.217774, 0.213659, -0.083391, -0.139698, -0.448216, 0.071524, 0.232023, 0.147885, -0.373342, -0.552889, 0.14555, -0.333572, -0.07768, 0.170457, -0.005201, -0.118122, -0.21507, -0.039848, -0.36409, 0.228059, 0.233028, 0.07426, 0.160775, 0.023808, -0.476169, -0.05549, -0.139176, 0.062786, -0.185678, 0.156863, 0.188845, -0.274913, -0.097126, 0.447264, -0.168079, 0.019905, -0.155467, 0.064006, -0.128999, -0.022166, -0.007415, 0.080933, 0.027351, -0.483269, 0.232498, 0.10185, -0.264306, 0.110252, -0.350824, 0.291594], [-0.044428, 0.280898, 0.07649, 0.506567, -0.034218, 0.128238, -0.001498, -0.006833, 0.149228, 0.2005, -0.251717, 0.156122, 0.075319, -0.138202, 0.08679, 0.058617, 0.068262, 0.232886, 0.060242, 0.235252, 0.020238, 0.231558, -0.091288, 0.583574, -0.274282, 0.103874, -0.082677, -0.16996, 0.113011, -0.111793, 0.091461, 0.276046, 0.166797, 0.132141, 0.059928, -0.1782, 0.159124, 0.357312, 0.463674, 0.122913, -0.078498, 0.328413, 0.185222, -0.260458, 0.118981, -0.122009, -0.048986, -0.278518, 0.423309, 0.072023, -0.203408, -0.06049, 0.128061, 0.468008, 0.183622, 0.36017, 0.01079, 0.305594, -0.036298, 0.42959, 0.163614, 0.360692, 0.652525, 0.264014], [0.075639, -0.078408, 0.274102, 0.417435, -0.010175, -0.018983, 0.493802, -0.041173, 0.202597, 0.163336, 0.303939, 0.033286, 0.476157, 0.031052, 0.018272, -0.037068, 0.040867, 0.20204, 0.411337, 0.410506, 0.266837, 0.445885, -0.029331, 0.341146, -0.011655, 0.11489, 0.371546, 0.165743, -0.128939, -0.314732, 0.03734, 0.216476, 0.395072, 0.154228, 0.25589, -0.170965, 0.05105, 0.172451, 0.229626, -0.04104, 0.495889, 0.408362, -0.110518, -0.133268, -0.148204, -0.002296, -0.143267, 0.427376, 0.020654, 0.126766, 0.400217, 0.480492, 0.403476, 0.169565, -0.122596, -0.024887, 0.435557, 0.602913, 0.089233, 0.081224, 0.303728, 0.52548, 0.57853, 0.453404], [0.183581, 0.136281, 0.179488, -0.115868, 0.322975, 0.340611, -0.170657, 0.168862, -0.345934, 0.469525, -0.267209, 0.056834, -0.36395, -0.059935, -0.168865, 0.043691, -0.394765, -0.094563, -0.061748, 0.021145, -0.01279, -0.157876, 0.214965, 0.017135, 0.187946, 0.193869, -0.044266, -0.001943, -0.451813, 0.388836, 0.380544, 0.16149, 1.026944, 0.360249, -0.252345, -0.315112, 0.604917, -0.197742, 0.581899, 0.162255, 0.110247, -0.124305, -0.072281, 0.24378, -0.005589, -0.174727, 0.253617, -0.123411, 0.34535, -0.018084, -0.159314, 0.315646, 0.0798, -0.216771, -0.004814, -0.149767, 0.715659, -0.109148, 0.796631, 0.041391, 0.089502, -0.150603, 0.416423, 0.647974], [-0.222603, -0.257318, 0.003798, -0.043098, 0.06495, -0.103539, -0.3876, 0.285397, -0.344472, 0.187104, -0.232985, -0.333974, -0.467161, 0.137517, -0.281289, -0.005568, 0.177704, -0.24106, -0.393052, 0.293326, -0.122845, -0.620412, -0.429738, -0.003222, -0.322968, -0.392031, -0.144094, 0.092639, -0.239976, 0.176138, 0.070148, -0.073435, -0.051796, -0.008491, -0.010239, 0.058705, -0.159375, -0.462515, -0.828698, 0.090435, -0.263479, -0.037739, -0.283619, 0.017199, 0.06296, -0.302977, 0.214277, -0.47554, -0.009785, -0.028562, -0.301682, 0.16362, -0.313032, -0.156349, -0.147361, 0.241213, -0.626641, -0.472459, 0.266326, -0.016796, -0.045625, -0.157734, -0.657339, 0.248907], [0.106362, -0.210285, 0.187925, 0.228463, 0.213794, -0.291088, 0.187049, 0.057029, -0.182923, -0.522457, -0.142029, -0.249176, 0.428689, -0.052491, -0.21936, -0.5418, 0.183621, 0.329062, -0.057293, -0.46323, 0.327163, 0.332598, 0.008335, -0.69265, -0.13121, -0.70196, -0.085561, 0.165717, 0.328122, -0.267224, -0.350415, 0.142897, -0.458201, -0.584746, 0.88975, 0.13559, -0.420875, 0.361768, -0.44637, -0.56117, -0.029992, 0.684249, 0.240682, -0.065519, -0.064341, 0.322621, -0.442777, 0.2416, -0.115379, -0.251954, 0.042702, -0.124741, -0.087082, -0.097734, -0.480695, 0.186956, -0.600365, -0.221217, -0.127505, 0.126011, -0.03574, -0.190611, -0.292004, -0.07425], [-0.364592, -0.098149, 0.093632, 0.282847, -0.109093, 0.244175, 0.015933, -0.286535, -0.056563, 0.686713, 0.26453, 0.322645, -0.111001, -0.059588, 0.525564, 0.354532, 0.449694, 0.106752, -0.066517, -0.4321, -0.001773, 0.055316, -0.213047, 0.135892, 0.52276, 0.56964, 0.358792, -0.354545, 0.007707, -0.1325, 0.632734, 0.141268, -0.083195, 0.261045, -0.458465, 0.188861, 0.595074, -0.167572, 0.335134, -0.113856, -0.162288, -0.387153, -0.115151, -0.252401, 0.172547, 0.380245, -0.119612, 0.304237, -0.232143, 0.967636, 0.002297, 0.117833, 0.218003, 0.35105, 0.277598, -0.361904, -0.055867, 0.341065, 0.130476, -0.40616, 0.484129, -0.160241, 0.013382, -0.248512], [0.438376, 0.070209, 0.026809, -0.679874, -0.059862, 0.282919, -0.196452, -0.005233, -0.009673, 0.647923, -0.175127, -0.041414, 0.003692, 0.241595, 0.386707, -0.225307, 0.656762, -0.093073, 0.120877, -0.614425, -0.024463, -0.601421, 0.259023, -0.372637, 0.277411, 0.229417, 0.272875, 0.013732, -0.408911, 0.34865, -0.110126, -0.006107, -0.170504, 0.329427, 0.432115, -0.024005, 0.4306, -0.065583, 0.489652, -0.413138, -0.007252, 0.323196, 0.206397, 0.197084, 0.300423, 0.375427, -0.472787, -0.03259, 0.056044, 0.397824, -0.09717, -0.162392, 0.225323, -0.466378, 0.120622, -0.130028, -0.309676, -0.047767, 0.407658, -0.3409, 0.224285, -0.47493, 0.534955, 0.194345], [-0.021546, -0.059697, -0.162825, -0.069831, -0.16453, -0.264035, -0.181535, 0.125342, -0.025934, 0.196182, 0.06907, 0.072289, -0.025094, 0.273648, 0.034848, -0.115648, -0.170379, 0.01891, 0.135572, 0.110496, -0.059647, -0.211077, -0.263438, -0.225751, 0.135303, 0.135865, 0.431119, 0.293635, -0.013505, 0.042767, 0.195125, 0.178893, 0.087996, 0.219064, 0.36494, 0.029405, -0.242041, 0.017237, -0.004216, 0.082177, 0.062348, -0.179063, -0.082313, 0.101253, 0.238956, -0.01657, -0.028508, 0.485688, 0.143623, -0.19169, 0.151141, -0.053745, 0.249026, -0.094819, -0.118788, -0.063595, 0.445149, 0.003022, -0.005412, 0.255686, 0.158779, 0.30127, -0.198127, 0.282548], [0.220878, 0.222388, 0.379121, 0.313059, 0.350976, 0.094021, 0.275944, -0.916806, 0.099579, -0.185799, -0.14084, -0.171036, 0.340935, -0.720125, 0.104017, 0.141025, 0.115561, 0.425147, -0.134046, -0.062662, 0.146507, 0.34864, 0.156954, 0.224123, -0.228994, 0.034813, -0.107357, -0.209448, 0.219931, -0.216038, -0.155209, 0.339601, -0.203929, 0.143432, 0.20081, -0.363162, 0.055, 0.352363, 0.036976, 0.164558, -0.084228, 0.289111, 0.813602, -0.499748, -0.025125, 0.388771, 0.036322, -0.048031, -0.05231, 0.064432, 0.075, -0.076119, 0.163223, 0.059366, -0.155285, 0.148009, -0.217014, 0.226845, -0.259257, 0.325392, 0.157944, -0.326547, 0.118187, -0.442933], [0.08837, -0.178392, 0.090763, 0.355736, -0.433078, 0.056624, 0.029191, 0.4475, -0.024565, -0.47859, -0.172938, -0.06977, -0.032924, 0.323739, -0.029786, -0.118445, 0.140565, -0.080276, 0.212275, -0.112115, 0.018855, 0.13366, 0.275029, 0.189353, 0.282887, 0.077791, -0.22762, 0.544688, -0.12525, -0.018524, 0.006395, 0.097323, 0.443866, -0.174411, 0.251088, -0.111738, -0.040244, -0.243933, -0.066414, -0.372055, -0.00708, 0.287133, -0.180587, 0.086915, 0.319972, -0.098181, -0.198495, 0.354067, 0.272786, -0.050558, 0.021108, 0.186346, 0.251606, -0.052584, -0.144764, -0.13752, -0.185392, -0.29151, 0.088439, 0.32312, 0.323372, -0.188299, -0.372413, -0.140552], [0.122491, -0.020177, -0.173549, 0.642607, -0.194228, 0.008577, 0.107646, 0.374307, -0.054229, 0.146708, 0.194348, -0.016428, -0.137875, 0.053744, 0.331906, 0.229327, -0.018432, -0.292192, 0.01851, -0.208016, -0.168802, 0.13789, -0.109473, -0.046878, 0.376902, 0.318315, 0.809314, 0.150059, 0.073716, 0.049154, 0.24777, 0.361967, 0.459682, 0.301379, -0.021753, 0.14513, -0.221618, -0.15471, 0.144627, 0.3195, 0.189911, -0.107969, -0.091244, 0.284701, 0.047382, 0.194766, -0.180239, 0.132195, 0.08191, 0.184312, 0.475665, -0.001019, 0.453805, -0.266034, 0.240878, -0.382284, 0.411919, 0.135968, 0.134541, 0.06052, 0.413042, 0.100698, 0.049828, 0.286097], [0.0285, -0.241932, 0.082732, 0.174889, -0.474314, 0.348315, 0.046447, 0.470497, 0.668921, -0.239522, -0.004693, 0.010567, 0.122085, -0.256469, 0.228241, 0.087278, 0.140383, -0.125845, -0.183983, -0.459279, -0.15676, -0.062403, -0.005942, -0.18903, 0.249528, -0.364856, 0.208551, 0.158152, 0.45706, -0.102408, 0.075419, -0.123725, 0.381134, -0.13458, -0.176087, 0.371455, -0.089106, -0.312784, -0.319191, -0.102794, 0.115709, -0.008637, -0.298451, 0.251619, -0.169777, 0.116974, -0.432927, 0.278117, 0.448303, 0.23006, 0.390805, -0.056857, 0.281901, -0.518739, -0.04008, -0.726149, -0.185078, -0.070802, -0.033607, 0.127433, 0.186563, -0.155195, -0.099274, -0.111043]], [-0.194218, -0.048312, -0.000638, -0.270571, 0.121301, -0.250826, -0.11469, -0.340541, -0.053356, -0.015543, -0.105467, -0.160479, -0.070066, -0.085262, -0.146871, -0.165903, 0.070516, 0.205566, -0.40287, -0.521389, -0.136295, -0.1413, 0.010331, -0.22694, 0.091908, -0.249333, -0.320675, -0.429996, 0.154175, 0.153643, 0.027111, -0.201652, -0.723388, -0.072432, -0.133209, -0.035761, 0.065762, -0.002242, -0.238559, -0.227711, -0.431586, -0.195409, 0.033141, -0.282865, -0.034265, 0.019294, 0.04354, -0.460897, -0.346534, 0.073647, -0.051523, -0.294271, -0.401546, -0.241524, 0.125394, -0.001413, -0.057357, -0.325034, -0.17308, -0.404708, -0.40534, -0.221322, -0.343191, -0.384564]),
    ([[-0.014199, 0.005877, -0.217338, -0.129334, -0.324898, 0.166429, 0.107399, 0.015992, -0.079144, -0.184682, -0.144615, -0.291356, -0.263862, -0.059579, -0.187477, 0.061269, 0.013711, -0.023302, 0.171382, 0.200431, -0.186748, -0.08493, -0.060653, 0.002274, 0.046419, 0.106992, -0.031941, 0.021591, -0.422257, 0.269965, -0.371244, 0.167401], [0.241196, -0.067613, 0.090224, 0.049139, 0.089918, 0.238531, 0.262092, -0.01997, 0.438128, 0.14824, 0.298791, 0.004443, 0.043625, -0.006566, -0.015208, 0.075825, 0.201579, 0.352684, 0.103181, 0.099699, -0.016344, 0.03983, 0.591849, -0.1093, 0.277366, 0.145163, 0.103478, 0.203685, 0.031367, -0.016587, 0.135467, 0.100068], [-0.341271, 0.091588, 0.161743, -0.062151, 0.040004, 0.1199, -0.484308, 0.123035, -0.103475, 0.140669, -0.165737, 0.209377, -0.121829, 0.203072, 0.081682, 0.171137, 0.184333, 0.17213, 0.171401, 0.284581, 0.058084, -0.04335, 0.17131, 0.091011, -0.101234, -0.001561, 0.015546, 0.307538, -0.14314, -0.188184, -0.026575, 0.237221], [0.143306, -0.017415, 0.216427, -0.103265, 0.241324, -0.153764, 0.409796, -0.224617, -0.082051, 0.215123, 0.114481, 0.337811, -0.013056, -0.222782, 0.476473, -0.309111, 0.004776, -0.223736, 0.059427, 0.058847, -0.030442, 0.134932, -0.088856, 0.159979, -0.073298, 0.062153, 0.079705, -0.197311, 0.283019, 0.050076, 0.098595, 0.138175], [-0.110277, -0.054337, -0.223881, -0.014093, 0.123079, 0.193462, 0.060455, 0.050318, -0.055857, -0.356062, -0.261752, -0.270764, -0.20446, 0.057318, 0.056107, 0.019166, 0.038227, 0.030979, -0.13064, 0.15835, -0.091799, -0.070855, 0.027063, 0.190809, -0.020573, 0.058228, -0.216427, -0.063987, -0.151595, -0.095253, 0.060457, 0.099827], [-0.12128, 0.020753, 0.195466, 0.030668, 0.136481, -0.012611, -0.410837, -0.111436, -0.131944, -0.114379, 0.148428, 0.142669, 0.013284, 0.081515, 0.249292, -0.311091, -0.229786, 0.007602, 0.132265, 0.162628, 0.09526, -0.103081, 0.14946, 0.22989, 0.066701, -0.011339, 0.170222, 0.022876, -0.323428, 0.048219, -0.006281, 0.089301], [0.029865, 0.018677, -0.09117, -0.210035, 0.006837, 0.059053, -0.02382, 0.063286, 0.138615, 0.062747, 0.085139, -0.065693, 0.104785, 0.201224, -0.312438, 0.06456, 0.175356, 0.172669, 0.106174, 0.13618, 0.059176, -0.050308, -0.071648, -0.28772, 0.067066, 0.002183, -0.024626, 0.017994, -0.316362, 0.086928, 0.018889, 0.179574], [-0.357069, -0.160392, -0.213395, -0.148343, -0.040435, 0.043978, -0.409988, -0.08016, -0.131976, 0.186277, -0.046862, -0.169309, 0.012553, -0.332758, -0.15785, -0.129415, -0.286195, -0.168097, -0.087076, -0.130719, -0.207747, -0.016942, -0.092112, -0.004745, -0.728362, -0.340093, -0.024323, -0.231481, 0.374261, -0.158957, -0.198311, -0.119204], [-0.043476, -0.292702, 0.117326, -0.153873, -0.604072, -0.034535, -0.029094, 0.134634, 0.108267, -0.218556, 0.183922, -0.245071, -0.285245, -0.070711, -0.027658, 0.066275, -0.013963, 0.219492, 0.099158, -0.103895, -0.494891, 0.191203, -0.064075, 0.027941, -0.046833, -0.01979, 0.138645, 0.091425, 0.024181, 0.040992, -0.304446, -0.699402], [0.141043, 0.105144, 0.218177, -0.056247, 0.212257, 0.126009, 0.217751, 0.18023, -0.317478, -0.152376, 0.073307, -0.210237, -0.020479, 0.046031, 0.215482, 0.375796, 0.059499, 0.035837, -0.123469, 0.101103, 0.190076, 0.156936, -0.061905, 0.053536, 0.050729, 0.223258, 0.198981, -0.092538, 0.012838, 0.347444, 0.037099, -0.051246], [0.224486, -0.089983, -0.139715, -0.016672, 0.000217, 0.105408, -0.017064, -0.021185, 0.380857, -0.022785, -0.130263, -0.114286, 0.238265, 0.235859, -0.375043, -0.194947, 0.143003, 0.020224, -0.068143, 0.07901, -0.110837, -0.067106, -0.144667, -0.12637, -0.111355, 0.029539, 0.084299, -0.10643, 0.352786, 0.110425, 0.066544, 0.2014], [0.305106, 0.054819, 0.239462, -0.128035, -0.09443, -0.002743, 0.31708, -0.084359, -0.183412, -0.252445, -0.340888, -0.33604, -0.237809, -0.539427, 0.044628, 0.109209, -0.150439, -0.019881, -0.144594, -0.398321, -0.207469, -0.074904, 0.082011, -0.301289, -0.047803, 0.07944, -0.197518, -0.437276, -0.430381, 0.029102, -0.192178, -0.277979], [0.111875, -0.19315, -0.058802, -0.043261, -0.393196, 0.0734, 0.187337, 0.132187, 0.137164, 0.184326, 0.135556, 0.1333, -0.380566, -0.010941, -0.467555, -0.010994, 0.119129, 0.0775, 0.107166, -0.133366, -0.06427, -0.161869, -0.092077, -0.130193, -0.017584, 0.033037, -0.072329, -0.158143, -0.31778, -0.035936, -0.136661, -0.500277], [-0.172187, 0.140559, -0.013218, -0.110499, -0.192261, 0.129513, 0.015536, -0.032918, -0.16214, -0.123486, -0.265588, -0.291042, -0.225736, -0.236176, -0.298052, -0.10541, -0.152074, -0.223029, 0.372905, 0.024979, 0.072132, 0.090402, -0.411059, 0.162878, -0.091158, 0.146006, 0.093826, -0.364008, -0.213002, 0.185518, -0.045276, -0.181827], [-0.038676, 0.133359, -0.125089, 0.179125, -0.008954, -0.254884, 0.041172, -0.390628, 0.202, 0.18819, 0.063635, 0.070247, 0.025212, -0.137825, -0.260995, 0.072794, -0.079033, -0.150761, 0.050752, 0.066313, 0.05506, 0.063545, 0.024163, 0.090233, 0.020315, -0.024789, 0.034812, 0.157651, 0.147758, -0.285667, 0.189021, 0.041898], [-0.041999, 0.156823, 0.147236, -0.170823, -0.070554, 0.138164, -0.109566, -0.052963, -0.014599, -0.09607, 0.027679, -0.389836, 0.142012, 0.04611, -0.257287, -0.236747, -0.018328, -0.231479, -0.231722, -0.097658, 0.074455, -0.004931, -0.41223, -0.096138, -0.203309, 0.148359, 0.222707, -0.208302, -0.082823, -0.298682, 0.172606, 0.140888], [0.02872, 0.054767, 0.015829, 0.052027, 0.188603, -0.076746, 0.261449, -0.160354, 0.112235, 0.025949, -0.236992, -0.078653, -0.074108, -0.108505, -0.061199, -0.360979, 0.160399, -0.005817, 0.011352, -0.073662, 0.021089, -0.004782, -0.030273, -0.121641, -0.053518, -0.353653, -0.140243, -0.211037, -0.142777, -0.474548, 0.203417, 0.006675], [0.009485, -0.116867, -0.093385, -0.140187, -0.238467, 0.23511, -0.085974, -0.018717, -0.241444, -0.318026, -0.247401, 0.293221, -0.113167, -0.069847, -0.348445, 0.175926, 0.073153, 0.065017, 0.114057, -0.139867, -0.008091, -0.054016, -0.075576, -0.233828, -0.016671, -0.058713, -0.282781, 0.013812, -0.236016, -0.188852, -0.224809, -0.309173], [0.083951, -0.229382, -0.1692, -0.1644, 0.024794, 0.016897, -0.064842, 0.062721, 0.444721, 0.471277, 0.086086, 0.032209, -0.21721, 0.158523, -0.418282, -0.066345, 0.008801, 0.041643, 0.09599, -0.360035, -0.082729, -0.17068, 0.055805, -0.05047, 0.217544, -0.089715, 0.025969, -0.017245, -0.343542, 0.309259, -0.011943, -0.514466], [0.155697, -0.208227, -0.519308, -0.331155, -0.485995, -0.167566, -0.181194, 0.236445, 0.307514, -0.045151, 0.077903, -0.391258, -0.12684, 0.482761, 0.088731, -0.140588, -0.066064, -0.048754, 0.229132, -0.475955, -0.340769, -0.254477, -0.18045, 0.386014, 0.270914, -0.20323, 0.041255, 0.038307, 0.298542, 0.499632, -0.137893, -0.279564], [0.238003, -0.140391, -0.15787, -0.147389, -0.492732, 0.196149, 0.06398, 0.111673, -0.23853, 0.150471, 0.032979, 0.089218, 0.056822, -0.170065, 0.238642, 0.12117, 0.203258, 0.21307, 0.141947, -0.286943, 0.006575, -0.401513, 0.150816, 0.15833, 0.018932, -0.013684, -0.31279, -0.118787, 0.276678, 0.059016, -0.084799, 0.039071], [-0.02406, -0.057601, -0.201566, -0.062621, -0.162719, 0.178541, -0.426246, -0.181833, -0.020328, -0.012664, -0.091939, 0.138561, -0.063519, -0.373382, -0.648282, -0.551466, -0.070921, 0.228563, 0.189245, 0.185448, -0.081971, -0.080776, -0.149975, -0.039699, -0.177909, -0.047876, 0.129033, -0.136617, -0.013191, 0.043731, 0.063168, 0.136994], [0.120944, -0.099401, -0.019467, -0.164997, 0.016212, 0.10853, 0.018464, -0.012559, 0.601189, -0.323137, -0.021638, -0.56538, 0.128824, 0.101927, 0.134199, -0.079003, -0.285851, 0.103145, -0.006323, -0.053348, -0.129865, -0.095917, 0.027404, -0.2028, 0.200312, 0.029557, -0.120004, -0.054188, 0.114612, 0.279252, -0.383575, -0.252668], [0.07001, -0.083923, 0.08198, -0.167145, 0.180762, -0.250088, -0.077306, 0.161567, 0.125377, 0.036643, -0.41837, -0.058706, 0.048953, 0.274033, -0.296712, 0.068146, -0.047171, 0.197888, 0.270327, -0.053153, 0.024485, 0.145764, -0.172975, -0.499698, 0.221006, 0.113879, -0.080874, 0.034933, 0.492125, 0.274956, 0.155737, -0.009575], [-0.320896, 0.114932, -0.040512, 0.047549, 0.020191, -0.255451, -0.229218, -0.158011, -0.080283, -0.060462, -0.200911, 0.00447, -0.02036, -0.227153, -0.092909, -0.107795, -0.204175, -0.310365, 0.012674, -0.100928, 0.019173, -0.068137, -0.280713, 0.000819, 0.035297, 0.097564, 0.092167, -0.111375, -0.047639, -0.149318, 0.044154, 0.085664], [-0.119196, 0.078862, 0.171599, 0.214563, 0.201252, -0.243933, -0.504277, -0.136909, -0.058702, 0.242334, 0.297235, -0.058469, 0.241729, 0.225531, 0.017606, -0.073779, 0.094043, -0.045069, -0.206145, -0.014927, 0.023028, 0.174025, -0.409388, -0.060421, -0.383959, -0.189892, 0.365084, 0.092494, 0.274693, 0.31648, 0.111194, 0.428938], [-0.088424, -0.010584, 0.03276, 0.078548, -0.147878, -0.269025, 0.070016, -0.502004, 0.280265, 0.034205, -0.083501, 0.038109, 0.279726, -0.260799, -0.460713, -0.022474, -0.189243, -0.035211, 0.055727, 0.051262, 0.063791, -0.029783, -0.503008, -0.054314, -0.097091, 0.007031, -0.043612, 0.139893, 0.476386, -0.313534, 0.104307, 0.059356], [-0.069796, -0.071587, 0.128429, -0.158504, -0.120517, 0.235541, 0.116286, 0.09138, -0.083818, 0.05207, -0.386309, 0.128229, -0.10879, 0.135751, 0.304521, -0.127733, -0.071552, -0.083347, -0.135627, -0.173556, -0.162021, -0.050252, 0.269317, -0.438228, -0.093184, -0.285542, -0.396055, -0.313284, -0.380323, -0.256861, 0.132796, -0.139755], [-0.598801, 0.120195, 0.086468, -0.122569, 0.104524, -0.059165, -0.109523, -0.009187, -0.10824, -0.114697, -0.218609, -0.05475, 0.073716, -0.586889, -0.252384, 0.069148, -0.068542, -0.108977, -0.221061, 0.062646, 0.059398, 0.040312, 0.116763, -0.289384, -0.583822, -0.071408, -0.039974, -0.13187, -0.078045, -0.543868, -0.031497, -0.046557], [0.030163, 0.135391, 0.034073, -0.044329, 0.098754, 0.047947, -0.557754, 0.111024, 0.003828, 0.110819, -0.150762, 0.077788, -0.005433, 0.055626, -0.054768, -0.105077, -0.348565, -0.185129, -0.44433, 0.000985, 0.039585, 0.101258, -0.10667, -0.004942, -0.118697, -0.069089, -0.121576, 0.009715, 0.017132, 0.079817, 0.100287, 0.059756], [-0.310954, 0.143248, 0.227307, 0.076022, 0.08445, 0.134017, -0.715424, 0.101916, -0.317814, 0.223276, -0.003296, -0.009685, 0.017378, 0.206522, 0.225342, 0.2457, -0.24166, 0.091756, -0.090927, 0.213195, 0.182834, 0.051714, -0.00507, -0.107746, 0.098392, 0.169596, -0.036932, -0.241971, 0.049784, 0.287603, 0.236943, 0.19327], [-0.067181, 0.251202, 0.057267, -0.000425, 0.200639, 0.024953, -0.437782, -0.26521, -0.142863, 0.023078, -0.159039, 0.217853, -0.214897, -0.063853, 0.299973, -0.103384, -0.004032, -0.192334, 0.293262, 0.169367, 0.212716, 0.185367, 0.189989, 0.220613, -0.259798, -0.314869, 0.260295, -0.155727, -0.283114, -0.189583, 0.18055, -0.02192], [-0.249713, 0.022537, 0.095548, -0.030482, 0.220475, -0.09392, -0.006997, -0.122195, 0.035993, 0.234488, -0.1255, 0.008657, 0.184914, -0.564683, 0.476767, -0.18479, -0.144226, -0.088692, -0.093441, 0.263227, 0.078924, -0.03985, -0.139907, 0.055347, -0.220861, -0.186278, -0.102698, -0.276013, -0.129379, 0.001366, 0.15109, 0.671692], [0.143465, 0.015019, 0.170624, 0.073735, 0.157922, 0.193041, -0.223042, 0.133658, -0.072672, -0.018037, 0.262831, -0.052619, 0.003709, 0.11524, -0.313636, 0.222343, 0.084568, 0.178403, -0.182958, 0.040601, 0.005952, -0.047075, -0.232261, 0.299118, -0.044908, 0.165109, 0.222779, 0.09416, 0.129616, 0.125498, 0.140191, -0.042483], [0.128124, 0.11237, -0.286452, -0.091955, -0.432034, -0.142618, 0.152708, 0.06118, -0.597294, -0.039948, -0.321282, -0.338003, 0.050418, -0.011745, -0.057737, -0.099163, 0.119237, -0.015256, -0.16695, -0.283055, 0.04997, 0.209997, 0.187252, -0.290004, -0.079487, -0.133389, -0.007318, 0.227295, -0.307234, -0.35375, 0.053582, -0.342598], [-0.345106, 0.236505, 0.046493, -0.083254, 0.019407, -0.312126, -0.482778, -0.1967, 0.192172, -0.120112, 0.134462, -0.158607, -0.064519, 0.034257, -0.119961, -0.119041, 0.044236, -0.450213, -0.132066, 0.206879, -0.052773, 0.058613, -0.045513, -0.25993, 0.270011, 0.032672, 0.012406, 0.048068, -0.067495, -0.155159, 0.014053, 0.102983], [-0.103257, 0.125281, 0.252425, -0.016974, 0.20902, 0.010252, 0.274994, 0.081067, -0.55961, 0.177063, -0.211327, -0.23298, 0.260286, -0.370144, -0.038389, 0.033367, 0.110535, -0.031227, 0.068725, 0.058491, 0.140067, 0.144341, -0.049285, -0.391214, 0.092838, -0.183995, 0.019503, 0.0779, 0.023453, -0.292459, 0.159571, 0.162194], [0.07616, 0.084051, -0.24738, -0.079205, -0.18349, 0.144221, 0.223847, 0.200283, -0.024194, -0.017463, 0.165153, 0.012324, 0.06312, 0.064829, -0.221295, 0.132039, -0.135025, 0.239936, 0.071899, -0.043895, -0.150618, 0.158406, 0.042452, -0.136308, 0.085037, 0.033712, 0.037293, -0.008748, 0.236071, -0.053383, -0.11099, -0.139186], [0.223544, 0.089924, -0.075784, 0.07358, 0.359912, 0.161938, 0.139117, 0.104208, 0.262266, -0.115874, -0.475917, -0.46076, 0.058514, -0.22594, 0.152237, 0.016515, 0.124503, 0.273175, 0.064941, 0.2359, 0.066289, -0.065873, 0.284588, -0.181198, 0.136774, 0.066842, -0.052179, -0.120686, 0.14598, 0.183192, 0.154344, 0.584844], [-0.202919, -0.08547, 0.00126, -0.119347, -0.097895, -0.052556, -0.150615, -0.078393, 0.236815, -0.191926, 0.101128, -0.158418, -0.023979, 0.001492, 0.02949, 0.212367, 0.181259, 0.052967, 0.056623, -0.137302, -0.123533, -0.253216, -0.457568, 0.203322, 0.186834, 0.037637, -0.317987, 0.347052, -0.199413, 0.165807, -0.136368, -0.096495], [0.113321, -0.127488, 0.192387, -0.238627, -0.111067, 0.121058, -0.015027, 0.196491, 0.089737, 0.167135, -0.083963, -0.266389, -0.206133, 0.088872, -0.175617, 0.303422, 0.131451, 0.232166, 0.130521, -0.024788, 0.058902, -0.066068, 0.230491, 0.054695, -0.390756, 0.158307, -0.082977, 0.264349, -0.499079, 0.03134, -0.104693, -0.549293], [0.233012, -0.170902, -0.034109, -0.100848, -0.1612, -0.194684, -0.52932, -0.062524, -0.274162, -0.309835, -0.280298, 0.020998, -0.413002, -0.150228, -0.416623, -0.117489, -0.201312, 0.074547, -0.226526, -0.134025, -0.079591, 0.080188, -0.063575, -0.414199, -0.106689, -0.180628, -0.279507, -0.017072, -0.661384, 0.200265, -0.401572, -0.358262], [-0.254023, -0.060772, -0.084606, 0.116369, -0.449593, 0.125171, 0.044732, 0.122895, 0.001178, -0.320095, 0.071153, -0.250276, -0.182059, 0.093474, 0.169643, 0.071352, -0.042216, 0.140554, -0.099847, -0.266976, -0.202967, -0.023329, 0.003216, 0.020517, -0.041823, 0.047151, -0.044667, 0.06515, -0.707342, -0.140403, -0.025007, -0.114503], [0.064596, -0.087961, 0.112813, -0.093047, -0.053764, -0.192917, 0.145331, -0.2161, -0.699098, 0.065894, 0.235699, -0.358016, 0.124236, -0.534628, 0.212306, 0.005746, 0.0667, -0.205873, 0.064789, 0.081503, -0.10478, 0.122392, -0.063806, -0.682919, -0.281348, 0.100631, 0.05995, -0.203621, -0.173185, -0.186952, -0.121544, 0.159126], [0.1539, 0.26915, 0.005552, -0.085396, -0.013239, -0.082502, -0.240173, 0.156248, -0.101694, 0.170241, -0.188133, -0.032698, -0.224809, 0.039944, -0.553237, 0.197706, -0.292057, -0.259691, -0.023719, 0.114276, -0.074931, -0.060592, 0.024165, 0.052134, -0.05938, -0.117559, 0.013404, -0.20756, 0.0993, 0.162141, 0.24038, -0.065453], [-0.220575, 0.071956, -0.004138, 0.09098, 0.054244, -0.158698, -0.192011, -0.187991, 0.187494, 0.078942, -0.126726, 0.094335, -0.054634, -0.205787, -0.788463, -0.503533, -0.104564, 0.152602, 0.129236, -0.085081, 0.0617, -0.042994, 0.062266, 0.230005, 0.041019, 0.034207, -0.042899, 0.029309, 0.053455, -0.247176, -0.005943, 0.074978], [-0.268575, -0.003877, -0.034251, -0.228933, -0.003512, 0.105231, -0.073801, 0.056997, 0.167927, -0.29045, -0.172845, -0.153521, 0.205236, 0.211052, 0.175754, -0.017626, 0.205487, 0.155358, 0.090285, -0.193328, -0.010488, 0.155544, -0.014032, 0.229768, -0.208878, 0.059138, -0.295621, 0.055895, -0.324137, 0.122441, 0.161365, -0.339041], [0.069884, -0.103919, -0.025524, -0.013497, 0.170477, 0.256687, 0.234805, 0.126766, -0.274308, 0.007979, 0.215378, 0.211405, -0.173744, -0.183295, -0.697853, 0.333999, 0.191719, 0.066081, 0.14442, -0.025042, 0.025739, -0.065138, -0.212593, -0.197767, 0.111962, 0.056013, 0.282007, 0.052156, -0.207767, 0.085902, 0.129695, -0.263508], [-0.270243, 0.079443, -0.117558, 0.106589, -0.101782, -0.078589, -0.049164, -0.27905, -0.711322, 0.266233, 0.008727, -0.008521, 0.008218, -0.259239, 0.134469, 0.050023, -0.004437, -0.008696, -0.073086, -0.14326, -0.277065, 0.084355, 0.027676, -0.172008, 0.031418, 0.081082, -0.142068, -0.146562, -0.023719, -0.308936, 0.23358, -0.135974], [-0.215402, 0.098034, 0.174092, 0.058749, 0.12503, -0.057019, 0.128119, -0.081344, -0.589578, 0.10455, -0.452911, -0.238086, 0.087178, -0.195666, -0.080328, -0.029361, 0.046742, -0.223835, -0.172488, 0.125407, 0.13979, 0.135571, -0.030292, -0.199295, 0.261375, 0.058078, 0.196187, -0.02758, 0.186945, -0.047049, 0.070224, -0.027298], [0.128855, -0.04824, 0.215686, 0.378047, 0.060093, 0.089209, 0.08981, 0.040985, 0.082979, 0.044479, -0.518138, -0.491136, 0.201158, 0.139531, 0.012592, 0.143314, 0.219815, 0.133103, 0.058284, 0.020088, 0.071386, 0.046791, 0.307099, -0.595212, 0.070931, 0.094499, 0.086365, 0.039805, 0.421963, -0.066426, 0.186511, 0.209551], [0.056751, 0.075198, 0.256554, 0.165943, 0.045702, 0.017686, -0.06499, -0.089695, -0.158458, 0.140047, -0.06636, -0.210425, -0.027078, 0.082667, 0.100301, -0.0438, 0.26394, 0.278543, -0.008128, 0.08083, -0.055232, -0.010705, 0.036582, 0.174356, 0.145876, 0.0221, 0.212536, 0.17626, -0.445766, -0.162174, 0.088036, 0.404119], [-0.151698, 0.162628, 0.193178, -0.053209, 0.150668, -0.11333, -0.056249, -0.048069, -0.000268, 0.175302, 0.411767, 0.41319, -0.009612, 0.063798, -0.280618, -0.40444, 0.00455, 0.088503, 0.29531, 0.07331, 0.103322, 0.002922, 0.170544, 0.152974, -0.212019, -0.271624, 0.171799, 0.066719, -0.055676, -0.156192, 0.240657, 0.089651], [0.336552, -0.131249, 0.137901, -0.059007, 0.054904, 0.103267, -0.050875, 0.021291, 0.028154, -0.122355, 0.018673, -0.508368, -0.278312, 0.073636, 0.051483, 0.149463, 0.341568, 0.036065, 0.253315, 0.018878, 0.140997, -0.116254, -0.329777, -0.19748, 0.299506, 0.101174, 0.160758, -0.191764, -0.240392, 0.300513, 0.094179, -0.425728], [0.074901, 0.079936, 0.04075, -0.136858, 0.093604, -0.084603, -0.038583, -0.064108, -0.284263, -0.069502, -0.083827, 0.0555, 0.051865, 0.118792, 0.050699, -0.16391, -0.130008, 0.058388, -0.068764, 0.116721, 0.049504, -0.001342, -0.068564, -0.245185, -0.034243, -0.054285, 0.064615, -0.133177, 0.113566, -0.025465, 0.159825, 0.251165], [-0.502289, -0.020564, -0.079336, -0.067335, -0.07115, -0.16147, -0.382848, 0.091622, -0.190081, 0.086331, -0.164697, 0.243852, -0.224366, 0.115172, -0.301816, -0.458065, -0.094978, -0.143279, 0.175124, -0.155104, 0.069388, -0.008281, 0.030197, 0.39135, -0.130943, -0.093324, 0.044487, -0.050171, -0.199635, -0.053511, 0.006955, -0.08687], [-0.190616, 0.14698, 0.010361, 0.046264, -0.116408, -0.333252, -0.294846, -0.005698, 0.163044, -0.083209, 0.26728, -0.431496, 0.235926, 0.269991, 0.100247, -0.133784, -0.308983, -0.446542, -0.165601, -0.094762, -0.153728, -0.003658, -0.268991, 0.102224, -0.112527, -0.093845, 0.000927, -0.283596, -0.098905, 0.070461, 0.077949, 0.19533], [0.254106, -0.054491, 0.162829, 0.076664, -0.0055, 0.05187, 0.219647, -0.10006, 0.362764, -0.149885, -0.117932, -0.468905, -0.364253, 0.15659, -0.01879, 0.117686, 0.157609, 0.227466, 0.075985, -0.146414, -0.095311, -0.199336, 0.092549, -0.117245, 0.208681, 0.160561, -0.220135, 0.01564, -0.401682, 0.234725, -0.055168, -0.140863], [-0.315029, 0.05478, 0.049879, -0.16354, 0.15267, -0.136762, -0.171507, 0.030845, -0.377337, 0.151731, -0.185932, 0.105685, -0.144071, 0.17807, 0.298459, 0.01982, -0.027926, -0.129212, -0.101049, -0.000114, 0.158268, 0.023315, 0.1733, 0.164036, 0.10604, 0.089255, -0.074318, -0.029283, -0.241617, -0.427322, -0.031115, 0.187771], [0.196064, 0.06202, 0.026887, 0.118658, 0.102513, 0.03207, 0.168036, -0.147269, 0.083086, 0.123573, -0.194752, -0.189031, -0.057181, -0.242976, 0.184483, 0.205569, 0.217652, 0.05037, 0.044064, 0.082291, -0.081717, 0.121185, 0.013278, -0.175508, -0.167223, 0.164553, -0.083819, -0.221189, 0.203933, 0.141588, 0.296443, 0.186389], [0.091939, 0.037183, 0.217243, -0.176744, 0.174368, 0.170621, -0.117223, 0.188672, -0.170886, 0.268231, 0.005015, 0.528356, 0.317835, 0.145468, 0.051063, -0.48329, 0.068539, 0.387456, 0.315702, 0.248549, 0.066305, 0.090638, 0.211577, 0.449831, 0.107377, -0.267832, 0.078945, 0.042719, 0.341118, 0.152428, 0.122907, 0.259111], [-0.303063, -0.108081, -0.021123, 0.041414, -0.28847, -0.01414, 0.038838, 0.119552, -0.065262, 0.054397, -0.174808, -0.463704, -0.203609, 0.084665, -0.331245, -0.243946, -0.192583, -0.186778, -0.100975, -0.256583, -0.232684, -0.072363, 0.177849, 0.292267, 0.005866, -0.028681, -0.081469, 0.04082, -0.132157, -0.189418, -0.121, -0.136798], [0.292899, -0.029992, 0.413915, -0.067661, 0.032754, 0.098418, 0.276751, 0.07364, 0.230198, -0.115634, 0.092817, -0.134937, 0.388759, -0.304219, 0.302702, 0.03332, 0.02028, 0.164564, -0.089048, 0.395457, 0.008602, -0.11642, 0.235254, -0.139963, 0.045732, 0.061302, 0.004115, -0.130638, 0.081508, 0.21725, 0.082838, 0.610454], [0.034244, 0.047362, 0.01037, -0.022692, 0.142051, 0.160068, 0.240843, 0.039861, -0.037463, 0.263627, -0.026189, 0.020243, 0.153754, -0.454146, 0.093675, -0.124686, 0.146516, 0.014125, 0.111282, 0.273906, 0.060684, -0.04599, -0.03509, -0.489764, 0.127555, 0.084474, -0.174404, -0.233982, -0.157225, -0.134542, 0.120288, 0.338362]], [-0.311021, 0.183667, 0.117473, 0.070704, 0.076225, 0.0893, -0.053701, 0.072521, -0.202639, -0.234102, -0.277473, -0.582427, 0.041805, -0.056164, -0.097713, -0.005578, 0.123961, -0.029294, -0.272594, -0.015896, 0.11212, 0.133003, 0.046323, -0.175023, -0.155375, 0.112302, -0.050167, -0.055679, -0.154009, -0.344024, 0.121122, -0.041353]),
    ([[0.294744], [-0.103411], [-0.095758], [0.114234], [-0.119802], [0.09255], [0.207793], [0.0841], [0.442516], [-0.204603], [-0.517856], [0.222586], [-0.125924], [0.19821], [-0.33545], [0.175339], [0.133916], [0.181211], [0.085766], [-0.12328], [-0.05197], [-0.045347], [0.091261], [0.16165], [0.151983], [0.041868], [-0.069886], [0.181729], [-0.310913], [0.274209], [-0.11216], [-0.151447]], [0.038904]),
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

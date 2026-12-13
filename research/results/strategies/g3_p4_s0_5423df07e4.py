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
SEQ_TM = [2.748641, -0.000111, 0.000111, 0.0, 0.053308, 0.053308, 0.0, 0.0, 0.0, 1.25666, 5.846188, 5.846188, 0.0]
SEQ_TSD = [1.078778, 0.135841, 0.135841, 0.102663, 1.444015, 1.444015, 0.669029, 0.222177, 0.183079, 0.616848, 1.678203, 1.678203, 0.651227]
SEQ_XM = [-0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.235948, 0.0, 0.0, 5.908366, 5.908316, 0.0, 7e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 4.009057]
SEQ_XS = [1.133423, 0.999352, 0.952236, 0.8477, 0.755997, 2.569228, 20.906504, 0.789135, 18.420658, 0.707402, 0.649149, 0.542064, 1.664617, 1.664603, 0.999991, 4.403231, 1.165521, 0.303697, 133.782867, 335.202209, 1064.944946, 1.340472]
SEQ_YSC = 1.9801905155181885
SEQ_WI = [[-0.456357, -0.372207, 0.511713, 0.097254, -0.257284, -0.237139, 0.045528, -0.004749, -0.12397, 0.131182, -0.06501, 0.224895, -0.039639, -0.11035, 0.026343, -0.2173, 0.016554, 0.117237, -0.554745, -0.388804, -0.115962, 0.109762, -0.501683, 0.244998, 0.038588, 0.025675, -0.269568, 0.207184, 0.405865, 0.432987, 0.221114, -0.142705, 0.080564, -0.136139, -0.029511, 0.306857, -0.044152, -0.133645, 0.440895, -0.072769, 0.63981, -0.101142, -0.043264, 0.08723, -0.119774, -0.23322, 0.14803, -0.220635], [0.255098, -0.426048, -0.826696, 0.026657, -0.147205, -0.135182, -0.077846, 0.508825, 0.18403, -0.201721, 0.347655, -0.714359, -0.080812, 0.104501, -0.234668, -0.036545, -0.406843, -0.040824, -0.697463, -0.028473, -0.312216, 0.123376, 0.419484, -0.23925, -0.084027, -0.433346, 0.0617, 0.119581, 0.005302, 0.506838, -0.601918, 0.346847, -0.045777, -0.098777, 0.558251, 0.368343, -0.226922, -0.12607, 0.339777, -0.060127, -0.00997, -0.639088, -0.128037, 0.051669, 0.07464, 0.110275, -0.156213, 0.459727], [-0.585154, 0.054829, -0.016632, 0.442597, 0.104894, 0.169604, -0.751929, 0.39266, -0.484461, 0.010837, -0.331471, -0.076654, -0.057437, -0.333432, 0.939994, 0.150629, 0.274484, 0.199629, 0.389592, -0.000998, 0.57407, -0.124854, 0.059531, -0.234245, -0.37872, 0.033782, -0.330991, 0.247363, 0.589544, -0.488474, -0.392075, -0.081435, -0.087599, 0.103054, -0.227376, -0.230167, 0.036853, 0.321199, -0.203498, 0.076144, -0.099359, 0.040576, 0.219033, -0.390776, 0.349955, -0.365795, 0.017547, -0.082832], [-0.192481, -0.202668, -0.036605, 0.176713, -0.351738, -0.096873, -0.165836, -0.025794, -0.223417, 0.0294, 0.092696, -0.049996, -0.075742, 0.120565, 0.144688, -0.086821, -0.12343, -0.08316, -0.323814, -0.184825, 0.337841, 0.379722, 0.264994, -0.395472, 0.092071, -0.302681, -0.322168, 0.284655, 0.00075, -0.135787, -0.621943, 0.259799, 0.071613, 0.235822, 0.186024, 0.00565, 0.034958, 0.048979, 0.075822, -0.123549, -0.360507, -0.089358, 0.300326, -0.19065, 0.472555, 0.135008, -0.344389, 0.081951], [-0.052789, 0.069727, 0.081361, -0.227309, 0.217591, 0.050734, 0.141868, -0.339729, -0.800292, -1.00144, 0.759637, -0.21951, -0.189479, -0.500214, -0.039985, 0.456719, -0.196778, 0.853695, 0.209198, -0.159803, 0.409457, 0.23416, -0.074918, -0.024497, 0.274115, -1.30131, 0.358716, 0.205092, 0.375955, -0.248988, -0.526656, -0.04014, 0.145709, 0.043056, -0.068793, 0.15376, 0.292384, -0.063388, 0.206645, 0.179424, -0.124772, -1.116291, -0.670476, 0.372449, -0.010104, 0.102568, -0.207653, 0.020271], [0.168593, -0.188522, 0.049733, 0.006818, -0.362186, 0.303635, -0.829527, 0.254786, 0.206817, -0.26016, -0.113496, -0.167553, -0.493927, -0.1968, 0.352728, 0.023099, -0.302166, -1.187693, 0.573901, 0.807814, -0.212175, -0.001546, 0.495392, 0.339885, 0.606738, 0.182368, 0.362704, 0.268837, -0.286617, 0.184581, 0.007641, -0.051467, 0.158746, -0.758954, 0.207186, -0.219651, -0.160685, -0.082575, 0.545351, -0.242767, -0.572549, -0.061086, -0.413335, -0.131427, -0.764733, 0.119801, 0.138106, 0.499465], [-0.022498, -0.03244, -0.312322, 0.459247, -0.421268, -0.030686, 0.16051, 0.214213, -0.542581, 0.260048, 0.053257, -0.036113, -0.484365, -0.15172, -0.289996, 0.133352, 0.041128, -0.115288, 0.291515, -0.088471, -0.085429, -0.044126, -0.217911, -0.136493, 0.233028, -0.028581, 0.12676, 0.305286, -0.191863, 0.636262, 0.02101, -0.246984, -0.0375, -0.067795, -0.331842, -0.240021, -0.049498, 0.212546, -0.048918, -0.046116, 0.19338, 0.157342, 0.174853, -0.010841, -0.155647, -0.327502, -0.05278, 0.005941], [0.204358, 0.121867, -0.371347, 0.60448, -0.474206, 0.184024, 0.019514, -0.118781, -0.303206, -0.110488, -0.143487, -0.264024, -0.474589, -0.165284, 0.001368, -0.147223, -0.110791, -0.157068, 0.208757, -0.062083, -0.01992, -0.001889, -0.179736, -0.033732, 0.02643, 0.37431, 0.186645, -0.235862, 0.214872, 0.434696, -0.139838, -0.410138, 0.107546, 0.150471, -0.355715, 0.057606, -0.327339, -0.027469, 0.240814, -0.001352, -0.107477, -0.007767, -0.093591, -0.071802, -0.052812, -0.149699, 0.167575, 0.305058], [-0.011913, 0.443349, -0.398435, 0.461718, -0.127584, 0.318897, 0.012595, -0.18915, -0.591878, -0.300964, -0.074856, -0.140414, 0.126901, -0.167824, 0.036808, -0.449565, -0.271656, -0.089875, 0.043416, -0.141631, 0.175082, -0.18304, -0.389218, 0.09972, 0.129406, 0.446919, 0.169075, -0.07114, -0.37398, 0.726154, -0.154643, -0.294595, 0.242633, -0.059035, 0.084768, -0.236713, -0.440432, 0.031419, 0.211816, -0.040776, -0.124169, 0.136304, 0.054181, -0.190526, -0.124752, 0.542748, 0.178022, 0.115268], [-0.136155, -0.434931, -0.068702, 0.040253, 0.109394, 0.434742, 0.186642, -0.127233, 0.446464, -0.115608, 0.08121, 0.172068, 0.024697, -0.224393, -0.13248, -0.058943, 0.379446, -0.227072, 0.203003, -0.210996, -0.204669, -0.207897, -0.49863, -0.37895, 0.122729, 0.08708, 0.0422, -0.322014, 0.045652, 0.077633, 0.473256, 0.447967, -0.644518, 0.089506, -0.06339, 0.216167, 0.186026, -0.018328, 0.084548, -0.236064, -0.165558, -0.000353, -0.041926, 0.237321, -0.16691, 0.220452, -0.279823, -0.15839], [-0.20123, 0.294209, -0.177134, 0.06471, -0.201367, 0.061141, -0.411441, 0.187807, 0.323191, 0.632451, 0.158356, 0.195444, -0.311437, -0.044953, -0.0346, -0.003559, 0.050477, 0.54443, -0.291644, -0.275687, -0.538661, 0.278049, 0.23531, -0.071503, -0.382717, -0.464521, -0.611876, -0.482593, -0.118694, 0.034408, -0.093462, -0.345637, -0.054613, -0.222757, 0.441505, 0.022631, -0.035756, 0.292141, 0.054113, -0.065877, 0.108548, -0.011725, 0.064314, 0.12948, -0.090911, -0.120888, -0.140651, 0.106984], [0.165699, 0.268271, -0.672722, 0.012658, 0.064382, 0.232602, -0.602622, -0.046812, -0.088335, 0.205913, 0.010852, 0.240957, -0.036014, 0.21275, 0.198595, -0.404011, -0.250249, 0.299029, -0.604247, -0.172034, 0.159405, -0.218658, -0.347569, -0.24769, -0.252347, 0.107523, 0.036172, -0.190631, -0.540758, -0.404696, -0.303398, 0.143606, -0.237898, -0.283, 0.207627, -0.021801, 0.134932, 0.329127, -0.135258, -0.037821, 0.071299, 0.091295, -0.068739, 0.079866, 0.098678, -0.089738, -0.104965, -0.069566], [-0.480263, 0.098469, 0.654402, 0.715143, -0.016468, -0.503364, -0.039622, -0.022479, 0.0127, -0.102292, 0.053507, -0.439504, -0.214884, -0.063648, -0.283477, 0.465216, -0.031262, 0.220384, 0.174681, -0.214565, -0.937941, 0.468333, 0.217559, 0.198368, 0.423695, -0.107748, -0.592969, -0.16942, 0.800178, 0.110272, -0.249148, -0.62417, -0.108836, -0.319911, -0.174142, -0.232131, -0.030273, -0.002791, 0.052971, 0.056171, -0.105184, 0.07884, 0.204959, 0.172673, 0.223381, 0.070146, -0.169441, -0.217204]]
SEQ_BI = [0.199349, 0.436613, 0.351125, 0.013846, 0.137316, 0.206262, 0.283836, 0.156059, 0.144692, -0.220422, -0.036249, 0.041159, 0.114828, 0.278488, 0.355934, -0.053867, 0.5921, 0.52643, 0.479546, 0.458388, 0.660519, 1.099327, 0.883429, 0.538145, 0.730453, 0.516845, 0.728319, 0.31016, 0.782651, 0.078409, 0.305276, 0.159282, -0.312196, 0.060284, 0.191621, 0.138446, -0.174637, -0.2871, -0.283965, 0.095975, 0.201565, -0.012214, -0.170185, -0.129843, 0.05294, -0.15209, -0.265024, 0.234964]
SEQ_WH = [[0.14634, 0.230079, 0.00577, 0.113432, 0.10922, -0.086927, 0.195225, 0.443781, -0.150939, -0.143999, -0.442003, 0.21215, 0.237351, 0.143293, 0.093041, 0.407913, 0.22109, -0.2569, 0.064821, -0.164309, 0.273426, -0.316219, 0.275614, 0.229827, -0.776902, 0.161989, -0.255221, -0.188533, 0.186014, -0.556596, -0.059812, -0.173602, 0.507954, -0.219452, 0.113923, -0.375902, 0.336004, 0.097055, -0.471911, 0.086969, 0.31366, -0.232971, 0.319356, -0.085468, 0.011757, -0.306708, 0.540785, -0.240648], [0.096828, -0.040167, 0.774687, 0.159814, 0.070842, 0.121699, 0.318028, -0.377267, -0.13109, 0.066487, 0.132476, 0.112932, 0.590166, -0.417961, -0.000905, 0.010072, 0.280039, -0.31496, 0.444174, 0.583246, 0.336476, 0.28116, 0.269346, -0.038199, -0.521319, -0.245319, 0.752303, 0.08739, -0.225354, -0.248225, 0.428003, -0.190385, -0.126762, 0.399971, -0.350046, -0.431036, 0.419377, 0.18825, -0.367381, -0.287649, -0.4113, 0.404162, 0.027424, -0.112054, 0.007992, -0.314305, 0.155614, 0.145149], [0.297777, 0.309253, -0.270639, 0.285035, 0.401822, 0.071184, 0.232133, 0.072587, 0.238133, 0.528021, 0.343714, 0.628567, -0.366316, -0.428026, 1.545633, 0.30147, -0.376167, -0.062511, 0.840912, 0.637396, -0.512023, 0.002528, 0.062065, 0.339673, 1.097852, 0.303346, 0.623853, 0.409143, 0.300269, -0.102381, 0.239346, 0.580527, 0.165505, 0.643164, 0.624824, -0.267371, 0.51557, -0.41238, 0.342387, 0.185976, 0.067119, 0.406065, 0.300566, 0.394273, -0.606856, 0.634256, -0.207402, 0.061303], [-0.68588, -0.584377, -0.457571, -0.316271, -0.758559, -0.239634, 0.068253, -0.659571, 0.435584, -0.472365, -0.4923, -0.591283, -0.124239, 0.202722, 0.212684, -0.324954, 0.148075, 0.141005, -0.054602, -0.125889, -0.501426, -0.102344, -0.079204, 0.315542, 0.509319, 0.161156, -0.663891, -0.109328, -0.466943, -0.083802, -0.121875, 0.193726, -0.378243, -0.550988, 0.257567, 0.681714, -0.205449, -0.485547, -0.126196, 0.485456, 0.410488, -0.027004, -0.465273, 0.148933, -0.289241, -0.044453, -0.052373, -0.000437], [0.062266, -0.289778, 0.037452, 0.325523, 0.473326, 0.376551, 0.358497, 0.063582, -0.484417, 0.319773, -0.23497, 0.311735, 0.693983, 0.211669, -0.17821, 0.383025, 0.061348, 0.048695, -0.476737, 0.285178, 0.158882, 0.01209, -0.904383, 0.380748, -0.730442, -0.781841, -0.1604, -0.563398, -0.856318, -0.174325, 0.972382, -0.441148, -0.032898, 0.098527, -0.340034, -0.005019, 0.141227, 0.604758, -0.001055, -0.415794, -0.113832, 0.254427, -0.142859, -0.358554, 0.48215, -0.121743, -0.202217, 0.098146], [0.250547, 0.378447, -0.094671, 0.108491, 0.362419, 0.30761, -0.098115, 0.358434, -0.133972, 0.308719, -0.105257, 0.464414, 0.065115, -0.242837, -0.048061, 0.071956, -0.465478, -0.056741, -0.783708, 0.019536, -0.116518, -0.284454, -0.696312, -0.207089, -0.960019, -0.552989, -0.806726, -0.055286, -1.052285, 0.027667, -0.320157, -0.568306, 0.275579, 0.133217, -0.120733, -0.313091, 0.048737, 0.613548, -0.110334, -0.448759, 0.075008, -0.078701, 0.056853, -0.216587, 0.103398, 0.167208, 0.183628, -0.277903], [0.118816, -0.188949, 0.292248, 0.330797, 0.381907, -0.002019, 0.098919, -0.195126, -0.099602, -0.010942, 0.369032, 0.160155, -0.001195, -0.709547, -0.471906, 0.14382, -0.180012, 0.013924, -0.074809, -0.420859, -1.281887, -0.450688, -0.121865, -0.441912, -0.069883, -0.410917, -0.06253, 0.020633, -0.185362, 0.300711, -0.245477, 0.034968, -0.413822, -0.065438, -0.483523, -0.015384, 0.015229, -0.208248, 0.918966, 0.036408, -0.349313, -0.144141, -0.024584, 0.14593, -0.14353, -0.197668, -0.40042, -0.113673], [-0.173951, 0.166641, -0.448623, -0.299955, -0.487787, -0.419743, -0.407049, -0.102841, 0.128246, -0.229347, -0.306453, -0.750222, -0.416423, 0.075056, -0.006843, -0.214917, -0.142414, 0.669767, 0.008281, 0.098846, -0.067992, -0.067064, 0.521045, 0.260841, 0.549908, 0.694251, 0.382826, 0.098584, 0.756472, 0.173516, 0.169369, -0.079571, 0.05809, -0.131612, 0.32351, 0.284991, -0.026404, -0.269007, -0.022455, 0.454973, 0.713839, 0.032468, 0.244124, 0.025844, -0.239853, 0.497973, -0.037543, 0.039346], [-0.408976, -0.278147, -0.110155, -0.056889, -0.091409, -0.2818, 0.372984, 0.485167, 0.014172, -0.222025, -0.575548, -0.658481, -0.127279, 0.175505, 0.178649, -0.458817, 0.089793, 1.084217, -0.304265, 0.395948, 0.247824, 0.698883, 0.261146, 0.858732, 0.617412, 0.038539, 0.010993, -0.536825, -0.257401, 0.541075, 0.092747, 0.158013, 0.320827, -0.488617, 0.177333, 0.41841, -0.078686, -0.042135, -0.326915, 0.375011, 0.227322, -0.362925, 0.142535, -0.425945, 0.25783, 0.402424, -0.205567, 0.217331], [0.280933, 0.337639, 0.286055, 0.646129, -0.33516, -0.26145, -0.192213, 0.283081, 0.301227, 0.33977, 0.302498, 0.390295, 0.333662, 0.650617, -0.149819, 0.081601, 0.426091, -0.511341, -0.256467, -0.068049, -0.529609, -0.049225, 0.111522, -0.596395, 0.433283, -0.479941, 0.166111, 0.325279, 0.672485, -0.859991, -0.07369, -0.508437, -0.170427, 0.216946, 0.221357, -0.172043, -0.058319, 0.279069, 0.034884, -0.409462, -0.758677, 0.400939, 0.500872, 0.622985, 0.070374, 0.150935, 0.44097, 0.357105], [0.532133, 0.69342, 0.014604, 0.213301, 0.204969, 0.244196, 0.203359, 0.261616, 0.005656, 0.563841, -0.283627, 0.412133, 0.160863, 0.122952, 0.221269, 0.236511, -0.259129, -0.133039, 0.518131, -0.18934, 0.616459, 0.242589, -0.310988, 0.077176, 0.972187, -0.385183, 0.45369, 0.381664, 0.532485, -0.406275, -0.419769, 0.135639, 0.384, -0.04848, -0.096253, 0.056035, -0.549918, -0.383268, 0.036658, 0.056735, 0.248151, 0.198089, 0.441741, -0.001259, 0.333846, -0.275355, 0.012835, -0.096277], [-0.102186, -0.284579, 0.576011, 0.017878, 0.013618, -0.240058, 0.268236, -0.541171, 0.464697, 0.206408, 0.600515, 0.168843, -0.134354, -0.206493, 0.093647, 0.149359, -0.105308, -1.04696, 0.457047, -0.389197, -0.811863, -0.566133, 0.261968, -0.409082, 0.264914, 0.215848, -0.565637, 0.113753, 0.501024, 0.054718, -0.471825, 0.107704, -0.115708, 0.121868, -0.101033, -0.171142, -0.050676, 0.074974, -0.197338, 0.131871, -0.431283, 0.419368, -0.291506, -0.004449, 0.001845, 0.256396, 0.041072, 0.065546], [-0.087125, 0.475899, 0.165995, 0.248428, 0.023764, 0.063782, -0.390101, 0.323558, -0.143414, -0.434911, -0.181097, 0.12669, 0.26711, 0.352154, 0.056621, 0.135242, 0.30196, 0.336805, 0.128647, 0.325967, 0.670681, 1.013615, -0.178502, 0.303076, -0.208837, -0.365349, 0.411892, -0.402168, -0.351577, -0.10639, 0.198526, -0.471071, 0.251409, 0.291227, -0.181403, 0.014909, 0.321193, 0.385229, -0.698346, -0.37995, 0.483117, -0.214855, -0.191027, -0.402585, 0.120059, -0.239533, -0.243411, -0.550079], [-0.324586, -0.386077, -0.151512, 0.151463, -0.116233, -0.194298, -0.175883, -0.368125, -0.081562, 0.191929, -0.129749, -0.397437, -0.248553, -0.443728, 0.515068, 0.183287, 0.068146, -0.247474, -0.139389, -0.978536, -1.951847, -0.123583, -0.037501, 0.122244, 0.712777, 0.36358, 0.10272, 0.375456, 0.229631, -0.328546, 0.007238, 0.860767, -0.189584, 0.000355, -0.169545, 0.012766, -0.371326, -0.295643, 0.131818, -0.030025, -0.054361, -0.076477, -0.229553, 0.213299, -0.014276, -0.183017, -0.189352, 0.330009], [0.021484, -0.27608, -0.411273, -0.186426, -0.414364, -0.014372, -0.304393, -0.215425, -0.080094, 0.481177, -0.240836, 0.07194, 0.136059, 0.01037, -0.157686, -0.13599, -0.393543, -0.489754, -0.202824, -0.567786, 0.131712, -0.739623, 0.248924, -0.535875, -0.776386, -0.513633, -1.005497, 0.484256, 0.49394, -0.03656, -0.370743, -0.331784, 0.367565, -0.033552, 0.625579, 0.055464, -0.366774, 0.075718, -0.101345, 0.213471, 0.049775, -0.030494, 0.453858, 0.365017, -0.247929, 0.051328, 0.518977, 0.146622], [0.575728, 0.176159, -0.582753, -0.299432, 0.21044, 0.536303, 0.214133, 0.05359, 0.326691, 0.091347, 0.051166, 0.007977, -0.136169, 0.254488, 0.21159, -0.084803, 0.37323, 0.871981, -0.91214, -0.061248, 0.689011, 0.67244, 0.761612, -0.932822, 0.026237, 0.442117, 0.648852, 0.429696, 0.485471, 0.735473, -0.215297, 0.092432, -0.215751, 0.101741, -0.003021, -0.128314, -0.441406, 0.087563, -0.18637, -0.051527, -0.277025, -0.099717, 0.005236, -0.227182, 0.070584, 0.026211, 0.232087, 0.383195]]
SEQ_BH = [-0.061402, 0.173749, 0.087562, -0.043092, 0.020535, 0.385737, 0.05779, 0.167834, 0.121945, -0.296092, 0.367247, 0.148529, 0.226735, 0.175088, 0.316932, -0.183185, 0.442107, 0.612929, 0.340024, 0.619817, 0.372676, 0.852724, 0.595263, 0.293114, 0.542493, 0.554613, 1.019557, 0.39874, 1.014508, 0.190278, 0.428147, 0.324357, 0.161738, 0.313948, -0.138311, -0.171034, -0.249301, -0.191912, 0.157171, 0.184209, 0.27378, 0.264154, -0.043094, -0.20188, 0.307405, 0.270937, 0.064002, -0.133014]
SEQ_HEAD = [
    ([[0.082249, 0.035029, 0.101632, 0.096203, 0.154766, -0.183966, 0.21435, -0.039343, 0.013735, -0.227772, 0.195822, 0.056285, -0.055123, 0.017332, -0.157891, -0.129491, 0.050092, -0.082724, 0.168711, 0.102865, 0.048987, -0.150511, -0.170811, 0.35254, 0.009334, -0.163225, 0.131924, -0.111627, -0.02848, -0.049499, -0.061213, -0.055013, -0.111806, -0.123588, -0.099432, 0.07194, -0.009501, -0.02425, 0.118334, 0.122708, 0.238171, 0.146995, -0.082797, -0.00365, 0.06957, -0.014114, 0.053233, -0.444841, -0.075214, -0.016277, 0.2451, -0.044184, -0.168061, 0.024395, -0.133193, 0.192927, -0.226321, -0.12228, 0.004565, 0.214743, 0.171097, -0.062767, 0.015885, 0.071023], [0.009218, -0.059591, -0.041224, -0.005101, -0.159916, -0.060815, 0.121547, -0.032134, 0.023726, -0.185645, 0.124497, -0.000767, 0.064664, -0.033871, -0.103754, 0.044716, 0.060748, 0.056939, 0.050659, -0.119201, -0.059445, 0.005782, 0.019554, -0.058941, -0.055312, -0.054699, -0.046539, -0.042487, -0.00224, -0.024541, 0.037145, -0.064046, -0.010151, -0.180382, 0.117254, -0.05217, -0.083709, 0.124774, 0.01875, 0.041221, 0.016286, 0.043103, 0.049881, -0.119284, -0.011901, -0.13128, 0.102162, -0.241804, 0.129, 0.137162, 0.185436, 0.128962, -0.113228, -0.157068, 0.231281, 0.055444, 0.067775, -0.114988, -0.018273, 0.158528, -0.114893, 0.115275, -0.007964, -0.048378], [0.113747, -0.08974, 0.00128, 0.003438, -0.155618, -0.131245, 0.183846, -0.052538, 0.05267, -0.138901, 0.169798, -0.149511, 0.047063, 0.025304, -0.00318, 0.049711, -0.107725, 0.114159, -0.000725, 0.049041, 0.037036, -0.149691, 0.062059, -0.093394, -0.099547, 0.0191, -0.108155, 0.036947, 0.098361, -0.128218, -0.024115, -0.025447, 0.006982, 0.034143, -0.055513, -0.151305, 0.117343, 0.015237, -0.006678, -0.216303, 0.132777, -0.121815, 0.017596, 0.097049, -0.055232, -0.092353, 0.052417, -0.116363, 0.016773, -0.041015, -0.078177, 0.018097, -0.093313, -0.216386, 0.057613, -0.148947, 0.098536, 0.122846, -0.118929, -0.047089, -0.116946, 0.083909, -0.072152, -0.164018], [0.061644, -0.164161, -0.200545, -0.096382, -0.233705, 0.120482, -0.104215, 0.025396, 0.046659, -0.057794, -0.047313, 0.095674, 0.149045, 0.006623, -0.092317, 0.040188, 0.159414, -0.187914, 0.113332, -0.178631, 0.180858, -0.062293, 0.153158, -0.010291, 0.200499, 0.062071, 0.098098, -0.098594, 0.015359, -0.000603, -0.0545, 0.046941, 0.219422, -0.038018, 0.063756, -0.00432, 0.186391, -0.066187, -0.084433, -0.101358, -0.02825, -0.265064, -0.060267, -0.151056, 0.014491, -0.098932, -0.122827, 0.103976, -0.101272, 0.046488, -0.082004, -0.09246, -0.147817, 0.008912, 0.012909, 0.102248, 0.309297, -0.01, 0.180582, -0.053572, -0.125751, 0.129656, 0.136042, 0.039691], [0.096092, 0.108911, -0.333446, -0.069634, 0.222776, -0.195665, 0.172662, -0.039872, 0.343294, 0.015558, -0.078002, 0.016931, 0.153861, 0.175076, -0.014703, -0.100621, -0.223676, 0.107454, 0.121239, 0.220822, 0.202551, 0.017692, 0.02596, -0.07885, -0.03567, -0.008659, -0.148907, 0.037468, -0.397804, -0.233913, -0.291176, -0.008985, 0.278741, -0.011745, -0.008249, -0.169208, -0.058172, 0.262829, 0.084999, -0.142601, -0.085489, -0.224899, 0.023274, -0.010366, -0.263006, -0.127997, -0.075518, 0.066849, -0.057748, -0.036044, -0.187408, -0.220119, -0.120989, -0.001273, -0.250602, -0.149677, 0.189051, 0.087804, -0.026367, -0.058909, -0.270993, 0.068506, 0.015234, 0.078135], [-0.168876, -0.1146, 0.09592, -0.020786, -0.068426, -0.11652, -0.041241, 0.119282, 0.041334, -0.148088, 0.071697, -0.115264, -0.104624, -0.25836, 0.011792, 0.038089, 0.028401, 0.036533, -0.016248, 0.044396, 0.156947, -0.03825, 0.071888, -0.039605, 0.035892, -0.122164, 0.017788, -0.064607, -0.051101, 0.10306, 0.040564, -0.026212, 0.121562, -0.063109, -0.101507, 0.023161, 0.172704, 0.058741, 0.154493, -0.127262, 0.100072, -0.020295, 0.126217, -0.045455, 0.055065, -0.154168, -0.114448, 0.082171, 0.1305, 0.122099, -0.004084, 0.121664, 0.024874, 0.024852, 0.177507, -0.038058, 0.098407, 0.060131, -0.030486, 0.046411, -0.150978, -0.024514, 0.015868, -0.068334], [-0.03307, 0.035505, -0.290231, -0.308272, -0.060998, -0.047179, -0.043696, 0.074195, 0.009891, 0.088573, 0.039182, 0.071587, 0.025064, 0.183692, 0.078071, 0.069243, 0.09153, -0.082428, -0.012739, 0.226028, -0.010375, 0.161845, 0.122926, 0.297306, -0.016677, -0.1417, -0.120107, -0.081035, -0.053644, 0.128981, -0.024627, 0.001952, 0.060103, 0.002574, 0.129772, 0.018728, 0.039739, 0.123935, 0.224305, 0.062193, -0.078033, -0.061556, -0.211018, 0.276643, 0.033313, -0.19583, 0.091358, -0.078978, -0.023115, -0.028474, 0.173372, 0.096212, -0.170687, -0.094789, -0.081734, -0.150223, -0.019664, -0.076625, -0.065827, 0.102278, 0.037768, -0.04641, 0.019788, 0.208657], [0.048129, -0.048333, -0.058979, 0.036822, -0.004, -0.072995, -0.010427, 0.255199, -0.026787, 0.159267, -0.095497, -0.152631, -0.034536, 0.255052, -0.120999, 0.185973, 0.014211, 0.229025, -0.081267, -0.023453, -0.071545, 0.095614, -0.07675, -0.044862, -0.217342, 0.073777, -0.028846, 0.161818, 0.067197, 0.160395, 0.191035, 0.028388, 0.01589, 0.088867, 0.273111, -0.113789, -0.016177, -0.055571, -0.039473, -0.094197, 0.073898, 0.204828, 0.035901, -0.021317, -0.1268, -0.106249, 0.074846, 0.2557, -0.295837, 0.043564, -0.061525, 0.189014, 0.010633, -0.016074, 0.005903, -0.274695, -0.269346, 0.030354, -0.089524, 0.023054, 0.087191, -0.021446, -0.076906, -0.025629], [0.102813, -0.030791, 0.081787, -0.13091, -0.161603, -0.205485, 0.064508, 0.022437, 0.065819, -0.099798, 0.042255, 0.122184, 0.228213, -0.1828, -0.121526, -0.217961, 0.038435, -0.052862, 0.107965, -0.056697, 0.169834, -0.124257, -0.142204, -0.062876, -0.215288, -0.090188, -0.241948, -0.051839, -0.229439, 0.005838, -0.036666, -0.294975, -0.219708, -0.012146, -0.000832, -0.182167, 0.172842, 0.129996, -0.037229, 0.015807, 0.267069, 0.049106, 0.072605, -0.114603, -0.279909, -0.15076, 0.093854, -0.102808, 0.01594, -0.01886, 0.094994, 0.249258, -0.122234, -0.157674, 0.022602, -0.087962, 0.001432, 0.050954, -0.105605, 0.159639, -0.21209, 0.089209, 0.107796, 0.048936], [-0.189987, -0.296047, 0.004684, 0.128237, -0.013886, 0.142567, 0.04896, -0.048505, -0.110173, 0.188647, -0.141977, 0.178201, -0.021704, -0.01716, -0.005156, -0.067324, 0.183852, -0.233706, -0.045992, -0.03269, 0.117143, -0.050422, -0.38192, -0.023116, -0.047227, -0.231465, -0.078169, -0.277328, -0.171365, 0.091185, 0.16932, 0.08253, 0.02993, -0.118993, -0.103156, -0.213071, -0.104982, 0.148056, 0.044115, -0.029188, 0.017154, -0.168451, -0.024511, -0.065992, 0.094432, -0.142769, -0.158307, -0.028544, -0.044248, -0.08224, 0.051268, 0.176696, -0.207572, -0.059363, 0.062403, -0.108146, -0.295752, -0.007085, -0.138465, 0.029427, -0.086833, 0.058087, 0.129758, 0.069325], [0.150131, -0.048455, -0.022728, -0.09453, 0.060021, -0.121833, 0.087153, 0.248326, -0.025829, -0.116046, -0.211461, 0.072221, -0.156717, 0.089613, -0.127227, -0.068272, 0.046834, -0.054028, 0.083274, 0.012067, -0.055455, -0.010594, 0.041189, 0.113283, -0.069155, -0.119828, 0.032806, 0.047679, 0.102589, 0.212642, 0.014224, 0.130925, -0.124826, 0.016743, 0.014091, -0.065405, -0.012238, 0.041116, 0.102467, 0.113817, 0.001941, 0.058197, -0.192012, -0.011242, -0.049246, 0.011034, -0.132373, 0.100343, 0.070694, -0.18196, -0.065258, -0.117141, -0.070086, -0.013, 0.229973, 0.094848, -0.01655, -0.015633, -0.095635, 0.094568, 0.052757, -0.00228, 0.074171, -0.096068], [0.150907, 0.215528, -0.013683, 0.102299, 0.015881, -0.011818, 0.088626, 0.051224, 0.041255, -0.23439, 0.050158, 0.365971, 0.034634, 0.05917, 0.067071, -0.262801, -0.093766, 0.06898, 0.069454, -0.051516, 0.346159, 0.139265, 0.239068, -0.164119, 0.181833, -0.222646, 0.003435, -0.285044, -0.049014, -0.012731, -0.157287, -0.051958, -0.022725, -0.150406, -0.110768, -0.143779, -0.085774, 0.074766, 0.215053, 0.307124, 0.378507, 0.086176, -0.122967, -0.172003, -0.216556, 0.129342, 0.233972, -0.164884, 0.267802, -0.245985, 0.168764, -0.043599, -0.152812, -0.145349, 0.010144, -0.054226, -0.198079, 0.216967, -0.083205, 0.199982, -0.015849, -0.277754, 0.187561, 0.035481], [-0.003152, 0.133588, 0.020184, -0.131471, -0.158042, 0.028854, 0.004696, 0.106374, -0.084205, 0.001131, 0.107637, 0.269644, 0.14692, -0.064514, -0.094705, 0.077257, 0.159562, 0.163397, -0.063648, -0.171891, -0.055889, 0.191963, 0.015141, -0.075363, -0.126534, 0.119816, -0.17836, 0.254261, -0.113258, -0.146043, -0.114479, -0.018992, -0.018017, -0.080611, -0.079712, -0.08299, 0.05178, -0.001883, 0.040052, -0.077566, -0.005634, 0.056713, -0.154567, 0.142444, -0.003001, 0.177378, -0.043669, 0.098458, 0.196497, -0.097484, -0.004503, -0.16023, 0.101787, -0.041117, 0.004271, 0.046574, -0.043521, 0.12844, 0.312826, 0.098126, -0.043114, 0.074926, 0.02837, -0.044027], [-0.263662, 0.081415, -0.144468, -0.025016, -0.339115, -0.050511, -0.095013, 0.09943, 0.027341, -0.035014, -0.047041, 0.333463, -0.000519, 0.079806, 0.015441, 0.084343, 0.110281, 0.070219, 0.072946, -0.007518, -0.21119, -0.047682, 0.160969, -0.026585, -0.081751, 0.134054, -0.040432, -0.067564, -0.043238, -0.205752, -0.126065, 0.045731, -0.045819, 0.05363, -0.071198, -0.058095, 0.002491, -0.18272, -0.019072, -0.207721, 0.090214, 0.079106, -0.007539, 0.23275, -0.085464, 0.172615, 0.076005, -0.216428, 0.059911, 0.020522, -0.08788, -0.168643, 0.03929, -0.07823, -0.032796, -0.019392, 0.050511, 0.163873, -0.018116, 0.113316, 0.047842, -0.059467, -0.075005, -0.004974], [0.012865, 0.072124, 0.131011, 0.2382, 0.088868, 0.135622, -0.070652, 0.110752, -0.169315, -0.131319, -0.113352, -0.189856, -0.165866, -0.152665, -0.051374, -0.100968, 0.132999, -0.28392, -0.036957, -0.11325, 0.044346, -0.097137, -0.042216, -0.094588, 0.102441, -0.04439, -0.212374, -0.027252, -0.137193, 0.021205, 0.070068, -0.100738, -0.347753, -0.100316, -0.009474, 0.200027, -0.047827, -0.08346, 0.17405, -0.168114, -0.007492, 0.00614, -0.167837, 0.064372, 0.193184, -0.120922, 0.058196, 0.129865, 0.153653, -0.026646, -0.1588, -0.07468, 0.032261, -0.211651, 0.017018, 0.304449, -0.05304, -0.219306, 0.174043, -0.163854, 0.057142, 0.037179, 0.061714, -0.209687], [-0.168634, -0.022474, 0.124569, -0.020976, 0.249682, -0.111845, 0.101373, -0.040261, -0.096331, -0.088725, -0.131119, -0.183326, 0.090297, -0.131769, 0.066051, 0.111233, -0.072499, -0.015705, 0.008018, -0.204144, 0.032505, -0.151785, -0.149456, -0.103281, -0.315305, -0.054814, 0.078543, 0.00833, -0.062684, -0.138489, -0.079203, -0.080886, -0.432868, 0.014989, 0.23562, 0.195829, -0.194299, -0.060936, -0.042454, 0.066051, -0.019803, -0.010615, 0.058394, -0.088438, -0.171973, -0.163805, -0.024237, -0.110999, -0.021032, -0.03353, -0.138536, 0.214529, 0.101445, 0.063001, -0.043797, 0.113089, -0.109687, -0.07736, 0.099284, -0.115193, 0.206804, 0.084571, 0.035651, 0.074168], [-0.182572, 0.260111, -0.054869, -0.226605, 0.124131, 0.016428, 0.23811, -0.129021, -0.07157, -0.110788, 0.10893, 0.043634, 0.248616, -0.091914, -0.097526, 0.13129, -0.208237, 0.505845, 0.260146, 0.165918, 0.15041, 0.165485, 0.20073, 0.015659, -0.020307, -0.073568, 0.091846, -0.039228, 0.194554, 0.007967, 0.023149, 0.035156, -0.161433, -0.3432, -0.189908, 0.10589, -0.420788, -0.046116, -0.30945, -0.003964, 0.2237, 0.102853, -0.072041, -0.253784, -0.003465, -0.14236, -0.144834, 0.029279, -0.366755, -0.191921, 0.131252, -0.067875, -0.156432, 0.423805, 0.247444, 0.179509, 0.142644, 0.238757, -0.421286, 0.297248, -0.286249, 0.176795, 0.139974, -0.187056], [0.123738, 0.132365, 0.067182, -0.044588, -0.185159, 0.134175, 0.271888, -0.004004, 0.146532, -0.15575, -0.141616, 0.154587, 0.04771, 0.164271, -0.072198, -0.140867, 0.082236, 0.013227, -0.102896, -0.124718, -0.197877, -0.115305, -0.053166, 0.199174, 0.088513, -0.062978, 0.358647, -0.070589, -0.171652, -0.018666, 0.140734, 0.134643, -0.025941, -0.147403, 0.067795, -0.172567, -0.019766, -0.127319, 0.034996, -0.155681, -0.07962, 0.038704, -0.165386, 0.01612, 0.11454, -0.113855, -0.190791, 0.238636, 0.025824, -0.161436, 0.030174, 0.002568, -0.142902, 0.076215, 0.041754, 0.04208, -0.0143, 0.031473, -0.018589, 0.089351, -0.17517, 0.21563, -0.118737, -0.058136], [0.027688, 0.035646, -0.107123, 0.12647, 0.058327, 0.006887, 0.038982, 0.122639, -0.10305, 0.116127, 0.140652, -0.038513, -0.104706, 0.110893, 0.062519, 0.034693, -0.01319, 0.001854, -0.045009, 0.033958, -0.022615, -0.089567, 0.019761, -0.073075, -0.267434, -0.005313, -0.009868, -0.026126, 0.125633, -0.131243, -0.02451, -0.120515, 0.076528, 0.024825, 0.254193, 0.012711, -0.126174, 0.147373, -0.107316, 0.070527, 0.013203, -0.148491, -0.155148, 0.002434, 0.055974, 0.154704, 0.034351, -0.022806, 0.005812, -0.022654, -0.119694, 0.253922, 0.174453, 0.171223, -0.05746, -0.138032, 0.054237, -0.013439, 0.007884, -0.061973, 0.028102, -0.023777, -0.144452, -0.01789], [0.047607, 0.253765, 0.015385, -0.126182, 0.041656, 0.076975, 0.030067, 0.18852, 0.026561, -0.012288, -0.075841, 0.142527, 0.20192, -0.071696, -0.061206, -0.048751, -0.206317, -0.009787, 0.061346, -0.177702, 0.139298, -0.14681, 0.125046, 0.226403, -0.063754, -0.004534, 0.114342, 0.139973, 0.019596, -0.215352, 0.043989, -0.013965, 0.251904, -0.118948, 0.022922, 0.014463, -0.206771, -0.1399, -0.193081, 0.070736, -0.005632, 0.015613, -0.032142, 0.129653, -0.262556, -0.15887, 0.100592, -0.02648, 0.236221, -0.12169, 0.153018, 0.397941, -0.248657, 0.092447, -0.206721, -0.395348, -0.094294, 0.020087, 0.139722, 0.082812, -0.120312, -0.07061, -0.00666, 0.13404], [-0.164461, -0.095432, 0.257926, -0.228201, -0.233845, -0.231107, 0.014141, -0.240464, 0.029914, 0.106953, -0.003566, 0.073208, -0.050575, -0.020771, -0.035217, -0.044381, -0.175839, 0.017335, -0.071179, -0.17371, 0.007438, 0.136401, -0.030252, -0.335089, -0.016653, 0.002978, 0.080869, 0.24797, 0.136242, -0.004855, 0.054545, -0.246896, -0.240774, 0.051735, -0.23935, -0.070754, 0.264963, 0.016613, 0.130801, 0.242738, 0.005868, 0.297075, 0.080733, 0.145685, 0.009813, 0.037025, -0.053141, 0.285867, -0.011839, 0.101323, -0.21617, -0.001354, 0.024706, -0.054553, -0.025361, -0.003185, -0.225235, -0.103604, 0.05382, 0.066492, 0.124548, -0.218655, 0.080831, 0.302832], [0.309227, -0.074305, 0.040121, 0.352261, -0.08641, 0.011275, -0.01405, -0.03193, 0.235281, -0.028427, 0.072526, 0.058707, -0.142561, -0.021249, 0.039639, 0.092634, -0.215342, -0.303905, 0.045615, 0.217849, -0.103032, -0.00199, 0.299426, 0.071284, -0.072193, 0.074764, 0.428956, -0.067388, 0.163182, 0.005919, 0.103758, -0.067435, -0.086012, -0.035754, -0.150546, 0.039531, -0.077817, 0.099725, -0.082466, -0.039499, -0.093023, -0.156681, 0.084558, 0.031788, 0.00467, 0.161384, -0.085379, 0.06769, -0.167122, -0.254257, -0.11837, -0.047807, -0.079748, -0.164093, -0.025135, -0.175901, 0.017748, 0.047408, -0.161446, 0.236355, 0.09751, 0.015626, 0.305567, 0.274657], [0.160721, 0.104439, -0.299143, 0.288624, -0.028111, 0.260823, 0.273249, -0.185105, 0.424441, 0.157739, 0.050862, -0.002538, -0.007009, -0.140897, 0.295422, 0.003943, 0.115431, 0.032485, 0.154878, -0.061517, 0.167806, 0.438943, 0.056765, 0.084448, -0.277905, 0.133667, -0.194174, 0.005465, 0.038393, -0.266456, -0.065146, 0.069696, -0.232365, 0.108458, -0.133287, 0.27424, -0.011713, -0.027461, 0.172843, -0.029753, 0.221983, 0.055712, 0.007839, 0.005971, -0.151408, 0.062466, -0.300035, -0.02216, -0.276158, -0.10852, 0.251415, -0.38611, 0.088787, 0.116801, -0.143363, -0.108241, -0.221094, 0.065577, 0.090618, -0.125127, 0.315707, -0.215314, 0.293702, -0.099105], [0.119808, 0.138199, 0.248294, 0.126845, 0.261325, -0.076074, 0.141892, -0.104737, 0.071935, 0.050491, 0.067824, -0.128961, -0.058528, -0.11599, 0.13405, -0.098708, -0.029238, -0.181207, -0.024497, -0.17444, 0.138584, -0.076478, -0.162498, 0.098086, 0.076047, -0.058562, 0.052797, -0.236441, 0.122693, 0.10868, 0.160794, -0.028162, -0.076925, 0.037307, -0.024322, -0.165536, 0.032383, 0.210305, 0.295525, -0.008516, -0.004085, -0.058431, 0.129324, -0.601805, 0.089379, 0.031325, 0.090172, -0.120326, -0.085108, -0.044607, 0.040984, 0.1439, -0.142922, 0.116044, 0.311476, -0.225483, -0.202906, -0.04721, -0.116149, -0.002655, -0.127917, 0.069385, -0.092722, -0.056944], [-0.259996, -0.042799, 0.168678, 0.032016, -0.019322, 0.248605, -0.208504, 0.225069, 0.170731, 0.141362, 0.338769, -0.2439, -0.281002, -0.168995, -0.039964, -0.217471, 0.122331, 0.0498, -0.03101, 0.169956, 0.064308, 0.085243, 0.257042, -0.180673, 0.290109, 0.092033, 0.059336, 0.128208, -0.106472, -0.022185, 0.264812, 0.160304, -0.154838, 0.122191, -0.055097, -0.069212, 0.079131, -0.247419, -0.026424, 0.004187, 0.055773, 0.133358, 0.298537, 0.023472, -0.036625, 0.121468, 0.207181, 0.151153, 0.215278, 0.086168, -0.124916, 0.214879, -0.34134, -0.121919, -0.096849, -0.057269, -0.18175, 0.027236, 0.125498, 0.178859, 0.107033, -0.128249, 0.116764, 0.235663], [-0.305169, -0.25807, -0.084524, -0.122126, -0.109702, -0.211667, 0.002911, 0.093394, -0.027667, 0.074005, -0.222038, -0.197415, -0.092454, 0.023849, 0.026282, 0.208385, -0.001702, 0.003005, -0.212584, 0.08691, 0.019107, 0.074963, -0.114021, -0.000517, -0.094321, -0.221288, 0.069835, -0.042858, 0.023272, -0.090087, -0.121699, -0.098117, 0.094924, 0.014072, 0.05665, -0.030575, -0.096018, -0.145667, -0.17469, -0.110048, -0.211493, -0.00213, 0.082591, 0.006296, -0.0009, -0.005893, -0.223449, 0.033841, -0.277692, -0.024379, 0.180196, -0.101392, -0.139638, -0.010826, -0.044253, -0.054998, -0.034095, -0.001324, -0.167982, 0.141228, -0.051703, 0.038029, -0.115596, -0.05263], [-0.01808, 0.597647, -0.139715, 0.325408, 0.04139, 0.046428, 0.280122, 0.121821, -0.009475, 0.225211, -0.072934, -0.182588, -0.04333, -0.192728, 0.0473, -0.090959, -0.030647, 0.144952, 0.174279, 0.188982, 0.053865, -0.070481, 0.100938, 0.133066, -0.23194, 0.086466, -0.099931, -0.069533, -0.073704, -0.037065, 0.049787, -0.026694, -0.155981, 0.063562, 0.015267, -0.299958, 0.221917, 0.202351, 0.215261, 0.037511, 0.041041, 0.189433, 0.072693, -0.179673, 0.021842, -0.205133, 0.011142, 0.220236, 0.055504, -0.053317, -0.005883, -0.005007, -0.059567, 0.463632, 0.096989, 0.30908, -0.266819, -0.182655, -0.06575, 0.322348, -0.010082, -0.176128, 0.230683, -0.020535], [-0.07409, 0.558263, -0.143528, 0.460229, 0.05696, -0.015521, 0.172908, -0.046672, -0.143523, 0.11502, 0.152989, 0.125833, 0.084826, 0.095166, -0.033381, 0.033112, 0.013359, 0.166569, 0.133182, 0.15861, 0.092773, 0.256581, 0.145607, 0.223524, -0.15875, 0.158094, 0.169185, -0.134472, -0.335298, -0.254925, -0.088795, 0.06613, -0.039699, -0.006718, -0.049976, -0.116134, 0.095415, 0.021571, -0.048498, -0.135893, 0.333635, 0.312869, -0.057196, -0.124463, 0.016422, -0.108666, 0.010753, -0.14622, 0.004339, 0.121813, 0.258507, 0.061239, 0.213077, 0.021258, -0.129425, 0.176188, 0.190941, -0.022155, 0.154676, 0.147684, 0.159045, 0.139339, 0.235969, 0.15834], [-0.135755, -0.130788, -0.067398, -0.211735, 0.073097, 0.042026, -0.108768, 0.111344, -0.13439, -0.044748, -0.039781, 0.200749, 0.016498, 0.150093, -0.136115, -0.066373, -0.045406, -0.171657, 0.131806, 0.348265, -0.008768, 0.070084, -0.016608, -0.483595, 0.249635, -0.041709, -0.073008, -0.122025, -0.108101, 0.32782, 0.107565, 0.114699, 0.050204, -0.128407, 0.205463, -0.058448, 0.367659, 0.083766, 0.266919, 0.190334, -0.102777, -0.052422, -0.108244, 0.073355, -0.043292, 0.065443, 0.213105, 0.096242, 0.13987, -0.033021, -0.323688, -0.000268, -0.042296, -0.11671, -0.068156, 0.30572, 0.298925, -0.181392, 0.198368, 0.377053, -0.012602, -0.120802, 0.11511, 0.00369], [-0.143643, -0.31545, 0.1148, -0.279342, -0.208353, -0.205693, -0.108601, -0.084011, 0.159905, -0.007063, -0.055176, -0.000405, -0.137233, 0.140272, -0.018609, -0.116936, 0.021547, 0.102775, -0.204246, -0.027078, -0.128847, -0.089103, -0.252425, -0.174039, 0.063307, -0.043882, -0.122271, 0.053281, 0.178619, 0.213609, -0.085457, 0.034498, 0.108961, -0.045314, 0.105316, 0.162867, -0.069486, -0.181413, -0.342144, -0.147912, -0.174044, -0.093586, 0.014885, 0.308662, -0.114967, 0.094017, -0.057321, -0.160352, -0.212927, -0.063095, -0.098992, 0.041541, -0.130551, -0.331645, -0.272034, -0.072672, -0.13711, 0.050066, 0.126127, 0.052418, -0.003931, -0.048861, -0.020894, -0.068696], [-0.093326, -0.056485, 0.249136, 0.037111, -0.118753, -0.185103, -0.033968, -0.002169, 0.147219, -0.181939, -0.157425, 0.250761, -0.002139, -0.174609, -0.203775, -0.161556, 0.037134, 0.225795, 0.069744, -0.249702, 0.045994, 0.25081, 0.020317, 0.132311, -0.030766, -0.253739, -0.097565, -0.110378, -0.046423, -0.143721, -0.10308, 0.067039, -0.017924, -0.266743, -0.128501, 0.005249, -0.564673, -0.033671, -0.441084, -0.063962, 0.128692, 0.025159, 0.045893, -0.099799, -0.04553, 0.105564, -0.205906, -0.40105, -0.459284, -0.136145, 0.040479, -0.255821, -0.301043, -0.112844, -0.30607, -0.191492, -0.101509, 0.406403, 0.017573, -0.307715, -0.280254, 0.081567, -0.266877, -0.093933], [-0.100901, 0.008104, -0.011842, -0.049954, 0.067329, 0.1101, 0.019052, -0.204965, -0.172778, 0.295189, 0.278029, 0.09711, -0.011131, 0.2209, 0.307758, 0.063399, 0.355972, 0.026999, 0.054289, -0.19798, 0.068076, -0.265107, -0.053382, 0.206062, 0.182852, 0.375663, 0.042134, -0.171302, 0.161312, 0.091292, 0.467265, 0.052348, -0.050622, 0.508914, -0.10923, 0.036563, 0.577471, -0.039805, 0.167452, -0.268826, 0.033634, -0.517657, -0.307801, -0.321478, 0.026612, 0.320889, -0.132566, 0.300734, 0.037679, 0.604645, 0.210579, -0.35623, 0.241399, 0.383776, 0.252309, -0.336735, 0.262786, 0.049938, -0.012381, -0.181892, 0.501029, -0.151045, 0.141942, -0.14106], [0.309592, -0.235005, -0.036527, -0.52566, -0.126389, 0.151275, -0.10954, 0.177549, 0.155005, 0.159363, 0.281279, -0.066815, 0.166275, 0.04917, 0.097844, -0.272385, 0.240067, -0.001676, -0.095185, -0.260839, 0.025707, -0.057139, 0.233886, -0.45709, 0.181417, 0.206264, -0.270044, -0.053798, -0.054967, 0.23197, -0.054634, 0.211028, -0.147294, 0.200691, 0.060229, -0.044736, 0.343384, -0.034172, 0.423255, -0.142795, -0.143573, -0.007216, 0.09137, 0.0896, 0.028975, 0.175402, -0.156961, 0.367136, 0.185085, 0.279399, -0.264405, -0.008222, -0.022971, -0.029581, -0.099411, -0.167317, 0.160735, 0.181203, 0.010422, -0.117475, 0.043249, 0.041395, 0.267462, -0.074235], [-0.095225, -0.293357, -0.04116, -0.103091, -0.140808, 0.067007, -0.191135, 0.020927, -0.020928, 0.176585, 0.214832, -0.106799, 0.08373, -0.140634, -0.093968, -0.166507, -0.156301, 0.058388, 0.094416, -0.077643, -0.077272, -0.042148, -0.034984, -0.045185, 0.158819, -0.047403, 0.106592, 0.113953, 0.022277, 0.113826, 0.185999, 0.06324, 0.050321, 0.161059, 0.102672, 0.084902, -0.029988, 0.069347, 0.190568, -0.026047, -0.076137, -0.101032, -0.058517, 0.040693, 0.09738, 0.023902, -0.061172, -0.09273, 0.139366, -0.03637, 0.038633, 4.4e-05, 0.247354, -0.226745, 0.165551, -0.166861, 0.273411, -0.013331, -0.035526, 0.265376, 0.279625, 0.066397, -0.172297, 0.170494], [0.256133, 0.20836, 0.090318, 0.097432, 0.153869, -0.000189, 0.156959, -0.234742, 0.100771, -0.046897, -0.16251, -0.293127, 0.126557, -0.071961, 0.05094, 0.272233, -0.007864, 0.064035, -0.113618, -0.245255, 0.086241, -0.1182, 0.271577, 0.116808, -0.126715, 0.026432, -0.073496, -0.109956, 0.186962, -0.289436, -0.030001, 0.160799, -0.100943, 0.148034, 0.023796, -0.195512, 0.010198, 0.271834, 0.12664, 0.148494, 0.072447, 0.201698, 0.149485, -0.036127, 0.070776, 0.090445, 0.102944, 0.428233, -0.114888, 0.003665, 0.027067, -0.138149, -0.029603, -0.018303, -0.172744, 0.037978, -0.098783, 0.005099, -0.244879, -0.234445, -0.132819, -0.149791, 0.126269, -0.244406], [-0.106976, -0.105788, -0.035131, 0.100093, -0.163713, -0.067765, 0.139856, 0.099287, 0.317256, -0.176727, 0.13271, 0.14641, 0.002682, -0.095865, -0.018359, -0.170317, 0.009454, 0.097532, -0.041136, -0.133648, -0.001988, 0.212543, 0.176564, 0.141812, 0.12391, -0.061082, -0.009893, 0.050633, 0.122999, -0.023164, 0.014344, -0.07012, 0.045818, 0.022274, -0.064553, -0.009526, -0.043879, -0.033132, 0.104418, -0.286602, -0.081686, -0.161112, -0.131345, 0.134709, 0.080452, 0.068449, -0.215662, 0.118155, 0.022477, 0.005842, -0.036434, -0.157779, 0.032342, -0.085617, -0.152079, 0.098604, -0.275584, 0.089827, -0.025628, 0.066442, 0.002819, -0.185756, -0.04935, -0.175565], [0.087096, -0.096361, -0.123094, 0.134179, 0.044901, 0.185372, 0.108795, 0.013245, -0.062475, -0.065278, 0.198363, -0.053343, -0.116343, -0.145008, 0.227357, -0.012416, -0.171235, -0.12184, -0.082596, -0.155795, -0.048139, 0.318131, -0.073715, -0.228191, 0.190846, 0.054595, 0.227965, -0.162912, -0.216936, 0.099488, 0.068279, 0.144623, 0.241387, 0.060369, -0.125566, -9.3e-05, 0.103057, -0.043561, 0.160628, -0.059284, 0.052749, 0.006632, 0.226528, -0.158158, -0.040896, 0.039978, -0.164803, -0.22847, -0.094117, 0.035333, 0.219768, -0.116148, 0.136786, -0.146898, 0.280752, -0.211505, 0.362592, 0.106167, 0.161956, 0.030003, -0.031697, -0.039567, 0.000113, -0.12879], [0.019442, -0.128622, 0.046005, -0.07393, -0.034749, -0.091477, 0.018732, 0.098834, 0.164086, -0.099579, -0.097534, 0.13871, -0.031406, -0.283164, 0.135339, -0.129954, 0.067857, -0.035312, -0.0946, -0.230505, -0.224072, 0.021322, -0.12499, -0.179775, 0.086515, -0.044271, -0.129165, 0.20006, 0.126809, -0.11215, 0.114053, -0.162948, 0.046548, -0.017646, -0.170978, 0.065596, 0.018786, -0.262471, 0.09309, 0.081333, -0.030947, 0.083827, -0.361649, -0.081734, 0.024084, -0.050635, -0.218755, 0.07146, 0.227224, 0.187802, 0.088033, -0.198224, -0.012457, -0.210065, -0.11715, 0.002499, 0.071744, -0.028558, -0.019813, -0.179704, 0.020288, -0.039548, -0.204621, -0.189382]], [-0.152553, -0.057389, 0.237283, -0.174239, 0.232353, -0.11862, 0.018074, -0.055705, 0.086869, 0.112402, 0.091286, -0.148619, 0.065662, -0.003075, -0.004008, -0.148845, 0.067692, 0.191115, -0.181943, -0.381492, -0.108161, -0.054919, -0.052783, 0.053867, 0.173845, -0.0946, -0.152229, -0.019938, 0.164529, 0.040496, 0.116539, 0.030486, -0.236105, 0.152776, 0.025071, -0.061449, -0.014576, 0.088152, -0.09416, -0.140602, -0.220222, -0.134263, -0.071768, -0.029996, -0.027084, 0.145242, 0.021713, -0.134017, -0.100131, 0.151445, -0.009341, -0.070514, -0.194004, -0.115607, 0.186474, -0.20194, -0.027892, -0.11709, -0.146009, -0.341938, -0.152481, 0.123118, -0.236931, -0.093648]),
    ([[-0.014927, -0.0257, -0.185791, 0.029902, -0.164635, 0.067202, 0.01515, 0.084997, 0.010225, -0.20304, -0.065951, -0.007651, 0.01452, -0.002058, -0.21871, 0.054575, 0.013754, 0.07202, 0.132542, -0.127237, -0.114076, -0.241937, -0.022005, -0.039661, 0.128081, 0.118358, -0.158537, 0.00565, -0.182834, 0.016821, -0.175452, 0.153667], [0.320726, -0.148365, 0.13365, 0.074462, 0.116948, 0.095861, 0.232719, 0.079482, 0.430936, 0.159218, -0.03123, -0.028323, -0.103594, 0.242285, -0.055668, 0.324969, 0.308359, 0.22996, 0.184259, 0.082843, 0.080269, 0.111094, 0.133819, -0.020161, 0.330838, 0.230058, -0.130192, 0.315231, -0.098192, 0.332712, 0.028701, 0.076855], [-0.512079, 0.042981, 0.066511, 0.009396, -0.005137, 0.006475, -0.340589, 0.031671, -0.014888, 0.145993, -0.089862, 0.088244, -0.017531, 0.099272, -0.034345, 0.123106, 0.071707, -0.307741, 0.090211, 0.114173, 0.010718, -0.097978, 0.092881, 0.050681, -0.201643, 0.011819, 0.096915, -0.207411, -0.015721, -0.367114, -0.082125, 0.053332], [0.173338, -0.029346, 0.162426, 0.066574, 0.210586, -0.109098, 0.232899, -0.052823, 0.32979, 0.138439, 0.248114, 0.289174, 0.062339, -0.052287, 0.282451, 0.001407, 0.113742, 0.076548, 0.168506, 0.238237, 0.059755, 0.123501, 0.109795, 0.330936, 0.104402, 0.026754, 0.024304, 0.037239, 0.111457, 0.220124, 0.044576, 0.107923], [-0.048013, 0.023162, -0.047368, -0.159891, -0.008037, 0.161506, 0.266372, 0.012277, 0.133637, -0.221662, -0.212087, 0.146679, -0.022247, -0.012681, 0.153044, 0.142496, 0.084263, 0.039124, -0.002785, 0.091364, -0.089836, -0.165137, 0.101987, 0.066465, 0.132433, 0.101455, -0.030134, -0.016505, 0.059415, 0.137706, 0.026197, 0.120783], [-0.144191, 0.002876, 0.110897, 0.010792, 0.038684, -0.126122, -0.19185, -0.063149, -0.005871, -0.057418, 0.15911, 0.086114, 0.072, 0.072505, 0.097576, -0.129222, -0.132809, -0.105644, 0.072794, 0.088263, 0.112032, -0.098828, -0.007238, 0.139715, 0.014402, 0.001809, 0.074027, 0.079835, -0.076556, -0.145279, -0.058104, 0.076722], [0.043425, 0.112411, -0.027284, -0.106891, 0.048314, 0.051809, -0.025741, 0.053065, 0.048085, 0.017925, 0.153005, -0.048418, 0.065679, 0.096716, -0.300503, 0.106256, 0.156146, 0.12494, 0.141386, 0.077198, -0.001465, -0.023656, 0.04079, 0.01895, 0.083253, 0.097443, 0.060231, -0.07064, -0.124694, 0.148478, -0.141982, 0.062886], [-0.087767, -0.049436, -0.026654, 0.017712, -0.023224, 0.078434, -0.259197, 0.052331, -0.127093, 0.038343, 0.049044, -0.292757, 0.000314, -0.051734, -0.221089, -0.026042, -0.093907, -0.106909, -0.079155, -0.005265, -0.14615, -0.03365, -0.170687, -0.127882, -0.335984, -0.020674, -0.058472, -0.058041, -0.097884, 0.125358, -0.089541, -0.204365], [0.039493, -0.05022, 0.064204, -0.113722, 0.022699, -0.08909, -0.000801, 0.051675, 0.001758, -0.195143, 0.038738, -0.30794, -0.048411, -0.090071, -0.416947, 0.076969, -0.120746, 0.170613, 0.023616, -0.160147, -0.180163, 0.10802, -0.064646, 0.069781, -0.006198, 0.019932, 0.111698, 0.054757, -0.210292, 0.103196, -0.174707, -0.224587], [-0.015874, 0.014953, 0.107566, -0.060805, 0.124232, 0.03338, 0.169439, 0.080596, -0.120532, -0.149233, 0.081705, -0.161099, 0.121151, 0.07559, 0.152452, 0.136703, 0.020681, 0.004786, -0.064281, 0.00346, 0.140602, 0.149272, -0.090062, -0.028931, 0.052334, 0.152372, 0.126024, -0.071419, 0.044197, 0.142761, -0.080619, 0.009735], [0.096659, 0.031482, 0.027126, 0.187752, 0.155807, 0.092158, 0.061345, -0.001072, 0.096902, 0.056577, -0.035528, -0.074498, 0.20113, 0.088397, 0.260371, 0.015033, 0.083391, 0.090199, 0.045718, 0.223675, 0.097406, 0.025127, -0.0611, -0.154085, -0.10942, 0.105963, 0.054739, -0.061689, 0.320628, 0.076907, 0.043171, 0.033835], [0.180215, -0.003922, 0.150575, -0.115922, -0.113711, 0.127577, 0.367335, -0.042369, -0.152615, 0.047485, -0.071038, -0.18174, -0.129975, -0.060251, -0.430526, 0.091546, -0.086576, -0.11191, -0.135735, -0.003059, -0.063922, 0.021632, 0.077461, 0.075629, 0.029674, -0.005539, -0.144406, -0.063701, -0.144445, 0.056233, -0.161553, 0.006382], [0.107119, -0.015953, -0.070377, 0.074702, -0.164386, 0.055983, 0.044682, 0.05381, 0.127703, 0.083393, -0.028756, -0.02614, -0.080947, -0.1348, -0.297154, -0.043366, 0.099179, 0.041093, 0.104342, -0.128864, 0.028636, -0.1569, -0.078614, -0.04207, -0.117869, 0.07411, -0.030578, -0.061051, -0.168869, 0.01423, -0.061879, -0.206084], [-0.026819, 0.087586, 0.12759, -0.01185, -0.099399, 0.108921, 0.027696, 0.131181, -0.17273, -0.074218, 0.067003, -0.133645, -0.064744, -0.111729, -0.259437, -0.064964, -0.076729, -0.117704, -0.036483, 0.113265, 0.039232, 0.078451, 0.008658, -0.09877, 0.098627, 0.157332, 0.13342, 0.023548, -0.20949, 0.105167, 0.073505, 0.164353], [-0.05376, 0.104112, -0.086334, 0.110697, -0.033691, -0.133581, 0.089159, -0.160307, 0.071088, 0.0715, -0.016875, 0.014299, 0.099023, -0.058578, -0.008216, 0.146705, -0.055478, -0.095485, 0.015726, 0.064062, 0.073183, 0.033834, 0.048062, 0.167413, 0.045831, -0.083096, 0.036223, 0.089479, 0.148868, -0.174058, 0.147135, -0.002486], [0.06886, 0.078465, 0.053609, 0.037244, 0.056677, 0.098549, -0.193209, -0.023659, 0.06631, 0.007862, 0.044672, 0.082495, 0.12748, 0.018519, 0.102508, -0.073748, -0.073258, -0.125264, -0.194077, -0.023925, 0.146863, -0.018283, -0.221404, 0.059553, -0.125836, 0.02747, 0.165308, -0.117961, -0.0544, -0.160082, 0.144936, -0.002481], [0.022175, 0.029094, -0.00652, -0.047053, 0.122482, -0.044982, 0.105332, -0.103724, -0.09679, 0.020548, 0.157243, -0.125688, -0.061734, -0.099304, 0.104177, -0.050753, -0.068641, -0.04162, 0.120129, -0.017415, 0.022047, 0.097144, 0.057906, -0.114146, -0.100484, -0.073686, -0.049192, -0.074637, -0.124876, -0.319526, 0.13207, -0.013409], [-0.003362, 0.027929, -0.142014, -0.051905, -0.173444, 0.126486, -0.124487, -0.033683, -0.079195, -0.336274, 0.051796, 0.14868, -0.142177, -0.100767, -0.35662, 0.136932, -0.040834, 0.055941, 0.172963, -0.005104, -0.004766, 0.076946, 0.056558, 0.061818, 0.025872, -0.070858, -0.208087, -0.005171, -0.024272, 0.127311, -0.140997, -0.150238], [0.111996, -0.006848, -0.076175, -0.043285, 0.016549, 0.017529, -0.111751, 0.027407, 0.225526, 0.141275, 0.053727, -0.047695, 0.058412, 0.023292, 0.197957, -0.084109, 0.040943, 0.014429, 0.103582, -0.235994, -0.179379, -0.030691, 0.104126, 0.050475, 0.131585, -0.076402, 0.124636, 0.079402, -0.008619, 0.077722, 0.092719, -0.268201], [-0.068231, -0.230177, -0.04569, -0.142161, -0.10384, 0.001371, 0.077286, 0.106588, 0.272475, -0.230873, 0.000287, -0.051607, -0.339038, 0.289124, -0.222613, -0.063472, 0.034408, 0.055015, 0.090384, -0.041238, -0.209331, -0.048725, -0.009011, 0.275875, 0.281005, -0.003402, -0.26706, 0.235821, -0.180264, 0.383186, -0.187774, 0.020823], [0.161033, 0.012732, -0.195847, -0.103388, -0.386766, 0.091675, 0.030402, 0.023286, -0.029029, 0.081471, -0.053248, -0.004079, 0.025915, -0.087132, -0.0402, 0.152943, 0.119086, 0.133148, 0.03788, -0.239459, -0.086188, -0.283038, 0.113049, 0.081177, -0.019451, -0.016096, -0.006179, -0.037646, -0.014953, 0.121098, -0.114138, 0.167338], [0.047175, -0.075122, -0.048012, -0.002202, -0.184925, 0.121162, -0.284964, -0.117841, 0.003913, -0.101501, -0.074483, 0.02523, 0.042943, -0.116349, 0.032842, -0.31878, -0.035731, 0.053913, 0.010626, 0.059303, -0.034165, -0.097168, -0.064591, 0.089601, -0.079104, -0.089857, 0.076564, -0.157529, -0.007835, 0.015606, 0.0449, -0.024297], [0.114948, -0.168314, 0.088738, -0.032501, -0.008519, 0.106483, 0.221472, -0.017746, 0.314633, -0.217229, -0.036939, -0.273061, -0.095504, 0.192214, 0.019475, 0.02077, -0.039572, 0.127438, -0.017864, -0.030641, -0.096526, 0.051763, 0.027445, 0.024567, 0.275117, 0.10759, -0.052503, 0.180651, 0.06604, 0.145231, -0.111769, -0.383998], [0.108305, 0.061713, 0.148025, -0.124939, 0.134241, -0.006097, 0.097655, 0.123455, 0.083887, 0.020529, 0.07011, 0.015123, -0.011129, 0.155161, 0.249254, 0.230911, 0.052594, 0.207474, 0.075242, 0.042692, 0.023531, 0.167393, 0.173367, -0.05922, 0.138885, 0.318622, -0.019087, 0.083797, 0.108604, 0.186612, 0.078021, 0.00203], [-0.019445, 0.173631, -0.017968, 0.155871, -0.073943, 0.037522, -0.07838, -0.077817, -0.01296, 0.008603, 0.014222, -0.007915, 0.110919, -0.203055, -0.116939, -0.153546, -0.183198, -0.174976, 0.029483, -0.105823, 0.073529, -0.021812, -0.157051, 0.024147, 0.071493, 0.020779, 0.168737, -0.07047, 0.063123, -0.187079, 0.12839, 0.095703], [0.056054, 0.027902, 0.086075, 0.036346, 0.105432, -0.012225, 0.097621, 0.0461, -0.010378, -0.026953, 0.162459, -0.139429, 0.144313, -0.160044, 0.090471, 0.005491, 0.042246, 0.038958, 0.003756, -0.063243, 0.037547, 0.142312, 0.003803, 0.049338, -0.052674, -0.072285, 0.159253, 0.160657, 0.018566, 0.148448, 0.034411, -5.1e-05], [-0.171655, 0.076474, 0.09856, 0.002289, -0.089455, -0.034167, 0.131086, -0.178238, 0.175741, 0.075478, 0.086213, 0.108805, 0.169476, -0.10815, -0.051594, 0.125359, -0.057659, 0.133162, 0.065408, 0.153367, 0.14394, 0.033323, -0.107225, 0.119933, 0.075071, -0.187844, -0.047475, -0.069714, 0.013026, -0.01629, 0.166556, 0.295102], [-0.032948, -0.111002, -0.0088, 0.024083, 0.026021, 0.094751, -0.131647, 0.05007, 0.15724, 0.087436, 0.061971, -0.149979, 0.035654, 0.080865, 0.238212, -0.190893, -0.071859, 0.008433, 0.020016, -0.110934, -0.000373, 0.033832, 0.039283, -0.778017, -0.091252, -0.028804, -0.109569, -0.125915, 0.103724, -0.007171, 0.111535, -0.040273], [0.049162, 0.074735, 0.076543, -0.075682, 0.00915, -0.120805, -0.288475, -0.005963, -0.157918, -0.127817, -0.044986, -0.200727, 0.098752, -0.104571, 0.131376, 0.035098, 0.010178, -0.198867, -0.321268, 0.038869, 0.049474, 0.021231, -0.006163, -0.189711, -0.352518, -0.065828, -0.023759, -0.131054, 0.019135, -0.228358, 0.011479, -0.013836], [0.016775, 0.092291, 0.048885, 0.032576, -0.034861, -0.005467, -0.183032, 0.054369, 0.058505, 0.082417, -0.144386, 0.115585, 0.035608, -0.008177, 0.007674, -0.230844, -0.221902, -0.234326, -0.092238, 0.031776, 0.124442, 0.060964, -0.116253, -0.009146, -0.054976, -0.053715, -0.093431, 0.002501, 0.049391, 0.008207, 0.140069, -0.027213], [-0.149917, 0.088675, 0.11817, 0.103834, 0.000973, 0.044883, -0.071485, 0.038748, -0.086275, 0.169679, 0.012711, 0.013689, 0.14141, 0.116162, -0.031528, 0.085987, -0.085307, 0.084186, -0.006565, 0.086765, 0.189997, 0.071914, -0.039659, -0.015439, 0.025429, 0.029615, -0.003439, -0.140681, -0.116677, 0.185225, 0.135933, 0.04379], [0.035417, 0.123518, -0.049363, -0.064004, 0.031489, 0.100447, -0.000868, -0.079413, -0.021233, 0.005698, -0.030857, -0.0318, -0.059722, -0.124207, -0.107796, -0.063339, 0.043669, -0.129637, 0.081694, 0.009881, 0.127523, 0.120529, 0.010131, 0.246384, -0.175059, -0.027655, 0.083621, -0.082968, -0.042272, -0.256401, 0.003849, 0.012554], [-0.11159, -0.064741, -0.015857, 0.081408, -0.010629, -0.078689, -0.132838, -0.064714, -0.291794, -0.093882, -0.200901, -0.016918, 0.038537, -0.204531, -0.440442, -0.044796, -0.223826, -0.100573, -0.244576, -0.027278, -0.113913, 0.016167, -0.252103, 0.077709, -0.234884, -0.141484, 0.034984, 0.029617, -0.050235, -0.221437, 0.141749, 0.112072], [-0.074412, 0.031462, 0.12898, 0.070819, 0.131118, 0.125501, -0.027998, 0.128116, 0.006581, 0.011337, -0.011101, -0.284879, 0.081555, -0.080317, 0.034047, 0.102426, -0.02877, 0.111557, -0.177916, -0.047318, -0.024899, -0.047242, 0.005108, 0.048231, -0.014576, 0.112249, 0.140266, 0.058283, 0.115268, 0.066289, 0.147611, -0.091942], [0.009739, -0.033574, -0.114979, -0.126625, -0.117222, -0.017749, 0.024458, 0.109364, -0.219822, -0.069467, -0.158352, 0.106835, 0.080622, -0.023917, -0.546066, -0.125509, 0.047492, -0.027341, -0.078622, -0.09626, -0.057467, 0.152801, 0.014806, -0.051233, -0.125991, -0.07714, 0.02239, 0.031664, -0.296614, -0.066772, -0.006378, -0.219907], [-0.186508, 0.161193, 0.06151, -0.03366, -0.147621, -0.227796, 0.005551, -0.230544, -0.273615, -0.021842, 0.043732, -0.405615, 0.05466, 0.050706, 8.2e-05, -0.056806, -0.072776, -0.334611, -0.240866, 0.061522, 0.002841, 0.021618, -0.103175, -0.082602, -0.127753, -0.019305, 0.031598, -0.165328, 0.045419, -0.380139, 0.106864, -0.080861], [0.057785, 0.163442, 0.170315, 0.111737, -0.027982, 0.104099, 0.159378, 0.10043, -0.230925, -0.01504, -0.203031, -0.01645, 0.121021, 0.129868, 0.284711, 0.107797, 0.138748, -0.000198, 0.107851, -0.086725, 0.184774, 0.177474, 0.057521, -0.224415, 0.194248, -0.019664, 0.085591, 0.070944, 0.359678, 0.033799, 0.189565, -0.283324], [-0.003153, 0.124122, -0.251354, -0.04438, -0.098348, 0.118116, 0.125255, 0.193697, -0.046841, -0.074974, 0.121003, 0.125125, -0.049302, 0.095696, 0.198753, 0.150462, -0.079837, 0.140015, 0.04802, 0.13899, 0.001591, -0.021875, 0.073867, -0.123915, 0.07621, 0.126875, 0.088113, 0.082693, 0.262374, -0.049164, 0.007696, -0.032583], [0.111832, 0.165631, -0.117119, 0.102459, 0.235805, 0.087913, -0.014395, 0.022736, -0.119059, -0.060221, -0.127943, -0.070269, 0.043635, 0.070509, 0.386278, -0.087224, 0.091324, 0.092914, 0.026999, 0.015497, -0.024111, 0.079022, 0.123197, -0.256023, 0.066995, 0.085183, 0.075012, -0.165372, 0.155895, -0.094776, 0.133112, 0.070988], [-0.177537, -0.045032, -0.009258, -0.080689, -0.136913, -0.004834, -0.028318, -0.096811, -0.019523, -0.1152, -0.276284, -0.129905, -0.001295, 0.042025, -0.110964, 0.061946, 0.048706, -0.20223, -0.138262, -0.076732, -0.115774, -0.225917, -0.166653, 0.246349, 0.139526, -0.055348, -0.159943, 0.187466, -0.114087, 0.003328, -0.154036, 0.166322], [0.070316, -0.063173, -0.17146, -0.137195, -0.320087, -0.026919, -0.01788, 0.061317, 0.067409, 0.072804, -0.035959, 0.124673, -0.139277, 0.077743, 0.019925, 0.207492, -0.015215, 0.021002, 0.042018, -0.048578, -0.023431, -0.248962, 0.134481, 0.196662, -0.051492, 0.106676, 0.038592, -0.00661, -0.180832, -0.011038, -0.015772, -0.158731], [0.083917, -0.242386, -0.168218, -0.017892, -0.188361, -0.04105, -0.117856, -0.01427, -0.08571, -0.255878, -0.020849, 0.0447, -0.244745, 0.310273, -0.379516, -0.040222, 0.036508, -0.033582, -0.011842, -0.338258, -0.020845, 0.13488, -0.080008, 0.0882, 0.056267, -0.033258, 0.018889, 0.05831, -0.076683, 0.090587, -0.165725, -0.32465], [-0.159591, 0.009136, -0.005103, 0.141788, -0.060979, 0.081777, 0.12, 0.109678, -0.061143, 0.034188, 0.091398, -0.17093, -0.028206, -0.056818, 0.029213, 0.055684, -0.141019, 0.070499, -0.147576, -0.036264, 0.053065, 0.009491, 0.005955, 0.036339, 0.052595, 0.080445, 0.158627, 0.076109, -0.161857, -0.022268, -0.046291, 0.0563], [-0.126599, -0.100255, 0.079687, 0.058042, -0.011891, -0.159434, 0.018522, -0.20586, -0.192796, -0.027994, -0.036639, -0.174236, -0.02294, -0.199243, 0.029046, -0.179177, 0.054977, -0.273432, -0.083913, -0.005147, -0.093515, 0.1511, -0.017849, -0.048203, -0.243917, 0.10484, -0.047181, -0.32894, -0.063065, -0.165997, -0.058491, 0.099118], [-0.148238, 0.127766, 0.01852, -0.062289, 0.060595, -0.22492, -0.146938, -0.037974, 0.226404, 0.121456, 0.04878, 0.033607, -0.121149, 0.020614, 0.034375, -0.065386, -0.139512, -0.118696, 0.097751, 0.120256, -0.024557, -0.056183, -0.074526, 0.164249, 0.040552, -0.310723, -0.081605, -0.201993, -0.03159, -0.195112, 0.154808, -0.124843], [-0.210679, 0.091848, 0.056794, 0.104856, -0.036935, -0.027425, -0.359133, -0.024081, -0.176528, 0.140499, -0.00615, -0.388084, 0.039123, -0.010679, 0.058937, -0.263797, -0.171373, -0.028329, -0.033516, -0.019475, 0.062969, 0.004303, -0.068844, 0.133034, -0.045177, 0.060642, 0.079634, -0.066807, 0.083206, -0.211352, -0.037451, 0.063195], [-0.0245, 0.008805, -0.117072, -0.121804, -0.15472, 0.091824, -0.100251, 0.029953, 0.040185, -0.040725, -0.105727, -0.085717, 0.04693, 0.169312, -0.350931, 0.057558, 0.116972, 0.030336, 0.026003, -0.217468, -0.155511, 0.097388, -0.114505, 0.191077, 0.022882, 0.08711, -0.158729, 0.057604, -0.335964, 0.021353, 0.015221, -0.150929], [0.155633, -0.005629, 0.105155, 0.090668, 0.127707, 0.073096, 0.248496, 0.160613, 0.077687, 0.186965, 0.019337, 0.24447, 0.034958, -0.008621, 0.063009, -0.012941, 0.190827, 0.184872, 0.081606, 0.001039, 0.023196, 0.204934, 0.166425, -0.578311, -0.03221, 0.127149, 0.207465, 0.056069, 0.227708, 0.289343, 0.105356, 0.055167], [-0.174732, 0.056111, -0.149125, 0.040939, -0.143792, -0.06907, 0.06309, -0.15187, -0.147066, 0.23871, -0.010183, -0.104738, 0.082932, -0.238971, 0.037686, 0.024712, -0.039995, -0.203, -0.129553, -0.237198, -0.224046, 0.126338, -0.063559, -0.061969, 0.03289, 0.148133, 0.011197, -0.222554, -0.063538, -0.509967, 0.02222, -0.281054], [-0.236811, 0.029518, 0.120961, 0.166591, 0.140378, 0.116797, 0.185877, -0.154753, -0.155774, 0.151123, -0.184533, -0.143416, 0.088928, -0.167799, 0.175097, 0.056114, 0.096769, -0.038046, -0.074663, -0.006476, 0.111834, 0.231304, -0.098819, 0.029607, 0.097442, 0.078333, 0.1362, 0.090433, 0.142463, -0.014223, 0.019444, -0.295994], [0.12758, 0.017355, 0.049786, 0.115088, 0.159929, 0.147471, -0.096104, -0.120186, -0.108056, 0.128705, 0.057287, -0.056609, 0.066955, -0.083196, 0.312699, 0.122264, 0.198824, 0.032917, 0.099461, 0.052703, -0.047061, -0.026128, 0.212506, -0.068844, 0.068725, 0.133424, 0.04241, -0.093989, 0.241445, -0.133665, -0.040196, 0.23151], [-0.106572, 0.077045, -0.084027, 0.113049, -0.138158, 0.024654, -0.0982, -0.044707, -0.144714, 0.150815, 0.049689, -0.000782, -0.075605, 0.039755, -0.614642, -0.004268, 0.144606, 0.130169, -0.046231, -0.111951, -0.093929, -0.126123, -0.068315, 0.046232, -0.011021, 0.033273, 0.116311, 0.044391, -0.327948, 0.008949, -0.000852, 0.170738], [-0.010036, 0.067892, 0.121971, -0.051791, 0.068283, -0.091379, -0.189753, -0.046179, 0.102093, 0.095072, 0.155659, -0.146945, -0.075668, 0.061348, 0.106277, -0.265466, 0.036913, -0.113781, 0.095656, -0.016256, 0.067701, -0.020114, 0.047705, -0.026065, -0.061235, -0.178536, -0.006309, 0.081921, 0.014647, -0.05259, 0.128449, -0.040752], [0.253089, -0.06819, 0.075006, -0.006157, 0.057537, 0.034393, -0.065719, 0.089314, 0.095256, -0.196674, -0.037767, 0.009991, -0.029588, 0.087553, 0.093265, 0.086686, 0.220305, 0.054022, 0.283278, -0.02029, 0.145864, 0.089312, -0.072844, -0.207355, 0.09049, 0.074673, -0.097284, 0.050075, 0.134036, 0.260946, -0.020994, -0.107138], [-0.028178, 0.091283, 0.018757, -0.023504, 0.055923, -0.158004, -0.089725, -0.057194, 0.121648, 0.013484, 0.024882, 0.089525, 0.058174, 0.048893, 0.169524, -0.081596, -0.027638, 0.006873, 0.000974, 0.093011, 0.154505, 0.012493, 0.043817, -0.035044, -0.102872, -0.092155, -0.031423, 0.017011, 0.057776, -0.091854, 0.126958, -0.019767], [-0.148772, -0.12084, -0.062759, -0.025783, -0.070197, -0.152525, -0.353188, -0.064262, 0.310989, 0.026916, 0.02609, 0.12599, -0.155447, 0.202821, -0.05842, -0.298546, 0.007408, -0.288386, 0.26982, -0.269741, 0.031724, 0.061422, -0.018563, 0.202213, 0.123567, -0.263573, -0.012939, -0.013943, -0.09679, -0.239323, -0.089564, -0.308939], [-0.245159, 0.269158, 0.082882, 0.219695, -0.133993, -0.182235, -0.076009, -0.086573, 0.04939, -0.104264, -0.132393, -0.161285, 0.297152, 0.017198, -0.042161, 0.050303, -0.085887, -0.160389, -0.031055, -0.137015, 0.017498, 0.140638, -0.091984, -0.013431, -0.22759, -0.124619, 0.08196, -0.043381, 0.130538, -0.146742, 0.189735, 0.117686], [0.157192, 0.045642, -0.047434, -0.039371, 0.051778, 0.109684, 0.106416, -0.04557, -0.016603, -0.224406, -0.11924, -0.025117, -0.153251, 0.123459, -0.161644, 0.080389, -0.026554, 0.149346, -0.094121, -0.037186, -0.080906, 0.080133, -0.007104, 0.026273, -0.027848, 0.118625, -0.124404, 0.181009, -0.154625, 0.041964, -0.096563, -0.106377], [-0.207669, 0.045519, -0.036765, -0.092694, 0.046111, -0.052309, -0.116478, -0.03166, -0.024068, 0.143281, -0.089988, -0.135517, -0.069204, -0.072314, 0.004211, -0.10701, -0.043013, -0.136125, -0.040876, -0.134037, 0.06549, 0.087588, -0.035904, 0.060348, 0.007747, -0.143407, 0.011312, -0.080005, -0.071027, -0.33612, -0.026947, 0.002363], [0.132193, 0.138512, 0.054243, 0.061409, 0.303209, 0.04426, 0.125778, -0.05434, -0.235814, 0.256969, 0.040164, -0.240377, -0.102286, 0.060479, 0.126387, 0.055552, 0.009543, 0.074671, -0.101, 0.079395, 0.02404, 0.12436, -0.092907, -0.500419, 0.04467, 0.023332, -0.076615, 0.046473, -0.154955, 0.096691, 0.064276, 0.118414], [0.002645, -0.061171, 0.135292, -0.094129, 0.087517, 0.087666, 0.022312, 0.078359, -0.160623, 0.153103, -0.002282, -0.20005, 0.147252, 0.081665, 0.177176, -0.166189, 0.053262, 0.179658, -0.0102, 0.163565, 0.024702, 0.064695, -0.086029, 0.094516, 0.180177, -0.191428, 0.028439, -0.042314, 0.090418, 0.125548, 0.007808, 0.089905], [-0.106913, -0.029533, 0.105828, 0.061693, -0.083488, -0.019847, 0.051944, 0.096954, -0.057771, 0.001843, -0.015278, -0.083031, -0.017948, -0.145048, -0.439824, 0.002568, -0.0818, -0.006022, -0.022322, -0.059161, 0.031473, 0.064183, 0.047218, -0.001942, -0.10204, 0.118731, -0.037351, 0.086355, -0.066116, -0.025906, -0.034374, -0.02327], [0.166723, -0.105603, -0.098269, 0.056319, -0.143406, 0.016973, 0.164913, 0.035544, 0.125016, -0.056529, -0.022534, -0.066479, 0.088945, -0.00783, 0.122223, -0.006591, -0.012917, 0.114766, -0.07304, 0.054612, -0.159116, -0.16694, 0.154911, -0.201165, 0.168579, 0.097488, 0.057871, 0.023456, 0.056156, 0.161527, -0.02663, 0.102111], [-0.002541, -0.123229, -0.047427, -0.025058, -0.118444, 0.032576, 0.155409, 0.036612, -0.030739, 0.130075, 0.088427, -0.085008, -0.021241, -0.010321, -0.313042, -0.099506, 0.124908, -0.027232, -0.033962, 0.121548, -0.118989, -0.073373, -0.055538, -0.025761, 0.107978, 0.11143, 0.016256, -0.067366, -0.26863, -0.078001, 0.035991, 0.111714]], [-0.128972, 0.14262, 0.101824, 0.115963, 0.038415, 0.075307, 0.073844, 0.083438, -0.055789, -0.124319, 0.005277, -0.165987, 0.030875, 0.014248, -0.042001, 0.166172, 0.104671, 0.015969, -0.140281, 0.031293, 0.13999, 0.077219, 0.076533, -0.047268, -0.189616, 0.135128, 0.061515, 0.047103, -0.052262, -0.141208, 0.114742, -0.013809]),
    ([[0.29716], [-0.157681], [-0.109673], [-0.026496], [-0.152833], [0.124204], [0.317355], [0.181202], [0.195189], [-0.298015], [-0.127153], [0.149133], [-0.09242], [0.146063], [-0.300647], [0.262165], [0.213894], [0.255705], [0.10719], [-0.175777], [-0.081514], [-0.150661], [0.105866], [0.107272], [0.273754], [0.086975], [-0.075018], [0.086797], [-0.165658], [0.25245], [-0.166475], [-0.092994]], [0.098582]),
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

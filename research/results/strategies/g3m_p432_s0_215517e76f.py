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
MLP_MEAN = [-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.220683, 0.0, 0.0, 6.026084, 6.025111, 0.0, 1e-06, 0.0, 0.0, 0.0, 0.0, -0.000252, 4.0616]
MLP_SCALE = [0.929959, 0.803688, 0.759501, 0.661356, 0.574299, 2.052154, 13.216879, 0.618244, 12.352522, 0.69158, 0.644442, 0.538965, 1.631655, 1.631465, 0.999997, 4.391726, 0.983446, 0.325461, 130.147293, 314.709808, 934.893738, 1.341869]
MLP_LAYERS = [
    ([[0.155288, 0.085529, -0.122195, -0.045753, -0.130292, -0.224895, -0.593522, 0.252086, 0.104046, -0.090947, -0.056806, -0.190817, 0.16898, -0.214345, 0.122857, -0.055988, -0.086472, -0.559777, 0.07793, -0.046574, -0.130199, 0.085026, 0.155553, -0.031403, 0.225437, -0.398043, 0.268533, 0.048908, 0.864973, 0.211843, 0.075916, -0.001424], [0.169384, 0.124091, -0.226965, 0.008176, -0.146204, -0.4246, 0.186376, -0.464685, -0.025149, 0.16349, 0.200108, -0.002412, -0.06129, -0.075587, -0.072541, -0.117171, 0.158214, -0.026539, 0.097524, 0.376286, -0.445037, -0.142468, 0.373969, 0.037192, 0.371926, -0.211875, -0.066826, 0.112989, 0.208508, -0.017814, 0.015188, 0.030401], [-0.34723, -0.158416, -0.061589, 0.086241, 0.109486, -0.422429, 0.449874, -0.223961, 0.081091, 0.13344, 0.069417, 0.158353, 0.07135, -0.137756, -0.107721, 0.379671, 0.191203, 0.517461, -0.078178, 0.317759, -0.373512, 0.004407, 0.453167, -0.161083, 0.481431, 0.209167, 0.007686, -0.18387, 0.26698, -0.262424, 0.266547, 0.066403], [-0.12244, 0.374879, 0.14484, 0.298746, 0.294302, 0.467614, -0.067378, -0.042432, -0.24623, 0.213879, -0.035982, -0.025226, -0.070027, 0.112151, -0.049977, 0.149125, -0.090524, 0.423467, 0.135731, -0.031383, 0.203027, 0.207038, 0.005677, 0.079144, -0.075277, -0.02949, 0.288517, 0.018761, -0.136408, -0.139434, -0.37936, -0.109645], [-0.39747, -0.049356, -0.276899, -0.120125, -0.026942, 0.270944, 0.009612, -0.020876, 0.057022, -0.44498, -0.054179, 0.227808, 0.39658, -0.176578, 0.009541, -0.033152, -0.221351, 0.301986, 0.510409, 0.091234, -0.135296, -0.091554, -0.078548, -0.026406, -0.371093, 0.091135, 0.017945, 0.234722, -0.100398, 0.63737, 0.197926, -0.080007], [0.104908, -0.425178, 0.224604, -0.018604, 0.380181, 0.373353, 0.210317, 0.118078, -0.033385, 0.052382, 0.292546, 0.033644, 0.077897, 0.245097, 0.020383, -0.096593, 0.303117, 0.153332, -0.051973, -0.16109, 0.205713, -0.123905, -0.081735, 0.048788, -0.73403, 0.266901, -0.449235, -0.063515, -0.442014, -0.147103, 0.302741, -0.424534], [-0.719429, -1.141893, 0.294785, -0.125361, 0.829044, -0.53619, -0.579551, -0.151128, 0.293226, 0.256218, -0.223611, -0.707108, -0.45497, 0.095953, -0.280741, 0.347422, -0.344583, 0.427207, -0.349957, 0.052592, -0.047635, 0.099793, -0.007263, 0.387682, 0.446755, 1.073645, -0.280355, 0.60888, 0.051107, -0.417848, 0.291982, -0.239212], [0.032985, 0.001594, 0.103523, -0.093227, 0.046512, -0.012963, -0.011404, 0.130113, 0.06963, 0.172111, -0.062054, 0.060852, -0.253201, -0.182013, 0.108386, 0.502755, 0.206842, 0.003357, 0.028521, -0.083308, -0.012338, -0.066484, 0.070025, -0.019086, 0.11974, -0.167666, 0.282376, 0.002348, 0.009817, 0.066155, 0.06134, -0.058914], [0.024473, 0.145078, -0.141294, 0.448556, -0.079276, -0.265346, 0.212276, -0.442538, -0.592752, 0.308457, -0.793473, -0.194652, -0.224384, -0.863725, -0.301193, 0.468927, 0.33385, 0.804879, -0.7126, 0.248634, -0.423198, 0.06577, 0.361829, -0.081506, -0.751082, 0.652581, -0.867003, 0.155839, 0.539702, -0.43161, -0.089414, 0.187309], [0.433023, 0.032518, 0.356653, 0.275799, -0.317646, -0.489947, 0.386265, -0.539259, -0.188052, 0.397576, -0.214453, 0.250162, -0.013012, -0.430052, 0.247715, 0.245199, -0.787558, -0.278692, 0.051567, -0.299862, -0.037197, 0.379638, -0.188002, -0.020314, -0.206329, 0.05035, -0.021535, 0.10644, -0.268414, 0.007876, 0.324046, -0.339355], [0.187462, 0.031424, 0.067898, -0.077465, 0.160637, 0.070396, 0.122543, 0.010756, 0.080044, -0.162979, -0.142437, 0.13247, 0.109111, 0.032071, 0.12683, -0.143819, -0.126788, -0.00391, 0.165844, -0.065958, -0.3119, 0.163386, 0.016371, -0.049439, 0.057303, 0.198948, -0.049623, 0.070394, -0.062416, -0.042596, -0.273921, -0.091613], [-0.35819, -0.073412, -0.439633, -0.114696, -0.655913, -0.29677, 0.071927, -0.086002, -0.794111, -0.018946, 0.039002, 0.007676, 0.149119, -0.322889, 0.167194, 0.111005, 0.042673, 0.064617, 0.059114, 0.531709, 0.035411, -0.133866, 0.197533, 0.047907, -0.032413, -0.039589, -0.208722, 0.092143, 0.041276, -0.253039, 0.306269, 0.555724], [0.024236, -0.26063, -0.019322, -0.338864, -0.152875, 0.124644, -0.050783, -0.29293, 0.001457, -0.14295, 0.200528, -0.378548, -0.162438, -0.018329, -0.083932, 0.218376, 0.154111, 0.001252, -0.065519, 0.023978, 0.149102, -0.101986, 0.006663, 0.347675, -0.021831, -0.03467, 0.050561, -0.162086, -0.081774, -0.046553, -0.449418, 0.069232], [-0.061718, -0.233105, -0.444522, -0.060435, 0.102615, -0.161072, -0.037671, -0.043637, 0.11067, -0.394173, 0.143385, -0.119884, -0.472595, -0.194447, 0.242451, 0.024163, 0.094773, 0.028929, 0.024643, 0.033233, 0.24915, -0.043925, -0.172501, -0.110202, -0.030413, 0.191147, 0.066307, -0.427886, -0.002249, -0.163925, -0.149949, -0.179747], [-0.052977, 0.075081, -0.464403, -0.959115, 0.084934, -0.152417, 0.536928, -0.502159, 0.30396, 0.26943, -0.253302, 0.244718, -0.204422, -0.782771, -0.419823, -0.588526, 0.054756, -0.204294, -0.53883, 0.072082, -0.228628, 0.663269, -0.168612, 0.385162, 0.284081, -0.053455, -0.101211, -0.191218, -0.032428, 0.271699, -0.294132, 0.106474], [-0.030938, 0.057888, -0.047381, 0.54799, 0.070034, 0.037598, -0.250057, 0.043756, -0.117926, -0.055202, -0.604471, 0.100866, 0.441741, 0.123928, 0.366836, 0.1775, 0.290743, -0.099688, 0.069363, 0.065039, -0.028643, -0.163395, -0.152344, -0.256753, -0.082521, 0.172481, 0.32454, -0.109093, -0.179587, -0.43088, 0.329191, -0.395564], [-0.149456, -0.048208, 0.293768, 0.5506, -0.918559, 0.131556, -0.231322, 0.876257, -0.404587, -0.05793, 0.684707, -0.794323, 0.063211, 0.482827, 0.377796, 0.407328, -0.349303, 0.00364, 0.792809, -0.002965, -0.206249, -0.244946, 0.12488, -0.501905, -0.330169, -0.255028, 0.138066, 0.004769, 0.115058, 0.165029, 0.12639, 0.869518], [0.199166, 0.092284, 0.200534, -0.040303, 0.053648, -0.142486, -0.572957, 0.336768, -0.117544, 0.292009, -0.148205, -0.342898, -0.159322, 0.084488, 0.016335, 0.151236, 0.327912, -0.248965, -0.217035, -0.004003, 0.029375, 0.305328, 0.330228, -0.195261, 0.458339, -0.104173, -0.012781, -0.131449, -0.246853, -0.677228, 0.011039, 0.107916], [0.094455, -0.06366, 0.023749, 0.073129, 0.018768, -0.023423, -0.136954, -0.005669, 0.013177, -0.112201, -0.1732, 0.027333, -0.008483, 0.065584, -0.074029, -0.008383, -0.028623, 0.027418, -0.048208, -0.000703, -0.069475, -0.02703, 0.045308, -0.030882, -0.015582, 0.128039, 0.120396, 0.049408, 0.018477, -0.022244, 0.206386, 0.007479], [-0.319888, -0.945678, 0.008473, -0.332843, -0.149066, -0.027849, -0.028527, -0.277198, 0.054296, 0.130219, 0.151329, -0.065595, 0.031926, -0.012209, 0.241916, 0.082004, 0.307687, 0.051979, -0.355611, 0.156602, -0.233188, -0.657151, 0.046706, 0.012575, 0.050335, 0.698615, -0.946139, 0.129679, -0.008403, 0.515481, 0.151208, 0.052407], [0.083409, 0.033566, 0.020554, 0.037219, 0.181798, 0.125046, -0.004134, 0.037704, -0.048857, 0.181831, 0.08453, -0.026527, -0.093473, -0.046535, -0.060869, 0.087287, 0.196144, -0.228953, -0.235678, 0.027837, 0.06629, -0.038488, 0.106575, -0.016083, -0.051322, -0.071759, -0.182068, -0.178612, -0.000495, -0.11571, -0.005724, 0.051452], [0.028097, -0.166691, -0.049599, -0.154097, 0.336993, 0.013773, 0.070888, 0.013789, -0.035149, 0.016153, 0.145647, -0.102863, -0.021641, 0.105172, -0.664603, 0.338006, -0.220356, -0.036863, -0.058299, -0.071808, 0.197217, -0.008522, -0.126793, -0.866621, -0.101547, 0.040926, 0.085393, 0.897405, 0.018894, -0.013016, -0.050772, 0.106538]], [-0.645515, -0.449735, -0.191822, -0.306654, -0.302604, -0.414824, 0.123286, -0.225298, -1.028041, -1.040726, 0.479734, -0.272742, -0.231527, 0.041611, -0.2904, -0.074651, 0.58277, -0.220608, -0.085977, -1.135454, -0.475614, -0.241305, 0.015631, -0.224223, -0.321572, -0.157796, 0.285941, 0.439528, -0.249142, 0.030158, -0.06206, -0.647469]),
    ([[-0.29353, -0.285122, 0.204432, -0.64911, 0.237851, 0.242145, 0.075509, -0.412016, -0.094457, 0.129366, 0.006144, 0.10184, -0.042091, 0.329342, -0.447331, -0.329919], [-0.354503, -0.078601, -0.228545, 0.187945, 0.146864, -0.413728, 0.024551, -0.37327, 0.092129, 0.044668, -0.212622, 0.22582, -0.168692, 0.23527, -0.056909, -1.36736], [-0.139738, 0.144087, 0.07882, -0.532318, -0.144529, 0.221855, 0.28912, 0.249015, 0.082592, 0.11492, 0.192948, 0.045301, -0.113305, 0.272795, 0.315432, -0.174709], [-0.510277, 0.03003, -0.037867, 0.22945, -0.46268, 0.368513, -0.123184, -0.451365, 0.165582, -0.149187, 0.077068, -0.115991, -0.064094, -0.183036, 0.390197, -0.193158], [-0.396485, 0.545431, -0.423183, -0.01956, -0.139317, -0.398842, -0.505348, -0.116488, -0.134262, 0.003699, 0.273063, -0.460723, -0.187741, -0.053533, -0.173132, 0.432914], [0.014446, -0.431808, 0.246008, 0.421995, 0.1032, 0.491551, 0.195939, 0.245269, 0.046138, 0.311982, 0.31989, 0.632337, -0.039632, -0.442817, -0.294646, -0.497521], [0.20905, -0.219077, 0.515227, 0.282212, 0.156222, 0.311052, 0.465429, 0.123883, 0.34361, 0.178433, 0.030485, 0.160871, -0.12025, -0.200639, -0.252413, -0.370203], [-0.241324, -0.202051, -0.118315, -0.242691, -0.214563, -0.531101, 0.357361, -0.049965, 0.335054, 0.031816, 0.146769, 0.12704, -0.128637, 0.296123, 0.362268, 0.134984], [-0.132513, -0.028127, -1.052242, 0.187779, -0.271295, -0.254647, 0.121861, -0.539333, 0.12599, 0.28921, 0.186841, -0.516527, 0.050551, -0.274633, -0.026973, -0.540532], [0.145869, 0.00774, -0.174042, -0.220345, -0.203552, -0.338933, 0.520114, 0.128728, -0.868745, 0.426447, 0.578555, 0.104271, -0.141217, -0.374674, -0.183525, 0.39398], [-0.007519, 0.387115, -0.16549, -0.141147, -0.260358, -0.324416, -0.040043, -0.047594, -0.447366, -0.101788, 0.317082, -0.292468, -0.18268, 0.168687, 0.021134, -0.770365], [-0.337655, -0.756922, -0.050065, 0.094922, 0.253799, -0.014852, 0.097165, 0.080029, -0.053144, -0.106277, -0.418325, 0.146046, 0.096811, -0.509939, -0.5636, -0.080147], [-0.16673, -0.110264, 0.006028, 0.005202, 0.135691, 0.098704, 0.08951, 0.189959, -0.014499, -0.257704, -0.332896, -0.235038, -0.014589, 0.011821, 0.488412, -0.055055], [-0.078591, -0.145972, -0.648515, 0.221004, 0.157005, 0.195011, 0.147342, 0.180227, 0.268249, 0.263516, 0.101245, 0.317366, 0.140696, -0.348506, 0.184937, -0.497558], [-0.336851, 0.213898, 0.192936, 0.235063, 0.01188, 0.23745, 0.050349, 0.098398, -0.056884, -0.282524, 0.150324, -0.053256, -0.091693, 0.262745, 0.042793, 0.200425], [-0.113801, 0.058623, 0.002917, 0.11573, -0.164692, -0.009669, -0.179107, 0.014111, -1.299189, 0.110747, 0.138863, -0.209322, -0.1284, 0.036049, 0.120566, 0.422849], [0.124878, -0.273251, -0.292547, 0.13907, 0.107337, 0.130742, -0.260758, 0.121137, -0.222993, -0.660909, -0.014097, -0.358071, -0.015696, 0.080033, -0.191798, -0.959799], [0.165894, -0.568496, 0.256996, 0.112683, 0.278566, 0.173273, 0.373733, 0.316419, 0.372121, 0.452965, -0.226397, 0.240427, -0.043719, 0.222233, -0.020045, -0.048526], [0.064633, 0.398306, -0.231129, -0.14142, -0.177832, -0.147104, -0.582609, -0.450284, -0.187011, 0.049762, 0.155525, -0.541886, 0.066597, 0.135963, -0.011916, -0.00717], [0.217517, -0.690126, 0.404643, 0.419876, 0.332989, -0.055289, -0.379186, 0.362628, 0.377306, 0.650906, -0.375758, -0.798217, -0.179713, 0.233825, -0.954622, -0.076358], [0.1859, -0.126305, 0.105907, -0.092411, 0.143652, -0.381027, 0.163658, 0.032275, 0.106589, 0.297521, 0.017429, -0.11488, -0.027061, 0.148444, -0.244961, 0.226074], [0.20111, -0.125157, -0.3372, -0.376693, 0.421468, -0.310794, -0.141339, -0.015209, 0.09428, 0.169652, -0.393919, 0.319527, 0.052779, -0.173273, -0.252469, 0.055649], [-0.065623, -0.066211, 0.089209, 0.19446, 0.209265, 0.010079, -0.000283, 0.136549, -0.030678, -0.065507, -0.143399, 0.203132, -0.093451, -0.396698, 0.041085, 0.090273], [0.08836, 0.11572, -0.118138, -0.20182, -0.750874, -0.254908, 0.0099, -0.045723, -0.059264, 0.279145, 0.129248, 0.124771, -0.10721, -0.210813, -0.022291, -0.608386], [0.603532, -0.545538, 0.250938, 0.519401, -0.017461, 0.585055, 0.468499, 0.150329, -0.085008, 0.103383, 0.479101, 0.330267, 0.025242, 0.078039, -0.145656, 0.193395], [0.214096, 0.400611, -0.270959, -0.213834, -0.313673, 0.043735, -0.425599, -0.301952, -0.924306, 0.112673, 0.069598, -0.412026, -0.16266, -0.219001, -0.114379, 0.189807], [0.151508, 0.402398, -0.196341, 0.140448, -0.151961, -0.783148, -0.074861, -0.259826, -0.250717, -0.081378, 0.486591, -0.223938, 0.008746, -0.332384, -0.069375, -0.30888], [0.276567, -0.037373, -0.240325, -0.153297, 0.17481, -0.087406, -0.025119, -0.045349, -0.154421, -0.172296, -0.016061, -0.297369, -0.177204, -0.746723, -0.28927, 0.064251], [0.236458, -0.454665, 0.333234, 0.167858, 0.129236, 0.165271, 0.001899, -0.03539, 0.461831, 0.225867, -0.119248, 0.924019, 0.028418, 0.247103, -0.05566, 0.230826], [-0.010516, -0.52946, 0.357897, 0.347678, 0.185423, 0.019316, 0.327001, 0.110278, -0.112302, 0.53465, 0.013843, -0.138256, -0.191443, -0.070038, 0.166598, -0.305625], [-0.111315, 0.071785, 0.289168, -0.010253, 0.108819, -0.022195, -0.126709, 0.095677, -0.183937, -0.237395, -0.101743, -0.359752, 0.057873, 0.367158, 0.136219, -0.117705], [0.575903, 0.029544, -0.133409, -0.141854, -0.161914, -0.23119, -0.121844, -0.04903, -0.149392, -0.431837, 0.047811, -0.214762, -0.181878, -0.107394, -0.603486, -0.973174]], [0.207385, 0.257001, 0.161661, 0.010951, -0.124344, -0.471704, 0.165022, 0.510669, 0.317936, -0.63953, 0.099869, -0.036568, -0.195196, -0.418547, 0.143969, -0.130548]),
    ([[0.257435], [0.336443], [0.423128], [0.352855], [0.250528], [0.633337], [-0.256437], [0.323972], [-0.561356], [-0.595877], [-0.232186], [-0.418981], [0.275722], [0.773338], [0.373855], [0.977466]], [-0.340142]),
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
SEQ_WI = [[-0.096833, 0.685332, -0.147603, 0.792315, -0.455857, -0.465564, -0.104865, -0.541075, 1.049705, 0.384662, -0.61291, -0.421185, -0.784009, 0.035678, -0.526065, -0.332709, 0.51042, -0.136612, -0.277844, -0.580325, -0.29082, -0.043602, -0.073151, -0.221225, -0.142207, 0.068589, -0.169995, 0.720423, -0.033656, -0.181759, -0.493843, -0.148159, 0.101183, 0.098564, -0.212574, 0.11528, -0.319416, -0.369158, 0.198896, 0.242997, -0.160406, -0.174665, -0.098387, 0.032622, -0.137823, -0.018891, 0.085529, -0.87428], [0.158156, -0.246441, -0.069516, 0.240057, 0.207491, -0.314061, 0.041922, 0.342954, 0.186851, -0.132304, -0.938287, 0.061709, -0.278211, -0.170146, 0.128159, 0.247823, -0.52276, 0.113934, -0.509005, 0.20705, -0.16795, -0.144241, 0.01398, 0.192939, 0.247386, -0.592753, 0.364092, -0.806999, 0.184805, 0.037387, -0.172723, 0.104974, -0.034642, -0.200493, 0.747935, -0.005552, 0.140295, 0.2294, 0.158254, -0.302255, -0.146273, -0.763906, -0.279419, -0.600658, -0.022701, 0.162936, -0.043772, 1.034753], [0.24766, 0.30799, -0.403868, -0.275123, 0.38358, 0.139145, -0.22972, 0.033816, -0.09713, -0.039754, 0.261332, -0.785041, -0.129931, -0.652201, 0.861903, 0.156634, 0.37375, 0.526645, -0.097088, 0.235861, 0.577131, -0.251913, -0.193339, 0.016258, -0.049701, 0.375873, -0.347884, 0.607912, 0.422416, 0.778036, 0.135155, -0.143994, 0.188107, 0.024516, -0.194872, 0.170753, 0.546949, -0.01602, -0.221036, 0.191602, 0.18233, 0.202357, -0.166644, -0.174983, 0.37382, -0.166094, 0.370254, -0.41264], [-0.467649, -0.070055, -0.475753, 0.365065, 0.145954, 0.047527, 0.663156, -0.517142, -0.205624, -0.050436, -0.244209, -0.348784, -0.370298, -0.477094, 0.319863, -0.08656, -0.131381, 0.144599, -0.255402, 0.116662, 0.492496, 0.346518, -0.435118, -0.160683, -0.132996, -0.52327, -0.042334, 0.042339, -0.095534, 0.55936, 0.07108, 0.401283, 0.162364, 0.249869, 0.080141, -0.133418, 0.587269, 0.016005, 0.074744, 0.174594, -0.04941, -0.033413, 0.335523, -0.324518, 0.282389, 0.217488, -0.229291, -0.086662], [0.216777, 0.024961, -0.460561, -0.102655, -0.57411, 0.681443, 0.671475, -0.093813, -0.177498, -0.804493, 0.579841, 0.256272, -0.511118, 0.490968, 0.382569, 0.167631, 0.36381, 0.571581, -0.573248, 0.367045, 1.446925, -0.105753, -0.465158, 0.02115, 0.504728, -1.347551, 0.314405, -0.789208, -0.248412, -0.029051, -0.800352, -0.033164, -0.039593, -0.03695, -0.510945, -0.187068, 0.213604, -0.359935, -0.116695, 0.126083, -0.207499, -1.003464, -0.688478, 0.121678, -0.265923, -0.155097, -0.876824, 0.182728], [-0.706382, -0.598173, 0.619355, -0.62369, -1.181676, -0.140039, 0.510235, 0.134317, -0.004644, -0.16554, 0.360921, -0.046828, -0.23905, 0.876619, 0.170536, -0.486981, -0.158727, -2.302583, 0.20431, 0.366207, -0.349637, 0.217684, 0.153294, -0.198007, 0.427341, 0.037608, 0.017115, 1.106086, -0.233776, -0.311129, 0.020521, -0.177369, -0.270316, -1.796706, 0.122331, 0.008472, -0.100147, -0.019255, 0.259018, 0.479162, -0.293053, -0.061193, -0.227027, 0.01963, -0.79648, -0.21729, 0.650557, 0.461496], [-0.320107, -0.442833, -0.244258, 0.106422, 0.052346, -0.37089, 0.458242, 0.223617, -1.044585, 0.476142, -0.065878, -0.142767, -0.214226, -0.429178, 0.067899, 0.568295, -0.040527, -0.297076, -0.102718, -0.242848, -0.330888, -0.049889, -0.126941, -0.381751, 0.172235, 0.378691, 0.21751, 0.097779, -0.455196, 0.434805, -0.332744, -0.173374, 0.096368, -0.152208, -0.218946, -0.077685, -0.04119, 0.347556, -0.576716, 0.045601, 0.183765, 0.36199, 0.206248, 0.328314, -0.156328, -0.615187, -0.27282, 0.127934], [-0.205939, -0.07556, -0.623081, -0.032791, -0.129622, 0.002067, 0.608998, 0.074306, -0.637328, -0.422237, -0.092852, -0.393543, -0.034667, -0.704102, 0.095576, 0.012376, 0.162308, -0.170254, -0.0426, -0.221192, -0.054356, 0.066276, -0.153069, -0.131069, -0.085351, 0.427059, 0.176553, -0.189607, 0.187965, 0.128682, -0.254833, -0.282975, 0.319999, 0.062281, -0.498073, 0.024687, -0.302978, 0.01887, 0.168608, 0.075678, -0.062437, -0.066977, -0.09112, -0.102004, 0.034471, -0.27331, -0.004605, 0.186127], [-0.301152, 0.176478, -0.731389, 0.040638, 0.477314, 0.059946, 0.549027, 0.081869, -1.120181, -0.05715, -0.336182, 0.307484, 0.083734, -0.701107, 0.114605, 0.232543, -0.235656, -0.244051, -0.181854, -0.287173, 0.055054, -0.106656, -0.091879, -0.027423, 0.162383, 0.54977, 0.309115, 0.170474, -0.332857, 0.165413, -0.316937, -0.011713, 0.282553, -0.140519, -0.027264, -0.421225, -0.245355, -0.036769, 0.19485, -0.028986, 0.005824, 0.089424, 0.073456, -0.358138, -0.212578, 0.274014, 0.110083, -0.100647], [0.63883, -0.495193, -0.318648, 0.260759, -0.136149, 0.178143, 0.158175, -0.299267, -0.550082, 0.113491, 0.012952, -0.043553, -0.183075, -0.059148, -0.47272, 0.474193, -0.126801, -0.619139, 0.639875, 0.080765, -0.177379, -0.441591, 0.228918, 0.233746, -0.004878, -0.19541, 0.08854, -0.13667, 0.144756, 0.418774, 0.519671, 0.317918, -0.602227, 0.183606, 0.141359, 0.133079, 0.169295, 0.004274, 0.175479, -0.231046, -0.347619, -0.146511, -0.011907, 0.247324, -0.186322, 0.083886, -0.264047, -0.227823], [-0.162275, 0.359991, -0.038256, 0.123306, -0.217265, -0.081442, 0.601089, 0.029066, 0.34605, 0.220027, -0.446975, 0.67101, -0.27813, 0.072642, -0.119798, 0.075288, 0.037205, -0.106928, -0.032726, -0.228302, -0.352398, 0.337215, -0.000495, 0.099893, -0.580613, -0.232264, -0.230698, -0.270441, -0.16222, -0.451515, 0.05409, 0.174169, 0.124213, -0.106302, 0.314827, -0.156467, 0.034318, 0.131989, 0.151168, -0.014273, 0.039525, -0.054135, 0.048083, 0.210093, -0.166152, 0.151676, -0.151587, 0.135423], [-0.577774, -0.177985, -0.648086, 0.390441, -0.253493, 0.061294, -0.202926, -0.08515, 0.710813, -0.104449, -0.50297, 0.52949, 0.085751, 0.088117, -0.160411, -0.243198, -0.742293, -0.257356, -0.545147, -0.443188, -0.107074, 0.147005, -0.160887, -0.351279, -0.131104, 0.173103, -0.0624, -0.026373, -0.011489, -0.680778, 0.07893, -0.180933, -0.178391, -0.044798, 0.060897, -0.1714, -0.074052, 0.389151, -0.209748, 0.018306, 0.09267, 0.039799, -0.213159, 0.135009, -0.044022, -0.010956, -0.050231, 0.072185], [-0.03478, 0.234063, 0.600482, 0.214565, 0.060847, -0.190331, 0.66017, -0.263559, -0.403333, -0.093642, 0.075957, 0.146562, -0.51904, -0.196374, 0.301388, 0.020488, 0.310373, 0.406338, 0.324453, -0.207713, -0.605529, 0.373564, -0.083454, -0.012497, -0.106245, 0.024043, 0.092651, 0.07302, 0.347734, 0.253153, -0.076, -0.100598, -0.05904, -0.246124, -0.035856, -0.355135, -0.168526, -0.165507, -0.081077, 0.062387, 0.046837, 0.081824, 0.128472, -0.077495, 0.000605, -0.152258, -0.162679, -0.209273]]
SEQ_BI = [0.074223, 0.413626, 0.326993, -0.203173, 0.274264, 0.323751, 0.141363, 0.298163, -0.300965, -0.195994, -0.174311, 0.116479, 0.235903, 0.147824, 0.33267, -0.047195, 0.497507, 0.640916, 0.487484, 0.373009, 0.73979, 1.140775, 0.949409, 0.792092, 1.138383, 0.383461, 0.538026, 0.255422, 0.855251, 0.486526, 0.489498, 0.196673, -0.413252, -0.072644, 0.256158, 0.267991, -0.22993, -0.460403, -0.139437, 0.07791, 0.475685, 0.020663, -0.188608, -0.23532, 0.08528, -0.262589, -0.353932, 0.328181]
SEQ_WH = [[0.155577, -0.414915, -0.255435, -0.031725, 0.19327, -0.318537, 0.217849, 0.256526, 0.557658, -0.144531, 0.033332, 0.120868, 0.275079, 0.012499, 0.130171, 0.641035, -0.105458, -0.036343, -0.63962, 0.555896, -0.795436, -0.390453, -0.484861, -0.064638, -0.538061, -0.215188, -0.525881, 0.09344, 0.134467, -0.149546, -0.78595, -0.542192, 0.813977, -0.343438, -0.226021, 0.048633, 0.51548, 0.527232, -0.342611, 0.26021, 0.362536, -0.256955, 0.161896, 0.033373, 0.046056, -0.391026, 0.364351, -0.395364], [0.274238, 0.079991, 0.477571, -0.080197, 0.085598, 0.401435, -0.709303, -0.738387, -0.960126, 0.398432, 0.225851, 0.476075, 0.496919, -0.40423, -0.351864, 0.015416, -0.211849, 0.364059, 0.672034, 0.58471, 0.646316, 0.501776, 0.744808, 0.276964, 0.591925, 0.285865, 0.004902, -0.255475, -0.347662, 0.027232, 0.231334, 1.058625, -0.127596, 0.516511, 0.24977, -0.59994, 0.229608, -0.05524, -0.033333, -0.376307, -0.538991, 0.190147, -0.027647, -0.549769, -0.028485, -0.790589, 0.040589, -0.200974], [0.788019, -0.2882, -0.061207, -0.512585, -0.085027, 1.183922, -0.157532, -0.130591, -0.644819, 0.125737, -0.398162, 0.299722, -0.83248, -0.442855, 0.146042, -0.151279, -0.06083, 0.346434, 0.455528, 0.47688, -0.062921, 0.818008, -0.130524, 0.938948, 0.88258, 0.01243, 0.692352, 0.4377, -0.364448, 1.111582, 0.195159, 0.769801, -0.296244, 0.22115, 0.470333, 0.307744, 0.284767, -0.622574, 0.746131, 0.085671, -0.233376, 0.120516, 0.164461, 0.033093, -0.391189, -0.079186, -0.247535, 0.097332], [-0.782511, -0.275504, 0.052319, 0.117278, -0.208828, -0.286475, -0.154106, -0.371804, 0.70807, -0.340685, -1.018892, -1.340587, -0.386235, -0.558145, 0.359522, -0.48834, 0.585659, -0.146282, 0.282168, -0.199087, -0.264304, -0.261531, 0.116696, 0.109701, -0.510444, 0.114916, 0.426348, -0.225703, -1.11646, 1.106009, 0.423573, 0.277187, -0.256019, -0.637396, 0.326784, 0.625604, -0.285808, -0.491521, 0.107377, 0.359598, 0.397613, 0.275971, -0.294079, 0.528691, -0.690083, -0.330415, 0.032141, 0.485287], [0.374139, -0.191722, -0.38426, 0.337599, -0.591568, 0.374275, -0.151965, -0.025594, 0.119522, 0.44228, -0.461572, 0.038752, 0.312515, 0.354339, 0.040494, 0.327807, -0.417236, 0.547939, 0.781514, -0.122745, -0.294888, -0.361991, 0.138201, -0.640522, -0.761155, -0.82729, -0.791725, -0.38485, -0.887436, -0.224796, 0.095732, -1.087188, 0.126573, -0.030725, -0.14073, 0.085227, 0.171691, 0.539523, -0.066092, -0.09942, 0.280059, 0.18494, 0.054111, -0.145528, 0.286276, -0.114375, -0.011704, 0.014978], [0.457505, -0.003212, -0.517193, -0.011822, -0.059154, 0.020122, 0.09561, 0.095454, 0.550055, 0.180212, -0.101599, 0.552562, -0.134443, -0.472422, -0.115437, 0.645929, -0.943398, -0.124379, -0.648575, -0.046295, -0.738269, 0.538011, -0.743006, -0.751082, -0.937276, -0.56514, -0.771928, 0.131221, -0.419348, -0.668664, -0.471396, -0.876585, 0.534476, 0.063708, 0.009392, -0.276717, 0.205085, 0.548783, -0.104262, -0.389216, 0.470269, -0.085635, 0.072352, -0.135193, 0.118089, 0.397685, 0.225143, -0.555729], [0.168503, -0.915652, 0.347399, 0.434794, -0.305127, -0.440204, -0.167307, -0.387666, -0.191567, -0.205472, -0.209794, 0.414837, -0.271488, -0.768555, -0.456398, -0.422222, -0.415549, -0.341763, 0.426697, -0.176745, -0.204317, -1.37206, -0.613514, 0.370829, -0.014051, 0.434929, -0.096116, 0.566985, -0.416144, -0.290026, -0.274837, -0.478031, -0.415481, 0.029837, -0.640756, -0.31948, -0.308066, -0.129292, 0.480884, 0.20156, -0.194131, -0.218665, 0.060193, 0.210324, -0.267611, -0.49897, 0.222402, 0.130227], [0.011691, 0.990727, 0.204862, 0.321198, -0.21386, -0.456409, 0.537518, 0.226535, 0.652555, -0.131225, 0.568603, -0.541901, 0.380987, 0.876281, 0.752919, -0.069339, -0.541589, 0.379372, -0.07454, 0.111936, -0.048876, -0.304568, -0.732988, 0.468639, -0.07205, 0.997745, 0.044912, 0.516378, 0.348067, -0.049677, 0.892978, -0.221817, 0.012542, 0.300921, -0.355471, 0.06022, 0.397024, -0.422519, -0.47075, 0.441413, 0.43246, 0.136214, 0.342751, 0.094916, -0.131837, 0.271342, 0.099589, -0.114192], [-0.063123, 0.269986, -0.785038, -0.037831, 0.087487, -0.299881, 0.675313, 0.936075, 0.604823, -0.252384, -0.292357, -0.943916, -0.253209, 0.268087, 0.173017, 0.019529, 0.629509, 0.787698, 0.682773, -0.272873, -0.394271, 0.050966, 1.410473, 0.396427, 0.080639, 0.069489, 0.082026, 0.097993, 0.008645, 0.638715, 0.761716, 1.089408, 0.337081, -0.460203, -0.2911, 0.702727, -0.053171, -0.370461, -0.719431, 0.080539, 0.411114, -0.554624, 0.082709, -0.585081, 0.010573, 0.347455, -0.16626, 0.122099], [0.728081, -0.437052, 0.048516, -0.275857, 0.431781, -0.093267, -0.202554, -0.300883, -0.208459, 0.495244, 0.80195, 0.840798, 0.428628, -0.564973, 0.035344, -0.022609, 0.348361, -0.836303, 0.158135, -0.277443, 0.008584, 0.527564, 0.358086, -0.472288, 1.097732, -0.235025, -0.036601, 0.168453, -0.345606, 0.080794, 0.184528, -0.433336, -0.353812, 0.454601, 0.71128, -0.13057, -0.275019, 0.210605, 0.395625, -0.357436, 0.143569, 0.63073, 0.484387, 0.71078, -0.283877, 0.152751, 0.600803, 0.09108], [-0.048384, 0.128385, -0.227438, -0.365672, 0.92136, 0.231625, 0.064014, -0.069362, -0.539009, 0.529766, 0.745147, 0.449225, 0.400211, -0.075359, 0.01619, -0.66689, -0.030121, -0.369862, 0.01298, -0.368118, 1.371658, -0.701923, -0.408177, -0.084745, 0.07777, -0.710908, 0.890381, -0.59455, 0.106423, -0.285047, 0.430352, -0.081443, 0.09037, 0.169226, -0.232597, -0.009875, -0.396895, -0.317671, 0.395001, 0.110176, -0.273619, 0.494712, 0.267086, 0.415168, -0.168263, 0.085418, 0.112047, -0.133984], [-0.239864, -0.434199, 0.070903, 0.449675, 0.346983, -0.65797, 0.385472, -0.385175, 0.658306, -0.218342, 0.127058, -0.289681, -0.070996, -0.184703, -0.46862, 0.274376, -0.219174, -0.768838, 0.213904, -0.555994, -0.44068, -0.565348, -0.19956, -0.493865, 0.718715, -0.273549, -0.700228, -0.181307, -0.294704, 0.499636, -1.282738, -0.671393, -0.054887, 0.151911, -0.237522, -0.337457, -0.290874, 0.35369, -0.331478, 0.227128, 0.459741, 0.163699, -0.409563, 0.554851, -0.112609, 0.064665, 0.471164, 0.068677], [0.2678, 0.071191, -0.202191, -0.552846, -0.500197, -0.012621, 0.209857, 0.204725, -0.078251, -0.149358, -0.140991, -0.188066, 0.559496, 0.135676, 0.110568, 0.39968, -0.029571, 0.522707, 0.400253, 0.313436, -0.040081, 1.28054, -0.444062, 0.473646, 0.246806, -0.62725, 0.160352, -0.143844, 0.062537, 0.061208, 0.093845, 0.011304, 0.249446, 0.189186, 0.276958, 0.173793, 0.47731, 0.449037, -0.428609, -0.514906, -0.164702, -0.120682, -0.457248, -0.283956, -0.024671, 0.144092, -0.20772, -0.482466], [-0.281749, -0.255648, -0.390364, 0.245179, -0.243216, -0.046619, 0.927322, -0.127674, 0.648015, 0.743241, -0.086274, -0.60286, -0.365221, 0.42258, 0.529491, 0.15635, 0.083127, 0.31938, 0.738696, -1.180173, -0.22116, 0.662174, 0.020278, 0.571639, -0.776086, 0.378488, 0.518357, -0.298795, -0.237175, -0.010342, 0.167293, -0.14438, -0.141935, -0.249513, -0.745615, 0.069422, -0.109172, 0.416042, 0.029411, -0.187842, 0.857823, 0.487379, 0.381181, 0.485454, -0.089237, 0.620703, -0.41405, 0.474971], [-0.161496, -0.470856, -0.400506, -0.040344, 0.057425, 0.015769, -0.536798, -0.151485, 0.043664, 0.135855, 0.212309, 0.186168, 0.092133, -0.043403, 0.220928, -0.142114, 0.146779, -0.45161, -0.286082, -0.224293, 0.148674, -0.61835, -0.537229, -0.723289, -0.600097, -0.312855, -1.184682, 0.180326, -0.189575, 0.307084, -0.597391, 0.282223, 0.224573, -0.068207, 0.177396, 0.211094, -0.405679, 0.2764, -0.032946, 0.36593, 0.409969, -0.010417, 0.575484, 0.237262, -0.34122, 0.060993, 0.631893, -0.027341], [-0.219727, -0.171952, 0.25758, -0.8156, 0.334044, 0.226873, 0.503966, 0.318391, -0.328833, -0.139014, 0.008516, -0.334891, 0.21632, 0.197203, 0.372851, -0.017842, -0.159661, 0.424895, -0.513141, 0.650812, 0.050639, -0.824932, 0.18607, 0.518907, 0.719663, 0.676868, -0.167653, 0.627443, 0.685108, 1.443877, -0.034569, 0.991241, -0.889995, 0.311487, 0.289485, 0.058405, -0.581287, -0.032066, -0.106444, -0.52075, 0.013255, -0.156059, 0.137477, -0.214294, -0.228454, 0.125952, 0.271923, 0.821136]]
SEQ_BH = [-0.182992, 0.154319, 0.066997, -0.259325, 0.15907, 0.500779, -0.081618, 0.309793, -0.3234, -0.270632, 0.223722, 0.222396, 0.346299, 0.045828, 0.294197, -0.174764, 0.349564, 0.726251, 0.349855, 0.532237, 0.455845, 0.8975, 0.665169, 0.550374, 0.952982, 0.420714, 0.825356, 0.342819, 1.08396, 0.596886, 0.610734, 0.359517, 0.021866, 0.232236, -0.009764, -0.123189, -0.327473, -0.342672, 0.298304, 0.13884, 0.26645, 0.283432, -0.039734, -0.234489, 0.34032, 0.185448, -0.036649, -0.045263]
SEQ_HEAD = [
    ([[0.061256, -0.638243, 0.341262, 0.036633, 0.165062, -0.302254, 0.190966, -0.086303, 0.064678, -0.158516, 0.140313, 0.070372, -0.071463, 0.142936, -0.221701, -0.17013, 0.040854, -0.066479, 0.164336, 0.238246, -0.082325, -0.141682, -0.220758, 0.391298, 0.092009, -0.263542, 0.463277, -0.076906, -0.074953, -0.0552, 0.057043, -0.092265, -0.183544, 0.016907, -0.110464, 0.024805, -0.069473, -0.056905, 0.013926, 0.070762, 0.197856, 0.0979, -0.111543, -0.023512, 0.186136, 0.007583, -0.006094, -0.047103, -0.022397, -0.109623, 0.260742, -0.159074, -0.22914, 0.063094, -0.033071, 0.258426, -0.128492, -0.048546, -0.055958, 0.2268, 0.35874, -0.000454, -0.094655, -0.131018], [0.07313, -0.245736, 0.064547, -0.044705, -0.083724, -0.234804, 0.064946, -0.049599, 0.151387, -0.147811, 0.248846, 0.037326, 0.113428, -0.106936, -0.121728, 0.042078, -0.012082, 0.130236, 0.087036, -0.053554, -0.05775, 0.027055, 0.082892, -0.053693, -0.083379, -0.062965, 0.026719, 0.002617, -0.060279, -0.025979, -0.009465, -0.192271, 0.04535, -0.210307, 0.02008, -0.243225, -0.140511, 0.100219, -0.067503, 0.04072, 0.105673, 0.059046, 0.147748, -0.119447, -0.059233, -0.119504, 0.11331, -0.234644, 0.147902, 0.041115, 0.286976, 0.152881, -0.251362, -0.143046, 0.254358, -0.058095, 0.060443, -0.056405, -0.005068, 0.278082, -0.081148, 0.028215, -0.053888, -0.095236], [0.188999, -0.068543, -0.001736, -0.078484, -0.075618, -0.280162, 0.142549, -0.054247, 0.179917, -0.098563, 0.27041, -0.103513, 0.145303, -0.089336, -0.014792, 0.072602, -0.193958, 0.176835, 0.081743, 0.080946, 0.111813, -0.125212, 0.133984, -0.116589, -0.179827, 0.018986, -0.160129, 0.067475, 0.058508, -0.134278, -0.168595, -0.143946, 0.087518, -0.036398, -0.129295, -0.345254, 0.099243, 0.010158, -0.0849, -0.184702, 0.224942, -0.064218, 0.095956, 0.088201, -0.163552, -0.107428, 0.040996, -0.189342, 0.021672, -0.12756, 0.009359, 0.105026, -0.23602, -0.183467, 0.023639, -0.334248, 0.041091, 0.149898, -0.072979, 0.089103, -0.189871, -0.002782, -0.055765, -0.122345], [0.012547, 0.113265, -0.332795, -0.183766, -0.267264, 0.251444, -0.156266, 0.05217, 0.034181, 0.108565, -0.095478, 0.108858, 0.185389, -0.002788, -0.045332, 0.191612, 0.218317, -0.268636, 0.243248, -0.225997, 0.252333, -0.039479, 0.093255, -0.067136, 0.234792, 0.074981, -0.025813, -0.261489, 0.180459, 0.126162, -0.248852, 0.125981, 0.227431, -0.02669, 0.100083, 0.071605, 0.317439, -0.116862, -0.115119, -0.036456, -0.13899, -0.223408, -0.262194, -0.081201, 0.01583, -0.083341, -0.200333, 0.008492, -0.066127, 0.119798, -0.122228, 0.035076, -0.128752, -0.004932, -0.044904, -0.026664, 0.137383, 0.000123, 0.30081, 0.007312, -0.259868, 0.181214, 0.207433, 0.171219], [0.024881, 0.26772, -0.255682, -0.170205, 0.159016, 0.012407, 0.065618, -0.028028, 0.257092, 0.13038, -0.232611, 0.001836, 0.218498, 0.302636, 0.087709, 0.087345, -0.268727, 0.1326, 0.407331, 0.155589, 0.338117, -0.07557, 0.03866, -0.0148, 0.018856, -0.057874, -0.207709, -0.416945, -0.046749, -0.287858, -0.514858, 0.289217, 0.128246, 0.095113, 0.3546, 0.174976, 0.074984, 0.394812, 0.079764, 0.173323, -0.386597, -0.266983, -0.117507, 0.136309, -0.168371, -0.246761, 0.058162, 0.065399, 0.044859, 0.021805, -0.269787, 0.0049, -0.04183, 0.120884, -0.451833, -0.108974, -0.400483, 0.14714, -0.093783, 0.043839, -0.505641, 0.271528, 0.084756, 0.095816], [-0.266513, 0.186248, 0.080343, 0.014033, -0.068675, -0.01792, -0.284545, 0.268973, 0.090766, 0.124183, 0.055545, -0.176159, -0.133973, -0.222718, 0.122083, 0.140125, 0.011117, 0.077117, -0.205749, 0.056706, 0.130774, -0.014123, -0.079448, -0.112836, 0.000463, 0.195825, -0.02496, 0.038136, -0.033927, 0.209564, 0.016574, -0.063503, 0.186721, 0.117264, -0.086043, -0.02184, 0.174053, -0.04426, -0.106165, -0.174829, -0.016335, 0.048218, 0.281586, 0.017427, 0.035416, -0.137342, -0.231699, 0.088796, 0.169146, 0.100638, -0.186939, 0.033214, 0.187091, 0.035197, 0.228781, -0.271828, 0.097046, 0.030614, -0.077748, -0.034971, -0.066053, -0.08421, -0.034068, -0.031784], [-0.272641, -0.026315, -0.126597, -0.039221, -0.039485, -0.174262, 0.157734, -0.084, 0.028755, 0.103732, -0.112976, 0.177393, 0.082792, 0.227948, 0.121142, 0.307866, -0.280935, -0.263635, 0.054497, 0.442033, -0.070046, -0.242707, 0.269751, -0.092859, -0.118796, -0.319283, -0.168923, 0.201303, -0.256462, -0.154393, 0.080649, 0.048221, 0.139606, 0.041688, -0.213356, 0.082153, -0.325812, 0.065192, 0.151208, 0.135178, 0.076362, -0.359005, -0.002395, 0.332353, -0.017976, -0.23269, 0.239589, -0.197887, 0.188404, 0.287126, 0.261054, 0.209586, -0.294157, 0.040034, -0.208131, -0.475984, -0.229833, -0.032654, 0.042562, -0.016033, 0.025528, -0.387979, -0.005238, -0.260622], [-0.051574, 0.004729, -0.199214, 0.190769, 0.151924, 0.042671, 0.008091, 0.118161, -0.061309, 0.120288, 0.159388, -0.106834, -0.146956, -0.025079, -0.09558, 0.14944, 0.000665, 0.10181, -0.040922, -0.14729, -0.033672, 0.088434, -0.064242, -0.166629, -0.186233, 0.071131, 0.028665, 0.121214, -0.169978, 0.045492, 0.140215, -0.116747, 0.074453, -0.082377, 0.091999, -0.05366, -0.025058, 0.094113, 0.194893, -0.128291, 0.018034, 0.015925, -0.012203, 0.034517, -0.113555, 0.156996, 0.239603, 0.045453, -0.180741, 0.147182, 0.027099, 0.112114, -0.021458, -0.12272, 0.076549, -0.062045, 0.035615, 0.114588, -0.097347, 0.047051, -0.086231, -0.377325, -0.15646, -0.133175], [-0.149632, -0.042943, -0.054621, -0.099033, -0.040406, -0.053749, -0.037017, -0.138978, 0.223216, -0.275462, -0.01343, 0.431053, 0.390438, -0.229221, -0.258523, -0.056341, -0.0881, 0.108062, -0.054231, -0.111674, 0.196082, 0.090331, 0.122716, -0.113327, -0.083696, 0.045765, -0.23567, 0.147121, -0.347275, -0.120362, -0.073019, -0.316413, -0.224032, -0.155005, 0.178786, -0.399208, 0.58411, 0.14102, -0.076146, -0.214671, 0.185382, -0.045183, 0.282102, -0.309781, -0.311394, -0.148421, 0.042468, 0.201285, 0.040612, -0.152202, 0.085425, -0.446294, -0.203637, -0.284378, 0.074808, 0.333327, 0.039324, 0.126705, 0.129438, 0.316731, -0.368127, -0.172248, 0.475914, 0.461293], [-0.444546, -0.361331, -0.172509, 0.066555, -0.037303, -0.017767, 0.080422, -0.060868, -0.100095, 0.09436, -0.159097, 0.071826, -0.042949, -0.536971, 0.094751, -0.265536, 0.130804, -0.086283, -0.235423, -0.012365, 0.233784, -0.188366, -0.141682, -0.046858, -0.014805, -0.081152, -0.179031, -0.193257, -0.122871, 0.074778, 0.213717, 0.041121, -0.007349, -0.002639, -0.02825, -0.172825, 0.110482, 0.126805, 0.015109, 0.069085, -0.22649, -0.405658, 0.040302, 0.020384, 0.18901, -0.064486, -0.157744, 0.464886, 0.050173, -0.116224, -0.11034, 0.114942, -0.404576, 0.122554, 0.038368, -0.068165, -0.202281, 0.061833, 0.084174, -0.192451, 0.03056, 0.03775, 0.19155, -0.064366], [0.126241, -0.012549, 0.169483, 0.009191, 0.227448, -0.289138, 0.059255, 0.121092, -0.212131, 0.039689, -0.106908, 0.177263, -0.092727, 0.099397, -0.15151, 0.042139, 0.3232, -0.03906, -0.043129, -0.001115, -0.033124, 0.115882, 0.029007, -0.089562, 0.029188, -0.045378, 0.078088, 0.186721, -0.057697, 0.240579, 0.107278, 0.00625, -0.031519, 0.096446, -0.009091, 0.032376, -0.055852, -0.055108, -0.013158, -0.021701, -0.045514, 0.079003, -0.099832, 0.026908, 0.050217, 0.042919, -0.177944, -0.010401, 0.074823, -0.143066, -0.038083, 0.15195, -0.072687, 0.073573, -0.01786, 0.126162, -0.063865, -0.183336, -0.108299, 0.050689, 0.13575, 0.036951, -0.038399, -0.124002], [0.432388, -0.005723, -0.238533, -0.259504, 0.053265, 0.144161, -0.073941, 0.084028, 0.133713, -0.470764, 0.078656, 0.408611, -0.051528, -0.343044, 0.392717, -0.464163, 0.011925, 0.239938, 0.155829, 0.107087, 0.496906, 0.696507, 0.139312, 0.03037, 0.110699, 0.157783, -0.047684, -0.219854, -0.135793, -0.042926, -0.28829, -0.332264, -0.016336, -0.680815, 0.15562, -0.296799, 0.189853, 0.06715, 0.187353, 0.070674, 0.568674, 0.342408, 0.266005, -0.238559, -0.262365, 0.225039, 0.380973, -0.248494, -0.016406, -0.135394, 0.268247, -0.129332, -0.611845, -0.096983, -0.075878, 0.070179, -0.110789, 0.046679, 0.093856, 0.562295, -0.072329, -0.288064, 0.1956, 0.107996], [0.143401, 0.135425, 0.085877, -0.024927, 0.047939, 0.040315, -0.050546, -0.043633, -0.119979, -0.182473, 0.138323, 0.484243, 0.175417, -0.025201, -0.207462, 0.214264, 0.201862, 0.108926, -0.233368, -0.233039, -0.068831, 0.147129, 0.022414, -0.095674, 0.058909, 0.060268, -0.110022, 0.567551, -0.041025, 0.002161, -0.017081, 0.030693, 0.101813, -0.072488, -0.169707, -0.047381, -0.089929, -0.04369, -0.085128, -0.035006, 0.037706, 0.280448, -0.029839, 0.196141, -0.021462, 0.295867, -0.084447, 0.447064, 0.275946, -0.082216, 0.028633, -0.0695, 0.046215, 0.035236, -0.041586, 0.141785, -0.204229, 0.17966, 0.076288, 0.203743, -0.186598, 0.185826, 0.019561, 0.066803], [-0.208735, -0.052281, -0.023421, 0.249777, -0.20522, -0.061755, -0.153073, -0.049895, 0.165704, -0.233698, -0.100651, 0.199314, 0.033156, 0.532415, 0.035969, 0.18343, -0.058914, -0.032013, 0.048928, 0.00746, -0.21228, -0.436322, -0.071269, 0.181768, 0.001724, -0.052684, 0.0335, -0.085463, 0.030378, -0.149762, -0.11068, 0.188487, -0.021606, 0.133058, 0.054168, 0.034266, -0.060325, -0.027697, -0.191741, -0.112063, 0.164505, 0.146965, -0.116544, 0.171835, -0.156563, 0.10937, 0.153095, 0.428944, -0.017309, 0.082551, 0.06996, -0.071343, -0.115623, 0.043414, 0.090648, 0.051232, -0.022372, 0.418665, -0.134593, 0.149105, -0.153667, 0.025711, -0.207867, -0.019169], [0.107985, 0.165171, -0.054264, 0.205083, 0.209211, 0.024813, -0.282616, 0.095173, -0.012973, -0.270168, -0.039654, -0.143611, -0.217369, 0.025406, 0.160893, -0.193967, 0.275675, -0.473822, -0.174088, -0.36275, 0.110372, -0.229167, 0.143072, -0.265992, 0.202805, 0.097638, -0.199128, 0.084872, -0.585579, -0.010566, 0.010441, -0.014754, -0.089232, -0.165564, -0.055606, 0.226053, 0.232902, -0.158659, 0.40781, -0.515337, 0.103691, -0.013948, -0.072866, 0.019204, 0.159935, -0.191968, -0.051636, -0.040818, 0.08536, 0.121576, -0.067382, 0.071604, -0.115359, -0.456983, 0.070563, 0.428585, 0.134039, -0.145408, 0.541227, 0.04987, -0.028735, 0.010238, 0.068279, -0.084266], [-0.091931, -0.132906, 0.177171, -0.023377, 0.273664, -0.277276, 0.382323, 0.100208, 0.053806, -0.198043, -0.516071, -0.301311, 0.147851, 0.130533, -0.037145, 0.26317, -0.22213, -0.004358, 0.078308, -0.067335, 0.105064, -0.153889, -0.202931, 0.19329, -0.109496, -0.391485, 0.008239, -0.065854, -0.455427, 0.002841, 0.035589, -0.080529, 0.02441, 0.104522, 0.396831, 0.067167, -0.520298, -0.213752, -0.053368, -0.128722, -0.048936, -0.135596, 0.036141, -0.272016, -0.238013, -0.236787, -0.142599, -0.135581, -0.249067, -0.044757, 0.129196, 0.549805, 0.046025, 0.30693, 0.035436, -0.094383, 0.184812, 0.085427, -0.002315, -0.013628, 0.304436, 0.235846, 0.045733, 0.126436], [-0.127416, 0.092425, 0.099438, -0.560761, -0.141145, -0.077666, 0.155364, -0.143888, -0.029425, -0.099008, 0.218465, 0.030945, 0.406682, -0.469862, -0.05033, 0.128492, -0.166617, 0.572722, 0.013383, 0.18666, 0.145426, 0.218098, -0.350017, 0.295046, -0.100102, -0.256691, -0.034918, -0.194975, 0.198663, -0.157128, -0.048599, -0.088481, 0.204114, 0.249794, -0.722255, 0.108663, -0.126502, -0.021175, -0.469454, 0.181544, -0.057857, 0.159114, -0.07159, 0.062953, -0.003293, 0.119759, -0.070998, 0.06676, -0.124374, -0.324948, 0.008172, -0.150872, -0.044894, 0.279621, -0.091135, -0.020448, 0.234115, 0.18472, -0.374314, 0.116599, -0.017253, -0.088747, 0.355377, -0.094945], [-0.012722, 0.293868, -0.079096, -0.015314, -0.105109, 0.297404, 0.337581, -0.154737, 0.109425, -0.11381, -0.263109, 0.015639, -0.0764, -0.004768, -0.134967, 0.053985, -0.022749, 0.193146, -0.075792, -0.132011, -0.159814, -0.086257, -0.008111, 0.167454, 0.156236, -0.219593, 0.513835, 0.064413, -0.136211, -0.053257, 0.204018, 0.053737, 0.04962, -0.294587, 0.144871, -0.252805, 0.151821, -0.17419, 0.237445, -0.157729, 0.031933, -0.016227, -0.085513, 0.06683, 0.042963, -0.012705, -0.145349, 0.05988, -0.005239, 0.031845, 0.000702, -0.056059, 0.019311, -0.148645, -0.002865, -0.101827, 0.148462, -0.16247, 0.061626, 0.05999, -0.355039, 0.211007, 0.099489, 0.213074], [-0.051325, -0.081462, -0.081514, 0.192351, -0.012252, -0.022546, 0.131322, 0.149149, -0.091383, 0.128416, 0.1214, -0.130054, 0.021425, -0.003669, 0.09918, -0.067627, -0.224424, 0.012268, -0.140222, 0.103833, -0.014231, 0.040737, -0.096799, 0.130569, -0.029326, -0.091021, 0.108544, 0.034633, 0.052235, -0.168224, 0.016552, -0.079883, -0.070738, 0.022237, 0.136948, 0.057322, -0.023135, 0.121296, -0.390377, -0.068866, 0.117067, -0.183596, 0.028984, 0.011097, -0.021632, 0.284802, 0.071794, -0.038537, 0.056856, -0.089227, -0.205907, 0.173813, -0.084699, 0.154402, 0.008427, -0.080675, -0.021351, -0.075381, -0.019983, -0.113426, -0.035246, -0.167046, -0.099038, 0.001532], [0.099372, 0.017327, 0.120991, -0.270648, 0.052838, 0.025517, 0.149607, 0.206544, 0.066444, 0.044405, -0.291337, 0.634131, 0.043773, 0.021818, -0.277627, -0.257633, 0.01415, -0.036848, 0.261458, -0.313593, 0.124078, 0.111191, 0.074844, 0.198183, -0.043562, -0.207049, -0.160705, 0.184265, 0.181913, -0.298359, -0.026352, -0.008365, 0.316754, 0.001877, -0.340395, 0.165263, -0.238682, 0.017351, 0.050499, 0.206299, -0.363636, -0.316359, 0.422602, 0.242464, -0.474113, -0.170309, 0.413799, -0.020558, 0.315896, -0.100554, 0.178569, 0.164963, -0.15553, 0.401735, -0.188306, -0.252252, -0.088219, 0.116824, -0.151677, -0.015961, -0.183344, -0.348269, 0.196695, 0.448226], [-0.005608, 0.009877, 0.131512, -0.167999, -0.095432, -0.091783, -0.04845, 0.085944, 0.263505, -0.032202, -0.103067, -0.293009, -0.0969, -0.122039, 0.024505, 0.104387, -0.285722, 0.058653, -0.287694, -0.056046, -0.039891, 0.15392, -0.140071, -0.079331, 0.071855, 0.180968, 0.041793, -0.027442, 0.167814, 0.188332, 0.116425, -0.248817, -0.179077, 0.063354, -0.078133, -0.124023, 0.298408, -0.059684, 0.062812, 0.200844, 0.137985, 0.195074, 0.066648, 0.278873, 0.003781, -0.031937, -0.038317, 0.155255, -0.033375, -0.116871, -0.341082, -0.342202, -0.000832, -0.152429, -0.027028, -0.020706, 0.007459, -0.589764, -0.107867, 0.112334, 0.428238, -0.312319, 0.124383, 0.185325], [0.003888, 0.063137, 0.022016, 0.20722, 0.059722, -0.054779, 0.151199, 0.174451, 0.347593, 0.072617, -0.192928, 0.271395, -0.166469, -0.174905, 0.073821, 0.017765, -0.039086, -0.40548, 0.218762, -0.027385, -0.024762, 0.091032, 0.796922, -0.027447, -0.209435, 0.129439, 0.156134, -0.05473, 0.238399, -0.087103, 0.031152, 0.034627, -0.146511, 0.168848, -0.099619, 0.068862, -0.172324, -0.114952, -0.07605, -0.218125, 0.274497, 0.007015, -0.01008, 0.320657, -0.058915, 0.357239, -0.281418, 0.182085, -0.595156, -0.299585, -0.141261, 0.050016, 0.09138, -0.253528, -0.143057, 0.005083, 0.14873, 0.039446, -0.437036, -0.045662, 0.067557, 0.181918, 0.271138, 0.623607], [0.53824, 0.399531, -0.268309, 0.536426, 0.098362, 0.336804, 0.16205, -0.476446, 0.398862, 0.169861, 0.091768, -0.040928, 0.247929, -0.002533, 0.250987, -0.342579, 0.332147, -0.01843, 0.368301, 0.405333, 0.209339, 0.350307, 0.203207, 0.01857, -0.319919, 0.115469, 0.158493, 0.024383, -0.274614, -0.164994, 0.16935, 0.285255, -0.253429, 0.300334, 0.158946, 0.079935, -0.011434, -0.024791, 0.386571, 0.096723, 0.386916, 0.465366, 0.083073, -0.155585, -0.070499, 0.002068, -0.098589, -0.01193, -0.196777, -0.136659, 0.201246, -0.132546, 0.236685, -0.16903, -0.034329, 0.118136, -0.02676, 0.216247, 0.004421, 0.311453, 0.473089, -0.103359, 0.614604, 0.270423], [0.169764, -0.017442, 0.393457, -0.011841, 0.021877, -0.158301, 0.296054, 0.124185, 0.14467, 0.030264, 0.12246, 0.197462, -0.152667, -0.320913, 0.195092, -0.090128, 0.391857, 0.277251, -0.110915, -0.107108, 0.181265, 0.010167, 0.094002, -0.024185, 0.058344, 0.082511, -0.163312, 0.045731, 0.164686, 0.114677, -0.06812, 0.166426, -0.26885, -0.232637, -0.413265, -0.359726, -0.185087, 0.442811, 0.50188, -0.1175, -0.019147, -0.220024, 0.46233, -0.558767, 0.212699, 0.155225, 0.254173, -0.084273, -0.318052, 0.11356, 0.057831, 0.246985, -0.259832, 0.051158, 0.303525, 0.092476, 0.021351, -0.104556, 0.1966, -0.019079, -0.05449, 0.129522, 0.190612, 0.011931], [0.056201, 0.026103, -0.030194, 0.151266, 0.113602, 0.055651, -0.281411, 0.096172, 0.030942, 0.093641, 0.205407, -0.413457, -0.164904, -0.01086, -0.017994, -0.383509, 0.079466, 0.003439, -0.196571, 0.023545, 0.077795, 0.142999, 0.134902, -0.455889, -0.012833, -0.417876, 0.170408, -0.186934, -0.047299, 0.132987, 0.138437, 0.053813, 0.274754, 0.099067, -0.386353, -0.145996, -0.191054, -0.026999, 0.069209, 0.044241, -0.197898, -0.045485, -0.068904, -0.036187, -0.267295, 0.061302, 0.08593, -0.250679, 0.167926, 0.010964, -0.088881, 0.041745, -0.37445, 0.014027, 0.192723, -0.124358, 0.045122, 0.301158, 0.134818, -0.16976, -0.103565, 0.124452, 0.179026, 0.218609], [-0.026306, 0.034196, -0.064997, 0.044032, 0.036256, -0.295695, -0.256661, -0.043488, 0.098626, -0.137067, -0.244871, -0.318991, 0.001876, 0.014537, -0.285824, 0.275236, -0.144369, 0.026918, -0.264545, -0.04162, 0.151818, 0.100668, -0.077594, -0.393981, 0.062893, -0.524461, -0.197405, 0.030146, 0.183538, -0.127488, -0.339773, -0.060922, -0.195863, 0.0755, 0.176278, -0.005074, 0.027377, -0.157536, -0.450404, -0.219828, -0.109197, 0.162689, -0.241733, 0.135501, 0.215784, -0.120907, -0.360036, 0.203841, 0.13495, -0.021671, -0.082678, 0.034256, -0.136221, -0.008673, -0.133789, -0.00067, -0.073081, -0.154133, 0.118617, -0.180368, 0.009805, 0.167594, -0.117007, -0.110474], [-0.134972, 0.211304, 0.035962, 0.344861, -0.240218, 0.078258, 0.32849, 0.09012, 0.369287, 0.05382, -0.062945, 0.120786, -0.162273, -0.112994, 0.235895, -0.21789, 0.279917, 0.157689, -0.016035, 0.110793, 0.106074, 0.102312, -0.042829, 0.402729, -0.283835, 0.149965, 0.00281, 0.077255, 0.062662, -0.250066, 0.010394, 0.127141, 0.199814, -0.015666, 0.115063, -0.207598, 0.184485, 0.456184, 0.314903, 0.118578, -0.19805, 0.272463, 0.004882, -0.117694, 0.092312, -0.14808, -0.135908, 0.004991, 0.09347, -0.073056, -0.251683, 0.226105, 0.151479, 0.06583, 0.153541, 0.502352, 0.099296, 0.027011, -0.100778, -0.023023, 0.113472, 0.324481, 0.50158, 0.340684], [0.046779, 0.070974, 0.208649, 0.371609, 0.081493, 0.047939, 0.520374, -0.109176, 0.230347, 0.056638, 0.104073, -0.125466, 0.475366, 0.169302, 0.096762, -0.095168, 0.077523, 0.085283, 0.601313, 0.401582, 0.356308, 0.41157, -0.056871, 0.423409, 0.063921, 0.166592, 0.332107, -0.093074, -0.258624, -0.236188, 0.029819, 0.122892, 0.448209, 0.099427, 0.15489, -0.200263, 0.166112, 0.154416, 0.148771, -0.017413, 0.418847, 0.324875, -0.173352, -0.220726, -0.105209, -0.011286, -0.077349, 0.191831, 0.056085, 0.053445, 0.365929, 0.51369, 0.308618, 0.114612, -0.12204, -0.105666, -0.000635, 0.480171, 0.187083, 0.486985, 0.263552, 0.384212, 0.504147, 0.418684], [0.028656, 0.133085, 0.089855, -0.151214, 0.415854, 0.05945, -0.387326, 0.473821, -0.375545, 0.069551, -0.180078, 0.313203, -0.418609, -0.079494, -0.216907, 0.105892, -0.300659, -0.218109, -0.253582, 0.208606, -0.128243, -8.2e-05, 0.392275, -0.178849, 0.184277, 0.206817, 0.10752, -0.006504, -0.145955, 0.411077, 0.248807, 0.096784, 0.88814, -0.11978, -0.052367, -0.276729, 0.380859, -0.140381, 0.486918, -0.045687, -0.007626, -0.119593, -0.066417, 0.054773, -0.182569, -0.015475, 0.213912, -0.25906, 0.331716, -0.046827, -0.36521, 0.030358, -0.283946, -0.455537, 0.168153, -0.175377, 0.470655, -0.004365, 0.405873, -0.018069, -0.000663, -0.358018, 0.08032, 0.535691], [-0.159162, -0.357113, -0.145701, -0.016769, -0.333718, -0.212336, -0.451099, 0.356379, -0.339838, 0.085568, 0.237412, -0.320898, -0.599535, 0.039873, -0.390311, 0.486735, 0.432775, -0.095451, -0.313776, -0.189023, -0.300092, -0.11556, -0.387884, -0.076562, -0.187256, -0.344479, -0.267942, -0.055766, -0.068795, 0.155661, 0.024876, -0.130209, 0.410918, 0.000566, 0.133301, -0.036903, 0.260316, -0.49714, -0.03654, -0.316732, -0.437236, 0.170146, -0.361417, 0.328146, 0.050301, -0.090806, -0.144693, -0.0867, 0.401338, -0.020888, -0.077377, 0.145583, -0.262898, -0.46586, 0.055497, -0.260659, -0.07948, -0.551781, 0.53585, -0.217161, -0.014304, -0.350474, 0.008051, -0.240533], [0.123358, -0.238906, 0.197291, 0.14024, 0.416508, -0.1737, -0.27404, -0.180535, 0.213007, -0.571405, -0.003266, -0.120736, 0.391058, 0.021529, -0.445895, -0.359355, 0.083571, 0.227302, 0.029261, -0.402584, 0.234392, 0.142669, -0.004679, -0.550582, 0.141247, -0.855352, -0.093311, 0.008694, 0.355451, -0.396619, -0.271907, 0.07116, -0.566745, -0.396766, 0.344895, 0.185039, -0.602973, 0.038687, -0.489452, -0.269204, -0.09302, 0.536417, 0.434996, 0.234398, 0.14416, 0.338163, -0.518122, 0.088948, 0.109946, -0.260723, -0.251366, 0.015839, -0.340878, -0.017037, -0.639322, -0.161717, -0.605344, 0.123517, -0.257054, -0.034288, 0.01695, -0.040154, -0.1419, -0.539599], [-0.374658, -0.112527, 0.220568, 0.006674, 0.011471, 0.408092, 0.162994, -0.068301, -0.049966, 0.879308, 0.197214, 0.507103, 0.146367, 0.262059, 0.282227, 0.420428, 0.312042, 0.06574, 0.000271, -0.378333, -0.03958, 0.135786, -0.333164, 0.116888, 0.667277, 0.540923, 0.206124, 0.092591, 0.092459, 0.097804, 0.689768, -0.089134, -0.176758, 0.423023, -0.606813, 0.14257, 0.568471, -0.193321, 0.109946, -0.131078, -0.268793, -0.459514, -0.107158, -0.467395, 0.003239, 0.396971, 0.106735, 0.397512, -0.377164, 1.004576, 0.160454, -0.128229, 0.136795, 0.308103, 0.19851, -0.447084, -0.006677, 0.044841, 0.108573, -0.128187, 0.426331, -0.228251, -0.148947, -0.496863], [0.119646, 0.143312, -0.114317, -0.328435, 0.013164, 0.530693, -0.218171, 0.320177, 0.107126, 0.715618, 0.100638, 0.037166, -0.001067, 0.071308, 0.233085, -0.129222, 0.377665, -0.187391, 0.039323, -0.629332, -0.39619, -0.230662, 0.206449, -0.352739, 0.4418, 0.249896, 0.26299, 0.205874, 0.045364, 0.358279, -0.147273, 0.140125, 0.079658, 0.412139, 0.285294, 0.233737, 0.436312, -0.181355, 0.227034, -0.579358, -0.202419, 0.210472, 0.19181, 0.276242, 0.251957, 0.560994, -0.377995, -0.261065, 0.264852, 0.352557, -0.142556, -0.306179, 0.517537, -0.491783, 0.106277, -0.381443, 0.035603, -0.340537, 0.120467, 0.142727, 0.220331, -0.367679, -0.092209, -0.13571], [-0.048936, -0.063862, -0.446943, 0.032657, -0.13036, -0.130563, -0.039729, 0.136773, 0.090903, 0.333033, 0.044976, -0.241924, -0.063265, -0.126334, -0.008102, 0.023476, -0.314112, -0.061429, 0.169749, 0.024619, 0.029034, -0.015469, -0.12454, -0.025592, 0.182629, 0.12567, -0.033118, 0.131352, -0.006151, -0.053139, 0.203212, 0.092037, 0.088673, 0.316403, 0.303682, -0.013393, -0.079313, 0.083104, -0.129425, -0.028838, 0.059379, -0.200937, -0.250079, 0.329388, -0.026417, 0.084279, -0.067818, 0.424454, 0.237522, -0.212842, 0.083958, 0.014269, 0.380907, 0.006881, -0.0778, -0.165395, 0.111229, 0.237585, -0.155601, 0.147024, 0.122182, 0.193321, 0.009281, 0.202568], [0.166348, 0.213537, 0.214597, 0.304429, 0.190257, 0.121936, 0.108112, -0.565614, 0.194089, -0.208635, -0.036813, 0.041436, 0.495256, -0.230104, 0.081031, 0.060587, 0.072294, 0.216346, 0.053625, -0.017423, 0.135644, 0.024691, 0.134754, 0.417838, 0.029575, -0.157963, -0.083854, 0.113803, 0.109848, -0.122443, -0.084479, 0.408946, -0.280447, 0.036731, 0.036034, -0.210522, 0.020949, 0.312527, 0.105286, 0.328087, 0.014162, 0.310497, 0.837531, -0.140563, 0.073845, 0.209004, 0.09719, 0.272128, -0.113222, -0.02638, 0.127225, -0.03687, 0.119473, 0.047502, -0.125146, 0.252809, -0.186987, 0.014719, -0.243095, 0.074232, 0.022816, -0.263783, -0.05091, -0.359045], [0.001181, -0.310503, 0.212894, 0.310579, -0.15258, -0.066581, -0.115103, 0.392608, -0.106847, -0.334397, 0.078369, 0.102186, -0.013437, -0.005278, -0.053265, 0.056093, 0.009289, -0.113556, 0.140659, -0.434205, -0.112116, 0.150778, 0.176481, 0.075314, 0.300454, 0.227944, -0.245949, 0.445041, -0.009082, -0.045003, -0.096756, 0.198363, 0.380379, -0.084281, 0.34953, -0.056523, 0.174605, -0.310385, 0.295772, -0.530988, 0.066533, 0.449624, 0.001657, 0.351508, 0.197264, 0.0457, -0.045158, 0.172943, 0.472066, 0.040238, -0.165542, 0.37268, 0.120453, -0.043865, -0.145391, -0.183898, -0.767351, -0.50771, 0.30976, -0.090723, 0.32644, -0.025833, -0.445456, -0.356706], [0.156808, 0.153691, -0.086597, 0.755041, 0.085385, 0.041399, 0.231296, 0.405036, -0.017406, 0.140377, 0.010211, 0.070092, -0.223536, 0.062136, 0.137985, 0.227767, -0.071091, -0.233948, 0.105313, -0.115918, -0.039713, 0.331733, -0.153778, -0.112423, 0.188592, 0.29021, 0.564512, -0.005721, -0.004234, 0.098986, 0.342072, 0.346751, 0.501886, 0.501395, -0.031313, 0.117447, -0.20076, -0.06471, 0.236836, 0.138854, 0.062682, -0.002865, -0.050398, 0.066222, -0.015222, 0.304349, -0.038275, 0.067466, 0.123045, 0.09103, 0.423825, -0.039983, 0.598783, -0.239158, 0.277616, -0.544268, 0.410219, 0.079476, 0.065563, 0.094339, 0.365822, 0.03807, 0.23153, 0.469597], [-0.10118, 0.043142, 0.049179, -0.060123, -0.415531, 0.148613, -0.507897, 0.380043, 0.499219, -0.200967, 0.112061, 0.037828, -0.079731, 0.0998, 0.060206, -0.115567, -0.066125, -0.253311, -0.401544, -0.228004, -0.257019, -0.227444, -0.170084, -0.17256, -0.277672, -0.22844, 0.073308, 0.078332, 0.481992, -0.101597, 0.001987, -0.247909, 0.01999, -0.053549, 0.033481, 0.195349, -0.062405, -0.093443, -0.212709, -0.063168, -0.26731, 0.189168, -0.371802, 0.050855, -0.337854, 0.21004, -0.531407, 0.097027, 0.398733, 0.092597, 0.025276, -0.482301, -0.059112, -0.14338, -0.103018, -0.535265, 0.027395, -0.088133, -0.145405, 0.101427, -0.043234, 0.27815, -0.057627, 0.137461]], [-0.164497, -0.179255, -0.011012, -0.448528, 0.079247, -0.276508, -0.114243, -0.12306, -0.112772, 0.030977, 0.042697, -0.10284, 0.031625, 0.013142, -0.110923, -0.154607, 0.102383, 0.21208, -0.369569, -0.597785, -0.217103, -0.148818, 0.051688, -0.324599, 0.121064, -0.157386, -0.34393, -0.286153, 0.160174, 0.098574, 0.030336, -0.117927, -0.763006, -0.091541, -0.123412, -0.015678, 0.018089, -0.02391, -0.296944, -0.18515, -0.349276, -0.144669, 0.061309, -0.186072, -0.019365, 0.059619, -0.052593, -0.397321, -0.306434, 0.114183, 0.025801, -0.297034, -0.425288, -0.220382, 0.142387, 0.064511, 0.095397, -0.341927, -0.150137, -0.391913, -0.352562, -0.137028, -0.398495, -0.348485]),
    ([[0.106032, 0.044048, -0.107707, -0.134047, -0.231491, 0.113153, 0.102179, 0.12487, -0.080995, -0.106854, -0.168525, -0.393991, 0.124368, 0.005082, -0.151216, 0.059342, -0.015077, 0.054188, 0.152864, -0.034343, -0.109381, -0.102459, -0.007253, 0.210025, 0.031433, 0.081179, -0.41154, 0.134108, -0.433317, 0.131685, -0.261727, -0.053259], [0.178998, -0.130586, 0.053751, 0.275215, 0.058882, 0.113955, 0.188605, -0.055226, -0.097759, 0.24983, 0.388879, 0.089559, -0.017382, 0.071942, -0.121557, 0.170938, 0.216002, 0.327953, 0.0643, 0.092305, -0.079035, 0.02911, 0.631708, 0.03348, 0.270482, 0.243076, -0.069371, 0.403285, -0.059411, 0.003696, 0.13771, 0.121133], [-0.237226, 0.030661, 0.090877, 0.013926, -0.020742, 0.049403, -0.511858, 0.190346, -0.135156, 0.081147, -0.175816, 0.1903, 0.076586, 0.25532, -0.315052, 0.073055, -0.060661, 0.142922, 0.248463, 0.230011, -0.039238, -0.010252, 0.163362, -0.282836, -0.079044, -0.097364, 0.104994, 0.226498, -0.047971, -0.082361, -0.098574, -0.00651], [-0.038066, 0.050374, 0.134835, 0.036428, 0.287538, -0.300318, -0.069512, -0.174475, -0.30999, 0.240222, -0.003465, 0.427583, 0.114049, 0.074938, 0.477602, -0.12445, -0.092733, -0.225562, 0.311561, 0.136734, 0.064215, 0.148937, 0.268441, 0.494093, -0.177126, -0.030045, 0.06843, 0.248593, 0.273174, -0.223673, 0.090658, 0.159882], [-0.05647, 0.086327, -0.029363, -0.149484, -0.239174, 0.297577, -0.053334, 0.086585, -0.131051, -0.253917, -0.180314, -0.246066, 0.017588, 0.017713, -0.038102, 0.060323, -0.003797, -0.008456, -0.089669, 0.13717, -0.145473, -0.112697, 0.07639, 0.187063, -0.04655, -0.094013, -0.149416, 0.027513, -0.383092, 0.008525, 0.003007, 0.12959], [0.056144, 0.100689, 0.200288, 0.018054, 0.132499, -0.227048, -0.411362, -0.164176, 0.151836, -0.038296, 0.093681, 0.247744, 0.146348, 0.170176, 0.153484, -0.20071, -0.150572, 0.067107, 0.086173, 0.206784, 0.158933, 0.004366, 0.165891, 0.018723, -0.087407, -0.022314, 0.06166, 0.014089, -0.131783, -0.037005, 0.078135, -0.006469], [0.246934, 0.059596, -0.233083, -0.060004, 0.158062, 0.074565, -0.01718, 0.05929, 0.237295, -0.104014, 0.104666, -0.163018, 0.129381, 0.125655, -0.103906, 0.11451, 0.259245, 0.136892, 0.179682, 0.092256, 0.184841, 0.298662, -0.060717, -0.464752, 0.165686, 0.08597, 0.020245, 0.022753, 0.224861, 0.255778, -0.017157, 0.275196], [0.011104, -0.041029, 0.026254, 0.065218, -0.077988, 0.161802, -0.027509, -0.143257, -0.407001, -0.075171, 0.29735, -0.596655, -0.027948, 0.02558, 0.136485, -0.107304, 0.019843, -0.083713, -0.017738, -0.183094, -0.173445, -0.076936, -0.638313, -0.047733, -0.051694, -0.174166, 0.126763, -0.23444, -0.037872, -0.001506, -0.03843, -0.105482], [0.074832, -0.099468, 0.149663, -0.110772, -0.296309, -0.02166, 0.058554, 0.169578, 0.028266, -0.164586, -0.098784, -0.337094, -0.442573, -0.062184, -0.025444, -0.013561, 0.00879, 0.192437, 0.097486, 0.044358, -0.137931, 0.160057, -0.05659, -0.25962, -0.025052, -0.023121, -0.04998, 0.027279, -0.390548, 0.069011, -0.457346, -0.861704], [0.24515, 0.126425, 0.230802, -0.035313, 0.150312, 0.002036, 0.132942, 0.191412, -0.453145, -0.148961, 0.131012, -0.078722, 0.147078, 0.178486, 0.151295, 0.331964, 0.069785, 0.118512, -0.037478, 0.097178, 0.170352, 0.202514, -0.15721, -0.124931, 0.16425, 0.209046, 0.124734, -0.028446, 0.007709, 0.143108, 0.047764, -0.039914], [0.199774, -0.050073, -0.022059, -0.0299, 0.171796, 0.064202, 0.059192, -0.104819, 0.302719, -0.093078, 0.04459, -0.4338, 0.123498, 0.037428, -0.470236, -0.197447, 0.113592, 0.120945, 0.08231, 0.087941, -0.096862, -0.096201, 0.04025, -0.207678, -0.046488, -0.002961, -0.172252, -0.177669, 0.312123, 0.064388, -0.145152, 0.219657], [0.157467, 0.033323, 0.27139, -0.207488, -0.00724, 0.164017, 0.47548, -0.087581, -0.070044, -0.29641, -0.34745, -0.405559, -0.171548, -0.302828, -0.156025, -0.074652, 0.138105, -0.026031, 0.061787, -0.153595, 0.007993, 0.079484, 0.210478, -0.520717, -0.058217, -0.09439, 0.088822, -0.343363, -0.257261, -0.005667, -0.038855, -0.351261], [0.131067, -0.190569, -0.389134, 0.050102, -0.315821, 0.128338, 0.055858, 0.194819, -0.145188, 0.123712, 0.240873, -0.260816, -0.214059, -0.023362, -0.293136, -0.025581, 0.112319, 0.049001, 0.090132, -0.401065, 0.068431, -0.157718, -0.151668, -0.333806, 0.043936, 0.080184, -0.419415, -0.131296, -0.411559, 0.100573, -0.030083, -0.309875], [-0.388792, 0.098966, -0.084177, -0.104453, -0.000625, -0.279367, -0.004169, -0.423284, -0.073618, -0.108486, -0.141242, -0.173908, -0.070557, -0.125231, -0.228143, -0.207677, -0.336201, -0.120382, -0.439641, 0.098869, 0.093262, 0.097956, 0.124067, 0.059744, -0.435273, -0.083871, -0.090346, 0.178053, 0.037332, -0.261376, 0.028578, 0.022863], [0.029333, 0.126031, -0.039974, 0.217314, 0.048942, -0.05296, 0.063696, -0.122008, 0.179146, 0.251869, 0.032183, 0.075081, 0.142316, -0.136424, -0.143566, 0.301963, 0.017241, 0.036064, 0.046843, 0.137861, 0.014296, 0.02756, 0.363124, 0.026209, 0.171703, 0.04015, -0.051974, 0.367728, 0.186395, 0.149042, 0.203226, -0.0593], [-0.132657, 0.046636, 0.035044, 0.089277, -0.239567, 0.108173, -0.241152, -0.136582, 0.319215, -0.074351, 0.031978, -0.724893, 0.061572, -0.084682, -0.140841, -0.256433, -0.118871, -0.121394, -0.22002, 0.087373, 0.119598, -0.131745, -0.359496, -0.358555, -0.331107, -0.053112, 0.084852, -0.05079, -0.146709, -0.093124, 0.021733, 0.013426], [0.031622, 0.054398, -0.060204, -0.202558, 0.158093, -0.156713, -0.267002, -0.161996, -0.389492, 0.015859, -0.05342, 0.008667, -0.060957, -0.183466, 0.19289, -0.355019, -0.240049, 0.024191, 0.177459, -0.029371, -0.05864, -0.026929, -0.003352, -0.134742, -0.208098, -0.104571, 0.035398, -0.222325, -0.277255, -0.188308, 0.157464, -0.053314], [0.048008, -0.063566, -0.085616, -0.108784, -0.192905, 0.21125, -0.211158, 0.069357, -0.349327, -0.261455, -0.171177, 0.019333, -0.133096, -0.137218, -0.14896, 0.22774, -0.034274, 0.06577, 0.171376, -0.074493, -0.013451, -0.083159, 0.064572, -0.181735, 0.082953, -0.129458, -0.130074, 0.11225, -0.178009, -0.135756, -0.073237, -0.1695], [0.092578, -0.37689, -0.363902, -0.045114, 0.077239, 0.078328, -0.07677, 0.099641, 0.306312, 0.573409, 0.242674, -0.230647, -0.280918, 0.234468, -0.39385, -0.030273, 0.102853, 0.051003, 0.102165, -0.173804, 0.044933, -0.111526, 0.269402, 0.103933, 0.221386, -0.049139, 0.147014, 0.191266, -0.200763, 0.316174, 0.01115, -0.531279], [0.054341, -0.048277, -0.233804, -0.407407, -0.146409, -0.300131, -0.013995, 0.08259, 0.385382, 0.016103, 0.296075, 0.525353, -0.503893, 0.333281, 0.052235, -0.030593, -0.006471, -0.139824, 0.048171, -0.322359, -0.246007, -0.129394, -0.209898, 0.434175, 0.360754, -0.143148, -0.00765, 0.205181, 0.3386, 0.580637, -0.241181, -0.246316], [0.254606, -0.026592, -0.000573, -0.309056, -0.348027, 0.178433, 0.109991, 0.139121, -0.305487, 0.197643, 0.039128, -0.17347, 0.170773, -0.134772, 0.257127, 0.14238, 0.225304, 0.221947, 0.175904, -0.303531, 0.055276, -0.412361, 0.044468, -0.017377, 0.00268, -0.040508, -0.171007, 0.031831, 0.164151, 0.03676, 0.054085, 0.232125], [0.145843, -0.069609, -0.080079, -0.153723, -0.097418, 0.373463, 0.114054, -0.098088, -0.112143, -0.029626, -0.023022, 0.115583, 0.076921, -0.368162, -0.659503, -0.395935, -0.013057, 0.040844, -0.027161, 0.16071, -0.044092, -0.106737, -0.032934, 0.162438, -0.102634, 0.033154, 0.162122, -0.244485, -0.037387, -0.201417, -0.039424, -0.026603], [0.0743, -0.092328, 0.042841, -0.181574, -0.03698, 0.164919, 0.093947, 0.01725, 0.542136, -0.212371, -0.006625, -0.502629, 0.031703, 0.235747, 0.147319, 0.007804, -0.161352, 0.167669, -0.051997, -0.197974, -0.151264, -0.028288, 0.193329, -0.251998, 0.187055, -0.062524, 0.176087, -0.00405, -0.123132, 0.257367, -0.188571, -0.447672], [-0.041938, -0.105495, -0.297775, 0.03088, 0.029571, -0.259299, -0.430622, 0.006643, 0.115382, -0.179164, -0.25237, 0.139871, -0.235661, 0.241047, -0.277836, 0.022727, -0.121326, 0.030399, 0.098784, -0.265289, 0.058104, 0.246744, 0.065367, 0.018657, 0.100832, -0.009678, -0.042653, 0.21396, -0.043397, 0.220231, -0.066974, -0.311145], [-0.087105, 0.168855, 0.001505, 0.125156, -0.018698, -0.04104, -0.12259, -0.215522, 0.064777, -0.056586, -0.124141, 0.014528, 0.09287, -0.195965, -0.448774, -0.182615, -0.1753, -0.12629, -0.144384, -0.016525, 0.060508, -0.042409, -0.147137, -0.254923, -0.024983, 0.098882, 0.068381, 0.048469, -0.070481, 0.031637, 0.116509, -0.084934], [0.258718, 0.073246, 0.180598, 0.12746, 0.140327, -0.220535, -0.855771, -0.106073, 0.003597, 0.204273, 0.522151, 0.000464, 0.342638, -0.00943, 0.105902, 0.031523, 0.0852, -0.066017, -0.375591, 0.067152, 0.049299, 0.158535, -0.328065, -0.170412, -0.022777, -0.021666, 0.253392, 0.125462, 0.150842, 0.403797, 0.110149, 0.274145], [-0.046353, 0.079169, 0.118079, -0.045993, 0.013922, -0.085052, 0.162842, -0.342224, 0.503181, 0.027017, 0.239911, 0.332613, 0.171093, -0.104382, -0.12423, -0.079789, -0.067537, -0.05274, -0.084986, 0.087688, 0.233745, 0.116993, -0.198402, -0.008445, -0.048187, -0.022705, -0.202574, -0.132633, 0.452626, -0.108682, 0.187104, 0.252935], [-0.265693, -0.095745, 0.105381, -0.164261, -0.057077, -0.093653, -0.228178, -0.020848, -0.211117, 0.100811, -0.11419, -3.1e-05, 0.007896, 0.277741, 0.066845, -0.149998, -0.266057, 0.135524, 0.126258, -0.087511, -0.109848, -0.205316, -0.113616, -0.476788, -0.274644, -0.11051, -0.291001, -0.375598, -0.275637, -0.61515, 0.0032, -0.085062], [-0.475202, 0.061719, 0.087042, -0.014695, 0.034981, 0.015746, -0.292168, 0.083449, -0.15881, -0.049928, -0.215664, -0.11247, 0.042515, -0.639018, -0.00129, 0.005606, -0.080992, -0.024518, -0.414067, 0.12251, -0.028204, -0.010615, 0.026852, -0.556791, -0.263292, -0.069133, -0.295928, -0.284114, 0.003406, -0.362357, 0.006999, -0.065383], [0.044623, 0.145961, 0.123213, 0.011003, -0.013672, 0.03278, -0.505668, 0.105086, -0.006486, 0.087417, -0.025408, 0.029576, 0.107725, 0.004204, 0.009445, -0.169836, -0.38549, -0.108839, -0.347196, 0.044088, 0.088425, 0.125286, -0.023955, 0.08371, -0.025153, -0.05912, -0.294568, -0.039249, 0.046698, 0.113019, 0.099781, 0.03678], [-0.003912, 0.150509, 0.184592, -0.157603, 0.017792, -0.224202, -0.643781, 0.012554, -0.014888, 0.21219, -0.020085, 0.001585, 0.128845, 0.25843, -0.031439, 0.327548, -0.330241, 0.010133, 0.05566, 0.135795, 0.14457, 0.064866, -0.22769, -0.094908, 0.183712, 0.230211, -0.096649, -0.154992, -0.069096, 0.220801, 0.173192, 0.103894], [0.191657, 0.221005, -0.02252, 0.028345, 0.121754, 0.167327, -0.132547, -0.288747, -0.046027, 0.076442, -0.19525, 0.106898, -0.010878, -0.037039, -0.101989, -0.266443, -0.091014, -0.216364, 0.005569, 0.046486, 0.166959, 0.195114, 0.092728, -0.009066, -0.225521, -0.259313, -0.027383, -0.161207, -0.213864, -0.038979, 0.115802, -0.098715], [-0.318375, -0.076565, 0.197264, -0.023256, 0.234134, -0.214108, -0.090233, -0.120373, 0.191623, 0.076036, 0.093998, -0.405753, 0.264439, -0.131243, 0.440851, -0.294441, -0.09359, -0.252779, -0.251629, 0.038431, 0.035178, 0.050576, -0.273194, 0.390911, -0.20212, -0.222709, -0.098562, -0.218805, -0.127796, -0.048689, 0.273262, 0.533994], [0.313783, 0.121863, 0.223608, 0.11958, 0.214532, 0.069543, -0.053716, 0.160537, -0.05297, -0.023504, 0.127586, -0.035606, 0.076926, -0.104758, -0.080436, 0.254851, 0.018652, 0.110187, -0.153855, 0.109973, -0.007326, 0.008279, -0.015065, -0.154088, 0.032533, 0.164622, 0.087035, 0.313071, -0.018047, 0.175081, 0.252089, -0.167019], [0.002992, 0.035459, -0.566363, -0.270012, -0.422977, -0.076436, 0.177006, 0.180181, -0.31157, 0.03123, -0.140802, -0.042567, -0.226935, -0.453207, 0.013319, -0.169968, 0.049912, -0.015729, -0.170939, -0.03294, -0.212702, 0.108835, 0.080842, 0.130013, -0.343861, -0.201834, 0.240503, -0.006811, -0.424458, -0.566285, -0.027966, -0.318083], [-0.675232, 0.162531, 0.078993, -0.186767, -0.013538, -0.02202, -0.396027, -0.074527, -0.245031, -0.076243, -0.019418, -0.066484, 0.075331, 0.064525, -0.223292, 0.039563, -0.145804, -0.442676, -0.124423, 0.190652, 0.030323, -0.040173, -0.123942, -0.44057, -0.291667, -0.051346, -0.328651, 0.182781, -0.079109, -0.251104, 0.081292, 0.087128], [-0.079066, 0.118789, 0.245703, 0.161765, 0.162938, 0.109686, 0.349108, 0.117255, -0.545744, 0.195697, -0.020771, 0.322868, 0.255753, -0.523504, -0.095431, 0.059522, 0.116124, -0.006319, 0.063044, -0.141578, 0.15121, 0.099704, -0.059691, -0.263578, -0.02036, -0.196812, -0.158935, 0.000599, 0.100729, -0.386608, 0.150188, 0.299942], [0.088338, 0.128719, -0.222313, -0.040084, -0.146882, 0.079408, 0.183061, 0.131379, -0.05749, 0.074455, 0.202713, 0.148926, -0.053536, -0.101802, -0.154776, 0.084191, -0.089938, 0.260308, 0.075312, -0.017253, -0.008252, 0.021343, 0.027529, 0.040207, 0.079739, -0.043569, 0.004195, 0.06369, 0.352841, -0.127443, -0.044599, 0.039704], [0.105982, 0.174925, -0.115032, 0.099306, 0.414948, 0.1296, 0.202451, -0.030705, 0.10966, -0.093305, -0.242364, -0.054084, 0.161055, 0.014489, 0.206905, -0.142847, 0.229208, 0.261538, -0.03186, -0.019924, 0.022565, 0.010183, 0.126387, -0.187915, 0.044847, 0.1046, -0.020979, -0.166947, 0.115531, 0.191481, 0.081911, 0.502948], [-0.014904, -0.043924, 0.036206, 0.013018, -0.308234, -0.08671, -0.310542, -0.018634, 0.101031, -0.093753, -0.307562, -0.130565, -0.116434, -0.112413, 0.18248, 0.16052, 0.110442, 0.072861, -0.082941, -0.185158, -0.240624, -0.213972, 0.030506, 0.142573, 0.21944, -0.03889, -0.318357, 0.298065, -0.282926, 0.239428, -0.141319, -0.061043], [0.257238, -0.201814, 0.052317, -0.078045, -0.067649, -0.040531, 0.374785, 0.098193, 0.437243, 0.097213, -0.21604, -0.498512, -0.285145, 0.131221, 0.201974, 0.346176, -0.01003, 0.318844, 0.216145, -0.030195, -0.082223, -0.037673, 0.22467, -0.286593, -0.036912, 0.115834, -0.048993, 0.190111, -0.423929, 0.109563, -0.257869, -0.555484], [0.186093, -0.099632, -0.158584, -0.195711, -0.427328, -0.054221, -0.329551, -0.06785, -0.221169, -0.286805, -0.160756, -0.03154, -0.425405, 0.140328, -0.328338, -0.19893, -0.24666, 0.072429, 0.084218, -0.116686, -0.145267, 0.083008, -0.845391, -0.43905, -0.132647, -0.142259, -0.111428, -0.566491, -0.606548, -0.059602, -0.375763, -0.613142], [-0.142858, -0.033467, -0.028906, 0.111206, -0.437508, 0.13486, -0.081068, 0.174767, -0.169495, -0.337304, -0.058773, -0.256473, -0.075037, 0.109523, 0.227455, -0.030538, -0.098318, 0.169971, -0.051395, -0.075629, -0.29275, -0.040546, 0.057562, -0.181951, 0.036435, 0.036822, 0.200055, 0.212357, -0.485208, -0.103766, -0.430866, -0.077854], [-0.093299, -0.093167, 0.076662, 0.01436, 0.078672, -0.056986, 0.01839, -0.076337, -0.333144, 0.146513, -0.256895, -0.02774, -0.232197, -0.439694, 0.047277, 0.02131, 0.122925, -0.325822, 0.096893, -0.098073, -0.120808, 0.119298, -0.348484, -0.288421, -0.355135, 0.157322, -0.094077, -0.766114, -0.146635, -0.141376, -0.224926, 0.052241], [-0.122876, 0.293756, -0.071009, -0.157133, 0.028852, -0.102315, -0.196867, 0.123651, -0.269167, 0.233873, 0.075085, 0.002479, -0.176538, -0.06056, -0.386092, 0.211169, -0.117028, -0.240105, -0.122543, 0.168657, -0.090372, -0.020756, -0.000944, 0.064681, 0.01479, -0.087699, 0.015632, -0.174209, 0.109022, 0.049086, 0.159845, -0.032497], [-0.306953, 0.043202, 0.057579, 0.025073, 0.023936, -0.220859, -0.315322, -0.188781, -0.382122, 0.097977, -0.104579, 0.036305, 0.026101, -0.040665, -0.140066, -0.373045, -0.132562, 0.046744, 0.142599, -0.016583, 0.023758, -0.120391, 0.027481, -0.042075, -0.194189, 0.203411, -0.117123, -7.8e-05, 0.096258, -0.835286, 0.016658, 0.064686], [-0.077618, 0.019068, -0.055904, -0.139952, -0.520237, 0.003258, -0.17556, -0.051918, 0.067414, -0.252047, -0.35102, 0.599686, -0.012078, 0.338825, 0.177299, -0.056309, 0.167465, 0.101448, 0.110123, -0.194392, -0.204961, -0.016191, -0.028526, 0.127, -0.042798, 0.066717, -0.135448, 0.08634, -0.23982, -0.063813, -0.001826, -0.252267], [0.104441, 0.001894, -0.079838, -0.198681, 0.237568, 0.124746, 0.367908, -0.075668, 0.041903, 0.196321, -0.11797, 0.134658, -0.18314, -0.131266, -0.241249, 0.045481, 0.406769, 0.004613, 0.235119, -0.242713, -0.027993, 0.137608, -0.064104, -0.56629, -0.140153, 0.168256, 0.197089, -0.525338, -0.077832, -0.108902, 0.173258, -0.218945], [-0.209793, 0.017506, -0.147449, -0.055324, -0.112856, -0.025934, 0.080949, -0.107397, -0.273319, 0.160009, 0.047076, -0.334548, 0.012475, -0.292654, 0.182225, -0.038305, 0.079313, -0.080157, -0.033332, -0.22214, -0.2068, 0.009292, -0.241979, -0.039204, -0.168003, 0.165328, 0.260238, -0.315375, -0.012277, -0.416782, 0.036417, -0.120771], [-0.011017, 0.12518, 0.193439, 0.140162, 0.119853, -0.010362, 0.312901, -0.130139, -0.360121, 0.088271, -0.151527, -0.206764, 0.171548, -0.145964, 0.013883, 0.014929, -0.103957, -0.023196, -0.155394, 0.250178, 0.108278, 0.195188, -0.040288, -0.033461, 0.056276, 0.088305, 0.012182, 0.101601, 0.107645, -0.065391, 0.053873, -0.05097], [0.092895, 0.093891, 0.170581, 0.241928, 0.125206, 0.017171, 0.053621, -0.019828, 0.085673, 0.111834, -0.180287, -0.4684, 0.204398, 0.022827, 0.049292, 0.016965, 0.147946, 0.226684, 0.154905, 0.098709, 0.052223, 0.04879, 0.312236, -0.055268, 0.104485, -0.042184, 0.204981, -0.081461, 0.328379, -0.017821, -0.101427, 0.3853], [-0.047166, 0.104447, -0.162574, 0.021616, -0.018973, 0.141857, -0.06953, -0.060278, -0.139591, 0.121224, 0.168534, -0.675923, 0.000688, 0.189874, -0.045319, 0.047345, 0.190936, 0.137736, -0.026547, 0.049185, 0.024603, 0.009206, -0.12913, -0.097738, 0.152699, 0.053523, 0.240867, 0.081277, -0.286141, 0.036896, 0.144486, 0.299643], [0.02444, 0.208888, 0.240006, 0.026836, 0.233007, -0.263835, 0.09099, -0.028291, -0.096581, 0.235021, 0.482567, 0.374871, -0.02349, 0.001925, -0.292169, -0.376879, -0.071262, -0.034218, 0.194807, 0.174743, 0.129896, 0.090506, 0.042611, 0.039202, -0.253796, -0.238149, -0.07611, 0.027097, -0.145623, -0.318658, 0.279823, 0.082584], [0.231446, -0.182169, 0.04897, -0.051177, 0.196782, 0.061017, -0.211338, 0.020664, 0.100544, -0.191691, -0.294396, -0.340389, -0.097529, 0.056571, -0.082678, 0.169229, 0.262656, -0.032555, 0.207555, 0.04943, 0.101858, 0.000837, 0.056244, -0.164393, 0.276011, -0.005164, -0.043297, 0.18423, -0.362909, 0.357366, -0.026049, -0.309154], [-0.035136, 0.114614, 0.044193, -0.055381, 0.090989, -0.278997, -0.051959, -0.14442, 0.006843, -0.105453, 0.1795, -0.02267, 0.04444, 0.052562, 0.125348, -0.096453, -0.145565, 0.047105, -0.244831, 0.065726, 0.106219, 0.023152, -0.022664, 0.066064, 0.004787, -0.056417, -0.065511, -0.021214, 0.122091, -0.034192, 0.010946, 0.102525], [-0.54346, -0.049786, -0.13448, -0.16108, -0.0556, -0.126299, -0.589169, 0.107611, 0.036837, 0.131251, -0.1121, 0.214003, -0.135616, -0.033299, -0.40586, -0.231396, -0.167075, -0.104016, 0.121827, -0.198213, -0.013203, -0.002012, 0.115983, 0.398118, -0.205546, -0.195012, 0.17744, 0.141724, -0.021274, -0.197366, -0.181367, -0.061463], [-0.295463, 0.181905, 0.047227, 0.123071, -0.285073, -0.028368, 0.219437, -0.010988, 0.091664, -0.091816, 0.268152, -0.218716, 0.154193, 0.049112, 0.084608, 0.214853, -0.000904, -0.394833, -0.185417, 0.061157, -0.161329, -0.108318, -0.061498, -0.041695, -0.04505, -0.110825, -0.014013, -0.050281, -0.034909, 0.025624, 0.076338, 0.131766], [0.08553, -0.145677, -0.027787, -0.158103, 0.038654, -0.062485, -0.181049, -0.0247, 0.06096, -0.181227, -0.419425, -0.316622, -0.368605, 0.084883, -0.380929, 0.170201, 0.129151, 0.025127, -0.244894, 0.021858, -0.031987, -0.018197, 0.114889, 0.274812, 0.098965, -0.065511, 0.122132, 0.022585, -0.504132, 0.02903, -0.392886, -0.563345], [-0.243817, 0.113404, 0.074887, -0.191766, 0.143939, 0.063319, -0.035324, -0.032239, -0.192016, 0.200872, -0.227056, 0.126822, 0.05115, 0.154012, 0.347017, -0.116001, -0.063792, -0.189676, -0.162487, -0.063425, 0.123951, 0.015024, -0.201384, 0.160698, 0.01064, 0.016715, 0.13483, 0.116342, -0.133462, -0.14853, 0.050948, 0.176714], [0.137698, -0.12973, -0.119242, -0.011614, -0.161488, 0.042798, 0.091296, 0.005462, 0.084328, 0.194759, -0.050791, 0.013286, -0.324977, 0.166796, -0.071109, 0.096724, 0.071302, 0.162612, -0.043663, 0.087069, 0.035221, 0.412073, -0.047577, -0.239324, -0.011882, -0.040913, -0.026949, 0.104472, -0.34754, -0.109939, -0.200008, -0.794005], [0.447021, 0.111032, 0.302936, -0.356473, 0.190417, -0.114853, -0.190832, -0.055763, -0.170165, 0.304589, 0.001674, 0.387929, 0.218196, 0.073628, -0.752385, -0.268626, -0.033009, 0.246395, 0.194925, 0.319925, 0.109715, 0.127249, -0.218239, -0.136546, 0.108049, -0.270399, -0.028359, 0.126796, 0.209911, 0.273729, 0.124871, 0.089093], [-0.368644, -0.120455, -0.067348, 0.144372, -0.195956, -0.148219, 0.030536, 0.091223, -0.193338, 0.094052, 0.01443, -0.02532, 0.019554, 0.001186, -0.442807, -0.096124, -0.092023, -0.254752, -0.304481, -0.133557, -0.069679, 0.027705, 0.120581, 0.339736, -0.060119, -0.084028, -0.187143, 0.104898, 0.050997, -0.083896, -0.133966, 0.041243], [0.285696, 0.027211, 0.167511, 0.000875, 0.101159, 0.031775, 0.286147, 0.02454, -0.216777, -0.076035, -0.023343, 0.045769, 0.32161, -0.309932, 0.30031, -0.05005, 0.03428, 0.081917, -0.028236, 0.045628, -0.0479, 0.00366, 0.224794, -0.149058, 0.173526, -0.020326, -0.042437, -0.051352, 0.152399, 0.209174, 0.007959, 0.443553], [0.195938, 0.041984, 0.206982, -0.135827, 0.349913, 0.179141, 0.307776, 0.040694, 0.194276, 0.212413, 0.448893, -0.145382, 0.286607, 0.132866, 0.148673, -0.103728, 0.348099, 0.09226, 0.113416, 0.174869, 0.094781, -0.031213, 0.091662, -0.204849, 0.175727, 0.031214, -0.11318, -0.08569, 0.20671, 0.284062, 0.226237, 0.440725]], [-0.290992, 0.21703, 0.160701, 0.033833, -0.030401, 0.152627, -0.068998, 0.145357, -0.233792, -0.287723, -0.201267, -0.710922, 0.030874, -0.018097, -0.026967, -0.027079, 0.058636, 0.052691, -0.221039, 0.080259, 0.127382, 0.133734, 0.067942, -0.112944, -0.131181, 0.005658, -0.060368, -0.018257, -0.133168, -0.448372, 0.107512, -0.021913]),
    ([[0.225278], [-0.093629], [-0.110845], [0.134088], [-0.14358], [0.090593], [0.286334], [0.079545], [0.442641], [-0.221377], [-0.304919], [0.336193], [-0.092976], [0.159627], [-0.272133], [0.150204], [0.124119], [0.151793], [0.07523], [-0.123347], [-0.042804], [-0.053292], [0.116259], [0.237896], [0.088692], [0.059277], [-0.191717], [0.094579], [-0.232516], [0.315877], [-0.108508], [-0.154608]], [0.03422]),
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

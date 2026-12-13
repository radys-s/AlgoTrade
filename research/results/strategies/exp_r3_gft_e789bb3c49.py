"""mm_r3_gru2 (home, R3 upload candidate): mm_r3_gru (leaderboard 976,148) with gate_thr 14 (from 11): round3 638,024 / mirror 625,673 / round2 447,035; holdout 157,152 / 158,439 / 112,310 (gru 634,519 / 624,778 / 437,941; holdout 156,075 / 157,441 / 109,156); gate 17 / 22 on the same plateau / lower.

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
SEQ_TM = [2.73969, -1.6e-05, 1.6e-05, 0.0, 0.047376, 0.047376, 0.0, 0.0, 0.0, 1.231694, 5.907079, 5.907079, 0.0]
SEQ_TSD = [1.080247, 0.118222, 0.118222, 0.089617, 1.451691, 1.451691, 0.632855, 0.196772, 0.156216, 0.572964, 1.651027, 1.651027, 0.652184]
SEQ_XM = [-0.0, -0.0, -0.0, 0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 1.233382, 0.0, -0.0, 5.906633, 5.906633, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.05788]
SEQ_XS = [1.020368, 0.879681, 0.830847, 0.723417, 0.628551, 2.281788, 12.978411, 0.674084, 10.704477, 0.755279, 0.651221, 0.545623, 1.651871, 1.651871, 0.999999, 4.399956, 1.05635, 0.427403, 127.463814, 323.861115, 938.76239, 1.34419]
SEQ_YSC = 1.490180253982544
SEQ_WI = [[0.237338, -0.371107, -0.520571, -0.314895, -0.350531, -0.516849, -0.104277, -0.542835, -0.601922, -0.551974, 0.083149, -0.260059, -0.156131, -0.266253, -0.097579, -0.180714, -0.165381, -0.061702, -0.108361, -0.146244, -0.280702, 0.345251, -0.22602, -0.029012, -0.196647, -0.184884, -0.208847, -0.103241, 0.09536, -0.007686, 0.021121, -0.171518, -0.001923, -0.063642, -0.164716, 0.110516, 0.050279, -0.124511, 0.015498, -0.109021, -0.141471, 0.071537, 0.035177, -0.005921, -0.138181, -0.019172, -0.252709, -0.020955], [-0.114042, 0.150212, 0.011394, -0.083601, 0.198583, -0.021543, 0.305664, 0.092696, -0.031634, 0.242067, -0.126659, 0.180057, -0.113167, -0.289752, -0.123235, 0.082052, 0.236462, -0.016452, -0.106893, -0.109616, 0.238294, -0.226118, 0.596776, -0.522439, -0.350856, -0.190225, -0.177093, 0.034392, -0.093484, -0.33172, 0.220292, 0.035223, 0.18301, 0.076058, 0.010312, 0.024598, -0.022619, 0.067178, 0.004665, 0.129652, -0.45811, -0.091383, 0.318115, -0.051212, -0.151409, 0.158368, 0.102332, 0.178307], [-0.189319, -0.09141, -0.153764, 0.15237, 0.02695, 0.175231, -0.118541, -0.066038, -0.210638, -0.180861, 0.101693, -0.120909, -0.075076, -0.002265, -0.165335, 0.152151, -0.338079, -0.442931, -0.361466, 0.098836, -0.461854, 0.30042, -0.074017, -0.021547, 0.172622, -0.041733, 0.137772, 0.116702, -0.526385, -0.028069, 0.23994, 0.046775, -0.147038, -0.211544, 0.12298, -0.088013, 0.013103, 0.017497, 0.356431, -0.123801, 0.110133, -0.332602, -0.114795, -0.195525, 0.060803, -0.019182, 0.414247, -0.10969], [0.069713, 0.118164, 0.034856, 0.155267, 0.248705, -0.142442, -0.024792, -0.143464, -0.337278, 0.168036, 0.088275, 0.142872, -0.290546, -0.183887, 0.143328, 0.246034, -0.20584, -0.173705, -0.009346, 0.262776, -0.116331, -0.090568, 0.04635, -0.123664, -0.307099, -0.049698, -0.221395, 0.159313, -0.311956, -0.276023, 0.017314, 0.228588, -0.00763, -0.021188, 0.106929, 0.237234, 0.03023, 0.203801, -0.124086, -0.112954, -0.069901, 0.05295, -0.006478, -0.081822, -0.078732, 0.319242, 0.003918, -0.11815], [-0.570685, 0.136897, -0.32466, -0.131227, 0.07167, 0.385741, -0.274298, 0.127158, 0.052555, 0.234001, -0.099334, -0.300847, -0.088859, -0.474173, 0.093269, -0.067416, -0.469418, -0.495198, 0.116807, 0.145433, -0.006375, -0.063275, -0.170631, -0.161084, -0.179901, 0.241444, -0.367008, 0.457867, 0.089662, -0.562605, 0.40487, 0.113888, -0.604607, 0.113568, -0.052311, -0.105542, 0.148084, -0.379023, -0.18648, 0.066761, -0.155725, -0.089213, 0.113126, -0.224855, -0.096327, 0.508324, 0.186478, 0.271008], [0.179538, 0.297687, 0.607617, -0.003968, -0.586297, 0.402675, 0.109375, -0.032908, 0.018845, -0.476699, 0.138032, 0.232392, -0.068254, 0.135019, -0.003747, 0.152987, 0.368003, -0.317793, 0.333342, -0.028082, -0.415712, -0.353827, -0.158687, -0.480053, -0.069432, -0.599158, 0.096908, 0.27444, 0.280219, 0.305148, -0.238303, 0.390789, 0.180998, 0.069511, 0.04323, -0.098218, 0.276652, -0.433531, -0.058871, -0.175248, -0.033766, -0.69217, -0.208787, 0.002022, -0.034292, 0.066993, -0.09738, -0.003347], [-0.052061, -0.066279, -0.22897, 0.30619, -0.132809, 0.018457, -0.592696, -0.300879, -0.174333, -0.397848, 0.000995, -0.065418, -0.059071, -0.127524, -0.08287, -0.276424, 0.245794, 0.580302, 0.017062, -0.175585, 0.129778, 0.050579, 0.246441, -0.143426, 0.445247, 0.242946, -0.261449, -0.169383, -0.237883, 0.198222, -0.103589, 0.012657, 0.025499, -0.255698, -0.144002, -0.31005, 0.173453, -0.096353, 0.00718, 0.179382, 0.05909, 0.263465, 0.215291, -0.10985, 0.180434, -0.035619, -0.031416, 0.111828], [-0.008452, -0.238125, -0.459067, -0.033, -0.226382, 0.063375, -0.848797, -0.265207, -0.089634, 0.043281, -0.107425, -0.130198, 0.002715, -0.183438, -0.073689, -0.049557, 0.127113, 0.324608, 0.002283, -0.150592, -0.098317, -0.076304, 0.15699, -0.231532, 0.235371, 0.310556, -0.214517, -0.007383, -0.010294, 0.088943, 0.011904, 0.117457, 0.171267, 0.08065, -0.159178, -0.017187, 0.221278, -0.112813, 0.023334, 0.185935, 0.015217, 0.224163, -0.067729, -0.074946, 0.067566, -0.094137, -0.135288, 0.226802], [0.065196, -0.263315, -0.526569, 0.233323, -0.37049, -0.098216, -0.665582, -0.269562, 0.072963, -0.142505, -0.277191, 0.185826, -0.22059, -0.267056, 0.034607, -0.299126, 0.109234, 0.355394, 0.158551, -0.273828, 0.139341, -0.024025, 0.197853, -0.015336, 0.173201, -0.026303, -0.20615, -0.201647, 0.06233, 0.502684, -0.08446, 0.188317, 0.068778, -0.047711, 0.134581, 0.075219, -0.166781, -0.083032, -0.101057, -0.079519, -0.103391, -0.07986, -2.2e-05, 0.018969, 0.212502, -0.185406, 0.11519, 0.163076], [-0.143374, 0.337224, -0.146931, -0.17362, 0.238575, 0.472033, 0.157968, 0.572401, -0.329844, 0.092822, -0.358723, 0.188378, 0.179087, -0.142428, -0.276554, 0.408162, -0.28719, 0.078566, -0.27957, 0.163407, -0.494495, -0.098908, -0.565212, 0.347458, -0.073615, 0.011629, 0.194841, -0.328737, 0.214636, 0.099935, -0.068112, 0.284198, 0.093009, 0.19772, 0.091648, -0.164277, -0.043008, -0.007443, 0.04312, -0.432697, 0.009585, -0.121084, 0.185512, 0.022446, -0.071089, -0.05237, 0.238409, -0.109743], [0.064514, 0.091363, 0.086871, 0.02116, -0.154334, -0.183224, -0.023019, 0.007991, 0.082915, -0.073886, -0.266254, 0.087146, -0.037507, 0.126037, -0.113623, -0.090717, -0.238551, -0.689504, -0.369384, -0.12444, 0.347089, 0.321451, -0.407478, 0.116568, -0.380878, -0.079146, -0.417122, 0.018503, 0.022336, -0.214648, -0.170032, -0.52356, 0.064512, 0.13822, 0.32107, 0.01984, -0.007118, 0.0452, 0.007606, -0.163262, 0.094374, -0.007878, 0.11048, -0.00399, 0.005769, 0.200321, -0.149876, -0.014446], [-0.095953, 0.116324, -0.255872, -0.311596, -0.197604, -0.085846, 0.159187, -0.258971, 0.356064, 0.05493, -0.165827, -0.539874, 0.054946, 0.051519, -0.005798, -0.178122, 0.18174, 0.381485, -0.166213, -0.107674, -0.271676, 0.196757, -0.22616, -0.3309, -0.195913, -0.277678, -0.331132, 0.135644, -0.130174, -0.269234, -0.063447, 0.196091, -0.06802, -0.093382, 0.051078, -0.10117, -0.308555, 0.060353, -0.053654, -0.070522, 0.098456, -0.07004, -0.06575, 0.125132, 0.255242, 0.123185, 0.017821, 0.120752], [0.028036, 0.036202, 0.111196, 0.038393, -0.161504, -0.046636, 0.101511, 0.31216, 0.091019, 0.102069, -0.166928, 0.110183, -0.150977, -0.166399, 0.277395, 0.060079, -0.254801, -0.5435, -0.45095, -0.183587, 0.4202, -0.03295, -0.197915, 0.15113, 0.05968, 0.076596, 0.075239, 0.146509, -0.018727, -0.087912, 0.102113, -0.168096, 0.028268, 0.194568, 0.260827, -0.13643, 0.127624, -0.050883, -0.082321, -0.054518, 0.050722, 0.113678, -0.149939, -0.012274, 0.027184, -0.076013, 0.020848, 0.092227]]
SEQ_BI = [0.0431, 0.079744, -0.19471, 0.165587, -0.034311, -0.049803, 0.13339, -0.02193, 0.046934, 0.153509, 0.182207, -0.062581, -0.049689, -0.008068, 0.304627, 0.090514, 0.507854, 0.570031, 0.710771, 0.623046, 0.380318, 0.262917, 0.58693, 0.370415, 0.544012, 0.755454, 0.76676, 0.555279, 0.563163, 0.346505, 0.619267, 0.339307, 0.032403, 0.147382, -0.039809, 0.263388, 0.109342, 0.311509, -0.081909, -0.057643, 0.057147, 0.02893, 0.241937, 0.003323, 0.240687, -0.148547, 0.097221, -0.269539]
SEQ_WH = [[0.170936, -0.058347, 0.365958, -0.036279, 0.005788, 0.139618, 0.052808, 0.050835, -0.07853, 0.132417, -0.181134, 0.079454, -0.056057, 0.05991, -0.521064, 0.101305, 0.117857, -0.431695, 0.529681, 0.538074, -0.012425, -0.402363, 0.790941, -0.057315, 0.328628, 0.153305, 0.046707, -0.233981, 0.410262, 0.04656, -0.114503, 0.393553, 0.381575, -0.08705, -0.158776, 0.2636, 0.080412, 0.328028, 0.335879, -0.189262, 0.383194, -0.227724, -0.313698, -0.029212, 0.019222, -0.352936, 0.098574, 0.108886], [0.184127, 0.058698, 0.001819, -0.176154, -0.032656, -0.074735, 0.136771, -0.010136, -0.11598, 0.042682, -0.19915, 0.222785, 0.571777, -0.285759, 0.288946, 0.370851, -0.167846, -0.058943, 0.05041, -0.003457, 0.332127, -0.104748, 0.271363, -0.1329, 0.116571, 0.020028, 0.395485, 0.107126, 0.476089, 0.483545, 0.711611, -0.061852, 0.060743, -0.016133, -0.211182, 0.173241, 0.264002, -0.097778, -0.186245, -0.113827, -0.167431, -0.108012, 0.091534, 0.292533, -0.226796, -0.041276, 0.16252, -0.138321], [-0.063415, 0.679408, 0.375882, 0.483317, 0.414519, 0.358026, 0.192335, 0.580319, 0.27747, 0.23079, 0.052471, 0.789998, -0.056033, 0.291516, -0.201244, 0.302194, 0.070536, -0.377157, 0.544582, -0.734871, 0.185704, -0.685697, 0.279575, -0.138494, 0.393285, 0.46795, -0.413956, -0.201303, -0.095684, 0.2826, 0.518585, 0.216388, -0.06804, -0.075001, 0.376368, 0.097547, 0.051887, 0.214476, 0.276933, 0.197208, 0.209546, -0.174437, 0.117485, 0.091483, 0.097611, -0.18881, -0.101945, -0.013796], [0.35783, -0.006456, 0.156343, 0.249238, -0.534205, -0.0396, -0.016685, -0.214361, 0.157886, -0.325868, 0.122771, 0.360284, -0.10689, 0.016329, -0.173801, -0.160104, 0.202362, -0.031065, 0.424524, -0.047871, 0.293345, -0.257117, 0.428442, 0.817954, 0.775148, 0.790334, 0.437673, 0.505659, -0.31203, 0.464924, 0.364564, -0.084914, 0.219474, -0.022674, -0.160742, 0.351703, 0.556474, -0.009897, -0.198468, -0.067672, 0.084489, -0.587461, -0.351296, 0.050202, 0.039697, -0.12796, -0.016712, 0.068999], [-0.080775, 0.013282, -0.036935, 0.004533, -0.026019, 0.345463, -0.337885, -0.049059, -0.160823, -0.476823, 0.154069, 0.171916, 0.154044, 0.079047, -0.060646, 0.096203, -0.030172, -0.207996, -0.218347, -0.320325, -0.347652, 0.18372, 0.451149, 0.079243, 0.714469, 0.322024, 0.020831, 0.128547, -0.442424, 0.220604, 0.141377, 0.091925, -0.220879, 0.338454, -0.207217, 0.195444, 0.396387, -0.276588, -0.053405, -0.073965, -0.100482, -0.287381, -0.125444, 0.124595, -0.198728, -0.1056, 0.319894, 0.014438], [0.190988, 0.046767, 0.302745, 0.046968, 0.161536, 0.052825, 0.294513, -0.2108, 0.076321, 0.506789, 0.170716, -0.021843, -0.122377, -0.104307, -0.302455, 0.306667, 0.733719, 0.460047, 0.452525, 0.633766, 0.376327, 0.316352, 0.423269, -0.235914, 0.090781, 0.255623, 0.874089, 0.113438, 0.380247, -0.116185, 0.825097, 0.203339, 0.281934, 0.000338, 0.04139, 0.161893, -0.205682, 0.325793, -0.209962, -0.054455, 0.101632, 0.108326, 0.086129, 0.012541, 0.012978, -0.146595, 0.034216, -0.23619], [0.170051, -0.028161, 0.380222, 0.391532, -0.090301, 0.169117, -0.131077, 0.137225, -0.140665, 0.422767, -0.051926, 0.156134, -0.679255, 0.048535, -0.404603, -0.066886, -0.129155, -0.453572, 0.30816, 0.268399, 0.128844, -0.714985, -0.102117, -0.590912, -0.28164, -0.498942, 0.175766, -0.913824, 0.16486, -0.129206, -0.656099, -0.055867, 0.352279, -0.245449, 0.229056, 0.317871, -0.12217, 0.206696, 0.386194, 0.203205, 0.143539, 0.033745, -0.101534, -0.24884, -0.114386, -0.022401, 0.258961, 0.171682], [0.131593, 0.134851, -0.114084, 0.224912, -0.038338, 0.112252, 0.081355, 0.110895, 0.219193, 0.045604, 0.309633, 0.307545, -0.136268, 0.255297, 0.242203, -0.21097, 0.149731, 0.367367, 0.091223, 0.154209, -0.011667, 0.36681, -0.229327, 0.242931, -0.163528, 0.319177, 0.08017, 0.376507, -0.531508, -0.117303, 0.172133, 0.433238, -0.052837, -0.178833, 0.232049, 0.088811, -0.011619, 0.438819, -0.088579, 0.425146, 0.193733, 0.292893, 0.01659, -0.334557, 0.097105, -0.172829, 0.156729, 0.223304], [0.050387, -0.062675, 0.724352, 0.393645, -0.174435, 0.369109, -0.018588, 0.031676, -0.114637, 0.060259, -0.015935, -0.000225, -0.46973, 0.168293, -0.334459, -0.047219, -0.354004, -0.322772, 0.33313, 0.24142, -0.032984, -0.311781, -0.210954, -0.143945, -0.299189, 0.076337, -0.056635, -0.479013, 0.189617, -0.476179, -0.353627, -0.422331, 0.203957, -0.260937, 0.286401, -0.038585, -0.216932, 0.390235, 0.369925, 0.144316, 0.322982, 0.119065, -0.086196, -0.422606, 0.134165, -0.277836, 0.3377, 0.233441], [-0.218264, -0.396129, -0.067044, 0.111803, 0.093338, -0.133654, -0.102146, 0.311493, -0.258094, 0.052245, 0.279305, -0.238416, -0.235109, -0.291688, 0.017933, -0.015051, 0.455819, -0.09317, 0.077941, -0.107499, -0.002382, 0.020434, 0.095674, 0.073499, -0.229356, 0.141839, 0.321181, 0.478835, -0.348978, -0.248144, 0.372527, 0.173745, -0.324687, 0.012005, 0.222359, -0.380811, -0.245635, 0.058781, -0.253903, 0.305175, 0.163053, 0.474433, 0.442715, -0.090855, -0.338272, -0.000586, 0.143161, -0.187929], [-0.041461, -0.144782, -0.032491, -0.083307, 0.525165, -0.017661, 0.344746, 0.223353, 0.259089, 0.240835, 0.36692, 0.098748, 0.145225, 0.004823, 0.072483, 0.219068, 0.927299, 0.488681, 0.485786, 0.242372, 0.269755, 0.564817, 0.66379, 0.183386, 0.378987, 0.66875, 0.429607, 0.772916, 0.522819, 0.237676, 0.644726, 0.327183, -0.14072, 0.207502, -0.050899, 0.029078, 0.023402, 0.070859, -0.034481, 0.202187, -0.169933, 0.332269, 0.216885, 0.017826, -0.24218, 0.124949, -0.039761, -0.33066], [-0.138978, 0.043793, -0.282486, -0.528323, -0.283364, -0.42538, 0.220475, -0.150007, -0.047539, -0.600785, -0.216906, -0.20142, 0.402327, -0.04775, -0.125001, -0.316021, -0.20885, -0.306394, -0.357586, -0.432131, -0.090801, 0.218353, -0.05869, -0.040564, -0.177067, 0.045113, -0.788965, -0.132716, 0.163952, 0.327511, -0.177248, 0.018371, 0.033139, -0.194211, -0.179449, 0.225461, 0.214559, -0.376512, -0.184271, -0.105819, -0.104791, -0.163491, -0.00699, 0.32835, -0.034363, 0.000849, -0.174321, 0.267603], [0.100266, 0.076256, -0.302884, -0.004319, -0.239979, -0.364802, 0.44399, -0.163873, 0.311442, 0.231319, 0.155267, 0.038269, -0.065064, 0.398435, 0.311158, -0.246768, 0.620373, 0.033583, 0.254986, 0.255016, 0.402532, 0.350567, -0.534513, 0.13709, -0.448782, 0.066738, 0.623575, 0.348864, 0.607442, 0.179456, 0.030476, -0.056987, 0.146058, -0.089546, -0.13476, 0.265175, -0.543579, 0.352185, -0.119875, -0.074277, -0.204267, 0.399731, 0.023196, -0.173298, 0.260431, -0.241324, -0.299508, 0.128247], [-0.132115, 0.079998, -0.316448, -0.407728, -0.041992, 0.050978, -0.233754, 0.072933, 0.149518, -0.042489, -0.22313, 0.066276, 0.307501, -0.187221, 0.12685, -0.120814, -0.156541, -0.046345, -0.589739, -0.431709, 0.051848, 0.304588, -0.528776, -0.096917, -0.551778, -0.554875, -0.428711, 0.107204, -0.410887, 0.23108, -0.434857, 0.045266, -0.244189, 0.13042, 0.146372, -0.239685, -0.08061, -0.395724, -0.134213, -0.025594, -0.120185, -0.000875, 0.206631, 0.181459, 0.03102, 0.293901, 0.088222, -0.042657], [-0.396004, -0.137981, 0.118667, 0.115044, 0.362434, 0.600816, -0.364603, 0.366911, -0.568241, 0.212599, -0.146044, -0.083638, -0.029738, -0.371024, -0.562961, 0.141566, -0.317146, 0.017187, -0.125848, 0.438823, -0.465375, -0.634617, -0.015735, -0.182172, -0.404146, -0.145537, 0.293008, -0.19747, -0.14058, -0.816515, -0.291283, -0.028852, -0.007928, -0.149596, 0.00822, -0.026447, 0.048156, 0.066571, 0.4653, 0.011803, 0.414539, 0.080404, 0.014374, -0.319915, -0.561863, -0.056112, 0.74679, -0.093029], [-0.201848, 0.06565, 0.232882, -0.119135, -0.2169, -0.110656, 0.089939, 0.07267, 0.162831, -0.185558, -0.334098, 0.048967, -0.032669, 0.027744, 0.085921, -0.415797, -0.555951, -0.190464, -0.326656, -0.198866, -0.335706, -0.510363, -0.435487, -0.481621, -0.504021, -0.650116, -0.684524, -0.539026, -0.495012, -0.204435, -0.50581, 0.063209, -0.027642, -0.019656, 0.12866, -0.035976, 0.133385, -0.01686, 0.218126, -0.128771, -0.05208, 0.198374, -0.249239, -0.216721, 0.096109, 0.092099, 0.093842, 0.11311]]
SEQ_BH = [0.236755, -0.059816, 0.083854, -0.090271, -0.052657, 0.133514, 0.093672, 0.040536, -0.03544, 0.181797, 0.268328, 0.168819, 0.191706, 0.09396, 0.067232, 0.177273, 0.76537, 0.276608, 0.578182, 0.307254, 0.598074, 0.422283, 0.830918, 0.623842, 0.380983, 0.588161, 0.624105, 0.717804, 0.443284, 0.336861, 0.501439, 0.274355, 0.182504, 0.014766, 0.097531, -0.043847, 0.024266, -0.017889, -0.289069, 0.045552, -0.153003, 0.160692, 0.20796, -0.168739, 0.026715, -0.087613, -0.113578, -0.278691]
SEQ_HEAD = [
    ([[-0.03108, 0.01814, -0.171617, -0.064985, 0.014804, -0.140498, 0.024246, 0.054575, -0.048418, 0.016358, 0.086706, -0.086844, -0.018303, -0.006126, 0.042375, 0.044112, 0.10514, 0.067441, -0.015813, -0.021801, -0.080424, -0.04861, 0.023868, 0.089351, -0.046854, 0.026698, -0.048218, -0.148922, -0.087406, -0.169242, 0.132404, -0.027495, -0.023331, 0.085411, -0.033506, -0.136539, 0.068179, 0.1151, -0.131496, -0.028763, 0.061025, -0.117379, 0.064327, 0.080242, -0.115184, 0.109059, -0.000351, 0.054941, 0.086329, -0.074524, -0.009207, 0.040045, -0.062263, -0.134789, -0.099868, -0.0867, 0.001345, -0.126142, -0.023426, -0.022631, 0.205137, -0.042753, -0.068046, -0.001781], [0.066055, 0.071228, -0.042089, 0.14652, 0.107147, -0.047522, -0.036094, -0.134977, 0.113015, -0.055391, -0.107921, 0.032299, -0.01612, -0.108466, -0.050115, 0.041956, 0.035458, 0.019276, -0.062177, 0.000783, -0.090147, -0.01002, -0.015143, -0.00948, 0.08328, -0.010758, -0.063073, -0.089655, 0.049363, 0.036957, -0.101206, 0.057781, 0.115287, 0.024692, 0.027152, 0.040604, 0.104042, -0.012024, -0.049187, 0.020777, 0.123856, 0.016813, -0.100172, 0.02796, -0.088532, 0.085552, 0.094917, 0.119897, -0.010954, -0.033175, -0.091323, -0.155042, -0.079798, 0.072746, 0.087906, -0.040585, -0.112519, 0.014181, 0.112867, -0.007926, -0.083925, -0.027533, -0.123614, -0.045529], [0.048171, 0.101164, -0.012851, 0.160402, 0.092444, -0.065251, -0.00699, -0.166881, 0.01611, -0.03997, -0.090527, -0.086099, -0.028197, -0.088862, -0.08686, -0.132202, -0.051213, -0.021997, 0.044198, 0.138201, 0.055341, 0.040129, 0.063192, -0.014262, 0.081272, -0.074646, -0.06206, 0.062766, 0.030909, 0.096395, 0.08027, 0.040962, -0.027062, -0.132302, -0.039079, 0.091148, 0.12211, -0.025626, 0.04951, 0.143971, -0.112686, 0.066998, 0.057177, -0.017346, 0.038326, -0.047399, 0.031622, 0.11064, 0.040223, 0.062506, 0.033616, -0.124588, -0.13341, 0.058802, 0.027271, -0.044764, 0.071133, -0.107473, 0.143253, -0.068684, 0.116288, -0.0216, -0.060888, 0.054718], [0.065596, -0.06822, -0.040788, 0.00115, -0.063329, -0.009152, 0.080144, -0.056936, 0.073853, 0.113259, -0.105993, 0.050662, -0.143941, -0.120468, 0.120074, -0.082251, -0.024729, -0.121025, 0.005413, 0.150082, 0.047556, -0.12408, -0.039063, -0.059149, 0.054767, 0.119605, -0.110618, -0.05246, 0.092983, -0.099937, 0.063068, -0.081296, 0.057382, -0.040597, 0.018884, -0.009517, 0.171773, 0.016405, 0.065637, -0.035733, -0.194123, -0.013808, 0.022095, -0.237005, -0.020022, 0.066727, -0.102476, -0.093618, 0.087323, -0.142513, 0.165316, -0.087678, -0.126198, 0.149202, 0.065851, 0.100163, 0.087401, 0.078965, 0.14156, -0.109807, -0.044666, 0.185748, -0.068387, 0.078645], [-0.046402, 0.018304, 0.116496, 0.135799, -0.140597, 0.031132, 0.061077, -0.159577, 0.073579, -0.165627, -0.090584, -0.086427, 0.048949, 0.197214, -0.00674, -0.140689, -0.066005, 0.176608, 0.013869, 0.149241, 0.053467, -0.055168, -0.004807, -0.051092, 0.016631, -0.100933, -0.086812, 0.059892, -0.012558, -0.317868, 0.019008, 0.110381, 0.178796, 0.091755, 0.086482, 0.079118, -0.024825, 0.131088, -0.026327, -0.016631, -0.214278, -0.078719, -0.082363, -0.245627, -0.105222, 0.021236, 0.05122, -0.064472, -0.11286, -0.067427, 0.081286, 0.049877, 0.096831, 0.032883, -0.087806, -0.046961, 0.205424, 0.173393, 0.166917, -0.10851, 0.084443, 0.007341, 0.056173, 0.133354], [0.058314, -0.026945, -0.045883, 0.143617, -0.00131, 0.115702, 0.00338, 0.058546, 0.015252, -0.020488, 0.001165, 0.046481, -0.068693, 0.124736, -0.106159, 0.092191, 0.065409, -0.107042, 0.067915, -0.078251, -0.016426, -0.041404, 0.131573, 0.055435, -0.076937, 0.075194, 0.144812, 0.073978, -0.053006, 0.003605, 0.00441, 0.096886, 0.148215, 0.040678, -0.000897, 0.079313, 0.166476, -0.073587, 0.086108, -0.00438, -0.035811, 0.053118, -0.103536, -0.081022, -0.103558, 0.009991, 0.062803, 0.065186, 0.142879, -0.035055, 0.088589, -0.129314, -0.040529, -0.044252, -0.06084, -0.009683, -0.106444, 0.006098, -0.103152, 0.114429, 0.023178, 0.157368, -0.010347, -0.025016], [0.067258, 0.05295, -0.110501, 0.094685, -0.185583, -0.182066, 0.165222, 0.034197, 0.237402, -0.054265, -0.041102, -0.039499, -0.170637, 0.315504, -0.196125, -0.108364, 0.003179, 0.025741, 0.044794, 0.171165, -0.024039, -0.058827, -0.016652, -0.100253, -0.010461, 0.069945, -0.046649, -0.170848, 0.202229, -0.032673, 0.110712, 0.081032, 0.03354, 0.063564, -0.199636, 0.044365, -0.064388, 0.131428, 0.145408, 0.036608, 0.0344, 0.047758, 0.021901, -0.15425, 0.094687, -0.260059, 0.118385, 0.128421, -0.222483, -0.032212, -0.019249, -0.051497, -0.02719, 0.035584, -0.181738, -0.035715, 0.012119, 0.05043, 0.103277, -0.097581, 0.039036, -0.009409, -0.044762, 0.085792], [-0.015506, -0.101388, -0.113203, 0.049344, 0.072239, 0.029803, -0.128931, -0.085866, 0.000206, 0.001349, 0.070915, 0.061046, -0.030483, 0.059326, -0.066609, -0.062217, 0.086767, -0.019566, 0.131277, 0.127861, 0.067302, -0.01478, -0.105525, -0.134011, 0.042211, 0.115798, 0.08762, 0.056751, 0.061601, -0.003528, -0.112227, -0.144764, 0.02929, 0.072762, -0.055657, -0.097744, -0.009345, -0.0913, -0.06283, -0.080988, 0.002898, -0.093923, 0.016526, 0.065733, -0.025643, 0.071731, 0.027167, 0.039423, 0.001092, 0.093198, -0.007332, -0.022486, -0.075253, 0.15288, 0.143156, -0.000504, -0.021311, 0.143935, 0.038277, 0.041354, 0.043627, 0.01416, -0.129818, 0.018472], [0.12271, 0.139188, 0.038659, 0.325521, -0.004897, -0.155921, 0.098285, -0.144645, 0.208442, -0.085628, 0.042296, -0.224545, -0.155813, 0.052056, -0.124537, 0.023183, -0.078118, 0.205172, -0.053209, -0.008329, -0.069978, 0.137551, -0.100857, -0.209323, 0.023098, 0.049682, -0.101163, -0.107855, 0.079813, 0.172477, 0.029095, 0.080406, -0.195542, 0.021667, -0.068819, -0.01109, -0.036712, 0.007632, 0.107392, -0.036203, 0.073686, 0.192682, 0.027558, 0.193665, -0.129759, -0.096628, 0.082905, 0.226369, -0.006602, 0.034913, -0.028509, -0.174521, 0.092605, -0.126182, -0.110862, -0.043057, -0.077013, -0.042732, 0.231487, 0.085874, 0.056777, -0.127261, -0.042624, 0.23084], [-0.106131, 0.072713, -0.029842, -0.041584, 0.061374, -0.021438, 0.087589, 0.230569, 0.094883, 0.053613, 0.11793, 0.022719, 0.083579, 0.06579, 0.080072, 0.286596, 0.080201, 0.071964, -0.098354, 0.218555, -0.193084, 0.112718, 0.059049, 0.096876, -0.03784, -0.133875, -0.027748, 0.085622, 0.029771, -0.044088, 0.066851, 0.01285, -0.211656, -0.167456, 0.006262, 0.037545, -0.0771, 0.195567, -0.068311, 0.090221, -0.232765, 0.115112, -0.141144, -0.070136, 0.081175, 0.075951, 0.165976, -0.136665, -0.05931, -0.077427, -0.212378, -0.003622, 0.010271, 0.026242, 0.232498, -0.000766, 0.064144, 0.048035, 0.169597, 0.008722, -0.070953, -0.068355, -0.258567, 0.020626], [0.027047, -0.015125, 0.004551, -0.054922, -0.120117, 0.103128, -0.041889, 0.004001, -0.04644, 0.014841, 0.172102, -0.101933, -0.033908, 0.078943, -0.003154, -0.004706, 0.028596, -0.147507, 0.04785, -0.089826, 0.057029, -0.099886, -0.066258, 0.126226, 0.092278, 0.041979, 0.010816, -0.007775, 0.018659, 0.041002, -0.039278, 0.17119, -0.004806, -0.131775, -0.015499, -0.046289, -0.081029, -0.041712, 0.03351, -0.022624, -0.024185, 0.086016, 0.038411, -0.023765, 0.069785, -0.059359, -0.090205, 0.117541, -0.056652, 0.055832, -0.092519, 0.124866, -0.069363, 0.114017, 0.191096, 0.115434, -0.003233, -0.057766, 0.073102, 0.001812, -0.096034, -0.043485, -0.162315, -0.06839], [0.104505, 0.092519, 0.119257, 0.074015, 0.044939, -0.175169, 0.076845, -0.276345, 0.203165, -0.085611, -0.111264, -0.172675, -0.148779, -0.066891, 0.079381, -0.22444, 0.053104, 0.301254, 0.139691, 0.046966, -0.196367, 0.077096, 0.01326, -0.000426, -0.092067, -0.259889, -0.172592, -0.091494, 0.014527, 0.007154, -0.083458, 0.020496, -0.187824, -0.232994, -0.157524, -0.109895, -0.118919, -0.345426, 0.140169, -0.071817, -0.141153, 0.214627, 0.095027, 0.113103, -0.192945, 0.118946, 0.1902, 0.309743, -0.049657, 0.016243, 0.002046, -0.218039, 0.056352, -0.016899, -0.072511, -0.001324, -0.044726, 0.088102, 0.136888, 0.100354, 0.232832, -0.119649, -0.073854, -0.066608], [-0.068556, 0.055692, 0.03686, 0.057615, 0.048941, -0.078905, 0.058105, -0.105933, -0.089444, 0.002059, 0.100429, 0.030718, -0.051399, -0.110361, -0.123736, 0.118379, 0.071401, 0.121651, -0.092314, 0.009473, -0.177401, 0.084894, 0.090315, -0.055751, 0.007418, 0.001753, 0.0125, -0.048507, -0.061878, 0.089058, -0.118882, -0.091751, 0.003052, -0.111676, -0.164813, -0.031863, 0.030202, 0.090391, -0.059663, 0.043096, 0.014548, 0.040388, 0.30071, 0.036297, -0.072137, -0.130803, -0.089647, 0.079101, 0.014456, -0.022959, -0.143586, -0.038121, -0.013901, 0.037126, 0.10509, 0.032331, 0.00712, -0.149237, 0.006208, 0.010156, -0.000678, -0.131233, -0.187927, -0.121343], [-0.135762, 0.046184, 0.011123, 0.010204, 0.044157, 0.027265, -0.063691, -0.074861, 0.051807, -0.10765, 0.082343, -0.024218, 0.015319, 0.101866, -0.145723, -0.034293, -0.029851, 0.311971, -0.184372, 0.006209, -0.125722, 0.022875, 0.028164, -0.048249, 0.140631, -0.008826, 0.070878, -0.071305, -0.074286, 0.04202, -0.004733, 0.016567, 0.154646, 0.043136, 0.090096, 0.026653, -0.00494, 0.244692, -0.071579, -0.082647, -0.016475, -0.178136, -0.079123, 0.003635, -0.089107, -0.00946, -0.057664, -0.076148, -0.058767, 0.066668, 0.12594, 0.023819, -0.060429, 0.054842, -0.110121, 0.162821, 0.042216, -0.050677, -0.034615, -0.177576, -0.050073, 0.072097, 0.072918, 0.053254], [0.028181, 0.029263, 0.10834, 0.026956, 0.101117, -0.061784, -0.065961, -0.036285, -0.11443, -0.063774, -0.053509, 0.003856, 0.147591, -0.130923, 0.189255, -0.178864, 0.052221, -0.042282, -0.031712, 0.036472, -0.11853, -0.090484, 0.117419, 0.115593, 0.036953, -0.070079, -0.050343, 0.018827, -0.225259, 0.056051, -0.180986, 0.03493, -0.178568, -0.026338, -0.079604, -0.066344, 0.075963, 0.069103, -0.143205, 0.08084, 0.055192, 0.052938, -0.161713, 0.035879, -0.127627, -0.066517, -0.091454, 0.063063, -0.027989, 0.043457, -0.057661, -0.046493, 0.056597, 0.124219, 0.152747, -0.017779, 0.03939, -0.220153, -0.042234, 0.060202, -0.070671, 0.191235, 0.05308, -0.05761], [-0.041806, 0.062912, 0.058455, 0.073539, 0.003274, -0.233724, 0.17805, 0.054434, 0.030922, 0.030927, -0.060891, -0.109369, 0.083094, 0.034572, 0.02167, 0.035191, -0.094668, 0.157374, -0.052266, -0.10509, -0.050828, -0.032031, -0.062787, 0.10611, -0.076297, 0.007906, -0.033591, 0.051996, -0.08458, -0.052959, -0.01137, 0.083975, -0.042998, 0.014867, -0.083541, -0.04202, -0.023115, -0.175003, -0.047031, -0.036622, 0.054791, 0.03419, 0.120212, -0.044528, 0.025909, -0.04084, 0.002051, 0.100704, 0.140937, -0.059187, 0.068502, -0.008641, -0.054162, -0.161874, 0.068425, 0.007088, 0.051923, -0.19879, 0.078417, -0.089864, 0.089648, 0.076243, -0.04843, 0.015456], [0.135626, 0.098345, 0.139174, -0.049403, 0.039269, -0.212107, 0.10559, 0.167878, 0.08599, -0.220716, -0.027957, 0.019516, -0.033898, -0.02318, -0.151492, -0.256223, 0.101252, 0.076256, -0.026015, 0.164816, 0.065144, 0.217068, -0.243465, 0.089473, -0.11266, -0.227892, -0.05558, -0.04429, -0.001401, -0.300412, 0.054889, 0.175204, 0.065356, 0.150394, 0.078333, -0.105228, -0.039119, -0.063042, -0.293968, -0.056954, -0.149629, -0.180614, -0.07032, 0.130287, -0.236008, -0.067531, 0.082502, -0.082168, -0.006455, 0.077855, 0.07181, -0.159305, -0.065756, -0.170529, -0.074769, 0.033065, 0.222696, -0.033403, 0.197636, 0.043703, 0.149658, 0.09311, 0.075092, 0.22986], [0.201667, -0.086587, -0.058578, -0.040248, -0.12788, -0.375528, -0.119962, 0.121009, -0.102566, 0.004184, 0.048215, 0.012913, 0.124457, -0.098438, 0.059973, 0.248029, -0.109463, 0.098026, -0.094284, 0.007221, 0.361872, -0.119552, -0.031528, 0.070325, 0.080674, 0.416611, -0.024637, 0.042353, -0.072165, 0.030082, -0.124508, -0.106969, 0.10356, -0.076132, 0.086821, -0.188516, -0.067115, -0.095762, -0.163897, 0.047851, -0.075793, 0.001406, -0.042413, -0.366924, 0.137617, 0.059256, -0.125082, 0.084269, -0.049421, 0.195238, -0.268439, -0.017712, -0.262336, -0.020889, 0.079469, -0.109632, 0.024934, 0.036509, -0.127181, 0.061221, 0.220914, 0.098856, -0.160273, -0.117094], [-0.014336, -0.031993, 0.045658, -0.028955, -0.048033, -0.050032, 0.095551, 0.023454, 0.024918, -0.092826, -0.200145, -0.045095, -0.111399, 0.138952, 0.014695, 0.001024, 0.003608, 0.007588, 0.066692, 0.05086, 0.024024, 0.085044, -0.011362, -0.082136, 0.003848, 0.025673, 0.111408, -0.03337, 0.084031, -0.052964, 0.158884, 0.084892, 0.042773, 0.099452, -0.078868, 0.054055, -0.140831, 0.119169, 0.019761, 0.004473, -0.038276, -0.054352, -0.132146, 0.101902, -0.085773, -0.110059, -0.026749, -0.1025, -0.124813, 0.019455, -0.125095, 0.066876, -0.047428, -0.016981, 0.034276, -0.037346, 0.003091, 0.014323, 0.094916, -0.079391, -0.055089, -0.056078, 0.10358, 0.066802], [0.150956, 0.124373, -0.088454, 0.036992, -0.039456, -0.095806, 0.038987, 0.067738, 0.126084, -0.006689, -0.228752, -0.150349, -0.235648, 0.233225, -0.359108, 0.029834, -0.10164, 0.038213, 0.013185, -0.105407, 0.058071, -0.010303, -0.041255, -0.298565, 0.192142, -0.046755, 0.298155, 0.001265, 0.489848, -0.065143, 0.103623, -0.017277, 0.115062, -0.105083, -0.23763, -0.10755, 0.006666, -0.014671, -0.09082, -0.188244, 0.058726, -0.029615, 0.105481, -0.070867, 0.116493, 0.026794, 0.19526, 0.023498, -0.040547, 0.218399, -0.007702, 0.058542, -0.020235, -0.120256, 0.027961, 0.033685, -0.374998, -0.003288, 0.172617, -0.181652, 0.119937, -0.191362, -0.067164, 0.094592], [0.070163, -0.124748, 0.122351, 0.033735, -0.100488, -0.151718, 0.040629, -0.019903, 0.025777, 0.168702, -0.156725, -0.074224, 0.044732, 0.092764, -0.128496, 0.045069, 0.138838, 0.035359, -0.113667, 0.021391, -0.15744, 0.005706, 0.01145, -0.024935, 0.053254, -0.046125, 0.182352, 0.158859, 0.009709, 0.12939, -0.21795, -0.000192, -0.034576, 0.029789, 0.020163, 0.133058, -0.053773, 0.063396, 0.123769, -0.00165, -0.02431, 0.051307, -0.064696, 0.012923, -0.108557, 0.137962, 0.042599, 0.032652, 0.077044, -0.036776, -0.029507, -0.051554, -0.061508, -0.052016, 0.163555, 0.007307, -0.319883, 0.093852, -0.023788, 0.039436, -0.005431, -0.17154, -0.055205, -0.029307], [0.001158, -0.080311, 0.038151, 0.029938, 0.090751, 0.057225, -0.200182, -0.041548, -0.157076, -0.032022, -0.062668, 0.122379, 0.022805, -0.003606, -0.097762, -0.089664, -0.01268, -0.140571, 0.005672, -0.049836, -0.035273, -0.167595, -0.307578, 0.016354, -0.08102, -0.098135, 0.131471, 0.006643, 0.087444, 0.04076, -0.047393, -0.07217, 0.161079, -0.122319, 0.033925, -0.160381, -0.004173, -0.025949, 0.246186, -0.068036, -0.055648, 0.124279, -0.021157, -0.020352, 0.035254, 0.211271, -0.058678, -0.086803, 0.04036, -0.11514, 0.022347, 0.00226, 0.044721, -0.184112, -0.005353, -0.331223, 0.111564, -0.137565, 0.081543, 0.040543, 0.03024, 0.036935, -0.086148, -0.02665], [0.002072, 0.144648, 0.069264, -0.047729, 0.250022, -0.080536, -0.005102, 0.212661, 0.117297, 0.16421, 0.116018, 0.171718, 0.114398, 0.020677, 0.02384, -0.095289, 0.11041, 0.089539, -0.135305, -0.033898, 0.082521, -0.129984, 0.178296, 0.183686, -0.123299, -0.005941, -0.303568, 0.067948, 0.074554, 0.035564, -0.037599, 0.146732, 0.251187, 0.229137, 0.112637, 0.069957, 0.122254, -0.002646, -0.165952, 0.084834, -0.184278, 0.034395, -0.001073, 0.068931, -0.011158, -0.025439, 0.006938, 0.032567, 0.109467, -0.015946, -0.150343, -0.174068, -0.117696, 0.153067, 0.029904, -0.15853, -0.028236, 0.020011, 0.148314, 0.133132, 0.028742, 0.202187, 0.096474, 0.057089], [0.056736, 0.060098, -0.082509, -0.129212, -0.093149, -0.147509, -0.143478, -0.061822, -0.07985, 0.074485, -0.089593, -0.070843, 0.03331, 0.053413, -0.044069, 0.007847, -0.135581, 0.041342, -0.123345, 0.12567, -0.082484, -0.221762, 0.089057, -0.166148, 0.037573, -0.262569, 0.062267, -0.006573, -0.029273, -0.003834, -0.137495, -0.038879, -0.149911, -0.223845, -0.178787, 0.035195, -0.027614, -0.115613, -0.114821, 0.018609, 0.025752, -0.110912, -0.076287, -0.046373, -0.203747, 0.001648, 0.056049, -0.092675, -0.077211, 0.007321, 0.065567, -0.108931, -0.021083, -0.178101, 0.012549, -0.106666, 0.038743, -0.104498, -0.081695, -0.005386, -0.146917, -0.113959, -0.040073, -0.071956], [-0.051771, -0.135825, 0.131401, 0.095343, 0.16358, 0.269363, -0.034534, 0.094834, -0.070445, -0.007326, -0.026035, -0.141169, 0.105654, -0.083849, 0.076426, 0.089449, 0.107309, 0.105372, -0.024007, -0.045711, 0.070482, -0.205057, 0.190417, 0.076862, -0.247947, -0.004741, -0.172457, 0.186524, 0.107531, 0.043095, -0.190036, -0.033888, -0.000936, -0.105665, 0.018205, 0.085593, -0.053717, 0.281639, 0.079333, 0.088274, 0.180419, 0.073291, 0.059344, -0.107267, 0.124678, -0.235979, 0.036922, 0.013758, -0.21287, 0.022314, 0.117405, 0.170971, -0.106612, 0.288206, 0.03256, 0.046174, -0.248703, -0.055541, -0.079359, 0.00085, 0.04827, -0.092715, 0.048936, -0.1024], [0.095291, -0.090756, 0.037238, -0.052057, -0.061863, -0.067263, -0.203068, -0.000535, -0.057172, 0.138282, 0.084135, 0.137477, 0.093602, 0.002611, 0.01836, 0.035365, 0.018727, -0.136238, -0.010508, -0.036597, 0.188345, -0.094727, 0.015847, -0.045537, -0.092327, 0.004869, -0.106738, -0.02503, 0.017642, -0.154811, -0.457326, -0.250119, 0.120767, 0.128776, 0.074346, -0.070515, -0.073254, -0.067445, 0.025095, -0.139614, -0.140601, -0.075667, 0.104733, -0.246827, -0.090802, -0.007213, -0.136923, 0.081523, 0.172132, -0.130606, 0.061832, -0.186007, -0.222369, 0.056088, 0.123923, -0.126928, -0.184266, 0.119941, -0.064485, 0.121308, -0.220181, -0.064317, 0.024434, -0.195173], [0.103225, -0.09062, 0.141471, -0.084305, -0.1764, -0.129559, -0.216184, 0.115225, 0.07841, 0.070382, -0.050011, -0.098023, -0.051265, -0.058132, -0.103881, -0.059378, -0.014751, -0.271873, 0.120851, 0.0499, 0.170454, -0.079983, -0.031998, 0.003248, 0.138197, 0.064753, 0.100084, 0.028273, -0.042328, 0.063612, -0.066611, 0.109929, 0.106634, 0.048163, -0.050645, -0.101397, -0.034135, -0.214494, 0.047126, 0.034263, 0.043771, 0.061054, -0.160412, 0.161135, 0.084372, 0.177614, -0.005405, -0.109619, 0.054536, -0.153538, -0.150662, -0.065277, 0.032736, -0.01394, 0.113194, -0.151792, 0.167162, 0.030551, -0.052511, 0.134043, -0.121393, 0.113832, -0.151969, -0.08156], [0.124078, 0.077154, 0.015207, 0.027058, 0.036503, 0.021019, 0.211297, 0.025482, 0.118316, -0.042399, 0.042509, 0.20029, -0.040295, 0.132098, 0.025346, 0.11204, 0.14436, 0.135449, 0.041402, -0.208843, -0.093828, -0.100652, 0.116688, -0.031925, -0.259205, 0.006289, -0.307859, -0.046136, 0.096735, -0.024558, -0.031251, -0.097208, 0.10602, 0.058037, 0.162152, 0.059142, -0.063275, 0.082288, 0.032896, 0.154106, -0.122016, -0.095285, -0.045967, -0.09729, 0.043394, -0.064353, 0.005733, 0.13965, -0.118194, 0.037479, 0.120979, 0.021316, -0.189683, 0.179322, -0.073412, -0.10984, -0.24881, 0.043, -0.017284, -0.067823, -0.010517, 0.071841, 0.085553, 0.172662], [0.107868, 0.027724, 0.115278, 0.185881, 0.275188, 0.41304, -0.101084, 0.006574, -0.098524, 0.3104, -0.070886, 0.253574, 0.114304, 0.247856, 0.03811, 0.204971, 0.253921, -0.024614, -0.120489, -0.075259, 0.149243, 0.097441, 0.099092, 0.220171, -0.053122, -0.001216, -0.318421, 0.220905, 0.15772, 0.088334, 0.053985, 0.120581, 0.120551, 0.134923, 0.241436, 0.058574, 0.320432, 0.071042, -0.092086, 0.180049, 0.001191, -0.002109, -0.02283, 0.101976, -0.000609, 0.15617, 0.138486, -0.061831, 0.143646, -0.049889, -0.120292, 0.040091, -0.070523, 0.335672, 0.116572, -0.039514, -0.161441, 0.112928, 0.008156, 0.019373, 0.143977, 0.043212, -0.031908, 0.171716], [0.34887, 0.054563, -0.054425, 0.064224, 0.109194, 0.002438, 0.169667, 0.157193, 0.199455, -0.076985, -0.037782, 0.123393, 0.080649, 0.042554, 0.156341, -0.076115, -0.022365, 0.127094, 0.01986, -0.125001, 0.003354, 0.028708, 0.030223, -0.187306, -0.230394, -0.14059, -0.27692, -0.234619, -0.027789, 0.094701, -0.051147, 0.206302, -0.002816, -0.218823, -0.174393, 0.05163, 0.081616, -0.178276, 0.046619, 0.016371, 0.096835, 0.288335, 0.057744, 0.023528, 0.161019, -0.146123, -0.065223, 0.329857, -0.090555, 0.054619, 0.204386, 0.181513, -0.075088, -0.017039, -0.1559, 0.182727, -0.290105, -0.033141, -0.057972, 0.105198, 0.270028, -0.141209, 0.173978, 0.358431], [0.013365, 0.146381, 0.082771, 0.06572, 0.049546, 0.135885, 0.040238, 0.214626, -0.011823, 0.037177, -0.009303, 0.271012, 0.01981, 0.216485, 0.093664, 0.146084, 0.18569, 0.195276, -0.013023, 0.049314, -0.004486, -0.001116, 0.178291, -0.040119, -0.002732, 0.044632, -0.255999, 0.262081, 0.223843, 0.286919, 0.151424, 0.144189, 0.081181, -0.064183, 0.029364, 0.072091, -0.04738, 0.244083, -0.218902, 0.222585, 0.056346, 0.02411, -0.007022, 0.065498, 0.064979, 0.035634, -0.025023, 0.03006, 0.116568, 0.395419, -0.018217, -0.001868, -0.006825, 0.398084, -0.036969, -0.032658, 0.026956, 0.033022, 0.057987, 0.151309, 0.093313, 0.097363, -0.001307, 0.121325], [0.177878, 0.232604, 0.010258, 0.126426, -0.00164, 0.088769, 0.352327, 0.026835, 0.312916, -0.097223, 0.120474, 0.055192, 0.035526, 0.020947, 0.054575, -0.032888, -0.065255, 0.201241, 0.12223, 0.111392, -0.190074, -0.030623, -0.076848, -0.08704, -0.218271, 0.036979, -0.111971, -0.241272, -0.091287, 0.129236, 0.154976, 0.228067, -0.139052, 0.045791, -0.100107, -0.000913, -0.038957, 0.230285, 0.044569, 0.100061, 0.01602, 0.280259, -0.125553, 0.236984, 0.249645, -0.192615, 0.068902, 0.124455, -0.134054, 0.225543, 0.015723, 0.005935, 0.109307, -0.003016, -0.189959, -0.097554, -0.059171, 0.015637, 0.171323, -0.025174, 0.15805, -0.248194, 0.085332, 0.242843], [0.060661, 0.119979, 0.04455, -0.22582, -0.259805, -0.113782, 0.136873, 0.02858, 0.080059, -0.284251, -0.085379, -0.044104, -0.149213, 0.134926, -0.043762, -0.151299, -0.09318, -0.028878, 0.23198, -0.144074, -0.070216, -0.045333, 0.044443, -0.08107, -0.097818, -0.262374, -0.152469, -0.204208, 0.2174, 0.077392, 0.125568, -0.043365, -0.200854, -0.266103, -0.157456, -0.093879, 0.024133, 0.112189, 0.065609, 0.006343, -0.223871, 0.007956, -0.210817, 0.017023, 0.187169, -0.244267, 0.133613, -0.033462, -0.160085, 0.171778, 0.131321, -0.304299, -0.026992, -0.222642, -0.068529, -0.081019, -0.206058, 0.059556, 0.029517, -0.020578, -0.111706, -0.087746, -0.09097, 0.154332], [-0.150171, -0.205687, 0.038397, 0.055374, -0.12682, -0.049858, -0.086996, -0.070993, -0.071149, -0.160299, 0.110056, -0.185036, 0.055184, -0.179546, -0.149865, -0.140572, -0.212699, 0.037623, -0.16118, 0.004871, 0.075068, 0.149439, 0.012808, -0.099673, 0.142122, -0.037972, 0.192594, 0.112987, -0.074741, -0.100848, 0.063153, -0.074032, 0.15399, 0.208233, -0.069108, -0.004423, -0.041556, 0.033331, -0.002842, 0.013052, -0.027638, -0.122314, -0.011689, -0.106433, -0.16846, 0.114245, -0.14986, -0.113349, -0.047117, -0.265075, 0.025424, 0.075504, -0.011877, -0.101375, -0.067396, -0.114049, 0.18642, -0.106543, -0.119523, -0.144406, -0.129202, -0.096601, 0.092874, -0.136031], [-0.161308, -0.091502, -0.010758, -0.068302, 0.066393, 0.101794, 0.037193, 0.100813, 0.000138, 0.010007, 0.196706, -0.059342, -0.03338, -0.023487, 0.127295, -0.030697, -0.068214, 0.099551, -0.175838, -0.063868, -0.187484, -0.100183, 0.124107, 0.108376, -0.070259, -0.029389, -0.010347, 0.082945, -0.098894, -0.234832, 0.023085, -0.014186, 0.026035, 0.019469, 0.070212, -0.067719, -0.215618, 0.240504, -0.273894, 0.030845, 0.008632, -0.248764, 0.140961, -0.101725, -0.13679, 0.015443, -0.073287, -0.046403, -0.061299, -0.103896, -0.004717, 0.008602, -0.148895, -0.167047, 0.01127, 0.094938, -0.094294, -0.028096, -0.094786, -0.062372, 0.079977, -0.079123, -0.048439, 0.039817], [-0.109905, -0.066407, -0.09326, 0.137121, -0.092583, -0.006824, -0.073312, -0.144845, -0.007826, -0.040058, 0.018198, -0.229079, -0.093647, -0.206359, -0.22946, -0.034514, -0.100143, -0.14936, -0.120739, -0.051463, -0.094588, 0.14875, -0.094816, -0.066688, 0.076353, -0.032523, 0.171467, -0.149695, -0.017599, 0.181587, 0.040219, -0.168875, -0.201483, -0.081263, -0.185232, -0.142471, -0.168585, 0.017572, 0.030649, 0.055945, 0.191907, 0.034003, 0.097424, 0.153954, 0.022127, 0.00532, -0.096945, 0.08115, -0.039835, -0.140431, 0.058725, 0.137341, 0.156161, -0.24566, -0.108774, 0.150162, 0.050472, -0.198156, -0.012264, -0.13072, 0.063434, 0.005283, 0.070907, -0.209196], [0.030491, 0.234298, 0.117069, -0.179304, 0.274436, -0.017477, 0.066085, 0.010465, 0.137391, 0.105073, -0.161868, -0.029783, -0.132393, 0.160754, 0.002181, 0.012872, 0.220312, 0.082715, 0.210633, 0.009379, -0.290041, 0.066703, -0.139807, -0.028269, -0.197545, -0.065448, -0.349032, 0.174351, 0.243899, 0.201031, 0.222224, 0.204335, -0.059424, -0.102053, 0.060628, 0.0111, 0.055765, -0.084319, -0.157325, -0.106475, 0.035025, -0.023869, -0.168884, 0.237607, 0.12148, 0.284847, 0.04087, -0.107117, 0.218471, 0.287802, 0.078813, -0.088249, 0.193154, 0.09833, 0.042452, -0.108779, 0.072222, 0.143045, 0.219339, -0.068052, -0.011485, 0.111743, -0.132499, 0.263497], [0.037796, 0.049441, -0.012469, 0.2276, 0.227522, 0.095565, -0.008282, 0.063833, -0.117582, -0.004457, 0.092748, 0.026823, 0.103582, -0.15054, 0.027585, 0.025915, 0.039082, 0.061336, -0.001061, 0.10326, 0.091998, 0.222639, 0.096516, 0.053537, 0.24945, 0.114553, 0.203716, 0.025603, 0.001903, 0.030288, 0.134362, -0.067823, 0.168069, 0.081126, 0.025699, 0.031732, 0.136966, -0.042358, 0.01759, 0.101023, 0.185656, -0.016577, 0.083996, -0.102896, 0.069371, 0.015886, -0.152737, 0.018251, 0.101039, -0.060667, -0.023375, 0.296701, -0.118297, 0.034062, -0.016728, 0.056252, -0.057595, 0.020146, -0.086627, 0.081776, 0.026611, -0.080806, 0.186121, -0.09588]], [0.10566, -0.113436, -0.004177, -0.169469, -0.152902, -0.190898, 0.063335, -0.038427, -0.101517, 0.082627, 0.067953, 0.162773, -0.116733, 0.039714, 0.114237, -0.068118, 0.025674, -0.081546, -0.003358, -0.13589, -0.036508, -0.275319, 0.039891, -0.065735, -0.187729, -0.134084, 0.015868, -0.107975, 0.054543, -0.073663, -0.228668, 0.046182, -0.009613, -0.10649, 0.144747, -0.100478, 0.051653, 0.067268, -0.114204, -0.120202, -0.055689, -0.034354, 0.072837, -0.010866, -0.002004, 0.024322, -0.001464, -0.161468, -0.064673, -0.065579, 0.068181, -0.279884, -0.1652, -0.153273, -0.032598, 0.066844, -0.1534, 0.019416, -0.032226, 0.109579, -0.190606, 0.021057, 0.020332, -0.12226]),
    ([[0.078833, -0.040982, 0.017853, 0.070114, -0.004755, -0.153168, 0.037271, -0.064203, -0.039378, 0.033313, -0.070329, -0.030266, -0.010171, -0.008151, 0.114023, -0.038484, 0.018034, -0.060773, 0.138622, 0.105418, 0.016173, -0.115474, 0.043349, 0.078715, 0.046621, 0.088531, 0.067231, -0.022756, 0.060666, -0.1387, -0.074481, 0.085931], [0.010393, 0.103477, 0.019067, 0.013835, -0.061946, 0.056057, 0.01419, 0.158268, -0.06101, 0.107104, 0.024254, 0.004529, 0.019572, -0.084819, -0.004378, 0.12763, 0.076314, -0.158425, 0.105408, 0.09473, -0.173621, 0.128998, -0.099535, 0.024142, 0.033982, -0.000125, 0.141874, -0.002842, -0.024154, -0.038528, -0.113534, -0.08141], [0.07367, -0.064629, 0.106712, -0.011517, -0.123961, -0.00282, 0.053922, 0.09627, 0.052062, 0.032008, 0.055225, 0.038833, -0.03295, 0.002946, 0.04985, -0.024646, 0.099266, 0.059451, 0.127117, -0.036707, -0.100245, 0.081403, 0.092582, 0.126251, -0.077953, 0.016404, 0.008127, -0.029113, 0.031437, 0.088974, 0.110011, -0.004164], [-0.000886, 0.146814, 0.146976, 0.055981, 0.015115, 0.12122, -0.145337, 0.08738, -0.218381, 0.12778, 0.027558, 0.003991, 0.018126, -0.009499, 0.049572, 0.101461, -0.194154, 0.095744, 0.040415, -0.033823, 0.008202, 0.062128, -0.017105, -5.6e-05, -0.103565, -0.002311, 0.085662, -0.042267, -0.093773, -0.009213, -0.024711, 0.086019], [0.016685, 0.169301, -0.104782, 0.043086, -0.202031, 0.118676, 0.158634, -0.174917, 0.162463, -0.150953, 0.186469, 0.088495, -0.001638, -0.045508, -0.107747, -0.041546, 0.0283, 0.080194, -0.039494, 0.126032, -0.101799, -0.122275, 0.139231, -0.137979, 0.061262, -0.09809, -0.206001, 0.003348, 0.157185, 0.120569, 0.183427, 0.023649], [-0.015761, 0.140329, -0.116103, 0.007348, -0.105343, 0.034345, 0.187863, -0.020456, 0.034647, -0.001842, 0.163955, 0.041975, 0.116797, -0.113328, 0.057167, -0.059444, 0.150523, 0.06033, -0.061291, 0.041371, -0.101138, 0.10801, 0.067387, 0.278073, 0.226441, 0.136889, 0.060266, 0.080781, -0.013134, 0.237658, 0.1616, -0.073987], [0.073225, -0.076476, 0.053314, 0.07996, 0.037277, 0.038337, 0.04528, 0.08414, -0.112167, -0.042431, -0.168015, -0.100356, -0.004201, 0.020982, 0.01765, 0.084561, 0.064006, -0.116318, 0.01728, -0.148835, 0.014043, -0.046917, -0.067017, 0.133291, -0.17671, 0.106469, 0.032609, -0.128842, 0.030607, -0.035503, -0.100546, 0.092797], [0.04701, 0.104665, 0.049118, 0.114369, -0.011665, -0.002498, 0.151139, 0.116783, 0.11202, 0.11118, 0.087637, 0.079309, 0.093412, -0.030257, -0.019756, 0.06869, 0.086306, 0.027834, 0.157486, 0.094942, -0.084595, 0.064359, 0.087514, 0.260872, 0.195582, 0.208639, 0.12536, -0.003939, 0.092425, 0.121827, 0.106969, -0.130344], [-0.006989, 0.004392, 0.048565, 0.10522, 0.027344, -0.01071, 0.01749, -0.022223, -0.060817, 0.120507, -0.047659, -0.045035, 0.025682, -0.062653, 0.076969, 0.017172, 0.071484, 0.048153, 0.030565, 0.003332, -0.155631, 0.03004, -0.005416, 0.088267, -0.122992, 0.098708, 0.146514, -0.002111, -0.082892, -0.099884, 0.042448, -0.01422], [0.029272, -0.004336, -0.031954, -0.005779, -0.090414, 0.14887, 0.064564, 0.049983, 0.101909, -0.008414, 0.085901, 0.11903, -0.022388, 0.041936, 0.009325, 0.082031, 0.08483, 0.149546, 0.092054, 0.052123, 0.079248, -0.056221, 0.10958, -0.153811, 0.04174, -0.074404, -0.057586, -0.059569, 0.052784, 0.061669, -0.01365, -0.010007], [-0.039496, 0.13643, 0.111085, -0.044111, 0.045798, -0.190747, 0.008289, -0.087096, 0.140128, -0.051165, 0.003715, 0.089182, -0.129401, -0.07535, -0.051958, -0.18723, 0.088108, 0.10911, -0.054143, 0.097852, 0.003194, -0.118016, -0.040344, -0.014836, 0.075099, -0.064699, -0.071711, -0.033997, 0.095909, -0.048873, -0.039452, 0.053897], [-0.151364, -0.058929, 0.008522, -0.028966, -0.084105, 0.042536, -0.003815, 0.021326, 0.105241, -0.185194, 0.079498, 0.090937, 0.036388, 0.022647, -0.008417, -0.13079, 0.033477, -0.011535, -0.064208, -0.001783, -0.082139, -0.073094, -0.024414, -0.206117, -0.013184, 0.024958, -0.077617, -0.030088, 0.052687, 0.01497, 0.108618, -0.082628], [0.046224, 0.13107, 0.160354, -0.096572, 0.049325, 0.02417, 0.032486, -0.073972, 0.129276, 0.03469, 0.013725, 0.048718, 0.024746, 0.052092, 0.013477, -0.161418, 0.12507, -0.045436, -0.09678, -0.007149, -0.096235, -0.116893, -0.020551, -0.016537, 0.103037, 0.012284, -0.003577, 0.023359, 0.110565, 0.107766, -0.01495, 0.046246], [0.049284, 0.053475, -0.23087, 0.006816, -0.004405, -0.053594, -0.214002, 0.116762, -0.102978, -0.005882, 0.05359, 0.026024, 0.091326, -0.125455, -0.040807, -0.030297, -0.149351, 0.019833, 0.123395, -0.102069, -0.034834, -0.026334, -0.053144, 0.050065, -0.125646, -0.028482, 0.111287, -0.070715, 0.071704, -0.224763, 0.093518, -0.138869], [-0.112854, 0.09976, 0.132602, -0.079368, -0.036536, 0.109, 0.104006, -0.059703, 0.137614, -0.171997, 0.062635, 0.080685, 0.049487, 0.070781, 0.010522, -0.173199, 0.024442, -0.073637, -0.116743, -0.007583, -0.1115, -0.001702, 0.049448, -0.324478, 0.027958, -0.163103, -0.138498, -0.014594, 0.126682, 0.085424, -0.033737, 0.042484], [0.095146, 0.093328, 0.014188, 0.023533, 0.055629, -0.076171, 0.0355, 0.113289, 0.112993, 0.075275, 0.139134, 0.001565, 0.055083, 0.117055, 0.040276, 0.008724, -0.011961, 0.064993, -0.021978, 0.022323, -0.086749, -0.019389, 0.140304, 0.187385, 0.063789, 0.097707, 0.097212, -0.096082, 0.163101, 0.114912, 0.0394, -0.134753], [-0.012255, 0.006537, -0.142637, 0.071412, -0.132135, 0.042276, 0.067743, -0.096646, 0.097003, -0.000586, 0.068137, 0.078982, 0.039025, -0.002551, -0.047806, 0.042406, 0.124468, -0.046065, -0.079807, -0.052964, -0.034055, 0.039324, -0.00615, -0.049761, -0.025336, -0.052393, 0.054225, -0.014855, 0.138566, 0.128267, 0.058207, 0.004936], [0.071427, -0.012224, 0.173914, -0.038709, -0.061948, -0.123933, 0.145322, 0.190153, -0.187941, 0.023932, -0.104908, -0.019987, 0.046084, 0.186222, 0.081164, -0.021614, 0.047483, -0.141711, 0.126562, -0.176515, -0.068525, 0.178751, -0.098405, 0.136502, -0.167697, -0.032642, 0.018709, 0.08063, 0.012857, 0.02019, 0.010384, 0.005538], [-0.125074, -0.133142, -0.014553, -0.017551, -0.150674, -0.108583, 0.005689, 0.043825, -0.024476, 0.008905, 0.013818, -0.074282, 0.135619, -0.100337, 0.091338, 0.148128, 0.029305, -0.013449, 0.090572, 0.01859, 0.02148, 0.099929, 0.089648, -0.028987, -0.115385, -0.001246, 0.104017, 0.14733, -0.016235, -0.089169, -0.105889, -0.080427], [0.076806, -0.011349, 0.102376, 0.119973, 0.081237, 0.148906, 0.054484, -0.057977, -0.0909, 0.000728, 0.089703, -0.010426, 0.113732, -0.024648, 0.095507, 0.038451, 0.001868, 0.085399, 0.051221, 0.04765, 0.016934, 0.05951, -0.045141, 0.089369, 0.140943, -0.024526, 0.12375, -0.083096, -0.148987, 0.056174, -0.053207, 0.162082], [-0.124423, 0.044067, -0.229918, -0.158193, -0.008708, 0.153067, 0.022919, -0.080618, 0.076312, -0.098906, 0.099513, 0.108058, 0.084979, -0.194692, -0.090957, -0.076063, -0.026188, 0.182849, -0.107493, 0.006375, 0.108864, -0.149824, 0.144348, -0.105761, 0.124272, -0.054783, -0.038986, -0.048142, 0.041094, 0.149177, 0.077648, -0.080107], [0.054248, -0.114033, 0.093823, 0.1655, -0.029362, 0.083921, 0.024096, 0.187206, -0.148937, 0.165853, -0.164484, -0.087006, 0.104497, -0.012079, 0.08531, 0.121574, -0.023628, 0.002502, 0.032836, -0.054266, 0.057054, 0.089526, 0.013506, 0.198657, -0.080631, 0.064807, 0.002751, 0.184411, -0.034598, 0.000428, -0.114292, -0.049268], [-0.204487, 0.036505, -0.061288, -0.121529, -0.022515, 0.014886, 0.09653, -0.054561, -0.036205, -0.000357, 0.070233, -0.038513, -0.143041, 0.001132, -0.096224, 0.061981, 0.054473, -0.107352, -0.148295, 0.075529, 0.126873, -0.137779, 0.078509, -0.147165, 0.029167, -0.076397, -0.05932, -0.160073, 0.105304, -0.026673, 0.02211, -0.060966], [-0.086825, 0.105527, 0.08705, 0.060778, -0.024966, 0.178841, 0.017159, 0.04586, 0.116783, -0.068483, 0.045197, 0.00296, -0.049825, 0.087986, 0.017772, -0.090689, 0.092027, 0.024769, 0.001112, 0.032522, 0.029319, -0.023636, 0.061526, -0.155356, -0.045503, -0.169236, -0.255434, 0.117571, 0.056319, 0.011771, -0.003926, -0.042317], [-0.012953, 0.099141, 0.032709, 0.020772, 0.041938, 0.028962, -0.027582, -0.18786, -0.090204, -0.125497, -0.137355, 0.003133, -0.044663, 0.036973, -0.127178, -0.095678, 0.038744, 0.089389, -0.062927, -0.033183, 0.067427, -0.222717, 0.070753, -0.158577, -0.234485, -0.137021, -0.0314, 0.114771, 0.031293, -0.053094, 0.073393, 0.122459], [-0.099531, -0.017294, 0.0882, -0.107513, -0.008859, -0.010809, 0.128532, -0.172687, -0.020387, 0.032895, -0.027962, 0.10012, 0.017527, -0.002036, -0.093827, -0.097552, 0.114411, 0.142692, -0.126912, 0.111641, 0.094307, -0.069118, -0.001892, -0.265884, 0.081414, -0.057372, -0.113506, 0.080699, 0.125233, 0.113725, 0.13603, 0.043329], [-0.08293, 0.109228, -0.066763, -0.170126, 0.092293, -0.042831, -0.049869, -0.096581, -0.082924, -0.188946, -0.017966, 0.077786, -0.070802, -0.074931, -0.051159, -0.267548, 0.078097, 0.015975, -0.030191, -0.068981, 0.175878, -0.209565, 0.035336, -0.442835, 0.089938, -0.385965, 0.013624, -0.194479, 0.116336, 0.012414, 0.09122, 0.081393], [0.02457, 0.064644, -0.23484, 0.009825, 0.030161, 0.105316, -0.00342, -0.006622, 0.086323, -0.018748, 0.043972, 0.066436, -0.084313, 0.039899, -0.076568, 0.124845, 0.0418, -0.010136, 0.001465, 0.124767, -0.021584, 0.023865, 0.109324, 0.048266, 0.082689, 0.221728, 0.017833, 0.012895, 0.066677, 0.133413, -0.016183, -0.028334], [-0.06919, 0.021008, -0.069373, -0.038044, 0.118447, -0.118898, -0.218479, 0.100898, -0.056942, 0.074684, 0.060438, 0.052052, -0.004509, -0.02165, -0.042779, -0.050311, -0.172806, 0.051227, 0.052287, 0.068735, 0.03276, -0.029004, -0.077255, 0.005895, -0.234601, 0.102578, -0.030194, 0.018851, -0.011774, -0.328147, -0.077981, -0.09299], [0.228901, 0.025236, 0.01523, 0.115839, 0.110775, 0.14552, 0.073466, 0.174481, -0.010315, 0.210517, 0.036661, 0.011449, -0.099773, -0.005555, 0.143215, 0.067497, 0.068973, 0.102075, 0.05822, 0.089662, -0.027752, 0.021989, 0.0156, -0.092766, -0.035664, 0.118475, 0.066308, -0.070105, -0.051781, -0.004949, -0.040552, 0.119425], [0.115051, -0.121275, 0.188571, 0.213137, 0.080783, -0.193084, 0.044479, 0.039256, -0.124206, 0.17578, -0.193555, -0.05452, 0.093697, -0.132147, 0.127399, 0.012165, -0.00362, -0.043893, 0.010931, 0.055232, -0.142339, 0.111467, -0.071596, 0.20761, -0.022024, 0.16996, 0.013858, 0.208984, 0.016123, -0.142155, -0.060752, -0.052689], [0.038315, -0.074081, -0.000751, -0.027424, 0.061281, 0.059516, 0.044443, -0.036995, -0.020109, 0.039752, -0.05732, -0.056654, 0.094959, -0.152182, 0.110798, 0.104187, 0.014241, -0.108166, 0.002912, -0.024014, -0.108449, -0.035318, -0.039969, 0.000233, -0.112796, 0.00732, 0.115266, -0.079862, -0.033223, -0.017359, -0.013351, -0.095016], [-0.122808, 0.050025, -0.274388, -0.08646, 0.030245, 0.038245, -0.076009, -0.221752, 0.003839, -0.05917, 0.024213, 0.056378, 0.000301, -0.132264, 0.001484, -0.057871, -0.080188, -0.048526, -0.012494, -0.115844, -0.088093, -0.148668, -0.050864, -0.161629, -0.013465, -0.087737, -0.050462, -0.008078, -0.06093, -0.047016, 0.044049, -0.203036], [-0.018679, 0.133077, -0.209261, -0.018872, -0.153023, -0.039502, -0.038053, 0.034032, 0.167988, -0.127243, 0.081926, 0.08881, 0.009544, -0.044466, -0.001762, -0.083782, 0.041617, 0.085357, -0.074018, -0.064304, 0.053974, 0.121699, -0.066783, 0.096796, 0.008118, 0.12847, 0.050664, -0.214055, 0.107807, 0.065405, 0.096683, -0.075887], [-0.238244, -0.028622, -0.062691, -0.079506, -0.023379, -0.01022, 0.076339, -0.040222, 0.102326, -0.14437, 0.137191, 0.130325, -0.030529, 0.015283, -0.144265, -0.206029, -0.044211, 0.123692, -0.049731, -0.047104, -0.05673, -0.027441, 0.039713, -0.06875, -0.069384, -0.157361, -0.076716, -0.080292, 0.145012, 0.060226, 0.103023, -0.094348], [-0.024203, 0.102626, -0.124202, -0.05139, -0.161641, -0.007005, 0.005359, 0.006216, 0.050534, 0.087731, 0.075309, -0.000788, -0.013448, 0.029812, -0.078354, -0.017592, -0.029658, -0.01551, -0.042765, -0.035638, -0.009295, -0.025244, 0.107911, 0.15779, -0.009073, 0.005768, 0.077439, 0.174712, -0.005918, 0.121714, 0.074199, -0.050925], [-0.082985, 0.095277, -0.011016, 0.118222, -0.004499, 0.158787, 0.041877, -0.040778, 0.071294, -0.012686, 0.059708, 0.035826, 0.051295, -0.049966, 0.058564, 0.042422, -0.052934, 0.068666, 0.050142, -0.071645, -0.133857, -0.063126, 0.024173, 0.094919, 0.02598, 0.105874, 0.060813, 0.075556, 0.06934, 0.106748, 0.072854, 0.118052], [0.042554, 0.083492, -0.212128, -0.13236, -0.26769, -0.039709, -0.002205, 0.128501, -0.027741, -0.114472, 0.128431, -0.051164, 0.083837, 0.067112, -0.079119, 0.105281, 0.06938, 0.042891, -0.011032, 0.094034, -0.065208, 0.021129, 0.016952, -0.080953, 0.229645, -0.014688, 0.077823, 0.040758, 0.113364, 0.137162, -0.000167, 0.02459], [0.04317, -0.012307, 0.11994, 0.157128, -0.042807, -0.067643, -0.023281, 0.117267, 0.01956, 0.123215, -0.082852, 0.12276, -0.034815, 0.070484, 0.196439, 0.037056, 0.031443, -0.003091, 0.113224, 0.050791, 0.026201, -0.021765, 0.054653, 0.052093, -0.360162, 0.146574, 0.012962, -0.018959, -0.060549, -0.114268, 0.045721, -0.056666], [-0.085214, 0.092338, 0.065493, -0.004982, 0.045691, 0.132686, 0.104135, -0.087827, 0.077451, -0.053757, 0.028488, 0.024337, 0.071715, 0.045755, 0.007647, -0.045357, 0.045337, 0.053829, 0.055056, -0.01327, 0.001384, 0.030265, -0.024912, 0.115715, -0.013034, -0.067747, 0.066879, -0.040508, 0.007016, 0.144067, -0.013621, 0.065233], [0.217324, 0.047959, -0.012656, 0.088005, -0.278504, -0.07647, 0.082967, 0.034604, -0.017168, 0.127695, 0.007343, 0.068745, -0.017066, -0.008124, 0.062561, -0.05071, -0.042127, 0.049654, -0.054694, 0.047732, 0.069746, -0.034557, 0.102672, -0.084243, 0.188066, -0.109109, 0.039529, 0.05996, 0.070004, 0.062315, -0.031233, 0.133369], [0.066891, -0.131684, 0.056949, 0.090506, -0.042112, -0.059731, 0.014365, 0.120632, 0.139353, -0.034826, -0.037009, -0.094571, -0.065006, -0.100284, 0.153715, 0.011916, 0.12977, -0.021426, 0.071691, 0.01543, -0.059112, 0.033342, -0.018976, 0.057242, 0.120437, -0.009452, -0.015186, -0.054923, 0.091388, 0.098082, -0.015109, 0.033263], [-0.051922, -0.101712, -0.046143, -0.094275, 0.09544, -0.162592, -0.058609, 0.054051, -0.112583, 0.026115, -0.062521, -0.005825, 0.062614, -0.120274, 0.057871, 0.024467, 0.050232, -0.113848, -0.063343, -0.094969, 0.236206, -0.08922, -0.042819, 0.019421, -0.022669, 0.094565, -0.117964, -0.093742, -0.07059, -0.011438, -0.067537, -0.00702], [0.258776, -0.060885, 0.057874, -0.014649, -0.093003, 0.114242, -0.048097, 0.136012, -0.0632, 0.13552, 0.087363, 0.101389, -0.051457, 0.019178, 0.093355, 0.003711, -0.014611, 0.097556, 0.099362, 0.085605, 0.026275, -0.030439, 0.088602, 0.227786, 0.094312, 0.007929, 0.112804, -0.000206, -0.022198, 0.053719, 0.097297, 0.062475], [-0.016701, 0.007955, -0.018235, 0.071417, -0.238338, -0.13382, 0.081356, 0.10802, 0.023561, 0.091649, -0.028119, -0.051359, 0.0662, -0.004676, 0.160294, 0.092194, 0.014709, 0.003573, 0.163242, 0.059276, -0.012844, 0.03139, 0.036875, -0.002813, 0.161674, 0.051654, 0.153986, 0.002444, 0.068965, -0.036027, 0.089101, -0.049647], [-0.196486, -0.003609, -0.031776, -0.016505, 0.082863, 0.092039, -0.109399, -0.154321, 0.125976, -0.02313, 0.015896, 0.024242, 0.074421, 0.018065, -0.046998, 0.03266, -0.098158, 0.062237, -0.008338, -0.022816, -0.029086, 0.061289, -0.021971, -0.043784, -0.004108, -0.023165, -0.076078, 0.012931, 0.064134, -0.068184, -0.013669, -0.002686], [0.076553, 0.009687, -0.06566, -0.026775, 0.071161, -0.049499, -0.013038, 0.100052, 0.171368, 0.09523, 0.077776, 0.03279, -0.020845, -0.081873, 0.06804, 0.009589, -0.06625, -0.022179, 0.108964, 0.131691, 0.072572, 0.106886, 0.082252, 0.081025, -0.001855, 0.075021, 0.03872, 0.061386, -0.026675, -0.091805, -0.087311, 0.064982], [0.128658, -0.079236, 0.254864, 0.024533, -0.044636, -0.127413, 0.067125, 0.015173, -0.034649, 0.15094, -0.074014, 0.027681, 0.047544, 0.083975, 0.056608, 0.055636, 0.078768, -0.14674, 0.013002, -0.062929, 0.061229, -0.042232, -0.010477, 0.05735, -0.092122, 0.05667, 0.084184, -0.013014, 0.069667, -0.101511, -0.045719, 0.121206], [0.004974, 0.127789, -0.073606, -0.102398, -0.052356, 0.136326, -0.049789, -0.169332, 0.086385, 0.011761, 0.066518, 0.152721, 0.039026, -0.015422, 0.114514, -0.035527, 0.127489, 0.080786, -0.099083, 0.087917, -0.04382, -0.047061, 0.045318, -0.008252, 0.132153, 0.007588, 0.041058, -0.096407, 0.086656, 0.039778, 0.082484, 0.073416], [0.086348, -0.02449, -0.036781, 0.049302, 0.017301, -0.012841, -0.072193, 0.082877, 0.00133, 0.097204, -0.109267, -0.058951, 0.084418, -0.143627, 0.052777, 0.024485, 0.024406, -0.089928, 0.068834, 0.044001, 0.103683, 0.071795, -0.053098, 0.12216, -0.040579, 0.029748, 0.025451, 0.005096, -0.03027, 0.021988, 0.087637, 0.031142], [-0.044759, -0.06899, -0.017346, -0.056021, 0.033041, 0.04008, -0.082857, -0.06907, -0.194394, 0.121763, -0.145879, -0.051621, 0.071703, -0.028047, -0.02741, 0.00268, -0.014808, -0.188402, -0.061598, -0.268808, -0.103598, 0.000222, -0.174776, -0.041219, -0.382204, 0.076681, 0.063669, 0.075349, 0.042276, -0.115071, 0.109971, -0.009361], [0.018742, 0.20379, 0.149841, 0.028896, -0.195995, 0.035295, 0.13806, 0.021366, 0.188641, 0.097274, 0.12123, 0.134738, -0.16202, 0.107143, 0.00411, -0.021554, 0.176966, 0.040734, 0.01218, 0.101935, -0.261181, -0.029366, 0.119339, -0.190531, 0.24694, -0.15505, -0.144283, -0.052914, 0.185257, 0.137084, 0.141684, 0.114374], [0.111113, 0.03673, 0.081629, 0.130824, -0.163974, -0.107131, 0.010771, -0.007585, 0.10981, 0.105104, 0.022626, 0.001013, -0.04454, 0.068873, 0.074535, 0.103597, 0.068544, -0.040206, 0.095444, 0.021136, 0.056372, 0.129651, -0.035096, 0.150535, 0.083264, -0.072456, 0.033147, 0.161736, -0.056655, 0.058772, 0.072261, 0.051787], [-0.126405, 0.198269, -0.104819, -0.101059, 0.003833, 0.234992, 0.108753, -0.016389, 0.060413, -0.090684, 0.10678, 0.054838, 0.011733, -0.078367, -0.226919, -0.01037, 0.114797, 0.200522, -0.053247, 0.013019, 0.090375, -0.14215, 0.185409, -0.120057, -0.0309, 0.092373, -0.041696, -0.113649, 0.020008, 0.200349, 0.068386, -0.077762], [0.045862, -0.029803, -0.22684, 0.027441, 0.01744, 0.077627, 0.033145, -0.064223, 0.149225, -0.055564, -0.030374, -0.096043, 0.01742, -0.134614, 0.104545, 0.115561, 0.03416, 0.138914, 0.117243, 0.120956, 0.030176, -0.045082, 0.151509, 0.010193, 0.12854, 0.020633, 0.083733, -0.030652, 0.069199, 0.064235, -0.088012, 0.109205], [-0.05143, 0.081006, -0.105876, -0.061273, 0.050709, -0.122703, -0.093186, -0.024442, -0.090504, -0.104214, -0.113268, 0.071995, 0.061878, -0.022161, -0.015174, -0.002372, 0.001989, -0.149101, -0.023968, 0.009548, 0.062806, 0.055372, -0.074024, -0.273456, -0.072876, -0.076227, 0.021911, 0.098839, 0.015468, -0.180466, -0.054288, 0.026474], [-0.132141, -0.034417, 0.254421, 0.178766, 0.206623, -0.092067, -0.036175, 0.008203, 0.003068, -0.106986, -0.059487, -0.156808, 0.149746, -0.089153, -0.211337, -0.092645, -0.193694, -0.121915, 0.038576, -0.247844, 0.031997, 0.114299, -0.309487, -0.280773, -0.091984, -0.337774, -0.173052, 0.159054, -0.038626, -0.148973, -0.13911, -0.096914], [0.012939, 0.001645, -0.111559, 0.079188, 0.036369, 0.089406, -0.066559, 0.017996, 0.09149, 0.135636, 0.054782, 0.118825, 0.101311, -0.075878, -0.042667, 0.049884, -0.132471, 0.090142, 0.109941, -0.033434, 0.056968, -0.066904, 0.115953, 0.057357, -0.257227, 0.102105, 0.133976, -0.05906, -0.091669, 0.056159, 0.049098, 0.062866], [0.146465, 0.037155, 0.024388, 0.012499, 0.025714, 0.012575, -0.121907, 0.102775, 0.08746, 0.014075, -0.145411, -0.090749, 0.068049, -0.068451, 0.025305, 0.076747, -0.081526, 0.057728, 0.093157, -0.008714, -0.100661, 0.115649, -0.080928, 0.0299, 0.053029, 0.099402, -0.002772, 0.053864, -0.103761, 0.034135, -0.030504, -0.004853], [-0.016053, 0.03936, 0.083465, 0.034606, -0.090787, -0.039603, 0.000982, -0.017593, 0.059553, 0.001804, -0.06415, 0.074776, -0.093576, 0.068097, -0.060685, 0.072617, 0.085325, 0.09157, 0.068533, 0.084091, -0.020053, 0.052242, 0.075402, -0.353193, -0.076171, -0.183914, -0.081516, -0.029758, 0.100327, -0.069868, 0.099452, 0.057661], [0.217409, -0.026834, 0.189323, 0.039534, -0.052384, 0.014453, -0.067751, 0.100411, -0.041486, 0.175306, -0.088745, -0.066992, 0.072886, -0.049984, 0.085091, -0.012843, -0.113548, -0.079595, -0.012027, 0.014768, 0.061953, 0.165195, 0.061051, 0.088827, 0.129757, 0.03644, 0.147136, -0.015978, -0.071539, 0.134475, 0.045622, 0.013868], [-0.226024, -0.012769, 0.016313, 0.033199, -0.033747, 0.09655, 0.075453, -0.181435, -0.055325, -0.182012, -0.091205, 0.05851, 0.032377, -0.020078, 0.0217, -0.032143, -0.046807, 0.058123, -0.056986, -0.030606, -0.052742, -0.083291, -0.087353, -0.128518, 0.071491, -0.161589, -0.043148, 0.104377, 0.001939, -0.05283, -0.063194, 0.022956], [0.035933, 0.079955, -0.022716, -0.023462, -0.097404, -0.072882, 0.134135, -0.037821, 0.052964, -0.080666, 0.10302, 0.125498, -0.063893, 0.06603, 0.079605, -0.037989, 0.122586, -0.01398, -0.019784, 0.115223, 0.086629, -0.074611, 0.028036, -0.232022, -0.007278, -0.056717, -0.050287, 0.005491, -0.000792, 0.092972, 0.075449, 0.019286], [-0.000595, 0.064979, 0.014906, -0.043396, -0.066306, 0.002898, -0.133289, 0.030281, -0.107287, 0.115619, 0.023345, 0.039694, 0.035908, -0.068579, 0.02785, 0.073635, 0.002167, -0.126225, 0.059362, -0.171715, -0.076855, 0.07206, -0.291069, 0.12257, -0.322708, -0.067495, 0.05745, -0.170421, 0.033924, -0.255348, -0.04936, -0.096859]], [-0.183798, 0.065417, -0.205262, -0.061331, 0.025441, -0.00522, 0.122065, -0.068948, 0.059594, -0.092559, 0.023118, 0.08185, 0.058377, -0.13741, -0.032998, 0.076581, 0.073816, -0.144855, 0.071409, 0.065215, -0.011521, -0.072615, -0.09616, -0.154034, -0.145951, -0.020826, 0.001375, -0.00182, 0.146555, -0.073962, 0.072951, 0.045898]),
    ([[0.202079], [-0.103392], [0.299111], [0.055285], [-0.170325], [-0.20031], [-0.124349], [0.173811], [-0.130472], [0.165137], [-0.053609], [-0.052102], [0.073349], [0.162504], [0.108457], [0.088133], [-0.055653], [-0.07911], [0.126917], [-0.06812], [0.147564], [0.167404], [-0.21745], [0.176519], [-0.188146], [0.151628], [0.163234], [0.043381], [-0.114494], [-0.140853], [-0.102259], [0.160824]], [0.058563]),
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
        'rt_ms': 130.0,
        'ri_ms': 0.0,
        'qa_max': 0,
        'fq_k_sp2': 2.0,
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
        dbid = floor(f - kb)
        dask = -floor(-(f + ka))
        tk = self.fq_take_k
        if tk > 0.0:
            ft = f
            if self.pred_on and self.pred_mode:
                ft = mid + (self.pred_scale * self.pred_sig if self.pred_mode == 1 else self.fq_scale * self.fair_sig) + fshift
            take_buy = floor(ft - tk) >= ba
            take_sell = -floor(-(ft + tk)) <= bb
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

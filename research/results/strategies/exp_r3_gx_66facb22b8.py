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
SEQ_TM = [2.785425, -3.6e-05, 3.6e-05, 0.0, 0.05362, 0.05362, 0.0, 0.0, 0.0, 1.215438, 6.052741, 6.052741, 0.0]
SEQ_TSD = [1.084381, 0.11764, 0.11764, 0.089737, 1.514138, 1.514138, 0.644491, 0.194564, 0.152923, 0.568171, 1.62469, 1.62469, 0.643755]
SEQ_XM = [0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 1.220976, -0.0, 0.0, 6.04486, 6.045293, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, -0.000858, 4.078255]
SEQ_XS = [0.861619, 0.738671, 0.69536, 0.597753, 0.510978, 1.88118, 9.619223, 0.563317, 8.326649, 0.712977, 0.643663, 0.539282, 1.627786, 1.627759, 0.999999, 4.385919, 0.963627, 0.357081, 128.598709, 307.96048, 894.555725, 1.345891]
SEQ_YSC = 1.3769046068191528
SEQ_WI = [[-0.23619, 0.17453, -0.324453, -0.006547, -0.418445, -0.476371, 0.112141, -0.019154, 0.177495, -0.071324, -0.764689, -0.159832, -0.482359, -0.329837, 0.090617, -0.46972, 0.104485, -0.154637, -0.168905, -0.225183, -0.24066, -0.031218, -0.370003, -0.029692, -0.045299, -0.078812, 0.09373, 0.015782, -0.303285, -0.030356, 0.077402, 0.278582, 0.046368, -0.083475, -0.311281, -0.076054, -0.009258, -0.159097, 0.204123, 0.006099, -0.195416, -0.162659, -0.129588, -0.007116, -0.27418, 0.061492, -0.071885, -0.338913], [0.026724, 0.165145, -0.066783, 0.44056, -0.01444, 0.00364, 0.165946, 0.132285, 0.441872, -0.054526, -0.362269, 0.036378, 0.061557, -0.338769, -0.146903, 0.103703, -0.332233, 0.214793, -0.374847, -0.19909, 0.194173, -0.170745, -0.14126, 0.27247, 0.230685, -0.356458, 0.514578, -0.025209, -0.020088, 0.340591, 0.106489, -0.078963, -0.086084, -0.002724, 0.388008, 0.109499, -0.245469, 0.050602, 0.122978, -0.078066, 0.008727, -0.624803, -0.191566, -0.274486, -0.13917, -0.101365, -0.017018, 0.467016], [0.133973, 0.200297, 0.148726, -0.426824, 0.871021, 0.048584, -0.041623, 0.079281, -0.831545, 0.029865, 0.024773, -0.583245, -0.056864, -0.18891, 0.314881, 0.183065, 0.274248, 0.315597, -0.179359, -0.008495, 0.255299, -0.225468, -0.196532, -0.024197, -0.51076, -0.032448, -0.012344, 0.126248, 0.575473, 0.392377, -0.365218, -0.088377, 0.100513, 0.196047, -0.180396, 0.276159, -0.126877, 0.043525, -0.140923, 0.319923, 0.194693, 0.162655, 0.241568, -0.085757, 0.267562, 0.039116, 0.012398, -0.385515], [-0.366963, 0.24758, 0.172165, 0.253772, -0.179763, 0.134425, 0.526603, -0.360813, -0.017029, 0.082652, -0.206063, -0.216633, 0.022704, -0.198411, -0.087375, 0.049217, -0.051472, 0.085376, -0.696616, -0.282993, 0.212263, 0.364161, -0.399966, -0.012374, -0.210354, -0.313505, 0.039953, 0.048069, -0.032967, 0.656983, -0.211806, 0.331514, 0.162849, 0.371331, 0.268662, 0.001768, 0.164443, 0.061248, 0.012483, 0.14764, -0.156537, -0.083163, 0.266826, -0.092666, 0.359401, 0.028998, -0.288035, -0.065884], [-0.0018, 0.156205, -0.362761, -0.190631, 0.147814, 0.653272, 0.299334, -0.023435, -0.031692, -0.811355, -0.165018, -0.274662, 0.084109, 0.083318, -0.432282, -0.208157, 0.187179, 0.869755, -0.034793, 0.242518, 0.649929, 0.09444, -0.340138, 0.09337, 0.457572, -0.910703, 0.321101, 0.210574, -0.197877, 0.002677, -0.352414, 0.032102, 0.016535, 0.086692, -0.12464, 0.021325, 0.027825, 0.080297, -0.077374, 0.052535, -0.013367, -0.858341, -0.600856, 0.130507, -0.026755, 0.199704, -0.425649, 0.024299], [0.027222, 0.230685, -0.284691, -0.285885, -0.99522, -0.837204, -0.249869, 0.095477, 0.089288, -0.201396, -0.011251, -0.039051, -0.172949, 0.206088, 0.414089, -0.42768, -0.341206, -1.088975, -0.305845, 0.076426, -0.41487, 0.106455, 0.244785, -0.061495, 0.200828, -0.072928, 0.068811, 0.070827, -0.149456, -0.144033, 0.171167, -0.389468, -0.46632, -0.700035, -0.099863, 0.024322, 0.099832, -0.011002, 0.148617, 0.341397, -0.07851, -0.135524, -0.323145, -0.130877, -0.620128, -0.036591, 0.147442, 0.34216], [0.167748, -0.311097, -0.225656, 0.164305, -0.026477, -0.023115, -0.032995, 0.162401, -0.465633, 0.426786, -0.058692, 0.160204, -0.123932, 0.041517, -0.062211, 0.488069, 0.007824, -0.287742, 0.048207, -0.190525, -0.170342, -0.012713, -0.133482, -0.294499, 0.203572, 0.168409, 0.204893, 0.448893, -0.343597, 0.407623, -0.114403, -0.126164, 0.100988, -0.164197, -0.175445, -0.164697, -0.091365, 0.364652, -0.409378, -0.061297, 0.18209, 0.19636, 0.10116, -0.161039, -0.081128, -0.308236, -0.232154, -0.029631], [0.461303, 0.011706, -0.355786, 0.172991, -0.121474, 0.15684, -0.07293, 0.000508, -0.042978, -0.131898, -0.105251, 0.070745, -0.116615, -0.181405, 0.231936, 0.065903, 0.078146, -0.261237, 0.090601, -0.167889, -0.020711, 0.048286, -0.080833, -0.233506, -0.011372, 0.403128, 0.29469, -0.028361, 0.016869, 0.074993, -0.371491, -0.334596, 0.132634, 0.016721, -0.468338, 0.070983, -0.385028, 0.015981, 0.015794, 0.03237, -0.072095, -0.09437, -0.081774, -0.385172, 0.095639, -0.350119, -0.244386, 0.183143], [0.292132, 0.233267, -0.451603, 0.100601, 0.111981, 0.228861, -0.045777, -0.125601, -0.286965, 0.013413, -0.063022, 0.055178, 0.040513, -0.3272, 0.243196, 0.129997, -0.189492, -0.282079, -0.163112, -0.106729, 0.075536, -0.203874, -0.190816, -0.157847, 0.24023, 0.415777, 0.164868, 0.127775, -0.359096, 0.153548, -0.374053, -0.242529, 0.10521, -0.299117, 0.086332, -0.256907, -0.270785, 0.004435, -0.038576, 0.042907, 0.003834, 0.206142, 0.109116, -0.39482, -0.14034, 0.183182, -0.004018, -0.084778], [0.211914, -0.46502, -0.131731, -0.298771, -0.027496, 0.214434, 0.255873, 0.083431, -0.602556, 0.080883, -0.220586, -0.258708, 0.046214, 0.073267, 0.152683, -0.182045, 0.053957, -0.046935, 0.611228, -0.231593, -0.062508, -0.350894, 0.405386, 0.06258, 0.074507, -0.264081, 0.031495, -0.24552, 0.064655, 0.541779, 0.209298, 0.272787, -0.526771, 0.158708, 0.102509, 0.034296, 0.114555, 0.070019, 0.365353, -0.205186, -0.215879, -0.046795, -0.107374, 0.222243, -0.200597, 0.004528, -0.204866, -0.242581], [-0.206373, 0.273653, -0.069348, 0.152165, -0.38357, -0.045783, 0.26477, 0.156637, 0.361829, 0.153458, 0.324836, 0.121234, -0.238755, -0.076338, 0.196549, -0.049544, 0.446566, -0.080539, -0.373595, -0.035428, -0.356223, 0.140713, 0.329313, 0.014597, -0.40588, -0.293246, -0.257836, -0.167454, -0.266855, -0.227747, 0.141192, -0.190416, 0.048888, -0.172701, 0.254845, -0.051835, -0.060302, 0.241387, 0.265263, 0.028562, 0.189484, -0.013291, -0.060235, 0.01796, -0.184812, 0.177575, -0.044727, 0.18165], [-0.195983, 0.148796, 0.058456, 0.111788, 0.004267, -0.298294, -0.023143, -0.354125, 0.072082, 0.018618, 0.25124, 0.220779, 0.13242, 0.222253, -0.056707, 0.027866, -0.408883, -0.408072, -0.493035, -0.119151, -0.103613, 0.135182, 0.02717, -0.32822, -0.187193, -0.024803, -0.229191, -0.329955, 0.060169, -0.12825, 0.398944, -0.465063, -0.137395, -0.155043, 0.072692, -0.098229, 0.042368, 0.291545, -0.121261, 0.099554, 0.148152, 0.079584, -0.156973, 0.203993, 0.057734, -0.039995, -0.007224, 0.021951], [-0.17208, -0.213169, 0.482985, 0.319677, -0.277817, -0.198597, 0.383176, -0.039647, -0.090612, -0.244054, 0.047682, -0.1731, -0.436387, -0.056071, 0.278894, -0.211954, 0.256433, 0.46591, -0.097577, -0.398699, -0.480219, 0.377037, 0.050249, 0.118636, 0.076598, -0.069997, 0.154763, 0.504256, 0.247295, -0.060757, -0.390034, -0.022193, -0.089301, -0.284776, -0.038822, -0.247484, -0.109475, -0.046251, 0.11377, -0.031329, -0.155812, 0.118945, 0.133542, -0.079388, 0.108033, 0.098222, -0.062312, -0.312987]]
SEQ_BI = [0.219034, 0.284591, 0.086387, -0.072733, 0.210671, 0.136608, 0.192835, 0.279314, 0.00153, -0.083999, -0.148742, 0.126038, 0.33953, 0.223699, 0.279737, -0.091898, 0.621416, 0.48525, 1.120021, 0.472294, 0.61892, 1.100302, 1.067408, 0.740638, 1.121775, 0.32907, 0.569625, 0.495094, 0.762941, 0.325562, 0.248532, 0.279666, -0.332075, -0.021748, 0.278717, 0.16649, -0.289129, -0.415081, -0.231454, 0.084118, 0.351314, -0.083343, -0.122467, -0.359408, 0.0036, -0.287815, -0.288738, 0.412229]
SEQ_WH = [[-0.035752, 0.180004, 0.148743, 0.148341, 0.092284, -0.254314, -0.011625, 0.123185, 0.523735, -0.290818, 0.083168, 0.075108, -0.083917, -0.055188, -0.211782, 0.398089, -0.219501, -0.070953, -0.228869, 0.591374, -0.291736, 0.067307, -0.504609, -0.295451, -0.467646, -0.363375, -0.570772, -0.151097, 0.357455, -0.553782, -0.402227, 0.110374, 0.508467, -0.308266, -0.087438, -0.153351, 0.359895, 0.407539, -0.410553, 0.201417, 0.105395, -0.277803, 0.052869, 0.106325, 0.139399, -0.069005, 0.208048, -0.226686], [0.02775, -0.536133, 1.071458, -0.154551, 0.307647, 0.281906, -0.21185, -0.342515, -0.419583, 0.269309, 0.066886, -0.093826, 0.752073, -0.573828, -0.114201, 0.027787, -0.406125, -0.073362, 0.771415, 0.355101, 0.118379, 0.35071, 0.57917, -0.287484, 0.14541, -0.423238, 0.51949, -0.138286, -0.426706, -0.0078, 0.075736, 0.162744, -0.08414, 0.499004, 0.322611, -0.68741, 0.214357, 0.049086, 0.145318, -0.261319, -0.495433, 0.249127, 0.038364, -0.101597, -0.190959, -0.331521, 0.226686, -0.069969], [0.344871, 0.112572, 0.012933, 0.269452, 0.27713, 0.233537, 0.008794, 0.376606, -0.52184, 0.279429, -0.166725, 0.41385, 0.495655, -0.315428, 0.074224, 0.133335, -0.00305, 0.998101, 0.926298, 0.805432, -0.191539, 0.626589, 0.041139, 0.355335, 0.834386, 0.101916, 0.177067, 0.57774, 0.60215, 0.078241, 0.243512, 0.500035, 0.04251, 0.557893, 0.323722, -0.07698, 0.226376, -0.279094, 0.17884, 0.046982, -0.25557, 0.131427, 0.199841, -0.102585, -0.221317, 0.058147, -0.254302, 0.056197], [-0.386077, 0.010041, -0.052755, 0.239206, -0.46413, -0.089131, -0.125566, -0.235418, 0.33882, -0.350151, -0.681257, -0.508322, -0.229287, 0.103329, 0.194244, -0.464038, 0.915059, 0.232341, -0.315216, -0.035812, -0.079343, -0.243308, 0.237648, -0.060005, -0.216964, 0.466842, 0.544386, -0.060064, -0.317827, 0.654715, 0.153943, 0.078409, -0.236328, -0.286653, 0.037899, 0.217136, -0.121257, -0.043112, -0.115424, 0.514344, 0.469794, 0.057184, -0.150468, 0.041907, -0.484447, -0.379401, 0.104561, 0.218304], [-0.337058, 0.13442, -0.176632, 0.05636, -0.055835, -0.071547, -0.142389, -0.286952, -0.189658, 0.356167, -0.150322, -0.008783, 0.321455, -0.13818, -0.357358, 0.43393, -0.183199, 0.484441, 0.111117, -0.392259, 0.016545, -0.064952, -0.245336, -0.350568, -0.755365, -0.718236, -0.337238, -0.427101, -0.830738, 0.232913, 0.291313, -0.063767, 0.103692, -0.167013, -0.198405, -0.211883, 0.168683, 0.42145, 0.039146, -0.013483, -0.017559, 0.225587, -0.001049, -0.140597, 0.164827, 0.052775, 0.110578, 0.055664], [-0.040418, 0.479805, -0.085403, 0.062826, 0.00811, -0.066796, 0.090219, -0.091931, 0.176067, 0.023072, -0.011619, 0.152055, -0.083271, -0.327244, -0.204403, 0.14834, -0.568825, -0.344148, -0.688445, 0.224482, -0.427969, -0.06181, -0.738495, -1.037392, -0.869034, -0.368931, -0.681831, -0.236023, -0.375632, -0.204213, -0.18762, -0.124548, 0.355861, 0.172551, -0.297019, -0.35942, 0.123818, 0.480755, -0.040973, -0.330262, 0.211442, -0.175549, -0.065106, 0.037845, 0.294993, 0.44264, 0.171788, -0.385099], [0.205249, -0.880319, 0.458764, -0.107393, -0.336182, -0.093781, 0.455278, -0.254513, -0.367161, 0.036006, -0.422194, 0.280977, -0.193013, -0.550214, -0.047864, -0.001188, -0.260017, -0.335517, -0.002386, -0.223266, -0.460166, -0.814745, -0.239848, 0.203092, 0.001149, -0.017541, -0.472521, 0.380621, -0.204694, -0.412281, -0.203936, 0.064928, -0.133637, 0.213782, -0.065657, 0.010237, -0.157492, -0.092854, 0.410639, 0.041622, -0.097966, -0.121159, 0.144121, 0.245306, -0.366171, -0.357219, 0.093564, -0.012487], [-0.003158, 0.371497, -0.561006, 0.009773, -0.219009, -0.332148, 0.109617, 0.201971, 0.445667, -0.055354, 0.095183, -0.804929, -0.160984, 0.258508, 0.05626, -0.371806, -0.326905, 0.663369, -0.295674, 0.122587, 0.099193, -0.075622, -0.289435, 0.493863, 0.327851, 0.544586, 0.220274, 0.287434, -0.161499, 0.379773, 0.270682, -0.456632, -0.173131, -0.044571, -0.182055, 0.478241, 0.329856, 0.074442, -0.191657, 0.34821, 0.672914, 0.229221, 0.339408, 0.265062, -0.348372, 0.441582, 0.021827, 0.106746], [-0.412942, 0.530632, -0.356597, 0.493675, -0.25879, -0.411896, 0.374628, 0.378878, 0.813217, -0.009495, -0.302021, -0.338663, -0.350338, 0.194701, 0.05571, -0.343045, 0.185352, 0.82085, -0.060496, 0.453878, -0.077906, 0.417167, 0.219142, 0.245651, 0.208335, -0.007888, -0.091311, -0.565168, 0.075069, 0.165129, 0.568566, 0.227001, 0.23878, -0.521836, 0.115406, 0.359118, 0.134739, -0.084779, -0.477422, 0.356552, 0.274125, -0.292783, 0.054945, 0.028839, 0.269705, 0.484525, -0.352403, 0.502254], [0.272567, -0.965952, 0.586201, -0.280993, 0.260549, -0.245529, -0.437859, 0.251032, -0.325053, 0.496739, 0.638763, 0.456849, 0.365967, -0.211647, 0.050789, -0.05804, 0.526877, -0.427181, -0.392889, -0.202621, 0.194757, 0.462534, 0.28135, -0.056874, 0.774644, -0.247648, 0.133536, 0.384137, -0.215375, -0.085194, -0.117798, -0.565977, -0.292576, 0.456569, 0.0539, -0.050937, -0.318374, 0.0889, 0.235174, -0.305097, -0.27, 0.513172, 0.587378, 0.088481, -0.195012, 0.06906, 0.64019, 0.063816], [0.442172, -0.060272, 0.16555, 0.245974, 0.70923, 0.320306, -0.527681, 0.455316, -0.281859, 0.575116, 0.47731, 0.019657, -0.026828, -0.197325, 0.691969, -0.404208, 0.084913, 0.034008, -0.309714, -0.241629, 0.575587, -0.013432, -0.070097, -0.366957, 0.280821, -0.334927, 0.754819, 0.258554, 0.280952, 0.002631, -0.395841, -0.42705, -0.175999, 0.159765, -0.17155, 0.12118, -0.25513, -0.263816, -0.045209, 0.265476, -0.171828, 0.444258, 0.430255, 0.129462, -0.055449, 0.180118, -0.081414, -0.114253], [-0.117597, -0.215784, -0.022913, 0.008003, 0.164686, -0.040596, 0.489035, -0.439779, 0.311432, 0.313684, -0.073426, -0.073299, -0.180996, -0.057198, -0.054735, 0.094862, 0.191518, -0.518688, -0.112688, -0.617572, -0.085171, -0.224548, 0.142913, -0.336872, -0.348096, -0.091455, -0.592714, -0.156859, -0.679679, 0.369344, -0.802937, -0.069378, -0.223292, 0.112183, -0.347698, -0.230096, -0.21016, 0.305458, -0.092953, 0.233248, 0.040644, 0.563507, 0.049311, 0.078931, -0.082473, 0.308575, 0.342017, -0.055878], [-0.04542, 0.686865, -0.031493, 0.222638, -0.230192, 0.005333, -0.143931, 0.164699, 0.363223, -0.365215, -0.082515, -0.007372, 0.316314, 0.192298, 0.00961, 0.352646, 0.11967, -0.00975, 0.465786, 0.364909, -0.063122, 0.945711, -0.03623, 0.138563, -0.007395, -0.551144, 0.076535, -0.05257, 0.299069, -0.030673, 0.25692, 0.199486, 0.384542, 0.06273, 0.078943, 0.168868, 0.268018, 0.215781, -0.574535, -0.435539, 0.121267, -0.195446, -0.295321, -0.341627, 0.194364, -0.010613, -0.286907, -0.226066], [-0.306486, -0.111056, 0.015785, 0.436208, -0.0856, 0.079286, 0.335287, 0.107133, 0.531584, 0.654849, -0.424282, -0.23014, -0.054895, 0.079873, 0.752429, 0.068595, 0.60184, 0.000546, -0.316474, -0.567731, 0.165364, 0.500764, 0.625959, 0.700651, -0.694113, 0.064208, -0.243039, 0.027339, -0.013383, 0.570338, -0.322004, -0.153936, -0.041693, -0.27107, -0.359111, 0.349397, -0.233099, -0.107519, -0.508839, 0.124537, 0.317039, 0.263333, 0.556248, 0.32454, 0.042734, -0.202206, -0.04941, 0.279557], [-0.298692, -0.637677, 0.032775, -0.344214, -0.038224, 0.04756, -0.583031, -0.410876, -0.218145, 0.009853, 0.212829, 0.138068, -0.049789, -0.237381, -0.145589, -0.147518, -0.307197, -0.425212, -0.931622, -0.399037, 0.279108, -0.56293, -0.517947, -0.485258, -0.425953, -0.312282, -0.917443, -0.108845, -0.121226, -0.285631, -0.393624, -0.122845, 0.040872, 0.146243, 0.028644, 0.15915, -0.278993, 0.12685, -0.072861, 0.338925, 0.055542, -0.057222, 0.442998, 0.386144, -0.342104, 0.129093, 0.208465, -0.065545], [-0.335725, 0.043223, -0.257844, -0.263874, 0.068161, 0.190358, 0.370593, 0.072825, 0.429272, 0.084191, 0.094743, -0.04294, -0.01484, 0.502988, 0.026578, -0.045633, 0.182443, 0.72032, -0.270312, 0.411443, 0.487106, -0.465097, 0.055843, 0.593892, 0.947329, 0.534191, 0.287459, 0.347631, 0.134875, 0.742374, 0.209664, 0.269726, -0.637441, 0.093996, -0.042955, 0.094659, -0.276197, -0.080402, 0.236881, -0.050669, 0.332134, -0.050272, 0.089988, -0.179134, -0.188791, 0.120508, 0.081134, 0.670721]]
SEQ_BH = [-0.041424, 0.022023, -0.176882, -0.129604, 0.094021, 0.315882, -0.032958, 0.291077, -0.021192, -0.159582, 0.254297, 0.233288, 0.451311, 0.120413, 0.240777, -0.221071, 0.471589, 0.571651, 0.980652, 0.633544, 0.331394, 0.853972, 0.779573, 0.495876, 0.934027, 0.366792, 0.86056, 0.583574, 0.994547, 0.437307, 0.371272, 0.444556, 0.123459, 0.191532, -0.004773, -0.164348, -0.387217, -0.297885, 0.202205, 0.163296, 0.35993, 0.224253, -0.010983, -0.402497, 0.263533, 0.182528, 0.041087, 0.004508]
SEQ_HEAD = [
    ([[0.116599, -0.269357, 0.170114, 0.092533, 0.149237, -0.166091, 0.215925, 0.003533, 0.015869, -0.111399, 0.073424, 0.018193, -0.086384, 0.078849, -0.146226, -0.059175, -0.000761, -0.084997, 0.191644, 0.069386, -0.069126, -0.286769, -0.238566, 0.253058, 0.185594, -0.204771, 0.216372, 0.030236, -0.06908, 0.042762, 0.132469, 0.02252, -0.101309, -0.01668, -0.11113, 0.016835, 0.054339, -0.138814, -0.018286, 0.018749, 0.189282, 0.013511, -0.142365, -0.02102, 0.09406, 0.042494, 0.082728, -0.151087, 0.027178, -0.042154, 0.096349, -0.109269, -0.210936, 0.022156, -0.020711, 0.138376, -0.236477, -0.013468, -0.016172, 0.174895, 0.409412, -0.025231, -0.044642, 0.01856], [0.093569, -0.119999, -0.105282, -0.076207, -0.218102, -0.066341, 0.089253, -0.046488, 0.157353, -0.189866, 0.090533, 0.051138, 0.104824, -0.033078, -0.097635, 0.031326, 0.015114, 0.016908, -0.029285, -0.139048, -0.057542, 0.026641, 0.008933, -0.071109, 0.026315, -0.047786, -0.148007, 0.01192, 0.019718, -0.007308, -0.015048, -0.060961, 0.053334, -0.182584, 0.167212, -0.153537, -0.137439, 0.169375, 0.026808, 0.010688, 0.010516, 0.005255, 0.036941, -0.099021, -0.036809, -0.134918, 0.096053, -0.17359, 0.138109, 0.07355, 0.15491, 0.157407, -0.135587, -0.14446, 0.258932, -0.046462, 0.051432, -0.053025, 0.04531, 0.226495, -0.151932, 0.066655, 0.02105, -0.047091], [0.192191, -0.104842, -0.076662, -0.040476, -0.193953, -0.139546, 0.147888, -0.079354, 0.198816, -0.153193, 0.172343, -0.074153, 0.119012, 0.005241, 0.003392, 0.028065, -0.159237, 0.083007, -0.088639, 0.059762, 0.083964, -0.117798, 0.057297, -0.050502, -0.102013, 0.045996, -0.257089, 0.03471, 0.144061, -0.162704, -0.147991, -0.066333, 0.01313, 0.009302, -0.0074, -0.22921, 0.015368, 0.122994, 0.002619, -0.195463, 0.138829, -0.093524, 0.041754, 0.128285, -0.097612, -0.126676, 0.059887, -0.09398, -0.01486, -0.119468, -0.049643, 0.092398, -0.074234, -0.144272, 0.022514, -0.222792, 0.027657, 0.142278, -0.065644, 0.023711, -0.2146, 0.019115, -0.023514, -0.123143], [0.05536, -0.125264, -0.179391, 0.025613, -0.14788, 0.142696, -0.161335, 0.014405, 0.08433, -0.043912, -0.05123, 0.116539, 0.2173, -0.004011, -0.047362, 0.105392, 0.152814, -0.203329, 0.045463, -0.163329, 0.228618, -0.07714, 0.126142, 0.067863, 0.071301, 0.106771, -0.030153, -0.242728, 0.133287, -0.04769, -0.221988, -0.007488, 0.056679, -0.057152, 0.061333, 0.045792, 0.094695, 0.066478, -0.085708, 0.004415, -0.047688, -0.108255, -0.066955, -0.071898, 0.035688, -0.164425, -0.103075, 0.07015, -0.105032, 0.003565, -0.020443, 0.047289, -0.011476, 0.13127, -0.05754, 0.169923, 0.137685, -0.047827, 0.20823, -0.064646, -0.211173, 0.096177, 0.151502, 0.155204], [-0.026607, 0.076935, -0.040614, 0.183286, 0.238219, -0.129081, 0.06636, -0.014989, 0.143888, 0.032888, -0.124538, -0.127521, 0.185225, 0.231951, 0.073096, 0.05353, -0.137172, 0.078455, 0.09525, 0.121911, 0.181151, -0.053889, -0.036209, -0.03413, -0.142051, -0.002742, -0.132493, -0.228534, -0.12801, -0.121228, -0.282013, 0.022103, -0.026748, 0.026077, -0.052029, 0.052946, -0.01948, 0.246312, 0.132855, -0.019705, -0.168895, 0.024819, -0.06857, 0.122026, -0.031791, -0.123494, -0.068143, 0.021398, 0.065059, 0.01935, -0.161775, -0.042262, 0.105341, 0.045136, -0.174656, 0.109653, -0.002391, 0.011027, -0.026028, -0.110525, -0.193188, 0.096833, -0.023695, 0.196978], [-0.174575, 0.031717, 0.069107, 0.004076, -0.086595, -0.016087, -0.183131, 0.199171, 0.116257, -0.036701, 0.012636, -0.065329, -0.087073, -0.139272, 0.043417, 0.118862, -0.040248, -0.010606, -0.142425, 0.075758, 0.148926, 0.083457, 0.016382, -0.018497, 0.0285, 0.006378, -0.018227, -0.063808, -0.014402, 0.089654, 0.04619, -0.050142, 0.164056, -0.041498, -0.030297, -0.016193, 0.070519, 0.064414, -0.070118, -0.163498, 0.005529, -0.026259, 0.137622, 0.014355, 0.075407, -0.201142, -0.149061, 0.026813, 0.066234, 0.072484, 0.023856, 0.173066, 0.198845, 0.114316, 0.210118, -0.231241, 0.033752, 0.080626, -0.031682, -0.054203, -0.146533, -0.091905, -0.005849, -0.062038], [-0.071452, -0.007142, -0.227621, -0.236636, -0.263358, -0.289187, 0.084215, 0.017948, 0.062722, 0.077399, -0.126063, 0.381402, 0.019375, 0.125514, 0.048856, 0.139538, -0.184389, -0.253381, 0.089925, 0.28131, 0.068763, 0.114799, 0.261762, 0.071677, -0.236976, -0.345488, -0.174663, -0.038425, 0.257163, -0.003176, -0.05867, -0.003564, -0.054211, 0.120027, -0.289504, 0.046382, 0.128029, 0.249825, 0.238299, 0.160795, -0.045489, -0.240959, 0.133325, 0.276815, -0.074004, -0.216349, 0.226086, 0.017144, -0.029173, -0.000569, 0.186244, 0.230365, -0.182082, -0.030351, -0.165359, -0.22556, -0.288272, -0.042682, -0.101655, 0.103732, -0.133653, -0.309318, 0.068129, 0.34729], [-0.038906, 0.066897, -0.148096, -0.061295, 0.086233, -0.064377, -0.005346, 0.022091, -0.027799, 0.12444, -0.123833, -0.042665, -0.064297, 0.039132, -0.089804, 0.077703, -0.060974, 0.136641, -0.116823, -0.099803, -0.002458, 0.069074, -0.060124, -0.04198, -0.098942, 0.125524, -0.049647, 0.036972, 0.027786, -0.010444, -0.01308, 0.073633, -0.002055, 0.08005, 0.135304, -0.088105, 0.133249, 0.049639, 0.006073, -0.072702, 0.006565, 0.007651, 0.092901, 0.012767, -0.108997, -0.024458, 0.079931, 0.082657, -0.198273, 0.063689, -0.127518, 0.111813, 0.076892, 0.020267, 0.170511, -0.114043, -0.037492, 0.00628, -0.135264, 0.016178, -0.13969, -0.135819, -0.057642, 0.100988], [0.139636, -0.10935, 0.041478, -0.194214, -0.051363, -0.081723, 0.010589, -0.216854, 0.125531, -0.054872, 0.005062, 0.260076, 0.184501, -0.307943, -0.131167, -0.083192, -0.0207, -0.107479, 0.077916, -0.107111, 0.146237, -0.014805, -0.041473, -0.154997, -0.08482, -0.159509, -0.263953, -0.021015, -0.136468, -0.170988, -0.260627, -0.280258, -0.154653, -0.100587, 0.166543, -0.24969, -0.035841, 0.20861, -0.043797, 0.058665, 0.28668, 0.137197, 0.230447, -0.204775, -0.319299, -0.181174, 0.01513, 0.059386, 0.019446, -0.067904, 0.087698, -0.101744, -0.145221, -0.096102, -0.05796, 0.000158, 0.026139, -0.007568, 0.067047, 0.307691, -0.237669, -0.054237, 0.173839, -0.111771], [-0.284307, -0.205893, -0.018188, 0.029127, -0.126036, 0.012765, 0.081108, 0.005171, -0.14516, 0.234926, -0.274315, 0.046618, 0.032356, -0.212194, 0.042396, -0.42938, 0.156369, -0.07753, 0.044552, 0.061371, 0.182734, -0.073096, -0.185456, -0.062215, -0.03401, -0.050927, -0.367204, -0.143744, -0.096624, 0.131758, 0.217293, 0.166924, 0.019692, -0.031414, 0.082256, -0.193931, 0.085387, 0.024373, 0.176867, 0.067387, -0.085517, -0.380622, 0.048904, 0.029709, 0.144861, -0.113973, -0.099089, 0.344958, -0.081938, -0.064196, 0.020545, 0.086184, -0.248394, 0.105079, 0.021209, -0.151644, -0.087433, 0.25211, 0.064655, -0.220101, -0.105101, 0.043502, 0.144995, -0.104765], [0.143085, -0.022595, -0.055955, 0.021696, 0.090165, -0.154195, 0.107417, 0.273739, -0.185762, -0.081356, -0.011102, 0.039999, -0.168085, 0.048172, -0.058748, -0.199918, 0.113671, -0.07913, 0.02633, -0.014585, -0.060152, -0.095459, -0.068775, 0.109604, -0.080409, -0.090869, 0.100606, 0.12508, 0.037936, 0.253548, 0.146243, 0.076891, -0.152412, -0.035048, 0.012101, 0.055938, 0.043291, -0.107929, 0.033596, 0.080512, -0.027379, 0.174473, -0.033201, 0.090044, -0.06009, 0.003065, -0.165397, -0.063682, 0.112032, -0.087551, 0.004362, 0.1086, -0.045808, -0.008008, 0.203339, -0.022661, -0.027828, -0.060904, -0.015558, 0.011728, 0.098524, -0.150828, 0.029119, 0.038738], [0.221975, -0.192336, -0.13906, -0.084151, 0.096219, 0.012744, -0.002989, -0.165631, 0.193036, -0.329772, 0.019039, 0.193886, 0.028738, -0.137517, 0.124758, -0.261934, 0.048901, 0.212978, -0.032755, 0.015823, 0.337151, -0.200776, -0.059363, -0.091446, 0.229977, -0.015578, -0.16944, -0.123954, -0.107982, -0.135143, -0.18574, -0.096241, -0.262646, -0.075229, -0.028574, -0.271263, -0.250182, 0.134366, 0.332886, 0.043004, 0.455936, 0.314648, 0.046369, -0.237456, -0.13722, 0.127427, 0.22524, -0.195138, 0.08061, -0.26602, 0.185942, -0.022529, -0.427566, -0.139532, -0.037048, 0.104057, 0.007055, 0.045569, -0.106348, 0.408342, -0.173259, -0.142862, 0.154506, 0.097248], [0.13252, 0.080244, 0.0674, -0.099029, -0.119919, 0.158812, -0.01968, 0.036101, -0.063569, -0.095168, 0.090123, 0.056352, 0.146474, -0.086159, -0.035411, -0.070258, 0.176746, 0.147167, -0.14444, -0.179267, 0.019261, 0.236606, -0.090553, -0.083096, -0.028615, 0.16872, -0.04486, 0.211308, -0.050031, -0.065066, -0.008946, -0.068969, -0.099939, -0.1977, -0.090355, -0.042583, -0.037214, -0.109131, -0.121839, -0.01837, -0.023973, 0.127778, -0.097578, 0.117232, 0.038742, 0.143118, -0.090421, 0.220846, 0.179692, -0.209202, 0.057785, -0.110636, 0.101287, -0.03081, 0.099915, 0.139738, -0.138838, 0.09265, 0.064449, 0.028859, -0.045521, 0.038998, 0.05316, 0.00031], [-0.20771, -0.028556, -0.093669, 0.087913, -0.05001, -0.001128, -0.053176, 0.007949, 0.145075, -0.088238, -0.300473, 0.057633, 0.010581, 0.272591, 0.009301, 0.161418, 0.033431, 0.012765, 0.115995, -0.027722, -0.112695, -0.059226, 0.055564, 0.147475, -0.069551, 0.081221, -0.075412, -0.22848, 0.13197, -0.270605, -0.094407, 0.120963, -0.095616, 0.067101, -0.051056, 0.013559, -0.013576, -0.072687, -0.210701, -0.196219, 0.140409, 0.001847, -0.122687, 0.319021, -0.144754, 0.148097, 0.048524, 0.126445, 0.072696, -0.194959, -0.145605, -0.048665, 0.015429, 0.053209, 0.019748, 0.061998, -0.011331, 0.12447, -0.039576, 0.159206, -0.024532, 0.017889, -0.03743, -0.009708], [0.073131, 0.080813, 0.056081, 0.192998, 0.153705, 0.053595, -0.158555, 0.086364, -0.122158, -0.230979, -0.06133, -0.12047, -0.106732, 0.059689, -0.062935, -0.149207, 0.140818, -0.411855, -0.081263, -0.136318, 0.111768, -0.07316, 0.000146, 0.02319, 0.175169, -0.053261, -0.156321, 0.024741, -0.544211, 0.088409, -0.07086, -0.140703, 0.043884, -0.161604, 0.056773, 0.179755, 0.036458, -0.069429, 0.379292, -0.268462, 0.043493, 0.135943, -0.190833, 0.034736, 0.134212, -0.156752, 0.015917, 0.061325, 0.227473, 0.09713, -0.169205, -0.024215, -0.040225, -0.374533, 0.041112, 0.161093, 0.145392, -0.183118, 0.360657, 0.044182, 0.034108, 0.100159, 0.072853, -0.124435], [-0.040598, -0.302066, 0.101923, 0.112991, 0.24779, -0.263021, 0.189339, -0.026062, 0.041716, -0.247518, -0.125052, -0.069032, 0.173245, -0.055127, -0.004541, 0.091616, -0.115023, -0.044964, 0.167906, -0.033304, 0.106598, -0.171864, -0.104584, 0.072622, -0.088039, -0.235652, 0.030971, -0.067341, -0.408865, 0.035134, 0.012295, -0.175445, -0.116026, -0.016769, 0.243205, 0.066677, -0.195706, -0.224518, -0.016948, -0.013091, -0.076523, -0.062096, 0.098279, -0.110129, -0.213635, -0.194104, 0.028548, -0.092276, -0.136035, -0.018563, -0.107167, 0.182285, 0.065724, 0.124254, 0.004907, 0.138051, -0.00084, -0.084392, 0.047819, 0.03025, 0.280664, 0.150095, 0.12221, 0.143767], [-0.126531, -0.095138, -0.029658, -0.29152, -0.052, -0.070408, 0.080807, -0.160094, -0.18317, 0.081122, 0.133689, -0.210835, 0.168019, -0.059248, -0.089862, -0.001549, -0.176885, 0.314226, 0.035395, 0.179062, 0.176527, -0.092066, -0.133238, 0.202813, -0.159694, -0.048535, 0.233213, 0.153041, 0.211991, -0.047289, -0.01628, -0.106282, 0.02779, -0.228453, -0.161388, 0.12435, -0.37188, 0.077416, -0.224867, 0.150993, -0.025212, 0.144539, -0.036681, 0.039214, -0.042524, -0.020878, -0.049396, 0.175, -0.331828, -0.15764, 0.146732, -0.037994, 0.081842, 0.298641, 0.189996, -0.049435, 0.172934, -0.008568, -0.332683, -0.008349, -0.070824, -0.015075, 0.231909, 0.159115], [0.143103, 0.413364, -0.012597, -0.035909, 0.025988, 0.270962, 0.301375, -0.073366, 0.159847, -0.15918, -0.19546, -0.039712, 0.051537, 0.112781, -0.12043, 0.051695, -0.026527, 0.153626, 0.016618, -0.092933, -0.133402, -0.130298, -0.068833, 0.135213, -0.005791, -0.212112, 0.145735, -0.013457, -0.047212, -0.034067, -0.034318, 0.181152, 0.12807, -0.146278, 0.025179, -0.124541, 0.071507, -0.260624, 0.114767, -0.187723, 0.019159, 0.052328, -0.138599, -0.042584, 0.050543, -0.10453, -0.15295, 0.056448, -0.139519, 0.072032, -0.100198, -0.247904, -0.148823, -0.058433, -0.001264, 0.00813, 0.154232, -0.029714, 0.01634, 0.058352, -0.232704, 0.000334, -0.056871, -0.132008], [-0.10872, 0.018281, -0.112798, -0.039126, -0.058745, -0.006839, 0.097103, 0.110544, -0.139345, 0.132623, 0.072253, 0.018709, -0.022359, 0.163453, 0.010867, -0.001972, -0.039783, 0.027068, 0.019774, 0.054365, 0.048682, -0.060888, -0.183008, 0.120158, -0.040279, -0.097105, -0.049907, 0.021803, 0.033525, -0.074243, 0.002724, -0.124703, 0.047828, -0.005115, 0.007387, 0.049048, -0.044893, 0.066911, -0.126229, 0.019357, 0.004971, -0.105012, 0.037858, 0.08715, 0.052614, 0.17695, 0.093543, 0.038476, -0.017708, -0.083176, -0.02113, 0.086218, 0.066313, 0.13562, -0.105863, -0.125779, -0.072028, -0.111537, -0.045485, -0.173673, 0.059621, 0.003762, -0.021289, 0.098966], [0.083396, -0.028677, 0.073935, -0.37157, -0.245931, 0.008595, 0.118824, 0.204124, 0.168836, 0.001616, -0.047919, 0.533372, 0.159283, -0.199103, -0.047382, -0.102036, -0.26537, -0.029084, 0.126679, -0.215862, 0.175625, -0.207381, 0.163208, 0.26115, 0.065673, -0.256191, -0.05138, 0.185021, 0.24973, -0.220718, 0.098244, -0.067193, 0.202143, -0.008437, -0.239539, 0.105422, -0.310564, -0.103995, -0.098348, 0.309951, 0.055143, -0.062353, 0.334035, 0.1437, -0.2886, -0.034465, 0.191353, -0.047492, 0.0222, -0.083012, 0.258224, 0.179542, -0.183231, 0.20964, -0.241935, -0.254501, -0.284745, 0.067909, 0.05671, 0.029448, 0.113192, -0.338478, 0.121764, 0.052797], [-0.06575, -0.101272, 0.04305, -0.036093, -0.070115, -0.068733, 0.034498, 0.019708, 0.004828, 0.080253, 0.022753, 0.03397, 0.024129, -0.006221, 0.071134, -0.145321, -0.119921, 0.069943, -0.105964, -0.24631, 0.005278, -0.044321, -0.093751, 0.002697, 0.050766, 0.092697, 0.091297, 0.124716, 0.144908, -0.123116, 0.001008, -0.323968, 0.070616, 0.066397, -0.002613, -0.082054, -0.056263, -0.007642, 0.270034, 0.182587, -0.0832, 0.194808, 0.31377, 0.138069, -0.009895, 0.02531, -0.082727, 0.031096, 0.169817, 0.023758, 0.020418, -0.177854, 0.273028, -0.173082, 0.07608, -0.209434, 0.043399, -0.081979, -0.007099, -0.025151, 0.075384, -0.172506, 0.108165, 0.206906], [0.103884, 0.006929, 0.060643, 0.214736, 0.079836, -0.02599, 0.038363, 0.135229, 0.320341, -0.071136, 0.039338, 0.249693, -0.144996, 0.074305, -0.098749, -0.115169, -0.13315, -0.354589, 0.02701, -0.031155, -0.03934, 0.038278, 0.27797, -0.073975, -0.166364, -0.015911, 0.126905, -0.009939, 0.023533, -0.082617, 0.056899, -0.077735, 0.01735, -0.052017, -0.128289, 0.08483, -0.245136, 0.07282, -0.112818, -0.016384, 0.139175, -0.137148, -0.057602, 0.034889, 0.092559, 0.204919, -0.193109, 0.096982, -0.383513, -0.070457, -0.015546, -0.053806, 0.143627, -0.375215, -0.124365, -0.158179, -0.054373, 0.087953, -0.382339, 0.197572, 0.108304, 0.319184, 0.148928, 0.247543], [0.309975, 0.133648, -0.150356, 0.258334, 0.099328, 0.231586, 0.239094, -0.193088, 0.21348, 0.131274, 0.166687, -0.152233, 0.068981, -0.14309, 0.132418, -0.022538, 0.170507, 0.093152, 0.140327, 0.077696, 0.157921, 0.199809, 0.120137, 0.139087, -0.209629, 0.095811, 0.023428, 0.173718, -0.25377, -0.227878, 0.215495, 0.205908, -0.168316, 0.031378, 0.1548, 0.00991, 0.075441, -0.036233, 0.320418, 0.019625, 0.319468, 0.327551, -0.01697, -0.305256, -0.088584, 0.008826, 0.012001, -0.069534, -0.273361, -0.071679, 0.218945, -0.008831, -0.078736, -0.03523, -0.093039, -0.016861, -0.196317, 0.193101, -0.02929, 0.244682, 0.398807, -0.179908, 0.272067, -0.06254], [0.057721, -0.122217, 0.223718, 0.240216, 0.222221, -0.069177, 0.090859, -0.134244, 0.167841, 0.10102, 0.175024, 0.053515, -0.027487, -0.22702, 0.214896, -0.041907, 0.070376, -0.093075, 0.135588, -0.164296, 0.16005, -0.000666, 0.223821, 0.16695, 0.10561, 0.139317, -0.075541, -0.019371, -0.206396, 0.035136, -0.015849, 0.105236, -0.384675, 0.081407, -0.06115, -0.373591, -0.049563, 0.067089, 0.27145, -0.009772, -0.091999, 0.016763, 0.206927, -0.463776, 0.093269, 0.118138, 0.212918, -0.03936, -0.169462, -0.077041, 0.180733, 0.210197, -0.174761, 0.1484, 0.282914, -0.087471, -0.071826, 0.110978, -0.032039, -0.158774, -0.083282, 0.191, -0.026155, -0.142652], [-0.19553, -0.302005, 0.219932, 0.108791, 0.129422, 0.031589, -0.35276, 0.084676, -0.107922, 0.224834, 0.103096, -0.171131, -0.294446, -0.070151, -0.06743, -0.245461, -0.208624, -0.17401, -0.08531, -0.121501, 0.073224, -0.202119, 0.102515, -0.082005, -0.007953, -0.11997, 0.020825, -0.169911, -0.194975, -0.129892, 0.010517, -0.121665, -0.153653, 0.087781, -0.292295, -0.216795, -0.211289, -0.179749, -0.150235, 0.198671, 6e-06, 0.085797, 0.111888, -0.354567, -0.125154, -0.122421, 0.227602, -0.426977, -0.101956, 0.001835, -0.017276, -0.226702, -0.392035, 0.078712, 0.011365, 0.009759, -0.198804, 0.176032, -0.093871, -0.093376, 0.044455, -0.066249, -0.122136, 0.078244], [-0.184115, -0.191546, -0.134704, -0.008371, 0.102835, -0.312484, -0.053617, 0.121257, 0.002674, -0.037404, -0.093534, -0.26178, -0.062976, 0.144827, -0.07128, 0.143408, -0.015433, -0.085404, -0.330027, -0.020262, 0.059816, 0.15754, -0.559562, -0.293032, -0.145093, -0.35867, -0.021528, -0.003899, 0.104776, 0.001812, -0.24117, -0.049451, 0.191493, 0.035611, 0.163546, 0.053759, -0.055341, -0.049996, -0.102348, -0.26586, -0.146901, 0.061277, -0.029529, 0.065395, 0.144406, 0.00475, -0.312231, 0.188295, -0.219378, 0.03641, -0.085394, -0.153341, -0.132493, -0.114702, -0.084537, 0.098835, -0.214967, 0.011043, 0.111085, -0.038653, 0.009009, -0.076792, -0.043522, -0.252095], [-0.123185, 0.206719, 0.172165, 0.287126, 0.036798, 0.001701, 0.085606, 0.11863, 0.122591, 0.069176, -0.18295, -0.208685, -0.026931, -0.129305, 0.108992, -0.224708, -0.167344, 0.260839, 0.110093, 0.312511, 0.047595, -0.155109, 0.039981, 0.045345, -0.311294, 0.03254, -0.033582, -0.068502, -0.070316, -0.121598, 0.13641, 0.05426, -0.127786, 0.080748, 0.1171, -0.145749, 0.086589, 0.106163, 0.28503, -0.017464, 0.026827, 0.106148, -0.157819, -0.236289, -0.022573, -0.137472, 0.025629, -0.041482, 0.064097, -0.121833, -0.086771, -0.057646, -0.000264, 0.246217, 0.058338, 0.358597, -0.098171, 0.305216, -0.106752, 0.156463, 0.156424, 0.162524, 0.149713, 0.034772], [-0.022016, 0.20206, 0.064987, 0.087776, 0.117057, -0.005771, 0.364191, -0.051042, 0.068456, 0.104936, 0.083676, -0.069085, 0.182465, 0.092956, -0.028459, -0.134918, 0.009594, -0.019358, 0.144254, 0.20926, 0.151423, 0.300932, 0.055672, 0.2, -0.047216, 0.068663, 0.239449, -0.187155, -0.264863, -0.210939, 0.097736, 0.126552, -0.023613, 0.01937, 0.039978, -0.104873, 0.068665, 0.116932, 0.18229, -0.172797, 0.372576, 0.155579, -0.168453, -0.229325, 0.004023, -0.060553, -0.017643, 0.090131, 0.024812, 0.085717, 0.124596, 0.259289, 0.211146, 0.033558, -0.121398, 0.176597, 0.267766, 0.008984, 0.04295, 0.403268, 0.24171, 0.243336, 0.298586, 0.359775], [-0.050759, -0.161812, -0.046579, -0.06141, -0.011423, 0.038645, -0.288692, 0.147882, -0.297045, 0.184007, -0.004729, 0.436064, -0.149804, -0.017575, -0.10595, -0.145704, -0.181654, -0.211595, -0.114093, 0.336356, -0.055356, -0.102214, 0.173979, -0.309861, 0.140993, -0.06615, -0.102363, -0.318273, -0.032358, 0.167537, -0.12035, -0.112615, 0.523544, -0.050234, -0.183622, -0.30326, -0.067909, 0.186586, 0.207611, 0.103305, -0.16036, -0.238196, -0.040185, -0.043585, -0.06017, -0.083011, 0.163114, -0.230444, 0.096224, 0.008368, 0.012233, -0.025137, 0.001892, -0.206857, 0.117058, -0.01065, 0.405616, -0.110637, 0.311536, -0.018178, -0.138489, -0.169535, -0.00639, 0.25682], [-0.105127, 0.018739, -0.198801, -0.051465, -0.084988, -0.170795, -0.183449, -0.000194, -0.182733, 0.109823, -0.095562, -0.262502, -0.120469, 0.097305, -0.083463, 0.17228, 0.086229, -0.029057, -0.183271, -0.201476, -0.205386, -0.0819, -0.651143, -0.33927, 0.013699, -0.132629, -0.108142, -0.113023, 0.159933, 0.323308, -0.056088, 0.097868, 0.307865, -0.021692, -0.125733, 0.077231, 0.251525, -0.226372, -0.000764, -0.31124, -0.274721, 0.055555, -0.254562, 0.075343, -0.016549, 0.120859, -0.305987, 0.064128, -0.03397, 0.071358, -0.281548, 0.0558, -0.220853, -0.297775, -0.06787, -0.006649, -0.423351, -0.083554, 0.265621, -0.078245, 0.22841, -0.312812, 0.082992, -0.026351], [0.117032, -0.185351, 0.112054, 0.043156, 0.122677, -0.172527, -0.130105, 0.019964, 0.144364, -0.377621, 0.202212, -0.138178, 0.239354, -0.163967, -0.258579, -0.303256, 0.078347, 0.098768, -0.010752, -0.14958, 0.211092, -0.006164, -0.072308, -0.161708, -0.295029, -0.479527, -0.106298, -0.022589, 0.122962, -0.23143, -0.086338, 0.150151, -0.083869, -0.23389, 0.132107, 0.048921, -0.248871, 0.034289, -0.25707, -0.094047, 0.026673, 0.346471, 0.059908, -0.076098, -0.140135, 0.23979, -0.198976, 0.160531, -0.250766, -0.131306, -0.147911, 0.000594, -0.34195, -0.030936, -0.518967, 0.104948, -0.429885, 0.24779, -0.190132, -0.016065, -0.099313, -0.023222, -0.043034, -0.183042], [-0.097331, 0.133145, 0.049847, -0.038763, -0.150074, 0.255388, 0.111101, -0.189622, -0.009631, 0.618626, -0.191397, 0.142302, 9.1e-05, -0.005579, 0.333455, 0.241565, 0.40177, -0.123758, 0.174943, -0.133506, 0.034661, 0.127387, -0.031648, 0.259974, 0.307626, 0.466562, 0.30334, -0.253002, -0.063438, 0.132701, 0.438477, -0.027347, -0.376019, 0.42111, 0.19196, -0.16829, 0.5149, -0.016102, 0.026004, -0.052501, -0.156201, -0.438079, -0.047969, -0.306007, 0.006803, 0.24718, -0.060783, 0.117176, 0.176634, 0.428259, 0.13898, -0.02222, 0.057687, 0.39427, 0.170807, -0.473787, 0.082713, -0.265973, 0.04791, -0.095253, 0.375245, -0.088403, 0.202175, -0.229552], [0.119509, 0.076343, -0.127564, -0.218836, -0.25881, 0.265956, -0.252836, 0.21273, -0.117906, 0.230697, -0.107298, -0.056231, 0.025204, 0.058918, 0.147973, -0.060606, 0.345838, -0.119601, -0.220359, -0.31996, -0.060992, 0.334118, 0.021892, 0.002959, 0.083668, 0.391396, -0.049441, -0.040609, -0.085934, 0.213658, -0.141167, 0.086171, -0.014923, -0.123583, -0.105898, -0.129709, 0.334474, -0.080854, 0.24011, -0.244052, -0.096719, 0.121097, 0.020224, 0.14418, 0.293453, 0.19482, -0.246017, -0.153952, -0.040481, 0.276477, -0.13075, -0.047903, 0.157487, -0.219886, 0.167873, -0.336254, 0.152039, -0.243926, 0.076627, -0.144332, 0.071766, -0.216937, 0.180981, -0.102068], [-0.021976, 0.063298, -0.05973, -0.181015, -0.082966, -0.009195, -0.018799, -0.060855, -0.068679, 0.124639, -0.072061, -0.055186, 0.124355, 0.039531, -0.065518, -0.243759, -0.176338, -0.131076, 0.107494, 0.089606, -0.080818, 0.130316, 0.052086, -0.178656, -0.005524, -0.03144, 0.164446, 0.149186, 0.222667, 0.085314, 0.240314, 0.11085, 0.022059, 0.071891, 0.097509, 0.053629, -0.164517, 0.166661, 0.160109, -0.013543, 0.027761, -0.31206, -0.126291, 0.080317, 0.137376, 0.039221, -0.017019, 0.076685, 0.138103, -0.129401, -0.127392, -0.059419, 0.275581, -0.127449, 0.114192, -0.178949, 0.370485, 0.203122, 0.046526, 0.104126, 0.025453, 0.080911, -0.120268, 0.295467], [0.244942, 0.120911, 0.134601, 0.012384, -0.002585, 0.031952, 0.051413, -0.2835, 0.269456, -0.169045, 0.179901, -0.19303, 0.170202, -0.169975, -0.058133, -0.023705, -0.088081, 0.106504, -0.13683, -0.155565, 0.120602, -0.173169, 0.32598, 0.330588, -0.012214, -0.17594, -0.041834, 0.052865, -0.006149, -0.223836, 0.114605, 0.035993, -0.176827, 0.156225, 0.33914, 0.004623, -0.007433, 0.290531, 0.058917, 0.147882, 0.08603, 0.294349, 0.445568, 0.064586, -0.091884, 0.088559, 0.132667, 0.082431, 0.017904, -0.147449, 0.267395, 0.093357, -0.11598, -0.010942, -0.319813, 0.189947, -0.110267, 0.047114, -0.184614, 0.173628, 0.085939, -0.20615, 0.063021, -0.240244], [0.024844, 0.056663, -0.063771, -0.05109, -0.216327, -0.100549, 0.085756, 0.183779, 0.243234, -0.208804, 0.058773, 0.218995, 0.05561, 0.063729, 0.044003, -0.396002, -0.005843, 0.099684, -0.058258, -0.157457, 0.074454, 0.291891, 0.090914, 0.078548, 0.023365, 0.155303, -0.008547, 0.320496, 0.078208, -0.090463, 0.206594, -0.130038, 0.132766, 0.017018, 0.066923, 0.130794, -0.010089, 0.316955, 0.046909, -0.184328, 0.069071, 0.085515, 0.021514, 0.130507, 0.127512, 0.043952, -0.027316, 0.153868, 0.239252, -0.097063, -0.038758, 0.078196, 0.098916, 0.003301, -0.226978, -0.215281, -0.167509, 0.216627, 0.298851, 0.051336, -0.126651, -0.326616, -0.001703, -0.106272], [0.06945, 0.13855, -0.088453, 0.156182, 0.110392, 0.133439, 0.25674, 0.061257, -0.109008, 0.199057, 0.014842, 0.101117, -0.096307, -0.052966, 0.218972, 0.222845, -0.049657, -0.115815, 0.006782, -0.008617, -0.054497, 0.373643, -0.000318, -0.073905, 0.220153, 0.237622, 0.281939, -0.028489, 0.011578, 0.026985, 0.245579, 0.033818, 0.209803, 0.222546, -0.229577, -0.012252, -0.078935, 0.059645, 0.257158, 0.17447, 0.058385, -0.029171, 0.167998, -0.124733, -0.002035, 0.135504, -0.01725, -0.058324, -0.082037, 0.154517, 0.086451, 0.04002, 0.286916, -0.040085, 0.154958, -0.297301, 0.237587, 0.068961, 0.050297, -0.039842, -0.091079, -0.013073, 0.014832, 0.050052], [-0.038776, -0.197585, 0.172597, -0.021555, -0.197492, 0.039216, -0.483231, 0.089135, 0.116807, -0.013126, -0.260423, 0.093435, -0.13545, -0.001299, 0.152421, 0.113019, -0.092059, -0.110206, -0.339971, -0.081174, -0.20449, -0.102117, -0.155355, -0.307407, -0.041828, -0.066966, 0.058201, 0.068453, 0.269871, -0.134697, -0.03319, -0.294304, -0.071217, 0.048538, -0.157258, 0.01771, 0.025548, -0.304488, -0.392295, 0.162618, -0.264506, 0.16517, -0.154122, -0.072962, -0.06744, -0.088447, -0.303028, -0.074604, -0.020139, 0.03328, -0.0059, -0.169755, -0.055324, -0.109122, -0.207565, -0.069322, -0.283668, -0.362491, -0.271349, -0.245214, -0.036358, -0.041283, -0.182009, -0.139787]], [-0.14137, -0.255279, 0.058235, -0.042183, 0.151271, -0.152009, -0.151308, -0.070754, -0.049444, 0.02917, 0.082997, -0.035413, -0.02031, -0.007755, -0.032002, -0.063883, 0.013623, 0.183177, -0.280158, -0.433887, -0.157526, -0.080967, -0.018276, -0.098751, 0.160305, -0.063043, -0.208735, -0.023915, 0.019602, 0.034214, -0.097517, -0.005809, -0.31906, 0.111468, 0.106452, -0.1184, 0.064489, -0.039667, -0.345466, -0.10472, -0.29405, 0.088166, 0.079708, -0.006813, -0.094281, 0.076514, -0.006566, -0.229074, -0.127288, 0.101839, 0.074768, -0.159724, -0.244346, -0.172271, 0.140316, -0.168252, 0.016287, -0.166961, -0.093617, -0.298205, -0.18127, 0.121285, -0.251202, -0.164121]),
    ([[0.009783, -0.05346, -0.236514, -0.014704, -0.381027, 0.086009, -0.002895, 0.115299, -0.371567, -0.035353, -0.067618, -0.187697, -0.011361, 0.01404, -0.094603, 0.046385, 0.059688, 0.053527, 0.195079, -0.085491, -0.099371, -0.155553, 0.026594, -0.150904, 0.054136, 0.115546, -0.148624, -0.037447, -0.154588, 0.040324, -0.190459, -0.025899], [0.188978, 0.000207, 0.15343, 0.117035, 0.102034, -0.132485, -0.094889, -0.095712, 0.024362, 0.167005, 0.106801, -0.21854, 0.042236, 0.140659, 0.119162, 0.149555, 0.222864, 0.185193, 0.274022, 0.248154, 0.079837, 0.058476, -0.042274, -0.406926, 0.158933, 0.09382, -0.061241, 0.095307, -0.003252, -0.050196, 0.168138, 0.162079], [-0.216693, 0.049888, 0.092882, -0.00274, 0.050674, 0.026792, -0.265156, 0.074588, 0.042179, 0.103695, -0.005483, -0.006537, -0.038239, 0.151747, -0.084503, 0.148454, 0.08872, 0.034728, 0.228904, 0.12116, -0.000447, -0.091152, 0.144058, -0.15421, -0.042579, 0.07442, 0.086861, -0.009343, 0.015215, 0.024249, -0.087156, 0.024958], [-0.356145, -0.017227, 0.075304, -0.007818, 0.024226, -0.05522, 0.023318, -0.026719, -0.100509, -0.124126, -0.000792, 0.004402, -0.098016, -0.027946, -0.729104, -0.189372, 0.063879, -0.169454, 0.130881, -0.045849, 0.035624, 0.055358, -0.102022, 0.144686, -0.173197, -0.177741, 0.002242, -0.191964, -0.018523, 0.004358, -0.011123, -0.260049], [-0.185819, 0.104495, -0.020281, -0.087194, -0.036661, 0.049324, -0.188283, -0.025694, 0.11664, -0.204814, -0.189724, 0.208169, -0.029022, -0.075334, -0.28746, -0.14399, 0.03407, -0.06133, 0.053492, 0.039553, -0.082545, -0.074875, 0.048957, 0.11376, -0.026528, -0.111823, 0.052659, -0.126208, 0.048105, 0.056447, 0.092981, 0.057407], [0.04016, 9e-06, 0.102605, 0.040318, 0.04172, -0.142111, -0.250102, -0.028936, -0.013838, -0.037781, 0.166987, -0.096063, 0.073688, 0.13651, 0.132639, -0.048662, -0.037233, 0.079811, 0.159907, 0.084537, 0.104775, -0.086143, 0.002028, -0.250974, 0.057656, 0.044855, 0.067844, 0.140317, -0.06462, 0.055599, -0.053409, 0.071361], [0.121454, 0.12475, -0.137996, -0.065635, -0.068412, 0.058089, -0.016951, 0.069848, 0.049641, 0.099413, 0.08846, -0.232256, 0.114679, 0.153559, -0.18737, 0.122528, 0.156757, 0.140281, 0.136892, 0.16515, 0.109756, 0.100891, 0.036644, -0.195849, 0.140446, 0.10473, 0.020187, 0.035475, 0.132476, 0.138441, 0.002183, 0.136923], [-0.056291, -0.004091, -0.032617, 0.056484, 0.052186, 0.094651, -0.063343, 0.046747, -0.066581, -0.005605, 0.125544, -0.293861, -0.02194, -0.083596, 0.265095, 0.027528, -0.152396, -0.053854, -0.141747, 0.129045, -0.117275, -0.046458, -0.135676, -0.060668, -0.050157, -0.128788, 0.070927, 0.07448, -0.022076, 0.218696, -0.095467, -0.20827], [0.09137, -0.11085, 0.159964, -0.139683, -0.151786, -0.032634, 0.049286, 0.163039, -0.056743, -0.004981, 0.132083, -0.310687, -0.079758, 0.062752, -0.205463, 0.105724, -0.043728, 0.164588, 0.074626, -0.148618, -0.182678, 0.061683, -0.009476, 0.019017, -0.025296, 0.09436, 0.025622, -0.019682, -0.191513, 0.111463, -0.185255, -0.436562], [0.194626, 0.037491, 0.115665, -0.057296, 0.162435, 0.016957, -0.004076, 0.08803, -0.236109, -0.08215, 0.076356, -0.244239, 0.123995, 0.079505, 0.133961, 0.177602, 0.059666, 0.011903, -0.070705, 0.053712, 0.154624, 0.161919, -0.126975, -0.257804, 0.045887, 0.208183, 0.134139, -0.070754, 0.089281, 0.185897, -0.05496, 0.062031], [0.055958, -0.107226, -0.071258, 0.036438, 0.029157, 0.055778, 0.045196, 0.035599, 0.034177, -0.018451, -0.15103, -0.180332, 0.123487, 0.037879, -0.500552, -0.096467, 0.094551, 0.062908, 0.082445, -0.044247, -0.036168, -0.111075, -0.076754, -0.02734, -0.133913, 0.087906, -0.068933, -0.316058, 0.089386, -0.075638, -0.041244, -0.085282], [0.008905, 0.053485, 0.011298, -0.100673, -0.06756, 0.092177, -0.094662, -0.005274, 0.058423, -0.28661, -0.260088, -0.231408, -0.120472, 0.087609, 0.027821, -0.138112, -0.151256, 0.057597, -0.041986, -0.267748, -0.08473, -0.017021, 0.137022, -0.085279, 0.165637, -0.066617, -0.014767, 0.075087, -0.130176, 0.011455, -0.230574, -0.240547], [0.089613, -0.047187, -0.031897, 0.112069, -0.239696, 0.06554, 0.138061, 0.12659, -0.022964, 0.176437, 0.123886, -0.021993, -0.118538, -0.089679, -0.095127, -0.005907, 0.064834, 0.053679, 0.086616, -0.11752, 0.068463, -0.109704, -0.087074, -0.076311, -0.104082, 0.106035, -0.157886, -0.158705, -0.157571, 0.038339, -0.003303, -0.242951], [-0.038361, 0.047307, 0.052738, -0.085057, -0.258267, 0.008632, 0.058022, -0.018894, -0.156918, -0.04936, 0.0235, -0.398956, -0.193613, -0.166843, -0.242368, -0.003129, -0.116136, -0.16973, -0.151849, 0.012986, 0.06448, 0.051893, -0.0262, -0.037978, 0.078194, -0.022451, 0.057707, 0.007738, -0.107596, -0.03308, 0.028671, -0.21071], [-0.005559, 0.077059, -0.124726, 0.099824, -0.020696, -0.087775, -0.010316, -0.129721, 0.040419, 0.105646, -0.003434, -0.047529, 0.076287, -0.01575, -0.367884, 0.162513, -0.029779, -0.02145, 0.046752, 0.063173, 0.038726, 0.026115, 0.029997, -0.133228, 0.055346, -0.03659, 0.014879, 0.124334, 0.132695, 0.051422, 0.1253, 0.012526], [0.005316, 0.173143, 0.068211, 0.023605, -0.004245, 0.035579, -0.279605, -0.06131, -0.068221, 0.025639, 0.0865, -0.218627, 0.149711, -0.065057, 0.129365, -0.111143, -0.018804, -0.238553, -0.400231, -0.087242, 0.156986, -0.044009, -0.285105, 0.006165, -0.248007, 0.034907, 0.122852, -0.157503, 0.07114, -0.078966, 0.168307, -0.102694], [-0.062301, 0.042282, -0.067081, -0.058576, 0.14748, -0.074511, -0.137265, -0.123995, -0.040039, 0.025551, 0.091004, -0.092486, -0.092113, -0.005681, 0.007124, -0.186075, -0.024879, 0.030515, 0.138478, -0.12418, 0.036289, 0.088475, -0.008408, 0.072501, -0.082745, -0.158969, 0.012986, -0.054305, -0.100563, -0.044011, 0.131883, -0.032228], [-0.03718, -0.027248, -0.038717, 0.003313, -0.151036, 0.163903, -0.183721, -0.000592, 0.205696, -0.250549, -0.018527, 0.304121, -0.176882, -0.293782, -0.112386, 0.135751, -0.035323, 0.020596, 0.042634, -0.126761, 0.060876, -0.011459, -0.007532, 0.00582, -0.002252, -0.006371, -0.117052, -0.031683, -0.150941, -0.05557, -0.087673, -0.237307], [0.200842, 0.007268, -0.018263, -0.049315, -0.082516, 0.041392, -0.067562, 0.057241, -0.006553, 0.071681, 0.088993, -0.305103, 0.008795, 0.090039, -0.17218, -0.031818, 0.074322, 0.034513, 0.163533, -0.069564, 0.006288, 0.090635, 0.140097, -0.053132, 0.203647, -0.044166, 0.018732, 0.064543, -0.017017, 0.09625, 0.226817, 0.143383], [0.150602, -0.177467, -0.087948, -0.192552, -0.172089, 0.034662, 0.022637, 0.210749, -0.015858, 0.002127, 0.180347, -0.471016, -0.161196, 0.359517, -0.14056, -0.048314, 0.021472, -0.052444, -0.01107, 0.095917, -0.15899, 0.008812, 0.034099, 0.275512, 0.125144, 0.003397, -0.116075, 0.261521, -0.109606, 0.452727, -0.112412, 0.140794], [0.187085, 0.017393, -0.199276, -0.109879, -0.351513, 0.102612, 0.069436, 0.086503, 0.028273, 0.165247, 0.05039, 0.155151, -0.001197, -0.115604, 0.13243, 0.153038, 0.164144, 0.14846, 0.076965, -0.149169, -0.102652, -0.203102, 0.117816, 0.151406, -0.080256, 0.011494, -0.125381, -0.130139, -0.051481, 0.095253, -0.070128, 0.067475], [0.036848, -0.064179, -0.048882, 0.015035, -0.109309, 0.108443, -0.138666, -0.169053, 0.064528, -0.0353, 0.116685, 0.136976, 0.02761, -0.163591, -0.006795, -0.27558, 0.01391, 0.08123, 0.022779, 0.203579, 0.00813, -0.054444, -0.011044, 0.167697, -0.084986, -0.036778, 0.09869, -0.196438, 0.011292, -0.081517, 0.081414, 0.102853], [-0.010739, -0.12162, 0.1019, -0.015024, 0.019938, 0.237752, 0.242517, 0.138688, 0.05768, -0.134063, 0.07662, -0.530081, 0.003558, 0.148279, -0.137103, 0.136099, -0.033446, 0.185401, -0.010818, 0.140733, 0.08984, -0.015736, 0.133119, -0.06014, 0.107915, 0.196399, -0.01278, -0.01162, 0.090013, 0.070713, 0.070637, -0.111471], [0.046871, 0.012405, -0.013755, -0.112408, 0.006652, -0.076274, -0.005596, 0.14843, -0.230517, -0.179935, -0.054422, -0.352327, -0.094514, 0.17811, -0.286234, 0.026537, -0.025108, 0.158196, 0.108364, -0.195358, 0.014679, 0.158378, 0.056095, -0.188592, 0.083999, 0.094037, -0.07122, 0.157754, -0.0424, 0.13686, 0.123985, -0.237286], [-0.022106, 0.168073, -0.078666, 0.12517, -0.025127, -0.0308, -0.187136, -0.077102, -0.026972, -0.034706, 0.093269, 0.112376, 0.096289, -0.08031, -0.152925, -0.018779, -0.157974, 0.01366, 0.084335, -0.09819, 0.040092, -0.000458, -0.114129, -0.190017, 0.115065, 0.100081, 0.189396, 0.005846, 0.109155, 0.062863, 0.07194, 0.112419], [0.097392, 0.076432, 0.109604, 0.066977, 0.109191, -0.119565, -0.129736, -0.051568, -0.057382, 0.113281, 0.287376, 0.15126, 0.210338, -0.238442, 0.081411, 0.004881, 0.066928, -0.196087, -0.003798, 0.091029, 0.066108, 0.167552, -0.06094, -0.266956, -0.190047, -0.114859, 0.199636, 0.158927, 0.070871, -0.025896, 0.096138, 0.271225], [0.01016, 0.106191, 0.131655, -0.014382, -0.053199, -0.045152, 0.082197, -0.182568, -0.060322, 0.069782, 0.115392, -0.075048, 0.211741, -0.069127, -0.023649, 0.063629, -0.085574, 0.114127, 0.151628, 0.091588, 0.180103, 0.072362, -0.094029, -0.227675, 0.12193, -0.108261, -0.052439, -0.037565, 0.126941, -0.319683, 0.20169, 0.176587], [-0.228431, -0.062738, -0.017139, -0.019348, 0.075875, 0.048361, -0.238561, -0.020608, -0.076012, 0.087023, -0.003049, -0.204469, 0.003095, 0.030021, -0.08284, -0.260207, -0.018864, 0.042843, 0.034956, -0.087515, -0.039495, -0.071157, 0.119808, 0.038045, -0.061345, -0.01918, -0.149077, -0.192579, -0.027623, -0.468928, 0.072807, -0.121342], [-0.2634, 0.018639, 0.117261, -0.12301, 0.045349, -0.092864, -0.162612, 0.029565, 0.132591, -0.134637, -0.137149, -0.07261, 0.062588, -0.439755, 0.093855, -0.052034, -0.03961, -0.062595, -0.243178, -0.075837, 0.010641, -0.007762, -0.040314, -0.024105, -0.355392, -0.081637, -0.018582, -0.219487, -0.017698, -0.433718, -0.1418, -0.435461], [0.081451, 0.119816, 0.049027, 0.037624, 0.049081, -0.072955, -0.324619, 0.005262, 0.055777, 0.076537, -0.103835, 0.122641, 0.038712, -0.009097, -0.071397, -0.183997, -0.188404, -0.143977, -0.15239, -0.047399, 0.150355, 0.142429, -0.089194, 0.030907, -0.067638, -0.031635, -0.026473, 0.075509, 0.142506, 0.117107, 0.122926, -0.035347], [0.060414, 0.027433, 0.092046, 0.040695, 0.07071, 0.025278, -0.205148, 0.0514, -0.266095, 0.161861, -0.041016, -0.372986, 0.072788, 0.143871, -0.130668, 0.201671, -0.015951, 0.111632, -0.018625, 0.032121, 0.158237, 0.065962, -0.08466, -0.224503, 0.121048, 0.171387, -0.052451, 0.026085, -0.087823, 0.160659, 0.1088, -0.031547], [0.127863, 0.132122, -0.111308, -0.05661, 0.077782, 0.042247, -0.16848, -0.059621, -0.021653, 0.111452, -0.099583, -0.126836, -0.046065, -0.002886, 0.148583, -0.059962, 0.118272, -0.081487, 0.160459, 0.038842, 0.147509, 0.137163, 0.006809, 0.371915, -0.14434, -0.127226, 0.111743, 0.012683, -0.000396, 0.06054, 0.025571, 0.043863], [-0.07924, -0.067142, 0.018668, 0.056266, -0.098486, -0.112143, 0.062355, -0.030657, -0.198549, -0.088401, -0.166555, -0.027952, -0.025148, -0.153519, 0.209495, -0.029472, -0.14007, -0.102264, -0.108787, 0.159576, -0.042709, 0.022916, -0.184789, 0.162127, -0.159529, -0.189828, -0.036571, -0.091042, 0.07069, -0.130002, 0.065211, 0.31716], [-0.022406, 0.01354, 0.117185, 0.049141, 0.109748, 0.060819, -0.157565, 0.112627, 0.003474, 0.012118, -0.030299, -0.235092, 0.03796, -0.093865, -0.275591, 0.125009, -0.068979, 0.07569, -0.097563, -0.062968, -0.046565, -0.053833, -0.00814, -0.008819, -0.049315, 0.110799, 0.130051, 0.02629, 0.08769, 0.004982, 0.136718, -0.107016], [0.086001, -0.054041, -0.114299, -0.106109, -0.024132, -0.001591, 0.175887, 0.180175, -0.147482, 0.049752, -0.158748, -0.141922, 0.00532, -0.079841, -0.149907, -0.112893, 0.112764, 0.013352, -0.123284, -0.13271, 0.016992, 0.126491, 0.049699, 0.084666, -0.168645, -0.062525, 0.022314, -0.042395, 0.018789, -0.129632, 0.137559, -0.056058], [-0.323529, 0.147864, 0.076041, -0.065349, -0.029495, -0.273923, -0.125345, -0.143481, -0.252341, 0.100788, -0.069541, -0.67445, 0.067251, -0.049301, -0.25041, -0.345713, -0.129773, -0.277713, -0.184456, 0.049819, 0.010078, 0.010232, -0.108735, -0.061571, -0.085638, -0.185063, 0.018107, -0.155561, 0.090762, -0.157961, 0.083538, -0.07088], [-0.149918, 0.184202, 0.147814, -0.003798, -0.019666, 0.016575, 0.212241, 0.05626, -0.215536, 0.037043, 0.026562, 0.049305, 0.158405, -0.126186, 0.071244, 0.019678, 0.064792, -0.252268, -0.090373, 0.03093, 0.149652, 0.140844, -0.05705, 0.255816, -0.114722, -0.182196, 0.066157, -0.067288, 0.106503, -0.044902, 0.181129, 0.062124], [0.059091, 0.160162, -0.271965, -0.083026, -0.116914, 0.089703, 0.191843, 0.166671, -0.103997, 0.107243, 0.215701, -0.056712, 0.033685, 0.164868, -0.019953, 0.170406, -0.062813, 0.15738, 0.111812, 0.09161, 0.039558, 0.055443, 0.052014, -0.139789, 0.053289, 0.087267, 0.019159, -0.001756, 0.04021, -0.072873, 0.030311, 0.113609], [0.120676, 0.187167, -0.1628, 0.107499, 0.234834, 0.064652, 0.104268, 0.016578, 0.079822, 0.059711, -0.168665, -0.011662, 0.15177, 0.029552, 0.268664, -0.048406, 0.01963, 0.086749, -0.015317, 0.189829, 0.053158, 0.195373, 0.144984, -0.007393, -0.06901, 0.046739, 0.119931, -0.084105, 0.093667, 0.035074, 0.180139, 0.449089], [-0.07354, -0.005212, 0.050212, -0.065281, -0.032323, 0.029332, -0.248524, -0.095373, 0.205187, -0.222181, -0.251942, 0.259527, -0.012257, -0.000392, 0.112461, 0.140503, -0.057277, 0.005234, -0.114067, -0.228487, -0.116294, -0.13453, -0.092833, 0.078859, 0.127992, 0.048412, -0.125651, 0.268356, -0.158847, 0.207212, -0.149269, -0.088253], [0.153487, -0.076811, 0.032215, -0.117372, -0.139744, -0.013446, 0.118839, 0.109425, -0.043301, 0.001105, -0.096582, -0.171434, -0.111941, 0.110797, -0.004412, 0.222123, -0.001491, 0.091002, 0.104759, -0.002981, 0.025815, -0.134509, 0.15153, 0.044301, -0.050121, 0.13843, -0.045573, 0.020526, -0.112835, 0.113357, -0.001335, -0.222305], [0.155784, -0.216148, 0.09323, -0.000902, -0.081806, 0.01821, -0.054501, 0.030857, 0.024638, -0.370302, -0.315726, 0.178533, -0.205698, 0.180423, -0.386114, -0.020526, -0.021763, 0.076345, 0.066029, -0.329036, 0.019669, 0.093793, -0.031122, -0.164101, 0.047698, -0.067518, 0.034011, 0.189418, -0.091096, 0.066856, -0.101239, -0.319567], [-0.121751, -0.032992, -0.010577, 0.078244, -0.262998, 0.105266, 0.071463, 0.136552, 0.106817, -0.216437, -0.05541, 0.006236, -0.104377, 0.083559, 0.22088, 0.057259, -0.079379, 0.081975, -0.070558, -0.012892, -0.077696, 0.03883, 0.022277, 0.160659, 0.001056, 0.097758, 0.102733, 0.089999, -0.119658, 0.010308, -0.123909, -0.009055], [-0.120519, -0.133474, 0.078366, 0.067874, 0.029543, -0.110485, -0.001894, -0.119773, -0.320662, 0.047223, 0.061217, -0.513284, -0.059462, -0.210741, 0.042857, -0.080955, 0.009005, -0.227091, -0.175595, 0.078126, -0.030496, 0.132098, 0.032005, -0.00764, -0.156394, 0.065255, 0.065192, -0.207711, -0.021788, -0.229058, -0.097986, 0.026341], [-0.093976, 0.139071, -0.044017, -0.07219, 0.076585, -0.038705, -0.018657, 0.00907, 0.062057, 0.170981, 0.108765, -0.019586, -0.134273, -0.014849, -0.192535, -0.023707, -0.196013, -0.052353, -0.095661, 0.107508, -0.003277, -0.031194, -0.008864, 0.121207, -0.061256, -0.212783, -0.027831, -0.082086, 0.082565, 0.116737, 0.139931, 0.036896], [-0.210305, 0.095535, 0.047023, 0.083078, 0.013775, -0.067785, -0.10893, -0.06275, -0.097888, 0.126006, 0.023352, -0.182849, 0.04416, 0.019099, -0.3603, -0.139567, -0.135149, 0.116051, 0.151123, -0.047153, 0.067902, 0.001896, -0.02777, 0.249737, 0.004196, 0.031764, 0.064571, -0.078392, 0.096168, -0.513219, -0.052339, 0.038732], [0.043492, -0.001639, -0.06527, -0.14144, -0.157658, 0.076556, -0.064055, 0.052751, 0.035304, -0.216127, -0.119406, 0.248158, -0.119184, 0.227188, 0.029472, 0.051022, 0.110007, 0.083897, 0.164154, -0.168383, -0.070973, 0.085119, -0.115503, 0.120424, 0.095099, 0.138242, -0.199876, 0.097315, -0.161564, 0.114766, 0.066959, -0.065096], [0.041338, -0.082048, -0.052756, -0.07226, 0.135039, 0.016063, -0.028913, 0.151231, 0.213854, 0.135212, -0.052827, 0.043914, -0.064335, -0.068454, -0.095859, -0.037935, 0.224716, 0.071801, 0.102552, -0.045652, -0.085687, 0.024634, -0.02485, -0.297739, -0.095437, 0.273447, 0.156914, 0.018488, -0.045115, -0.09789, 0.099235, -0.101873], [-0.205965, 0.099459, -0.165495, -0.004163, -0.081217, -0.077653, -0.025874, -0.145175, -0.216686, 0.203566, 0.148323, 0.078429, 0.081871, -0.180915, 0.124143, 0.07881, -0.028941, -0.097975, 0.074074, -0.06975, -0.188126, 0.157871, -0.14468, -0.14039, 0.104292, 0.150925, 0.084911, -0.171722, -0.140959, -0.235216, -0.00403, -0.093742], [0.011421, 0.086872, 0.135404, 0.130202, 0.019967, 0.031458, 0.166628, -0.064126, -0.181428, 0.065963, -0.106935, -0.077157, 0.122018, -0.089237, 0.164381, 0.078097, 0.180319, -0.155976, -0.177028, 0.076007, 0.101006, 0.180588, -0.048275, 0.057777, 0.031905, 0.062702, 0.136708, -0.014211, 0.192682, 0.029122, 0.034407, -0.087183], [0.060367, -0.037414, -0.078023, 0.107369, 0.08252, 0.117308, -0.073839, -0.087414, -0.165358, -0.026669, -0.354496, -0.181184, 0.032876, -0.042696, -0.09412, -0.00502, 0.116229, 0.12028, 0.086413, -0.216388, -0.064179, -0.023162, 0.14574, -0.385021, 0.106495, 0.104508, -0.016486, -0.034613, 0.159306, -0.074438, -0.047408, -0.008388], [-0.019302, 0.082871, -0.187579, 0.112118, -0.171735, 0.047514, -0.028052, -0.016643, -0.221075, 0.125748, 0.100495, -0.256066, -0.110939, 0.112763, 0.044971, -0.009057, 0.123188, 0.145867, 0.003298, -0.038289, -0.117461, -0.152876, -0.082503, 0.087228, 0.056231, 0.056194, 0.038083, -0.008462, -0.098578, -0.040366, 0.014121, 0.184887], [0.008627, 0.142248, 0.202078, 0.012571, 0.140197, -0.096019, -0.072937, -0.054554, -0.00307, 0.199136, 0.239582, -0.120053, 0.026313, 0.01133, 0.082421, -0.200002, 0.104166, -0.030613, 0.086361, 0.150337, 0.140998, 0.05573, 0.054724, -0.231761, -0.101837, -0.209214, 0.048753, 0.028147, 0.116227, -0.046671, 0.214829, 0.217595], [0.313252, -0.152724, -0.029492, -0.028047, -0.035478, 0.073446, -0.189594, 0.1004, -0.008394, -0.204853, -0.169136, -0.175286, -0.135493, 0.114144, 0.010879, 0.052117, 0.1972, -0.051809, 0.129886, -0.030887, 0.061737, -0.025762, -0.188781, -0.031088, 0.104547, 0.065601, -0.172547, 0.069166, -0.053874, 0.331163, 0.026854, -0.354912], [-0.080041, 0.071394, -0.027102, -0.054478, 0.073956, -0.154662, -0.061765, -0.103126, 0.159412, -0.024849, 0.114273, 0.189057, 0.077093, 0.00075, 0.102483, -0.030407, -0.025805, -0.009381, -0.13629, 0.166369, 0.141372, 0.054822, -0.003541, -0.144688, -0.158734, 0.011872, -0.016847, -0.003636, 0.060601, -0.188662, 0.071941, 0.16058], [-0.119351, -0.054652, -0.072994, -0.040097, -0.09048, -0.100177, -0.341894, -0.102264, -0.04086, -0.092646, -0.13887, 0.070846, -0.191787, 0.113828, -0.340022, -0.196322, -0.105273, -0.071203, 0.232212, -0.387632, 0.070698, 0.028159, 0.023061, 0.173689, -0.051876, -0.181153, 0.113049, 0.044978, -0.061487, 0.102388, -0.04332, -0.384842], [-0.3083, 0.188182, -0.056374, 0.103087, -0.246589, -0.1378, 0.00985, -0.011174, -0.075358, 0.003845, 0.162575, -0.234363, 0.18959, -0.033776, -0.208121, 0.008114, -0.129409, -0.271959, 0.035829, 0.077909, -0.025231, 0.06944, -0.113028, -0.156644, -0.175201, -0.055095, -0.055717, -0.078946, 0.05705, -0.022927, 0.104204, 0.283513], [0.070263, 0.155925, -0.034806, 0.048482, 0.329538, -0.038473, 0.056585, -0.036101, 0.014094, 0.02088, -0.206932, -0.088856, -0.059807, 0.12404, -0.098465, 0.045915, 0.180616, 0.131977, -0.041996, -0.000227, 0.134618, 0.084304, 0.051894, -0.317425, 0.014752, 0.093296, -0.047115, 0.106285, -0.018717, -0.032764, 0.092083, 0.153933], [-0.155738, 0.084784, -0.104889, -0.114554, 0.04758, 0.04579, 0.004066, -0.090811, -0.152596, 0.15453, -0.075628, -0.156977, -0.082974, 0.069165, 0.336705, -0.140245, -0.121161, -0.061797, 0.001386, -0.026072, 0.049237, 0.117174, -0.098053, 0.004485, 0.078268, -0.089415, 0.048873, 0.006611, -0.057254, -0.240931, 0.010544, 0.136009], [0.15656, 0.156386, 0.117633, -0.037409, -0.086976, 0.121641, 0.135845, 0.049392, -0.13243, 0.168662, 0.015759, 0.01286, -0.145604, 0.211038, 0.053237, 0.105154, 0.081447, 0.099743, 0.003508, 0.002699, 0.010033, 0.092585, -0.016744, -0.271958, 0.159967, 0.045957, -0.010847, 0.043347, -0.107077, 0.157969, 0.025838, -0.083733], [0.135954, -0.026852, 0.194091, -0.077122, 0.111296, 0.084679, -0.144932, 0.081728, -0.193685, 0.198836, -0.003528, -0.19645, 0.206301, 0.139982, -0.414167, -0.055267, 0.029267, 0.253314, 0.183978, 0.099587, 0.023778, 0.091124, -0.004248, -0.221278, 0.224479, -0.13145, 0.049415, -0.030538, 0.122379, -0.020771, 0.067843, 0.057573], [-0.194375, -0.033333, 0.062814, 0.022368, -0.12878, -0.050943, 0.059628, 0.111296, -0.071576, -0.045103, -0.045242, -0.118917, -0.071297, -0.079151, -0.554329, -0.081218, -0.112635, -0.141873, 0.040477, -0.007547, 0.021819, 0.081022, -0.011161, 0.031554, -0.109074, 0.076117, -0.036598, 0.016705, 0.034938, -0.068743, -0.102232, 0.098946], [0.147994, -0.086755, -0.142845, 0.024542, -0.083119, 0.019916, 0.115326, 0.071808, 0.006545, -0.002745, 0.032696, -0.298316, 0.027403, -0.081008, 0.180331, -0.054564, -0.013148, 0.111533, -0.073953, 0.058346, -0.108219, -0.101998, 0.167189, -0.203077, 0.056761, 0.11442, 0.020816, -0.106797, 0.020601, 0.102085, -0.02887, 0.023019], [0.078665, 0.0549, 0.159134, -0.040176, -0.022482, 0.036662, 0.190333, 0.048745, -0.412844, 0.136985, 0.189408, -0.115516, 0.081588, 0.154223, 0.220743, -0.056069, 0.135504, -0.024683, 0.1241, 0.133581, 0.0262, 0.01825, -0.062517, -0.020614, 0.15474, 0.093839, 0.048216, -0.187071, 0.087769, -0.023701, 0.086535, -0.119867]], [-0.200958, 0.129185, 0.085137, 0.100588, 0.06518, 0.04779, -0.02812, 0.07965, 0.088847, -0.213816, -0.072072, -0.049853, 0.023324, -0.011829, -0.216714, 0.097367, 0.100185, 0.020107, -0.158751, -0.085394, 0.103651, 0.06393, 0.058665, -0.075605, -0.16967, 0.09853, 0.090712, -0.023467, -0.058589, -0.234862, 0.08285, -0.164634]),
    ([[0.270608], [-0.154747], [-0.104393], [-0.007923], [-0.14075], [0.073284], [0.221767], [0.154782], [0.176027], [-0.285605], [-0.205011], [0.243705], [-0.090559], [0.14411], [-0.306025], [0.211798], [0.150001], [0.221132], [0.136333], [-0.249258], [-0.058903], [-0.090972], [0.063765], [0.153784], [0.175591], [0.083074], [-0.044921], [0.080643], [-0.057408], [0.216327], [-0.14407], [-0.199406]], [0.099141]),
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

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
SEQ_WI = [[-0.718878, 0.512894, -0.048272, -0.24591, 0.323305, -0.05158, 0.095251, -0.785283, -0.066926, 0.087022, -1.012904, 0.045917, -0.578641, -0.311146, -0.453668, 0.1804, -0.017566, -0.153949, 0.116769, 0.359773, -0.332264, 0.127197, -0.384966, -0.078568, 0.072993, -0.119621, 0.244028, 0.138338, 0.205458, -0.012687, -0.044967, -0.134917, 0.132365, -0.02353, 0.017625, 0.126526, -0.004397, -0.173779, -0.215755, 0.14744, -0.141949, -0.042093, 0.31835, -0.053163, 0.405316, -0.157838, -0.205182, 0.039718], [0.179855, 0.212829, -0.078492, 0.092379, 0.091621, 0.230452, -0.225236, 0.296996, 0.29278, -0.174488, 0.330137, 0.397162, -0.005979, -0.070908, 0.048764, 0.044433, -0.349278, 0.459182, 0.152338, -0.455532, -0.085312, -0.115406, 0.190349, 0.01246, -0.193536, 0.087038, 0.065603, -0.352225, 0.188422, -0.012995, -0.074429, -0.45764, 0.179039, -0.237992, 0.085473, 0.108773, 0.105162, 0.022387, -0.220801, 0.061756, 0.101138, 0.230407, 0.02643, -0.106833, 0.031936, 0.331101, -0.195939, 0.229696], [0.019778, 0.010355, 0.210902, -0.378834, -0.206799, -0.410793, -0.298189, 0.26385, 0.001818, -0.457497, -0.314979, -0.038481, 0.381729, -0.108591, -0.057147, -0.258708, -0.145247, 0.05526, -0.200388, 0.196736, 0.063901, -0.285773, -0.212647, -0.127878, 0.05419, -0.302605, 0.249085, 0.97466, -0.0118, -0.050239, -0.504206, 0.153849, -0.242484, 0.496828, -0.059345, 0.234483, -0.188976, 0.179024, 0.154804, 0.138463, 0.01679, 0.273904, 0.479378, 0.223997, -0.142826, -0.066185, 0.106887, -0.050066], [-0.105894, 0.181509, 0.140556, 0.247067, -0.0841, -0.062553, -0.524792, 0.306617, 0.234286, -0.155409, -0.056235, -0.134875, 0.099987, 0.026066, -0.191855, 0.059176, -0.132431, -0.02948, 0.003855, -0.052462, 0.230934, 0.096036, -0.056064, 0.323235, 0.424952, -0.004197, -0.217563, 0.126323, -0.171726, 0.136065, -0.290926, -0.200736, -0.151273, 0.236999, 0.156768, -0.013891, 0.169679, -0.281763, -0.105862, 0.374208, -0.14895, -0.172344, 0.125532, 0.220375, 0.197674, 0.116174, -0.039175, 0.019656], [-0.118298, 0.555723, -0.207784, -0.525877, -0.011386, 0.049457, 0.209516, 0.306322, -0.77177, 0.262714, -0.155348, 0.250571, -0.452096, -0.399002, -0.195832, -0.155916, -0.342319, 0.271248, 0.156137, 0.23147, -0.230856, -0.068845, -0.206411, 0.337741, -0.04693, -0.040793, -0.063781, -0.134861, 0.122865, -0.095546, -0.081783, -0.635251, 0.496222, -0.209092, 0.125245, 0.234582, -0.079851, 0.111334, -0.255843, -0.189315, -0.172254, 0.023348, -0.137456, -0.084772, -0.167719, -0.739469, -0.028259, 0.531739], [-0.30732, -0.533652, 0.337033, 0.088824, -0.50431, -0.020757, 0.28338, -1.843938, -0.213093, -0.437127, -0.279862, 0.131113, 0.190907, -0.365859, 0.259349, -0.441545, 0.175406, -0.300544, 0.006491, 0.046238, 0.42496, 0.099367, -0.562346, -0.437778, -0.085935, -0.013379, 0.043577, -0.373321, 0.048205, -0.157562, -0.450533, 0.712744, 0.09399, 0.574024, -0.23553, 0.020303, 0.007003, -0.22025, -0.629855, 1.360638, 0.163359, -0.25159, 0.020369, -0.354707, -0.098414, 0.070399, 0.173393, -0.214046], [0.038042, 0.227544, 0.176823, -0.225583, 0.402345, 0.573743, -0.250438, 0.047172, 0.048084, 0.323325, 0.221302, -0.055473, -0.062389, 0.145179, 0.211177, -0.057083, -0.496711, 0.432578, -0.446004, -0.025364, -0.193365, -0.185632, 0.351094, 0.356522, 0.389506, 0.059717, 0.03972, -0.215772, 0.001471, 0.216682, 0.143635, 0.574822, 0.307006, 0.069005, -0.466326, 0.251429, -0.021585, 0.117853, 0.045723, -0.198717, -0.426528, -0.062421, 0.379648, -0.063855, -0.28465, 0.152018, 0.080188, -0.135322], [-0.161536, -0.448541, 0.340422, -0.219024, 0.378717, 0.258653, -0.259161, 0.020715, -0.118004, 0.252136, -0.294265, 0.212159, -0.225965, 0.081656, 0.18563, 0.092048, -0.147666, 0.24022, -0.222368, -0.025687, -0.082594, -0.108859, 0.214009, 0.100696, 0.348393, 0.079806, -0.289814, 0.203657, -0.072991, 0.125676, 0.138852, 0.187517, 0.052634, 0.124701, -0.368777, -0.118985, -0.02975, -0.191601, 0.249866, -0.066842, -0.234838, 0.118816, 0.190916, -0.081657, 0.065082, -0.122618, -0.122838, 0.047943], [0.13088, -0.290232, 0.071663, -0.287511, 0.195973, 0.536557, -0.005622, 0.061887, -0.166401, -0.105615, 0.464573, -0.065443, -0.048579, 0.225397, 0.196277, 0.068499, 0.037858, 0.096787, -0.472387, 0.240367, 0.012543, -0.301263, 0.488406, -0.24672, 0.062274, 0.107431, -0.322682, -0.231621, 0.344792, 0.085764, 0.19388, 0.325357, 0.170663, -0.177839, -0.093712, -0.023289, -0.055936, 0.152264, 0.139023, -0.169587, 0.235118, 0.244484, -0.147582, 0.055267, 0.002795, 0.296955, -0.008144, -0.078587], [-0.519809, 0.444952, -0.325769, 0.20812, -0.011374, -0.080345, -0.498893, 0.038813, -0.377893, 0.485273, -0.028096, -0.103285, 0.154737, 0.535065, -0.285881, 0.202312, 0.13028, 0.009683, -0.004884, 0.364239, -0.371038, 0.221919, -0.63211, -0.068172, 0.205329, -0.07094, -0.069152, 0.432881, 0.126054, 0.199009, 0.336469, -0.151685, -0.130517, -0.070114, 0.212716, 0.319334, -0.151441, -0.23563, -0.008889, 0.146807, -0.435643, -0.349585, -0.186016, -0.295358, 0.065193, -0.036724, -0.206391, -0.181318], [-0.380282, 0.232659, 0.154603, -0.012294, -0.129439, 0.08631, -0.145832, 0.128775, -0.231331, 0.03088, -0.359332, 0.196733, -0.308826, -0.411643, 0.24772, 0.202292, -0.003636, -0.037904, -0.063698, 0.129049, 0.021902, -0.151621, -0.145873, -0.052263, 0.20196, 0.186234, -0.24171, -0.139862, -0.23233, -0.074108, 0.208308, -0.001024, 0.10748, -0.036419, -0.09087, -0.144926, 0.274841, -0.069053, -0.050853, 0.223212, 0.068172, -0.031974, 0.071868, 0.095301, -0.1561, -0.013718, -0.147125, -0.084063], [-0.436009, 0.020065, -0.023157, 0.094536, 0.175874, -0.144308, -0.278666, -0.198127, -0.332669, -0.025618, -0.30475, -0.255205, -0.247969, -0.24512, 0.096542, 0.208092, 0.198903, -0.009779, -0.467137, 0.064044, -0.041958, 0.246458, -0.254601, 0.009129, 0.080296, 0.28081, 0.306794, -0.512231, 0.071695, -0.181829, -0.117613, -0.232018, 0.087272, -0.077815, -0.172768, 0.105333, -0.044331, -0.288116, 0.477621, 0.143068, 0.224084, -0.077677, 0.097374, -0.177196, 0.05178, 0.128064, 0.189539, 0.123073], [-0.099358, 0.29563, -0.059624, 0.24086, 0.139037, -0.048251, -1.5e-05, 0.298946, 0.040225, -0.70659, 0.273935, 0.110137, 0.0464, -0.457111, 0.075663, 0.008908, 0.119201, 0.00586, 0.477174, 0.001846, -0.052101, -0.264703, 0.217839, -0.291387, 0.013829, -0.302049, -0.322171, 0.045333, -0.090951, 0.047921, 0.49797, 0.113242, -0.029335, 0.009735, 0.086954, -0.32348, 0.096622, -0.231692, -0.208501, 0.19573, -0.032226, 0.125401, -0.031899, 0.141658, 0.067819, 0.060824, -0.348542, -0.044914]]
SEQ_BI = [0.03618, 0.128271, 0.098671, 0.241905, 0.573288, 0.110363, -0.030097, -0.027607, -0.280888, 0.231206, -0.293317, 0.167464, 0.263249, 0.306448, 0.161967, 0.23539, 0.67858, 0.664081, 0.152119, 0.614593, 0.644736, 0.394253, 0.845819, 0.410963, 0.580932, 0.719363, 0.28318, 0.265252, 0.69321, 0.704956, 0.530125, 0.808333, 0.130714, 0.146521, 0.270929, 0.046326, 0.06606, -0.267968, 0.047309, -0.33106, -0.179323, -0.05616, -0.349848, -0.138126, -0.39258, 0.287884, 0.469745, 0.190325]
SEQ_WH = [[-0.081155, -0.009025, -0.037226, -0.57051, 0.437041, -0.419381, 0.357331, 0.112791, -0.48697, -0.450256, -0.110625, -0.216554, -0.010645, -0.38688, 0.381165, 0.086929, 0.596103, -0.649088, 0.24855, -0.052094, 0.532607, 0.088893, 0.679456, -0.824763, -0.112985, -0.165883, 0.239592, 0.18149, 0.246882, 0.370865, 0.132789, -0.32839, 0.307144, -0.308297, 0.178428, -0.101758, -0.174294, 0.277586, 0.058826, -0.383801, -0.531895, 0.072628, 0.523014, -0.066495, -0.39652, -0.408806, 0.340996, 0.214985], [-0.558788, 0.04508, 0.245206, -0.017766, -0.067531, 0.195599, -0.448348, -0.142155, 0.214177, -0.034409, -0.228917, 0.467816, 0.108877, -0.495255, 0.56423, 0.062239, -0.07218, 0.137047, -0.269224, -0.361129, -0.536342, -0.206883, -0.029223, -0.106561, 0.322151, -0.270116, -0.173803, 0.108036, 0.298935, -0.36897, -0.140571, 0.065035, -0.089187, 0.323604, 0.11565, -0.104514, 0.426467, -0.146094, 0.29132, 0.220097, 0.159631, 0.392146, -0.023762, -0.363174, 0.00932, -0.378703, 0.102773, 0.141535], [-0.436985, -0.318256, -0.106479, 0.197906, -0.123768, -0.074204, -0.010243, -0.375806, -0.131557, 0.151804, 0.031683, -0.055662, -0.029596, 0.277313, -0.308683, -0.162448, 0.198565, 0.173003, -0.563189, 1.358382, 0.224561, -0.217163, 0.387971, 0.755225, -0.325996, -0.422944, 0.212456, 0.271614, -0.331824, 0.303814, 0.236219, -0.417797, 0.225989, -0.383752, -0.04053, 0.313769, 0.184774, -0.048725, -0.80624, -0.207949, -0.14554, -0.048347, -0.243456, -0.143989, 0.127073, 0.167238, 0.077615, 0.147501], [0.168012, -0.257861, 0.235471, 0.46836, -0.051446, 0.148576, 0.484961, -0.123622, -0.103829, 0.272709, 0.176006, -0.325163, -0.216594, 0.457238, -0.582093, 0.220578, -0.065616, 0.170809, 0.070866, 0.277859, 0.409933, 0.141018, -0.187291, -0.081778, 0.244975, 0.036133, 0.236826, 0.243903, -0.177803, 0.028619, 0.345305, -0.006687, -0.352095, -0.11669, 0.130066, -0.02752, 0.29128, -0.224425, -0.14647, -0.175887, 0.285986, -0.067307, -0.032384, -0.091268, 0.198013, 0.064169, 0.348476, -0.188549], [-0.350714, -0.080429, 0.402648, -0.008422, 0.197166, 0.150879, -0.155156, 0.112691, -0.019778, 0.045739, -0.178431, 0.094781, 0.070363, -0.865355, -0.122593, 0.582592, -0.345002, 0.210111, -0.780117, -0.426356, -0.283124, -0.075558, 0.087882, 0.524261, -0.014148, -0.725942, -0.246209, 0.096042, 0.009738, 0.037875, -0.209632, 0.550599, -0.229575, 0.690786, 0.019591, -0.304316, 0.303354, -0.511892, -0.039104, -0.077602, -0.220197, 0.250234, -0.105098, -0.293048, 0.086658, -0.192974, 0.206166, 0.524508], [0.322337, -0.502341, 0.145886, -0.274772, -0.122194, -0.394867, 0.274823, -0.066833, 0.052755, -0.295023, 0.054374, -0.095981, 0.110738, 0.008367, 0.407562, -0.671317, -0.049733, -0.83791, -0.376012, -0.649771, -0.413043, -0.231378, -0.515745, -0.316092, -1.002745, -0.272165, 0.009027, -0.196256, -0.793611, -0.287884, -0.328049, -0.530832, 0.281622, 0.159552, 0.166923, -0.142802, -0.30564, 0.077992, 0.424973, 0.399688, -0.01385, -0.125779, 0.125743, 0.041257, 0.104023, -0.423636, -0.197218, 0.24537], [0.205783, -0.266589, -0.149933, -0.275136, -0.139164, -0.287121, -0.346787, -0.194225, -0.171488, 0.546998, -0.002178, 0.044095, 0.020459, -0.133872, 0.158905, -0.257287, 0.132046, -0.320696, -0.338054, -0.096578, 0.150359, 0.137194, -0.209366, -0.333269, -0.133976, 0.142115, 0.314186, -0.238454, -0.656323, -0.052883, -0.684625, -0.216183, 0.101051, -0.269847, -0.162647, -0.22461, -0.003833, 0.441504, 0.033525, 0.083815, -0.105961, 0.243269, 0.07953, 0.389232, 0.248827, -0.202962, -0.072984, 0.359863], [0.197593, 0.039529, 0.230821, -0.154053, -0.154219, -0.067774, -0.515848, -0.225009, 0.261966, -0.035178, 0.183811, 0.271674, 0.10591, -0.108222, -0.016952, 0.255817, -1.120364, -0.484034, -0.391936, -0.102504, -0.997298, -0.677867, -0.38952, 0.085392, -0.294645, -0.407344, 0.061854, -0.185441, -0.357029, -0.371015, -0.406821, -0.317537, -0.179563, 0.548934, 0.009545, 0.157847, 0.252122, -0.092574, 0.246221, 0.387511, 0.17801, -0.09662, -0.037706, -0.080159, 0.066186, -0.391841, -0.313258, 0.07563], [-0.000221, -0.3906, -0.007056, 0.184977, 0.414335, -0.03182, -0.049625, -0.033021, 0.338512, -0.140727, 0.02194, 0.201635, 0.219089, -0.551616, 0.03475, 0.354131, -0.380769, 0.443693, -0.224361, -0.056529, 0.55932, -0.235416, 0.022898, -0.033415, 0.182505, -0.107805, 0.165982, -0.232851, -0.097138, -0.213374, -0.623299, 0.501839, -0.470491, 0.367794, 0.107773, -0.16991, 0.408074, 0.083532, -0.006693, -0.075838, 0.471489, 0.576461, -0.095852, -0.326132, 0.331884, 0.139069, -0.164897, -0.182234], [0.101816, -0.465111, -0.086373, 0.124169, 0.06102, -0.123135, -0.452089, -0.321792, 0.293959, -0.096251, -0.0104, 0.104946, 0.197258, -0.298776, 0.25474, 0.205935, 0.093067, -0.275479, 0.049647, -0.593133, 0.123234, -0.532917, 0.262004, -0.046274, -0.151748, 0.00772, -0.166474, -0.101049, 0.033266, -0.242855, -0.056937, 0.194168, -0.130916, 0.125376, -0.174983, -0.167879, 0.266756, -0.108294, -0.074662, 0.235533, 0.153383, 0.28101, 0.278377, 0.196946, -0.241743, -0.291758, 0.007462, 0.067318], [0.058236, 0.133109, -0.255943, -0.208404, 0.067759, -0.065243, -0.197704, 0.093108, -0.126557, 0.023294, 0.201163, -0.049222, -0.188934, -0.303783, 0.031338, 0.056496, -0.173208, -0.618134, 0.586009, -1.24304, -0.547793, -0.263073, -0.621623, -0.78185, -0.482855, -0.11529, -0.035298, -0.509343, 0.000174, -0.291485, -0.339245, -0.274906, 0.121615, 0.162343, -0.024979, -0.159597, -0.160941, 0.593299, 0.527883, 0.136734, 0.000297, -0.286064, 0.541421, 0.090101, 0.069201, -0.400203, -0.245995, -0.07009], [0.140316, 0.046064, 0.030185, -0.014773, -0.504359, -0.060856, -0.179192, -0.093264, 0.400131, -0.253764, 0.112406, 0.009614, -0.017774, 0.051947, 0.523891, -0.165856, -0.075871, -0.728337, -0.21806, -0.446121, 0.153972, -0.057368, 0.029022, -0.306031, -0.039864, -0.052806, -0.494781, -0.230827, -0.112082, -0.553499, 0.132774, -0.490661, -0.120216, 0.05094, 0.230779, 0.063555, -0.044957, 0.070123, 0.050234, 0.15416, -0.181076, -0.038056, -0.259237, 0.293628, 0.045498, 0.078248, 0.252367, -0.391524], [0.196407, 0.009833, 0.12479, 0.156387, -0.081148, -0.403106, -0.237048, -0.226869, 0.467319, 0.437631, 0.055842, -0.21414, -0.091458, 0.233585, -0.242628, -0.579246, -0.61173, -0.349456, 0.064863, -0.132994, -0.78421, -0.379283, -0.695954, 0.197795, -0.233444, -0.81583, -0.58219, -0.675464, -0.340895, -0.585694, -0.205548, -0.57735, 0.034493, -0.137126, 0.150033, 0.08985, -0.139292, -0.116575, 0.179723, 0.09077, -0.008611, 0.184107, 0.131145, -0.18342, 0.605312, 0.204195, -0.425573, -0.268986], [-0.117996, 0.131492, -0.209956, 0.379494, 0.137845, 0.55051, 0.273426, 0.161123, -0.201727, 0.132299, 0.103646, -0.453222, 0.071819, 0.609349, -0.564113, 0.088228, 0.165288, 0.364725, 0.314284, 0.358304, 0.068536, 0.276894, 0.277522, 0.191848, 0.752809, 0.167383, 0.202539, 0.12375, 0.437066, 0.409991, 0.434091, 0.745378, 0.026636, -0.613842, -0.196788, 0.31424, -0.170963, -0.392136, -0.242592, -0.612313, -0.18007, 0.006541, -0.250606, -0.053629, -0.032343, 0.263122, -0.008471, -0.507743], [-0.027655, -0.322603, 0.046504, -0.028798, 0.258889, 0.149588, -0.160785, 0.148278, 0.089707, 0.173742, -0.388038, -0.287862, 0.034913, 0.071019, 0.231661, 0.178019, 0.629318, 0.295134, -0.536995, 0.409566, 0.70552, 0.530282, 0.272019, -0.275506, 0.278866, 0.60951, 0.385704, 0.311238, 0.391132, 0.452477, -0.229501, 0.630754, 0.291639, -0.215244, 0.041944, -0.248818, 0.044306, -0.235663, 0.086978, -0.466695, 0.066153, 0.337607, 0.056622, 0.203889, -0.279109, -0.13948, 0.10567, 0.264638], [-0.477954, 0.013241, 0.115628, -0.405886, 0.35047, -0.225385, -0.083457, -0.136162, -0.317745, -0.212407, -0.83837, 0.220732, -0.069592, -0.604497, 0.324789, 0.165498, 0.500053, -0.296762, -0.095314, -0.052555, 0.190885, -0.247331, 0.297193, -0.491879, -0.751513, 0.195774, 0.325798, 0.837018, 0.004376, 0.137723, -0.49086, -0.479944, 0.230708, 0.501168, 0.411003, 0.105191, 0.714863, 0.132297, -0.140677, -0.276309, -0.192921, -0.150515, 0.012997, -0.005137, -0.347673, -0.414845, 0.215349, 0.381345]]
SEQ_BH = [-0.21971, 0.374999, -0.033847, 0.03936, 0.356761, 0.392994, -0.010313, 0.080532, -0.055021, 0.250023, 0.061072, 0.168611, 0.336562, 0.183097, 0.314166, 0.218904, 0.847491, 0.583273, 0.389504, 0.861321, 0.733986, 0.279319, 0.394586, 0.16219, 0.424608, 0.725949, 0.123085, 0.430346, 0.712935, 0.326248, 0.468387, 0.687314, -0.142232, 0.013613, -0.133856, 0.103414, 0.138584, -0.449547, 0.089798, -0.225503, 0.207102, -6.8e-05, -0.135323, -0.226035, -0.036594, 0.167329, 0.367852, -0.045755]
SEQ_HEAD = [
    ([[0.100784, -0.168131, -0.277133, -0.145963, -0.064334, 0.067873, -0.067663, 0.100489, 0.131545, 0.191391, -0.106795, -0.300581, -0.141152, 0.038325, -0.234763, 0.199203, -0.042451, 0.110317, 0.120752, -0.020572, 0.078927, 0.014488, 0.049641, 0.182386, -0.171057, -0.071707, -0.078848, 0.496155, -0.003213, -0.029934, -0.229888, 0.039253, 0.051802, 0.195508, -0.05966, 0.168559, -0.125911, 0.05647, 0.096704, 0.211321, -0.153635, 0.051696, 0.018489, 0.073718, 0.202566, 0.026303, 0.104697, 0.003264, 0.225501, -0.041306, 0.087388, -0.110656, 0.081399, 0.002699, 0.00063, -0.194793, -0.029167, 0.106424, 0.075584, 0.127201, -0.037683, 0.147166, 0.044317, -0.06416], [-0.186178, 0.09758, 0.015001, 0.098084, -0.138392, -0.04801, -0.191203, 0.054258, -0.049822, -0.199397, 0.163858, 0.210897, -0.121816, 0.128633, -0.10333, 0.125373, 0.186411, 0.006322, -0.148746, 0.140686, -0.04664, 0.020671, 0.037562, 0.132368, -0.051465, 0.033769, 0.090353, 0.001924, 0.029142, 0.143243, -0.054009, 0.045749, -0.221839, -0.222106, -0.10355, 0.031205, 0.001759, -0.122159, -0.081092, 0.20881, -0.063099, -0.094983, 0.141356, 0.111212, -0.098712, -0.029807, 0.031425, 0.050531, 0.086984, -0.074495, -0.07785, 0.092972, -0.041798, -0.057599, 0.198716, -0.032279, -0.081618, 0.002008, -0.028228, 0.014597, -0.196746, -0.167807, -0.148369, 0.075461], [0.073638, -0.044148, -0.035631, 0.016551, -0.024314, -0.067167, -0.12592, -0.068238, 0.12999, -0.083727, 0.189736, 0.115298, -0.066411, 0.123166, 0.003512, -0.094245, 0.21343, -0.067001, -0.039987, -0.085818, -0.172996, 0.187486, 0.250663, -0.089299, -0.185196, 0.056898, -0.152432, 0.086259, 0.004133, 0.132835, 0.054628, -0.183263, -0.120034, -0.081497, -0.056376, 0.128036, 0.086592, 0.057948, -0.109437, 0.166561, -0.079126, 0.007475, 0.201883, 0.088692, -0.050825, 0.044191, 0.089323, 0.121663, 0.002802, 0.067807, 0.081337, 0.099504, 0.15017, -0.154809, 0.106, 0.118977, -0.173198, -0.197783, -0.023931, 0.09628, -0.086865, -0.200851, 0.061715, -0.101153], [0.112486, 0.132048, 0.202056, 0.129319, 0.108265, -0.048664, -0.019655, 0.041541, -0.052464, -0.081806, 0.090551, 0.205531, 0.059527, 0.140281, 0.156908, 0.09624, -0.042274, -0.006848, -0.205862, 0.069979, 0.107473, 0.027814, -0.063723, -0.096104, -0.089774, 0.011447, 0.097691, -0.093913, -0.049679, -0.082838, 0.197136, -0.09151, -0.230401, -0.197832, -0.104007, -0.007578, 0.09541, 0.067305, -0.106134, 0.009993, -0.196164, -0.157842, 0.15083, -0.00492, -0.108068, -0.155371, 0.070257, -0.074651, -0.12904, 0.140714, -0.107904, -0.213393, -0.040139, -0.141874, -0.084502, 0.223652, 0.003818, -0.212352, 0.137575, 0.228855, 0.088812, -0.091528, -0.145953, -0.126425], [-0.07007, -0.088561, 0.082203, 0.081516, 0.202894, 0.066194, -0.021837, -0.164801, -0.062577, -0.231698, 0.016452, 0.028748, -0.028809, 0.041702, 0.179172, -0.063262, 0.103982, -0.195687, -0.237302, -0.092122, 0.109316, -0.084336, -0.235152, 0.082511, 0.110378, 0.138873, -0.088688, -0.320012, -0.015933, -0.094002, 0.113842, -0.128153, -0.017116, 0.038261, -0.179522, -0.018093, -0.071528, -0.033449, -0.122935, 0.024893, -0.129263, 0.173807, 0.110892, 0.20985, -0.035788, 0.009929, 0.114136, -0.039627, 0.151379, 0.041708, 0.175136, -0.233023, -0.162524, -0.153931, -0.113704, 0.057137, -0.104272, -0.085066, 0.144279, -0.054985, -0.06856, 0.158195, -0.214569, 0.08835], [-0.017793, -0.08098, 0.043905, 0.095199, 0.105569, -0.090848, 0.051032, -0.0515, -0.213824, -0.038272, -0.093369, 0.190687, 0.126459, 0.046746, 0.065893, 0.129469, 0.06119, 0.017687, -0.057378, 0.004288, 0.107637, -0.210367, -0.012682, -0.179327, -0.058785, 0.102762, -0.238329, -0.175861, -0.2261, 0.010156, 0.180403, 0.056589, -0.091306, -0.040965, 0.169455, -0.000541, 0.027655, -0.083066, -0.217895, -0.167488, 0.109372, 0.080938, 0.022109, -0.074213, -0.137842, 0.07848, 0.058292, 0.029937, -0.067603, -0.036315, -0.150212, 0.10884, 0.118911, 0.087143, 0.180389, -0.055068, 0.062723, -0.114903, -0.067034, -0.090893, -0.091226, -0.107056, -0.010993, -0.048452], [-0.068296, -0.088674, 0.1413, 0.125668, -0.246941, -0.084481, 0.031283, 0.186933, -0.123277, 0.112736, -0.023078, 0.116734, -0.10782, 0.084326, -0.246094, 0.108467, 0.143226, 0.230088, -0.410742, 0.046891, -0.031264, 0.068882, 0.090394, 0.159541, -0.104876, 0.113895, 0.051714, 0.193371, -0.06568, 0.00316, 0.274461, -0.23958, -0.194598, -0.120363, 0.0458, 0.053818, -0.274637, 0.136302, 0.014543, 0.102273, -0.094151, -0.085146, 0.048327, -0.018138, -0.158603, 0.107884, 0.128753, -0.211306, -0.085621, 0.173188, -0.123503, 0.219193, 0.008005, -0.154939, 0.079994, 0.102699, 0.045913, -0.070142, 0.027465, -0.152653, -0.04702, 0.206044, -0.18551, 0.1926], [0.01806, -0.042567, -0.02037, -0.130872, 0.043521, 0.070277, 0.009603, 0.029345, -0.109507, -0.108611, -0.082227, 0.05714, -0.044309, 0.058388, 0.00931, 0.065492, -0.036685, 0.029188, -0.041948, -0.02376, -0.11439, -0.04657, 0.032329, -0.046762, 0.08852, 0.026805, 0.13824, -0.058663, -0.010458, 0.01971, 0.146409, -0.037481, -0.068309, 0.008545, 0.081043, 0.026132, -0.003493, -0.018166, -0.040362, -0.163553, -0.083752, -0.077223, -0.063909, 0.089076, 0.095571, 0.04916, -0.033801, -0.089768, 0.011172, 0.042784, -0.097708, 0.126464, -0.107168, 0.130771, -0.008163, -0.153135, -0.067337, -0.113745, -0.143366, 0.144279, 0.073049, -0.200341, -0.188284, -0.006618], [-0.21943, 0.061262, -0.234749, 0.179741, -0.083489, 0.13819, -0.167242, 0.068395, 0.247525, 0.085109, 0.239634, -0.124995, -0.03599, 0.099973, -0.214919, 0.152508, 0.082581, 0.24766, -0.226026, 0.028669, -0.350427, 0.280011, 0.396756, 0.193239, 0.098353, 0.034642, -0.041538, 0.200255, -0.232037, 0.03713, -0.018119, -0.01224, -0.279608, 0.037735, 0.179707, 0.092297, 0.150852, -0.001023, 0.080046, -0.008996, -0.313295, -0.178677, 0.102796, 0.069818, 0.014947, -0.031532, -0.058335, -0.048675, -0.227286, 0.080066, -0.101646, 0.2446, 0.091623, -0.000769, -0.014, -0.053285, -0.169472, -0.251667, 0.028163, 0.160518, -0.192743, 0.11507, -0.013056, 0.282144], [-0.104366, 0.207232, -0.034742, 0.103695, -0.059871, -0.078199, -0.309909, -0.06151, -0.37261, -0.074264, 0.059166, 0.049103, 0.105276, -0.044758, 0.093876, 0.034323, -0.227381, 0.053229, -0.278292, 0.283954, -0.20322, -0.485062, -0.119206, -0.024036, 0.023537, 0.156123, 0.060319, -0.209988, -0.156317, 0.133497, -0.359234, 0.149462, 0.270479, 0.119402, 0.033217, -0.005477, -0.150768, 0.003904, -0.208976, -0.100268, -0.252707, -0.078792, -0.136248, 0.077523, 0.23155, 0.118571, -0.120539, 0.002354, 0.119404, 0.112549, 0.097846, 0.067861, 0.0673, 0.111564, -0.065149, -0.198412, -0.171271, -0.27541, 0.115512, 0.143681, 0.02518, 0.021854, -0.22764, 0.081183], [-0.137041, 0.23071, -0.008982, -0.042788, -0.0818, 0.0686, 0.018465, -0.076455, 0.138565, -0.106738, 0.020485, 0.080603, 0.052161, 0.05665, -0.037962, -0.096491, -0.022349, 0.149037, 0.204192, 0.01946, 0.055329, 0.027385, -0.076367, -0.066498, 0.016158, -0.091955, -0.037852, -0.013933, -0.166514, 0.024718, -0.01621, -0.020599, 0.107713, -0.065057, -0.159001, -0.140688, -0.181408, 0.102531, -0.004674, 0.073033, 0.119441, 0.023024, -0.051481, -0.013467, -0.005038, -0.0353, -0.208897, -0.019468, -0.003503, -0.255225, -0.071263, -0.22137, 0.039838, -0.006058, -0.044514, 0.028788, -0.014995, 0.098238, -0.086069, 0.082854, 0.04331, -0.035962, 0.114551, 0.03533], [-0.160669, -0.09484, 0.058725, 0.137579, -0.069418, 0.09075, -0.408837, -0.158906, 0.129338, 0.069873, 0.152539, 0.074608, 0.181247, 0.284702, -0.050907, 0.284788, 0.23211, 0.070381, -0.103088, 0.15777, -0.129208, 0.051546, 0.262538, 0.190436, -0.114463, 0.013423, 0.169766, -0.031383, 0.066067, 0.10695, -0.325364, -0.276471, -0.183624, -0.169037, 0.075624, 0.010657, -0.020894, 0.211548, 0.391136, 0.338536, -0.355313, -0.084695, 0.222735, 0.068602, -0.147736, -0.015157, -0.025171, 0.245273, -0.215597, 0.260098, 0.063196, 0.147743, -0.14413, -0.186621, 0.054706, -0.26711, -0.252057, -0.270565, 0.075236, 0.026312, 0.036364, -0.313312, 0.061086, 0.256242], [0.016459, 0.486334, -0.068675, -0.036827, -0.168493, 0.045247, 0.041291, -0.198003, 0.145878, 0.062831, -0.002081, -0.138957, 0.03044, -0.036593, -0.05973, -0.057421, -0.026051, 0.122801, -0.087969, -0.138384, -0.145936, -0.260703, 0.061534, -0.013178, 0.013801, 0.065802, 0.097774, -0.002991, -0.111554, 0.133425, 0.097607, -0.09039, -0.038403, -0.008436, 0.254375, -0.065377, -0.040128, 0.099809, 0.142529, -0.14229, -0.054167, 0.04539, -0.163722, 0.112467, -0.155014, -0.034553, -0.061689, -0.094857, 0.158632, -0.299034, 0.060623, 0.023228, 0.180383, -0.214614, 0.044591, 0.001193, 0.026037, -0.088647, 0.105969, -0.015506, 0.116367, -0.206694, 0.068623, -0.074986], [-0.073788, 0.014585, 0.003821, 0.20561, -0.066984, -0.167085, -0.070106, 0.138687, -0.208446, 0.185956, -0.167418, -0.124877, -0.138267, 0.009183, -0.121375, 0.104511, 0.076177, 0.020212, -0.06865, -0.098788, 0.205724, 0.098439, 0.071552, 0.06029, 0.023259, 0.116626, 0.233594, -0.015128, 0.036988, 0.09396, 0.054839, -0.129011, -0.027477, 0.011458, -0.016858, 0.040675, 0.089942, 0.067718, 0.00391, 0.15649, 0.073725, 0.13661, -0.164273, -0.070532, -0.068342, -0.162317, 0.264459, -0.025388, 0.278678, -0.037128, 0.005074, 0.123193, 0.105829, 0.039627, 0.114997, -0.103013, 0.117312, -0.065397, -0.028108, -0.071511, 0.057348, -0.155157, 0.080543, -0.189633], [0.085872, 0.246429, -0.055188, -0.107383, 0.129342, 0.365633, -0.136386, -0.002188, 0.087808, 0.060547, 0.089234, 0.047087, 0.223584, 0.045209, 0.102635, -0.083066, -0.191989, 0.05501, 0.232619, 0.126548, 0.119078, -0.110493, -0.061803, -0.18722, 0.064484, -0.056133, 0.107442, 0.022664, 0.011014, 0.10972, -0.24541, 0.060661, -0.234967, -0.235109, 0.11353, 0.019115, -0.093086, 0.093039, 0.017352, 0.091395, 0.003926, 0.221206, 0.081673, -0.133947, -0.090948, -0.241264, -0.225915, 0.148941, -0.07642, -0.111818, 0.009885, -0.061729, 0.193387, 0.131639, 0.004699, 0.005095, 0.094811, 0.155544, 0.030113, -0.201733, -0.083872, 0.061474, 0.139875, 0.000716], [-0.122413, -0.221701, 0.146672, -0.020505, -0.079168, 0.168602, 0.001256, 0.064566, 0.021281, 0.163834, 0.054675, -0.126287, -0.126956, -0.129259, -0.016124, 0.250036, 0.132313, 0.090376, 0.20376, 0.150696, 0.176585, 0.11518, 0.154049, 0.169094, -0.100499, 0.127516, 0.060618, 0.09331, 0.147482, -0.113704, 0.060376, -0.192484, 0.177882, 0.189333, 0.049081, 0.039837, -0.144035, 0.222661, -0.022237, 0.158034, -0.01848, 0.170783, 0.062365, -0.018324, -0.067584, 0.135918, -0.032085, -0.024718, -0.102555, -0.122391, 0.104136, -0.122014, -0.103058, 0.013765, -0.094938, 0.080071, -0.139828, 0.187567, 0.094737, 0.031033, 0.035462, -0.097579, 0.026962, 0.055646], [0.15892, -0.201151, -0.042998, 0.170447, -0.151136, -0.042256, -0.075099, -0.115452, 0.083584, 0.129991, 0.026771, 0.003977, -0.103333, 0.249875, -0.049687, 0.095322, -0.388012, 0.140167, 0.2216, 0.005019, 0.037259, -0.060685, -0.094762, -0.039068, -0.08229, 0.216235, 0.319141, -0.032837, -0.021845, -0.006494, 0.119144, -0.034216, 0.160985, 0.151322, 0.048693, 0.012646, -0.145854, 0.175947, -0.084908, -0.010742, -0.156144, 0.110403, -0.119856, -0.045354, -0.139531, -0.017172, -0.180763, -0.117433, -0.269894, 0.230026, 0.290534, 0.205825, -0.272857, -0.01708, 0.11547, 0.139276, 0.310852, -0.062182, -0.240908, 0.153329, -0.101907, 0.183301, -0.084703, -0.035809], [-0.008178, -0.054488, 0.326066, 0.061465, 0.083134, 0.2817, 0.070685, 0.077993, -0.364557, 0.170932, -0.049962, -0.247248, 0.048198, -0.01472, -0.321583, -0.017482, 0.075514, -0.076968, 0.044707, -0.00566, 0.031061, 0.036786, 0.154831, 0.192217, -0.189791, 0.072808, 0.13162, 0.253387, 0.038961, 0.126817, 0.048446, 0.122498, -0.096661, -0.085328, -0.001076, 0.187023, -0.051019, 0.16355, 0.086015, -0.372858, 0.030056, -0.116381, -0.037987, -0.158468, 0.14969, -0.171146, 0.049618, 0.083828, -0.158462, 0.059456, -0.012719, -0.081567, -0.076972, 0.173878, -0.187095, -0.231322, -0.139661, 0.007341, 0.033466, 0.075616, -0.092444, -0.230878, 0.039802, -0.187041], [-0.107478, 0.026965, 0.035788, 0.127372, 0.094456, -0.117513, -0.025222, 0.021372, -0.054169, 0.17522, 0.086044, -0.075965, -0.141177, -0.183347, 0.058962, -0.137398, 0.016005, 0.038595, 0.000975, -0.008248, -0.131805, -0.161706, -0.035867, 0.093749, -0.14439, 0.071564, -0.120402, -0.131304, 0.004364, -0.053911, 0.136983, -0.074536, 0.06199, 0.063235, -0.017657, -0.184126, 0.024498, 0.112924, -0.053521, 0.005276, 0.049957, 0.059692, 0.023307, -0.081777, -0.112857, 0.121052, -0.059607, -0.104224, -0.135884, -0.040108, -0.028119, -0.049509, 0.099712, -0.067497, -0.012777, 0.015639, 0.02509, -0.028023, -0.010396, 0.020474, 0.183706, -0.080544, 0.021246, 0.05413], [-0.419785, -0.062573, 0.011834, 0.121749, -0.210417, -0.366025, 0.032833, -0.110856, 0.133562, 0.159333, 0.327825, -0.121203, -0.338561, -0.024593, 0.037405, 0.0475, -0.31713, 0.262049, 0.06788, 0.30734, -0.481633, 0.031955, -0.203195, 0.171923, -0.20088, 0.210005, -0.176356, 0.190167, -0.250748, -0.264023, -0.14883, -0.179165, 0.031044, 0.183378, 0.038422, -0.140514, -0.159875, 0.189896, -0.016925, 0.106111, -0.193221, -0.168977, -0.005483, 0.051715, -0.185767, -0.039946, -0.035887, -0.150775, -0.143228, 0.195245, -0.257482, 0.35228, -0.027629, -0.286014, -0.256602, 0.056877, 0.362603, -0.098596, -0.256624, -0.031353, -0.033975, 0.152312, 0.20932, 0.214473], [-0.252421, -0.002477, 0.257924, 0.164706, 0.151186, -0.046399, -0.068054, -0.116717, 0.092957, -0.008345, -0.030432, -0.128974, 0.044391, 0.001583, 0.109455, 0.044823, -0.143104, -0.213058, 0.329566, 0.284524, -0.211951, 0.079835, -0.163175, -0.101334, 0.082567, -0.015617, -0.078764, -0.319996, -0.066672, -0.097162, -0.110122, 0.131299, -0.244742, -0.148739, 0.068685, -0.082806, -0.093341, 0.140407, -0.00042, 0.057964, -0.025833, -0.085618, -0.04898, 0.076615, -0.03908, -0.197386, 0.088872, 0.356615, -0.010535, 0.040328, -0.305899, 0.191999, 0.116114, -0.242728, -0.325942, 0.107246, 0.13535, 0.066195, -0.051436, -0.030087, -0.130591, -0.113334, 0.149436, 0.065377], [-0.130981, -0.127718, 0.083575, -0.057653, 0.073736, -0.015672, 0.02318, 0.262182, -0.076922, -0.092464, -0.045947, -0.040352, -0.125709, 0.06213, 0.19954, -0.041929, 0.112696, 0.039188, 0.121488, -0.080201, -0.079716, -0.077122, 0.375638, -0.107337, 0.031584, -0.279664, -0.262466, 0.034609, -0.175319, -0.276613, 0.079501, 0.050933, -0.036216, -0.238345, 0.550667, 0.013594, 0.054284, -0.014943, 0.054438, 0.097905, 0.041, 0.18502, 0.014659, 0.050201, 0.04406, 0.133413, 0.145132, -0.142277, 0.277434, -0.157608, 0.226781, -0.115032, -0.432661, -0.054857, 0.044549, 0.131907, 0.087147, -0.073756, -0.222534, 0.057227, -0.103432, -0.107602, -0.155344, -0.023511], [-0.153569, 0.06715, -0.239856, 0.254182, -0.325986, -0.254045, -0.070634, -0.017184, 0.154284, 0.059399, 0.015298, 0.04817, 0.078083, -0.000766, -0.059558, 0.198565, 0.148857, 0.280595, 0.284927, 0.021592, -0.065218, 0.291209, 0.107676, 0.313141, -0.200447, 0.37402, -0.021762, 0.144049, 0.213328, -0.361108, -0.173793, -0.086359, -0.135472, 0.268809, -0.017213, -0.106442, -0.009364, 0.169791, 0.446819, 0.113852, -0.141673, -0.073921, 0.237438, 0.112334, -0.263008, 0.487374, 0.038959, -0.17917, 0.042944, 0.358543, 0.007618, -0.230593, -0.328263, -0.162448, -0.033609, 0.184292, 0.035334, -0.109465, -0.020489, 0.17395, -0.271658, 0.152063, 0.209522, 0.393619], [-0.0428, 0.107757, 0.40578, -0.169881, 0.111353, -0.231569, 0.051344, 0.178429, -0.070596, 0.005629, 0.08776, -0.097151, 0.043513, -0.037387, 0.090467, 0.054104, 0.463463, -0.332527, -0.122108, 0.033564, -0.063629, -0.114475, 0.292088, -0.377934, 0.224103, 0.008504, 0.120699, 0.020962, -0.04693, 0.223282, -0.059, 0.087429, -0.026764, -0.121594, 0.054644, -0.058102, -0.027306, -0.06675, -0.145179, -0.08315, 0.244854, -0.026851, 0.030334, -0.201921, 0.167543, -0.069139, 0.036212, -0.110557, 0.150088, -0.235321, -0.287832, 0.086881, 0.180801, -0.057166, -0.198799, -0.091981, 0.409615, 0.183805, 0.166717, -0.158838, 0.323891, -0.048827, 0.210558, -0.371315], [-0.060901, -0.417597, -0.273436, 0.088837, 0.08025, -0.113558, -0.20312, 0.070461, -0.073235, 0.105565, 0.069944, 0.018149, -0.138713, -0.111975, 0.378587, 0.111127, 0.112027, 0.2202, -0.042322, -0.173879, -0.077614, 0.151892, 0.125821, 0.055553, 0.085182, 0.193852, 0.342106, 0.145889, 0.046851, 0.093349, -0.053434, 0.052583, 0.055037, 0.036387, 0.156994, -0.090075, -0.041678, -0.045611, -0.110527, -0.112546, 0.194574, 0.107286, 0.159699, -0.043456, 0.27743, -0.13132, -0.027816, -0.286628, 0.001793, 0.015244, 0.123796, -0.072667, 0.011335, -0.079166, -0.082802, 0.174468, 0.174254, 0.20064, -0.170636, 0.101341, -0.020338, -0.166415, 0.260739, 0.043865], [0.025005, -0.140348, -0.173442, -0.145424, 0.076287, 0.139341, -0.05275, -0.307109, -0.138608, -0.309261, -0.030061, 0.274639, -0.008662, -0.259708, -0.249447, -0.276073, -0.187408, -0.042166, -0.235867, 0.197205, -0.026884, -0.059173, -0.13967, 0.032305, -0.025488, -0.259197, -0.201828, -0.175451, -0.225663, -0.059236, 0.050048, -0.004489, -0.108613, -0.032263, 0.10377, 0.1188, 0.136399, -0.244929, -0.05279, -0.160101, -0.057997, -0.025188, -0.193321, 0.326158, -0.044382, 0.058681, 0.27044, 0.243671, -0.179245, 0.17181, -0.256618, 0.088573, -0.058301, -0.134413, 0.168931, -0.074719, -0.228385, -0.146806, 0.002664, 0.03076, -0.257922, -0.205617, -0.02958, -0.055588], [-0.203775, -0.121855, 0.304539, -0.189061, 0.142381, -0.05284, -0.033424, 0.218876, -0.07238, -0.337168, -0.316971, -0.143313, 0.024246, -0.04706, 0.206121, -0.163553, -0.070164, -0.356489, -0.280929, -0.23865, -0.036147, -0.319089, 0.206483, -0.498487, 0.124218, -0.119407, 0.160836, -0.149961, -0.042669, 0.065398, 0.176938, 0.198643, 0.014413, -0.402089, 0.062546, 0.138946, -0.212416, -0.123705, -0.290709, -0.028774, 0.114978, -0.063125, -0.101656, 0.076131, 0.251606, -0.054726, 0.152343, 0.066262, 0.108052, -0.376719, -0.199029, -0.010396, 0.250426, -0.02205, -0.300395, -0.260415, 0.438456, 0.222429, 0.184546, -0.112908, 0.062365, -0.004628, 0.094759, -0.243534], [-0.038506, 0.128097, 0.198099, -0.061696, -0.045165, 0.131492, 0.257831, -0.007979, 0.007963, 0.31194, 0.157621, 0.118563, 0.114009, 0.314184, 0.090882, 0.176616, 0.01234, 0.138814, 0.09286, 0.158863, 0.101978, 0.174845, 0.084413, 0.304817, 0.240822, 0.205965, 0.110933, 0.303496, 0.129306, -0.122386, 0.036822, -0.00148, 0.284971, 0.386487, 0.145684, 0.042104, 0.176555, 0.131261, 0.144425, 0.397181, 0.355387, 0.008735, 0.13114, 0.044369, -0.118021, 0.058428, 0.027442, 0.099, 0.071978, 0.13724, 0.160157, 0.00773, -0.111123, -0.206097, 0.347902, 0.186601, 0.122536, 0.166351, 0.071746, 0.36951, 0.043895, 0.09806, 0.45758, 0.081459], [0.109572, 0.017111, 0.020527, 0.391481, -0.048293, 0.157539, 0.192025, -0.177558, -0.020339, 0.21056, -0.014066, -0.168453, 0.12268, 0.187597, 0.129344, 0.317062, 0.084675, 0.182045, 0.117012, 0.25967, -0.013538, 0.335359, 0.087734, -0.025459, 0.000575, 0.174813, -0.051099, 0.127974, -0.011208, -0.020722, -0.079915, 0.12934, 0.255103, 0.018002, 0.066243, -0.084484, -0.085984, 0.341693, 0.062873, 0.084397, 0.293849, -0.123185, 0.28353, 0.069179, 0.214725, 0.088538, -0.002702, 0.062909, 0.215235, 0.068181, 0.118121, 0.244713, 0.000266, -0.055584, -0.021455, -0.076369, -0.028698, 0.132722, 0.206114, 0.295497, 0.224427, 0.15482, 0.058592, -0.12562], [-0.105879, 0.121272, 0.038002, 0.001624, 0.111846, -0.141744, 0.032003, -0.043776, -0.1821, 0.03091, -0.076848, 0.225533, 0.010529, 0.108043, 0.1422, 0.11986, 0.23349, -0.063829, 0.183957, 0.12155, -0.032979, -0.100131, 0.312336, -0.093134, 0.26584, -0.003809, 0.054309, -0.089112, -0.039697, -0.173851, 0.041688, -0.080448, -0.107524, -0.173712, -0.087181, 0.197285, 0.075882, 0.177374, -0.036212, 0.10638, 0.253035, -0.141637, 0.02093, 0.041933, -0.115755, 0.037887, -0.080601, 0.126818, -0.057865, -0.11617, 0.062725, 0.226075, 0.177061, -0.024782, -0.065032, 0.201814, 0.213647, -0.00826, 0.134285, 0.234128, -0.124187, 0.011547, 0.051137, -0.131912], [0.13114, 0.046183, -0.022476, 0.068494, 0.261123, -0.176875, 0.189108, -0.372657, 0.253505, -0.029029, -0.1337, 0.214651, 0.314632, 0.160104, 0.005664, 0.041188, 0.159339, 0.143523, 0.07536, -0.174321, -0.139589, -0.094834, 0.294289, -0.031427, 0.391032, 0.117494, 0.064727, 0.034945, -0.347435, 0.129812, 0.118026, 0.014191, -0.060086, -0.139538, -0.120699, 0.207986, 0.317666, 0.117232, -0.204983, -0.050219, 0.229965, 0.006225, 0.028041, -0.037848, 0.118614, -0.26165, 0.187394, 0.091047, 0.16777, -0.35185, -0.084296, -0.116959, -0.044793, 0.245575, 0.173621, 0.049265, -0.034411, 0.178033, 0.190073, -0.07829, 0.208562, -0.174933, -0.078384, -0.247409], [0.046687, 0.195472, 0.255898, 0.092075, 0.045331, -0.120431, 0.089087, -0.219386, 0.237047, 0.130956, 0.071849, -0.013362, 0.26356, 0.080549, -0.009611, -0.000772, -0.002008, -0.077245, 0.106469, 0.02966, -0.204144, -0.002597, -0.095316, 0.005915, 0.022795, -0.03866, -0.215937, 0.039044, -0.150073, -0.039475, 0.086715, -0.037063, 0.12867, -0.195994, -0.050818, 0.189545, -0.015983, -0.11014, -0.152598, -0.166175, 0.046903, -0.008982, -0.024098, -0.105289, 0.047071, -0.294827, -0.036695, 0.02744, 0.136424, -0.195686, -0.069, 0.003089, -0.172761, 0.149791, 0.065166, 0.073786, 0.401376, 0.063383, 0.321944, -0.097636, 0.329623, 0.213656, 0.140779, -0.089808], [-0.072052, 0.193606, -0.003089, 0.048297, -0.20917, 0.225064, 0.157332, -0.147925, -0.169229, 0.034538, -0.050064, 0.175027, -0.013191, 0.029488, -0.104861, -0.028536, -0.000703, 0.045651, -0.190593, 0.235835, 0.035852, 0.01936, 0.18807, 0.063173, 0.009579, 0.009859, 0.182787, -0.00179, -0.041152, 0.019571, 0.139499, -0.131263, 0.070416, 0.118193, 0.025948, -0.016688, -0.043821, 0.102835, 0.182636, 0.274329, 0.063758, 0.046232, 0.143735, 0.000696, 0.052842, 0.131308, -0.177589, -0.023155, 0.061108, -0.015593, 0.210251, -0.028946, -0.194911, 0.039289, 0.046935, -0.03304, -0.004788, -0.086742, 0.077556, 0.15061, -0.030461, 0.236512, 0.273887, -0.138582], [0.005647, 0.203252, -0.011845, 0.542834, -0.234517, 0.061288, 0.04097, -0.112971, 0.395911, 0.176061, 0.225489, 0.289141, 0.069063, 0.059323, 0.095548, 0.291082, 0.008148, 0.244111, 0.025391, -0.204271, -0.126459, 0.317202, -0.190474, 0.279449, 0.18894, 0.306204, -0.122537, -0.063166, -0.061681, -0.007979, 0.078112, 0.085909, -0.081574, 0.068951, 0.07042, 0.105774, -0.105548, 0.500113, 0.355843, 0.061871, 0.031146, -0.279853, 0.376018, 0.008123, -0.046754, 0.023176, -0.042597, -0.054873, 0.022713, -0.037867, -0.076999, 0.118259, 0.209129, -0.04211, 0.224375, 0.250248, -0.153515, -0.104763, 0.087374, 0.162819, 0.063642, 0.023853, 0.325977, 0.272533], [0.013101, 0.018829, 0.227856, -0.228122, 0.259781, -0.094141, 0.190783, -0.265592, -0.081092, 0.166701, -0.099353, 0.484219, 0.21852, 0.21347, 0.327707, -0.074945, -0.122784, 0.005169, 0.175546, 0.442614, -0.058509, -0.020164, 0.090118, -0.001246, 0.437092, -0.183418, -0.188646, 0.170854, -0.207639, 0.134256, -0.005381, 0.175898, 0.471047, 0.177155, 0.134453, 0.371363, 0.271997, -0.089525, -0.024914, 0.353404, 0.525324, -0.037992, 0.104428, 0.274418, 0.215147, 0.202039, -0.115584, 0.172401, -0.031539, -0.021216, -0.086657, 0.388937, -0.144179, 0.060609, 0.302633, 0.09897, -0.100801, 0.278132, 0.057859, 0.270877, -0.155935, 0.000819, -0.00644, -0.106891], [0.279542, -0.232513, -0.083399, -0.271683, 0.113171, 0.263941, -0.38079, -0.094566, 0.107194, -0.030245, -0.089008, -0.057863, -0.086266, -0.417375, -0.114605, -0.21371, -0.07224, -0.040749, -0.080407, -0.160747, -0.050987, 0.056783, -0.091844, -0.041325, -0.212041, -0.339109, -0.346067, -0.04454, -0.093978, -0.093974, 0.015494, 0.069713, -0.313326, -0.207366, 0.046176, 0.244011, 0.08738, -0.191894, 0.03589, -0.280007, -0.129073, -0.011041, -0.371389, -0.044633, -0.017539, -0.165222, 0.240357, 0.104861, -0.361494, 0.07203, -0.133041, -0.136955, -0.03047, 0.175086, -0.1676, 0.009978, -0.573536, -0.188064, 0.011305, -0.219636, -0.058473, -0.283758, -0.526463, 0.015383], [0.192025, -0.267488, -0.132299, 0.405606, -0.025089, -0.139016, -0.180077, -0.153787, 0.06721, 0.213042, -0.060676, -0.263975, -0.181765, -0.223858, -0.135296, 0.089725, -0.103347, 0.080117, -0.21931, -0.623756, 0.053493, -0.004684, 0.015849, 0.16496, -0.032587, 0.328588, 0.013393, -0.081186, -0.045222, -0.174771, -0.019608, -0.000331, -0.122335, -0.221191, 0.083268, -0.019265, -0.152347, 0.148815, 0.041111, -0.146256, -0.152931, -0.058316, -0.150314, -0.405373, -0.017597, -0.038013, 0.050353, -0.606976, 0.224692, 0.137933, -0.203809, -0.681503, -0.320576, -0.075302, -0.326166, -0.124526, -0.035278, -0.108195, -0.018895, 0.030541, 0.112519, 0.106326, -0.105635, 0.004135], [-0.202169, -0.243968, -0.205142, 0.175942, -0.300576, 0.041704, 0.038698, 0.346307, 0.448738, 0.10883, 0.109523, -0.289592, -0.43039, 0.232041, -0.131291, -0.015368, 0.569317, -0.109731, -0.189699, 0.059959, 0.290383, 0.295167, 0.273123, -0.124789, -0.308322, 0.00447, 0.557408, -0.12363, 0.659025, -0.092798, -0.247543, -0.280404, 0.053936, -0.064995, 0.013486, -0.382546, -0.306773, -0.065045, 0.290155, 0.042938, -0.038779, 0.062941, 0.068448, -0.222343, -0.188885, -0.072472, -0.137341, -0.147361, -0.015601, 0.120268, 0.449068, -0.216669, 0.046314, -0.180858, -0.273573, -0.011588, 0.204402, -0.300154, -0.411961, -0.016182, -0.025863, 0.053894, 0.573131, -0.000827]], [0.223881, -0.138205, -0.077531, 0.121378, 0.098726, 0.077847, -0.281224, -0.010273, 0.165985, -0.13739, -0.159722, -0.075766, -0.127956, -0.29684, -0.151633, -0.256855, 0.040578, -0.105446, -0.133563, -0.202705, -0.160803, -0.01885, -0.004853, -0.081797, -0.227065, -0.039073, -0.150794, -0.137518, -0.149182, 0.064589, -0.243128, 0.055544, -0.164099, -0.185239, 0.10235, -0.164176, -0.149855, 0.004184, -0.21026, -0.197032, -0.306623, 0.166688, -0.135584, -0.19185, -0.109452, -0.17042, 0.152493, -0.115514, -0.269529, -0.013975, -0.112568, -0.046434, 0.078161, 0.158515, -0.153955, -0.239489, 0.003719, -0.141499, 0.052367, -0.236893, 0.070826, -0.213997, -0.115543, 0.094738]),
    ([[0.071367, -0.053725, -0.234312, 0.220516, -0.093177, -0.184392, 0.040831, 0.057718, 0.041824, 0.045985, 0.086862, -0.157876, -0.404801, 0.10978, -0.085755, -0.209033, 0.064811, -0.138654, -0.230626, 0.081276, -0.053622, -0.079677, -0.234261, 0.186414, 0.074476, 0.045727, 0.058758, -0.000218, -0.226269, 0.049978, -0.180389, 0.077582], [-0.145465, 0.145761, 0.016655, 0.062326, 0.103082, -0.158965, 0.031547, -0.137813, 0.053123, 0.117521, 0.133987, -0.131326, -0.093806, 0.132912, -0.110328, -0.09344, 0.185315, -0.180009, 0.105991, 0.063419, 0.06208, 0.027774, -0.117556, 0.099391, 0.1434, -0.051405, 0.189615, -0.038078, -0.244799, 0.039723, -0.015321, -0.004298], [0.095562, 0.141905, 0.059804, 0.201281, -0.012825, 0.122369, -0.100946, 0.140896, 0.153571, 0.101456, 0.081423, -0.138699, -0.300293, -0.000472, -0.116197, 0.118677, 0.103648, -0.119502, 0.115659, 0.233049, 0.098981, 0.135954, 0.031221, 0.157604, 0.167668, -0.041936, -0.021577, -0.021396, 0.061106, 0.17176, 0.253604, -0.065361], [0.102737, -0.037511, -0.025124, -0.072117, -0.048635, 0.047254, -0.001452, 0.097284, -0.118391, -0.097301, -0.111406, 0.003549, -0.144591, -0.07838, -0.017593, 0.167702, -0.160038, -0.000749, 0.219741, 0.055129, -0.101743, 0.082585, 0.114905, -0.061703, -0.00701, 0.179591, -0.010384, 0.069903, -0.185506, 0.273378, -0.172525, 0.02771], [-0.11078, 0.015323, 0.103836, 0.000371, 0.011386, 0.138021, -0.00395, 0.096823, -0.00195, 0.04955, 0.13903, 0.084411, -0.16436, 0.121169, -0.037505, 0.030125, 0.145344, -0.089991, 0.053771, 0.091936, 0.034948, -0.090725, -0.041394, 0.164221, -0.047195, -0.05528, 0.008132, 0.105425, -0.096079, 0.00159, -0.168385, -0.068257], [0.170556, -0.089137, -0.066517, 0.065369, -0.037314, 0.024122, -0.184187, -0.235292, 0.097609, -0.045429, 0.055178, -0.0965, -0.161753, 0.061175, 0.114463, 0.073654, 0.085522, -0.12304, -0.109171, -0.278599, 0.194097, 0.085685, -0.068064, -0.087846, 0.021723, 0.07654, -0.190499, -0.15506, -0.077341, 0.02268, -0.096176, 0.030885], [-0.139244, 0.074141, -0.066362, 0.020765, -0.025048, -0.117108, -0.018364, -0.018035, 0.052027, -0.012557, 0.082665, 0.136368, 0.156886, 0.060222, 0.029423, 0.001052, 0.075541, -0.0552, -0.101798, 0.053447, 0.15027, 0.064719, 0.123485, 0.235004, 0.087997, 0.168711, 0.021146, 0.035002, -0.328301, 0.010005, -0.033958, 0.022112], [-0.127119, -0.087237, 0.123069, -0.181323, -0.076212, -0.163788, -0.003183, 0.075525, -0.155993, -0.125869, 0.118925, 0.083237, 0.023431, -0.017989, 0.009355, -0.131523, 0.055196, 0.049074, -0.22878, -0.370003, 0.028561, -0.00085, -0.043601, 0.008743, -0.048238, -0.039791, -0.012305, -0.022947, 0.059573, 0.026553, 0.068163, 0.205061], [0.031267, -0.097686, -0.159837, -0.14732, -0.090238, -0.151735, -0.127083, -0.170716, -0.082801, 0.010771, -0.151922, 0.109954, -0.031898, -0.006868, 0.123798, 0.111457, 0.110597, 0.013908, 0.087153, -0.412358, -0.067691, -0.017098, 0.082423, -0.228031, -0.245196, 0.123436, 0.033288, 0.056334, -0.233416, -0.242073, -0.236569, -0.041425], [0.086817, 0.08129, 0.006603, -0.092924, -0.164861, -0.020502, 0.04853, 0.053223, -0.144511, -0.12867, 0.135369, -0.046244, 0.220239, -0.034984, -0.13704, -0.082189, -0.158458, 0.085158, -0.019488, -0.017762, -0.139569, 0.066157, 0.137442, -0.101176, 0.063267, 0.188576, 0.0315, 0.098044, -0.278535, -0.091327, 0.217068, 0.045477], [0.122261, -0.157331, 0.011769, -0.048612, 0.088233, 0.007797, -0.017062, 0.147048, -0.139895, 0.153523, 0.1025, 0.001401, -0.020269, 0.006819, 0.119363, 0.045786, 0.087684, 0.030057, 0.01484, 0.038218, 0.185534, -0.146629, 0.145911, 0.085912, 0.178135, 0.088634, -0.116488, 0.006134, -0.451302, -0.048859, -0.073351, -0.003695], [0.146392, -0.088154, -0.136537, 0.192671, -0.026684, 0.129279, 0.088654, 0.033231, -0.04043, 0.055733, 0.018556, -0.161324, 0.127394, 0.022432, 0.00885, 0.138608, -0.158493, 0.108056, 0.018747, 0.111246, 0.092832, 0.072348, 0.112093, 0.128303, 0.083908, 0.033662, 0.063464, 0.124467, -0.20483, -0.084591, -0.09148, -0.137191], [-0.01778, -0.011565, 0.107604, 0.019382, 0.022167, -0.122301, 0.019265, -0.189544, 0.057909, 0.116967, 0.149495, 0.088962, 0.006276, -0.016846, -0.065512, -0.039115, -0.087573, 0.092341, -0.080259, 0.087013, 0.038851, -0.006773, -0.070122, 0.147831, 0.037544, 0.06389, -0.031777, 0.119107, -0.143718, -0.064843, 0.099908, -0.005909], [0.142182, 0.218238, -0.106906, -0.07583, -0.080558, 0.137526, 0.053052, 0.019832, -0.04521, -0.099359, 0.110417, -0.117444, 0.138264, -0.143527, -0.121028, 0.00172, 0.00661, 0.023583, 0.200498, 0.201442, -0.030222, -0.213941, 0.12216, 0.139806, 0.135301, 0.000865, 0.034583, -0.134244, 0.04343, -0.085617, -0.058137, -0.024388], [0.021147, -0.016774, 0.043161, 0.005504, -0.097751, 0.271723, 0.074826, 0.162251, 0.127499, -0.1491, 0.001698, 0.069635, 0.071291, -0.013112, -0.138119, 0.027202, 0.186149, 0.075259, 0.176789, 0.168129, 0.139016, 0.056974, 0.158848, -0.101722, 0.120217, -0.023514, 0.074417, 0.019715, 0.243594, 0.057201, -0.179546, -0.04284], [0.130298, 0.108566, -0.011878, -0.051682, -0.146032, 0.057927, 0.113792, 0.080257, -0.1478, -0.215861, -0.102031, 0.003772, 0.072348, -0.023404, 0.063951, 0.132047, -0.001542, 0.013194, 0.101428, 0.197738, -0.139613, -0.107669, 0.136762, 0.04282, -0.001928, 0.088733, -0.050288, 0.072467, 0.010698, 0.036659, -0.184461, -0.215587], [-0.071028, -0.025217, -0.122186, 0.021684, 0.032321, 0.004433, -0.004765, 0.069138, -0.367176, -0.29495, -0.018235, 0.050001, -0.046448, -0.3489, -0.061659, 0.105122, -0.239188, -0.116715, 0.01614, 0.091419, -0.299191, -0.368178, 0.123309, -0.166851, 0.005968, 0.122169, 0.082702, -0.066944, 0.025281, -0.209611, -0.124317, -0.351536], [0.156651, -0.189144, 0.012458, -0.071751, 0.029887, 0.024044, -0.25251, -0.085185, -0.295508, -0.101744, -0.124929, -0.170864, 0.117703, 0.093381, -0.075346, 0.074147, 0.17245, -0.052358, 0.075994, -0.089815, -0.086276, -0.099194, 0.122279, -0.115526, -0.018218, 0.066961, 0.043097, -0.092346, 0.336031, -0.070198, 0.05506, -0.159101], [-0.058347, -0.033887, 0.237407, -0.008413, -0.090522, -0.054911, 0.071441, 0.005059, -0.059444, 0.069922, -0.082349, -0.13406, 0.103904, -0.083262, 0.007423, 0.140939, 0.005557, -0.019328, -0.009405, 0.396581, 0.179631, 0.157755, -0.044358, -0.118646, 0.234169, 0.163011, 0.025765, -0.01975, 0.197529, -0.170774, -0.259166, -0.251455], [0.045733, -0.165286, 0.067311, 0.115076, 0.268796, 0.165274, -0.245848, -0.05173, 0.112483, 0.286873, -0.166305, -0.111187, 0.136538, 0.004669, -0.037539, 0.130426, -0.019544, -0.077863, 0.142451, -0.031602, 0.212926, -0.183937, 0.182935, 0.18057, 0.355524, 0.018901, -0.208753, 0.095352, -0.941282, -0.037135, 0.122569, -0.189854], [-0.058029, -0.088288, -0.162488, 0.095238, 0.010586, -0.018797, -0.058787, -0.003529, -0.268833, -0.059279, 0.023612, 0.050809, -0.203762, -0.245231, 0.091278, -0.118887, -0.183816, -0.15189, -0.209464, -0.000346, -0.178788, -0.154396, -0.131446, 0.05321, -0.017759, 0.03027, -0.008419, 0.054524, -0.205739, 0.012178, 0.096589, 0.055352], [0.067675, -0.123832, -0.013343, -0.228796, -0.162418, -0.038331, -0.029602, -0.076321, -0.155005, -0.19, 0.16849, 0.073364, 0.122808, -0.20208, -0.08641, -0.021917, -0.363687, 0.083684, 0.064632, -0.172806, -0.189338, -0.085636, 0.174935, -0.163308, -0.121995, 0.01936, -0.003787, -0.136326, 0.075043, -0.387653, -0.095395, 0.06451], [0.011007, -0.114539, 0.005688, -0.439703, 0.011223, 0.169774, -0.087775, 0.116965, -0.073105, -0.219566, -0.112404, 0.030823, 0.221669, -0.177886, 0.067062, 0.013853, -0.238806, 0.036401, 0.312186, -0.18697, -0.098162, 0.107415, 0.040832, -0.151055, -0.074066, 0.140803, 0.058128, 0.07377, -0.054154, -0.182955, 0.136363, 0.088342], [-0.020896, -0.154634, -0.076823, -0.007288, -0.292279, 0.125612, 0.082806, 0.10138, 0.189263, -0.142187, 0.234775, 0.147461, 0.235655, -0.037797, 0.016068, 0.103929, 0.239024, 0.138658, 0.193808, -0.029614, 0.064204, 0.078722, 0.076373, -0.052551, 0.044921, 0.119013, -0.148567, -0.041584, -0.52084, -0.156095, -0.017799, -0.203724], [-0.006199, 0.023196, 0.181463, 0.161363, -0.010141, 0.042541, -0.001322, -0.272367, 0.110714, 0.123602, 0.163525, -0.049811, 0.163276, -0.058435, -0.049775, -0.138985, 0.013161, -0.07223, -0.041267, 0.247757, 0.123328, 0.124015, 0.068951, 0.144449, 0.059813, 0.078636, -0.023404, 0.081727, -0.187866, -0.000999, 0.081544, 0.163384], [0.034904, -0.046992, -0.214647, -0.019757, 0.029137, 0.210343, -0.077947, 0.19785, -0.138908, -0.149528, 0.082988, -0.14159, -0.053069, -0.149877, -0.104335, 0.181771, -0.120499, 0.059017, 0.057369, 0.069883, -0.060757, -0.221044, 0.143514, 0.021704, -0.016116, 0.211128, 0.039046, -0.008003, -0.266765, 0.00828, -0.031301, -0.075103], [-0.071617, -0.284822, 0.061562, -0.252556, 0.014668, -0.104959, -0.095325, 0.170458, -0.25971, -0.128838, -0.255622, -0.029371, 0.032323, 0.04791, -0.287485, -0.248772, -0.066746, -0.136953, -0.008855, -0.467837, -0.073654, -0.022839, -0.072401, -0.250836, -0.273446, 0.009795, 0.054596, -0.076845, 0.2072, 0.267697, 0.033533, -0.120611], [0.065775, -0.007105, -0.098249, 0.072711, -0.11582, -0.145159, 0.005309, 0.10866, 0.243081, -0.075902, 0.087017, -0.074711, 0.202736, 0.104407, -0.046938, 0.232677, 0.126585, 0.115215, 0.03148, -0.002187, 0.12476, 0.06438, 0.161064, 0.10426, -0.100236, 0.097334, -0.095798, -0.053809, -0.08938, -0.101103, 0.293297, 0.191807], [0.020681, -0.004227, -0.209525, -0.33631, 0.02879, -0.093691, 0.042953, 0.067931, 0.027195, -0.008272, 0.078315, 0.129309, 0.018028, -0.122903, -0.110725, -0.145766, -0.024132, -0.036805, -0.22934, -0.442541, -0.033742, 0.002016, 0.005531, -0.10195, -0.083591, 0.039349, 0.045752, 0.050827, -0.027186, -0.28225, 0.114509, 0.239862], [0.097235, 0.006465, 0.113731, 0.128995, -0.16142, -0.110743, -0.067608, 0.156378, 0.177794, 0.16186, 0.108977, -0.006037, -0.100572, 0.077459, 0.057654, -0.026515, 0.060465, 0.00359, 0.059479, -0.05609, -0.00742, 0.095597, -0.092586, -0.025242, 0.055456, 0.016495, 0.109021, 0.070875, 0.212867, -0.059772, 0.030048, -0.118234], [-0.035005, 0.053057, 0.017192, 0.06796, -0.133109, -0.039722, -0.044583, -0.103881, 0.122673, 0.132376, 0.114817, -0.118977, -0.310028, -0.045229, 0.02537, -0.145986, 0.105446, -0.071851, -0.083315, 0.248419, -0.076597, 0.152964, -0.115279, 0.093287, 0.100809, -0.015534, -0.005227, 0.13732, -0.353067, -0.159887, -0.036607, 0.062623], [-0.132891, 0.16013, 0.068814, 0.077634, -0.004693, 0.162165, 0.102782, 0.006501, 0.145532, 0.015824, -0.077089, 0.075496, -0.036865, 0.020611, -0.093282, 0.029453, -0.094282, 0.162511, 0.093388, 0.084335, 0.09313, 0.1631, -0.097541, -0.045513, 0.063958, -0.138063, 0.102287, 0.16134, 0.03229, 0.017401, 0.011029, -0.052604], [0.103498, 0.164373, 0.06954, -0.356196, -0.122362, 0.141343, 0.020807, 0.130318, 0.044574, -0.236099, 0.115445, 0.183912, 0.058908, 0.138103, -0.073596, 0.087421, 0.105234, 0.119423, 0.309535, 0.011941, -0.096637, 0.151725, 0.068746, -0.136095, -0.12851, 0.015076, 0.018421, -0.079475, 0.295877, -0.1024, 0.126642, -0.007377], [0.019964, -0.179886, -0.127055, -0.177696, -0.068964, 0.10598, -0.051264, 0.259813, -0.08773, -0.152931, -0.123885, 0.032633, 0.31421, -0.0774, -0.109319, 0.130143, -0.150428, 0.141335, 0.106211, -0.078039, 0.004418, -0.038843, 0.236243, -0.149253, -0.227145, 0.264217, -0.067602, -0.132517, 0.02459, -0.176584, -0.210161, 0.054441], [-0.001197, -0.01619, 0.108583, 0.002571, -0.083896, -0.175613, -0.002494, -0.175833, 0.003215, 0.003382, -0.10572, -0.001314, -0.132196, 0.055452, -0.014626, 0.005756, -0.076201, -0.18206, 0.02461, 0.105366, -0.036909, -0.111191, -0.044134, -0.164882, 0.019497, -0.021918, -0.105015, -0.083104, -0.061903, -0.012642, -0.036341, 0.074715], [-0.123254, 5.9e-05, -0.011544, -0.02346, -0.074802, 0.096723, 0.080078, -0.00615, 0.158359, 0.020767, -0.056402, -0.171324, 0.083918, 0.064766, -0.130004, 0.055701, 0.140999, -0.011786, -0.071693, 0.065869, 0.001072, 0.213943, 0.011185, 0.030644, 0.038039, -0.045451, -0.073939, -0.078245, 0.050273, -0.007824, 0.1052, -0.114032], [-0.078337, -0.086624, -0.006083, -0.048878, 0.030141, 0.343524, 0.080454, 0.107405, 0.109162, 0.033092, 0.020258, 0.006733, -0.094114, -0.022677, 0.051949, 0.157913, -0.090783, -0.095189, 0.146225, 0.164786, -0.032089, 0.111677, 0.098671, -0.013058, 0.055257, -0.062754, -0.044928, 0.05268, -0.502473, -0.074505, 0.0417, -0.074911], [-0.00067, -0.048011, -0.187734, -0.024376, -0.129316, 0.040032, -0.152549, 0.193325, -0.123615, -0.000956, 0.100496, 0.131585, -0.017971, 0.028216, 0.077242, 0.129955, -0.065357, 0.078838, 0.062101, 0.114027, -0.133042, 0.046864, 0.037768, -0.03871, -0.018404, 0.044954, 0.019196, -0.030009, -0.017588, 0.08569, 0.058756, -0.049909], [0.151497, -0.061182, -0.146556, 0.046564, 0.067704, -0.007448, 0.089274, -0.03062, 0.01574, 0.008264, -0.113946, -0.15752, 0.111164, -0.037578, 0.073762, 0.092261, -0.140225, 0.052624, -0.183716, -0.130273, -0.088603, 0.021811, 0.087614, -0.151861, -0.045619, 0.259506, -0.124119, -0.13818, -0.123058, -0.169373, -0.105768, -0.182433], [0.17985, 0.098262, 0.082498, 0.182137, -0.037567, 0.065374, -0.123433, 0.094481, 0.00357, -0.098171, -0.076139, -0.230351, 0.204096, -0.064581, 0.058748, 0.075162, 0.006273, 0.08619, 0.215271, 0.258713, 0.073208, -0.105219, 0.039767, 0.137302, 0.151081, -0.004284, -0.019038, -0.04984, 0.011923, -0.008714, 0.115905, 0.011337], [-0.069045, 0.133652, 0.040522, -0.143076, 0.013724, -0.210765, -0.010621, -0.118838, 0.170282, 0.013696, -0.000829, 0.002216, 0.189895, -0.037987, -0.079404, -0.104136, 0.016793, -0.040227, -0.110983, 0.181205, 0.199557, 0.142534, -0.108889, 0.234859, -0.026996, 0.123087, 0.102574, 0.189202, -0.459447, -0.026226, 0.100315, 0.231238], [0.137852, 0.056821, 0.146133, 0.02986, -0.124691, -0.09768, 0.047214, -0.145862, -0.126037, -0.119936, -0.002385, -0.147659, -0.140848, 0.003442, -0.143744, -0.189848, -0.037373, -0.07184, -0.051129, 0.001798, 0.056447, 0.05457, -0.130948, -0.015659, 0.018562, -0.10033, 0.087414, 0.05568, -0.147801, -0.128069, -0.137172, -0.133097], [-0.001076, 0.045664, 0.088881, -0.078037, -0.06702, 0.145531, 0.08311, 0.202441, 0.005377, -0.043121, -0.084145, 0.026336, -0.036571, 0.095029, 0.078248, 0.075696, -0.009888, 0.072755, 0.053293, 0.066742, 0.015345, -0.008486, 0.111504, -0.080789, 0.029033, 0.142421, -0.111708, -0.07939, -0.033008, -0.135484, -0.124993, -0.048455], [0.05795, 0.091577, 0.051404, 0.136454, 0.259654, -0.008261, -0.025655, 0.125478, 0.076386, 0.123789, -0.16801, -0.068325, 0.310113, 0.09905, 0.015892, 0.052734, -0.203905, -0.067434, -0.039099, 0.099857, -0.094538, -0.135387, 0.052968, 0.086234, 0.07328, 0.017788, 0.123734, 0.130707, 0.010536, 0.019733, -0.062861, -0.001554], [0.046756, 0.137537, -0.000505, 0.009796, -0.074743, -0.039441, 0.150709, 0.056003, 0.11742, -0.063398, -0.029216, 0.01551, 0.04, -0.053159, -0.035268, 0.035951, 0.09788, -0.042555, 0.096424, -0.011168, 0.007433, 0.142079, -0.097898, -0.030332, 0.015951, -0.14361, -0.010635, 0.110372, 0.218353, 0.077798, 0.115411, -0.068532], [0.188913, -0.022264, 0.097622, -0.034278, -0.111082, -0.027372, 0.017125, 0.203004, -0.125326, -0.079739, -0.011215, -0.150557, 0.125506, 0.016738, 0.039849, 0.104661, 0.104095, 0.070653, 0.030862, -0.086157, -0.048868, -0.019649, -0.108206, -0.213681, -0.115185, -0.066217, 0.05383, -0.201121, 0.351102, 0.012151, -0.177565, -0.07649], [-0.18327, 0.082403, -0.151697, 0.100946, -0.054629, 0.086129, 0.156639, 0.062451, -0.063768, 0.031066, -0.045106, 0.082456, 0.006012, 0.038664, 0.022044, 0.031811, -0.101085, -0.144538, -0.102792, -0.04599, -0.268489, 0.041938, -0.089226, -0.086577, -0.239365, 0.078378, 0.028554, 0.150537, -0.028287, -0.042909, -0.02495, -0.147867], [-0.064305, -0.100187, 0.009274, 0.123097, 0.05318, -0.085023, -0.064969, 0.081781, -0.058713, 0.170838, 0.057828, -0.084083, -0.182866, 0.102273, 0.013457, -0.160364, -0.129476, 0.067863, -0.212195, 0.072624, -0.013158, -0.056476, -0.021492, 0.100169, 0.126969, 0.110463, 0.073026, 0.015625, -0.269829, -0.097836, 0.111284, 0.013652], [-0.296602, 0.034315, 0.035916, -0.361906, 0.024921, -0.23903, 0.108289, -0.242347, -0.009434, -0.213424, -0.012125, 0.044991, -0.085892, 0.084808, -0.070008, -0.128447, 0.127993, -0.052048, -0.260874, 0.012923, 0.253774, 0.07286, -0.066726, -0.067129, -0.105472, -0.056216, -0.042403, -0.077909, 0.109558, 0.188817, 0.19466, 0.061009], [0.076509, 0.072555, 0.057132, -0.02265, 0.033829, 0.101398, 0.013412, 0.013818, -0.205972, -0.002218, 0.044912, 0.06274, -0.029976, -0.174827, -0.138484, 0.167078, -0.052355, 0.12645, -0.015872, -0.255701, -0.123571, -0.175009, 0.14827, 0.047874, -0.033273, 0.12589, -0.291121, 0.014945, -0.405401, -0.039067, -0.123806, -0.124728], [0.023279, -0.078612, 0.155541, -0.042796, 0.014138, -0.232646, 0.06348, 0.19901, -0.058698, 0.043969, -0.235255, -0.122873, -0.087807, -0.07796, -0.047883, -0.189406, -0.272108, -0.103622, -0.102765, -0.009886, -0.066693, -0.095821, -0.196327, -0.08241, 0.122025, 0.063279, -0.037668, -0.016716, 0.156368, -0.006193, -0.095557, -0.239831], [-0.104796, -0.287476, -0.002361, 0.119807, 0.233372, -0.070854, -0.101525, -0.048567, -0.242893, 0.199331, -0.037557, -0.128873, -0.076945, -0.110439, 0.073427, -0.131402, -0.337477, -0.190191, 4.1e-05, 0.01065, -0.047103, -0.488954, -0.031882, 0.142529, 0.229904, 0.071191, -0.048648, -0.074988, -0.253356, 0.055766, -0.154138, 0.029946], [-0.23439, -0.062202, 0.109562, -0.100668, -0.132403, -0.241113, 0.014776, -0.176313, 0.011481, -0.091287, -0.029293, -0.09829, -0.416382, 0.074161, -0.097027, -0.097504, -0.092773, -0.432504, -0.258606, -0.032533, 0.124999, 0.025979, 0.001697, -0.031367, -0.086024, 0.11597, 0.020761, 0.078468, 0.088757, 0.074754, -0.000731, 0.107342], [-0.064615, 0.00621, -0.075944, 0.024549, -0.068427, -0.169867, 0.052079, -0.005463, 0.111266, 0.158217, 0.047398, 0.021939, -0.115794, 0.165, -0.152862, -0.150153, 0.15344, -0.15657, -0.230445, 0.062037, 0.039066, 0.082441, 0.013381, 0.077029, 0.019897, -0.1285, 0.092852, 0.171615, -0.135767, -0.201917, 0.09775, 0.036466], [0.104088, -0.089943, 0.004249, 0.178278, -0.014962, 0.122824, 0.06133, 0.203445, 0.097179, 0.097496, 0.041273, -0.167643, 0.115757, -0.023365, -0.058047, 0.164502, 0.081066, 0.206169, 0.094465, 0.252805, 0.044907, 0.137055, -0.011683, 0.036364, 0.070398, 0.030822, -0.022959, 0.040795, -0.090284, -0.003159, 0.020951, 0.036069], [0.095108, 0.107163, -0.012609, 0.069451, 0.047008, 0.072978, 0.069989, 0.026043, 0.102225, 0.088347, 0.090007, 0.039622, 0.219013, 0.098863, 0.04566, 0.077662, 0.12985, 0.174448, 0.19745, 0.045206, -0.016021, 0.040027, 0.213112, 0.01147, -0.008696, 0.02924, 0.10664, 0.044519, -0.229208, -0.146694, 0.109536, 0.097309], [-0.2799, -0.010796, -0.065035, -0.108218, -0.015748, -0.644774, 0.062114, -0.466109, -0.12379, -0.041514, 0.056975, 0.042848, -0.254191, -0.071578, -0.069463, -0.430839, -0.001774, -0.361083, -0.430539, -0.020038, -0.001763, -0.082304, -0.233857, 0.136596, -0.013284, -0.077593, 0.021577, 0.126805, -0.216773, 0.125534, -0.105394, 0.046053], [-0.023727, 0.158969, -0.002477, -0.173683, -0.002137, -0.102114, 0.152076, -0.165527, 0.064963, -0.094939, 0.146761, 0.126642, 0.096083, 0.123555, -0.117988, -0.003437, 0.102371, -0.120823, -0.173846, -0.039087, 0.142223, 0.127892, -0.005209, 0.012596, 0.041646, 0.021797, -0.033278, 0.087867, -0.117928, -0.079206, 0.176049, 0.081856], [-0.187673, -0.048177, -0.076337, -0.031971, 0.081778, -0.127045, 0.120848, -0.124626, -0.077035, -0.004631, 0.109544, -0.025649, -0.071719, 0.063415, -0.083372, -0.051421, -0.087244, -0.253997, -0.152647, 0.145156, 0.157465, 0.021882, -0.060174, 0.117461, -0.110449, 0.098507, 0.088647, 0.126025, 0.083787, -0.033141, 0.113595, -0.059063], [-0.023054, 0.062154, -0.080851, 0.103766, -0.120691, 0.112256, -0.009426, -0.038911, 0.202199, 0.026317, 0.057169, -0.025228, 0.136702, -0.045445, -0.010649, 0.118343, 0.039192, 0.107326, 0.104403, 0.074204, 0.028122, 0.047848, 0.054385, 0.103276, 0.142898, 0.157531, 0.007428, -0.032061, -0.218522, 0.085103, 0.079431, -0.024494], [-0.092635, 0.029986, -0.017351, -0.035042, 0.155658, -0.380857, -0.024278, -0.29533, -0.001912, -0.056989, 0.106635, 0.05749, -0.105654, -0.071842, -0.040598, -0.145877, 0.15251, -0.131127, -0.296197, -0.044707, 0.079838, 0.068275, -0.082317, 0.085906, -0.045908, 0.144961, 0.05389, 0.130377, 0.082079, -0.1114, -0.021411, -0.132154], [-0.086229, 0.124648, -0.039543, -0.205296, 0.004872, -0.017554, -0.028027, 0.13169, -0.092568, -0.142141, 0.002322, 0.057023, 0.087577, 0.027381, -0.142318, 0.010709, 0.111912, 0.079102, 0.021917, -0.152923, 0.120773, 0.144811, -0.10444, -0.015123, -0.06805, 0.136382, 0.006314, 0.12577, 0.131304, 0.028639, 0.049916, 0.109492], [0.039171, -0.273682, -0.135627, -0.12894, -0.008721, -0.316722, -0.0583, -0.230323, -0.365314, -0.135477, 0.075964, 0.122451, 0.167883, -0.030734, -0.13472, -0.128476, -0.298802, 0.02998, -0.0886, -0.098971, -0.230992, -0.151547, -0.072849, -0.11727, -0.331129, 0.03613, -0.007888, -0.048905, -0.206611, -0.002737, -0.406413, -0.363393], [0.089855, -0.013725, 0.131262, 0.022816, -0.061701, 0.180495, -0.07189, -0.130345, -0.28569, 0.047147, -0.111504, 0.092644, 0.09085, 0.103808, 0.016788, 0.081898, -0.107989, 0.143169, -0.067411, -0.237743, 0.017286, -0.098753, 0.247088, -0.06491, -0.260635, 0.046305, 0.003957, -0.126594, 0.195291, -0.100769, -0.224286, 0.016215]], [0.016039, 0.022256, -0.030624, -0.004329, 0.147044, -0.055117, 0.131164, -0.164386, -0.122708, -0.033559, -0.012873, 0.042802, -0.254076, 0.109748, -0.12682, 0.032412, 0.104785, 0.007027, -0.09185, -0.224396, 0.033193, 0.02021, 0.063748, 0.076454, -0.162572, -0.20382, 0.024094, 0.171907, -0.012465, -0.125853, -0.120377, -0.081384]),
    ([[0.102903], [-0.053098], [-0.169186], [-0.204036], [-0.154249], [0.090107], [-0.036831], [0.223904], [-0.271758], [-0.172089], [-0.047888], [-0.031883], [0.308682], [-0.134062], [-0.031277], [0.137663], [-0.062377], [0.141631], [0.279013], [-0.332737], [-0.200395], [-0.191808], [0.162319], [-0.243218], [-0.134338], [0.050036], [-0.057073], [-0.172335], [-0.274977], [0.205032], [-0.046651], [-0.121862]], [0.114052]),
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

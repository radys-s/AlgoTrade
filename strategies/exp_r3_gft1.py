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
SEQ_WI = [[0.234592, -0.387338, -0.523381, -0.322946, -0.36126, -0.516568, -0.1414, -0.53401, -0.612456, -0.545124, 0.081972, -0.250731, -0.165048, -0.262412, -0.099663, -0.200273, -0.176449, -0.058947, -0.112453, -0.165064, -0.280691, 0.360393, -0.220879, -0.039581, -0.206051, -0.180452, -0.195987, -0.112052, 0.092447, -0.006395, 0.018723, -0.169581, 0.014095, -0.063907, -0.161531, 0.113142, 0.050773, -0.126774, 0.007575, -0.106572, -0.146471, 0.067454, 0.0251, -0.003867, -0.134736, -0.024282, -0.248504, -0.005455], [-0.118449, 0.158273, 0.014893, -0.084946, 0.206866, -0.012048, 0.299666, 0.089934, -0.044525, 0.260811, -0.120303, 0.162688, -0.117976, -0.277569, -0.11013, 0.081395, 0.231191, -0.019539, -0.106422, -0.104515, 0.220497, -0.223442, 0.602238, -0.52786, -0.352405, -0.198649, -0.161446, 0.043059, -0.088699, -0.311498, 0.219021, 0.048319, 0.17862, 0.080215, 0.008197, 0.014291, -0.00911, 0.061354, -0.00052, 0.123202, -0.451695, -0.095497, 0.304998, -0.04777, -0.149221, 0.156888, 0.106245, 0.174676], [-0.192065, -0.086949, -0.157928, 0.133898, 0.05593, 0.182, -0.131604, -0.047784, -0.194477, -0.151897, 0.120933, -0.124235, -0.081579, -0.010913, -0.159699, 0.14717, -0.355534, -0.452943, -0.358875, 0.103543, -0.440697, 0.284787, -0.071326, -0.02019, 0.172921, -0.038061, 0.138347, 0.113635, -0.543182, -0.039929, 0.247393, 0.038944, -0.143932, -0.213395, 0.121078, -0.093706, -0.00549, 0.027603, 0.359158, -0.122987, 0.128511, -0.326261, -0.109689, -0.20582, 0.070358, -0.01413, 0.411105, -0.104057], [0.063924, 0.124461, 0.037367, 0.135543, 0.265918, -0.12829, -0.030659, -0.148176, -0.325569, 0.192462, 0.105988, 0.127897, -0.298174, -0.192792, 0.153013, 0.240029, -0.217338, -0.182568, -0.004366, 0.26537, -0.130254, -0.097533, 0.052322, -0.126035, -0.307476, -0.056081, -0.205473, 0.162966, -0.308022, -0.263454, 0.023558, 0.225804, -0.009168, -0.02004, 0.099401, 0.226794, 0.027216, 0.210767, -0.130607, -0.119619, -0.055622, 0.048644, -0.000884, -0.084957, -0.068135, 0.320735, 0.003793, -0.111064], [-0.537099, 0.127455, -0.303292, -0.120582, 0.089519, 0.396057, -0.274322, 0.132544, 0.041698, 0.253343, -0.095023, -0.291981, -0.088693, -0.434341, 0.098005, -0.060795, -0.44646, -0.482983, 0.134279, 0.141995, -0.015196, -0.060524, -0.169492, -0.147999, -0.174548, 0.262817, -0.363095, 0.450695, 0.099612, -0.543321, 0.392465, 0.10794, -0.587551, 0.113007, -0.057032, -0.098946, 0.151082, -0.36156, -0.187779, 0.062356, -0.15705, -0.099782, 0.096731, -0.218654, -0.103392, 0.500046, 0.182893, 0.264833], [0.162712, 0.291273, 0.597668, -0.016114, -0.576626, 0.395194, 0.104351, -0.040464, 0.007742, -0.452144, 0.160597, 0.218849, -0.080107, 0.122483, -0.020451, 0.14959, 0.354697, -0.30492, 0.329458, -0.015678, -0.407714, -0.354685, -0.149469, -0.472245, -0.078554, -0.576205, 0.11073, 0.286873, 0.255673, 0.314296, -0.233101, 0.398559, 0.15691, 0.070709, 0.031902, -0.097007, 0.255545, -0.426785, -0.057818, -0.161884, -0.036482, -0.657308, -0.207559, 0.000857, -0.015677, 0.078179, -0.097274, -0.000467], [-0.046458, -0.069213, -0.220944, 0.303247, -0.1076, 0.031833, -0.568019, -0.290833, -0.178496, -0.358595, 0.021118, -0.064989, -0.066115, -0.1183, -0.067745, -0.281715, 0.255671, 0.574665, 0.024899, -0.175185, 0.125634, 0.043039, 0.244139, -0.147372, 0.441197, 0.247121, -0.284313, -0.179309, -0.221273, 0.210947, -0.112218, 0.012799, 0.024453, -0.254691, -0.147795, -0.316247, 0.187364, -0.095615, 0.004673, 0.178194, 0.056735, 0.30058, 0.223989, -0.114714, 0.185409, -0.031874, -0.02974, 0.130326], [0.003293, -0.244392, -0.453234, -0.035394, -0.208485, 0.079978, -0.827362, -0.254748, -0.095369, 0.073718, -0.088973, -0.128816, -0.002794, -0.173276, -0.058679, -0.043974, 0.135501, 0.318285, 0.010656, -0.14859, -0.104307, -0.083266, 0.158435, -0.233807, 0.231296, 0.319189, -0.233039, -0.012637, 0.000444, 0.103254, -0.000764, 0.120498, 0.174588, 0.075803, -0.162022, -0.022371, 0.229284, -0.114071, 0.022114, 0.183697, 0.01389, 0.258333, -0.06023, -0.079092, 0.061499, -0.092917, -0.1351, 0.237957], [0.07415, -0.273553, -0.522702, 0.23749, -0.352224, -0.083703, -0.649888, -0.257811, 0.063508, -0.11634, -0.255458, 0.19033, -0.223706, -0.258245, 0.05083, -0.299704, 0.113055, 0.350264, 0.167425, -0.270501, 0.1361, -0.034489, 0.195945, -0.011739, 0.167895, -0.021888, -0.220044, -0.204466, 0.076537, 0.513029, -0.09646, 0.191114, 0.074139, -0.057853, 0.131874, 0.071668, -0.159679, -0.09376, -0.098064, -0.083161, -0.101512, -0.05543, 0.007629, 0.018629, 0.209065, -0.186562, 0.115994, 0.17879], [-0.13609, 0.332373, -0.145969, -0.172848, 0.25563, 0.472982, 0.1809, 0.587224, -0.318559, 0.095923, -0.341736, 0.202835, 0.177467, -0.138842, -0.271947, 0.408434, -0.285677, 0.095058, -0.279269, 0.165076, -0.495552, -0.082603, -0.573533, 0.345778, -0.07455, 0.011642, 0.218207, -0.335174, 0.216519, 0.098595, -0.076021, 0.294804, 0.093937, 0.195117, 0.08671, -0.166567, -0.039039, -0.014607, 0.042763, -0.426925, 0.013701, -0.122029, 0.183946, 0.019093, -0.066528, -0.052774, 0.237244, -0.104825], [0.060318, 0.087211, 0.080718, 0.013248, -0.141897, -0.172186, -0.025102, 0.002565, 0.079245, -0.076603, -0.262869, 0.086713, -0.0318, 0.134227, -0.124063, -0.08698, -0.244826, -0.68485, -0.379606, -0.125136, 0.35271, 0.320003, -0.402782, 0.10897, -0.378373, -0.086985, -0.408879, 0.002222, 0.02496, -0.214166, -0.166897, -0.529248, 0.059916, 0.13728, 0.322621, 0.018492, -0.006228, 0.041088, 0.008227, -0.161346, 0.093051, -0.007366, 0.115234, -0.004393, 0.0055, 0.20395, -0.146572, -0.017898], [-0.100905, 0.112564, -0.261843, -0.31497, -0.203482, -0.081283, 0.159091, -0.248094, 0.353318, 0.050399, -0.170581, -0.523714, 0.055561, 0.058835, 0.009197, -0.172953, 0.179844, 0.384355, -0.156693, -0.097319, -0.268522, 0.212905, -0.225006, -0.333791, -0.201829, -0.278562, -0.330466, 0.124862, -0.136403, -0.267437, -0.0786, 0.203366, -0.074274, -0.092983, 0.060654, -0.105023, -0.306761, 0.051235, -0.051804, -0.074233, 0.098484, -0.073556, -0.064501, 0.129954, 0.249688, 0.127644, 0.017338, 0.119617], [0.027018, 0.03637, 0.111969, 0.035008, -0.141768, -0.038856, 0.098178, 0.304453, 0.091267, 0.108195, -0.163839, 0.103473, -0.150984, -0.164304, 0.262839, 0.058367, -0.252861, -0.547346, -0.467006, -0.18262, 0.41821, -0.0517, -0.201376, 0.151202, 0.057469, 0.065518, 0.082126, 0.141521, -0.011832, -0.089125, 0.118333, -0.176878, 0.031268, 0.194651, 0.252134, -0.135491, 0.125143, -0.045101, -0.084692, -0.051304, 0.050111, 0.117831, -0.148909, -0.016274, 0.034852, -0.080395, 0.022365, 0.089291]]
SEQ_BI = [0.041552, 0.085304, -0.194392, 0.170268, -0.028291, -0.050601, 0.141482, -0.01956, 0.051936, 0.150858, 0.186871, -0.057011, -0.055943, -0.01535, 0.302871, 0.09473, 0.516546, 0.576273, 0.697428, 0.61994, 0.369726, 0.26024, 0.582636, 0.377232, 0.539263, 0.763415, 0.76881, 0.558825, 0.565246, 0.339387, 0.614545, 0.340003, 0.032169, 0.149297, -0.040258, 0.265303, 0.112156, 0.307169, -0.077476, -0.060466, 0.055992, 0.023757, 0.240467, 0.003705, 0.236337, -0.149635, 0.093433, -0.267454]
SEQ_WH = [[0.177599, -0.053367, 0.366077, -0.044686, 0.005915, 0.146621, 0.066129, 0.037751, -0.065872, 0.115, -0.174136, 0.085173, -0.058686, 0.058525, -0.533886, 0.094234, 0.112342, -0.418541, 0.527769, 0.521864, -0.003512, -0.395725, 0.78488, -0.052464, 0.32768, 0.163881, 0.041158, -0.250789, 0.407799, 0.05247, -0.127717, 0.389703, 0.377961, -0.090801, -0.161227, 0.255373, 0.083849, 0.312723, 0.343453, -0.193274, 0.38523, -0.225582, -0.309721, -0.036376, 0.008337, -0.342471, 0.102826, 0.111547], [0.18684, 0.053467, -0.002031, -0.165452, -0.028784, -0.07239, 0.142251, -0.009462, -0.116653, 0.043866, -0.189241, 0.22595, 0.56438, -0.28727, 0.274217, 0.372208, -0.16327, -0.04875, 0.038632, 0.007111, 0.322493, -0.104025, 0.268846, -0.131881, 0.112441, 0.035492, 0.401466, 0.106713, 0.480028, 0.472959, 0.705133, -0.057653, 0.064154, -0.011872, -0.215441, 0.176794, 0.269321, -0.103421, -0.184997, -0.116721, -0.168213, -0.109664, 0.085101, 0.286965, -0.229542, -0.046439, 0.157911, -0.141083], [-0.055589, 0.69523, 0.379416, 0.4814, 0.442282, 0.373989, 0.201988, 0.585012, 0.289924, 0.244687, 0.059049, 0.80192, -0.067892, 0.303111, -0.212362, 0.311853, 0.070683, -0.379967, 0.539705, -0.714352, 0.180353, -0.664906, 0.28418, -0.127377, 0.385739, 0.450959, -0.384305, -0.216999, -0.080839, 0.298305, 0.523157, 0.220606, -0.070733, -0.075315, 0.371377, 0.089351, 0.043849, 0.218972, 0.277006, 0.200091, 0.211171, -0.165086, 0.118908, 0.084246, 0.107989, -0.183745, -0.098178, -0.020501], [0.353459, 0.002734, 0.157767, 0.246253, -0.535284, -0.03668, -0.016871, -0.23203, 0.159758, -0.340268, 0.117, 0.340117, -0.110052, 0.011597, -0.18289, -0.161289, 0.201824, -0.04237, 0.414825, -0.056077, 0.298663, -0.284907, 0.432712, 0.817838, 0.77797, 0.808944, 0.432701, 0.49722, -0.32177, 0.457364, 0.393202, -0.117316, 0.221349, -0.018835, -0.159857, 0.356195, 0.561215, -0.018797, -0.195803, -0.075464, 0.08451, -0.597768, -0.349835, 0.058892, 0.031805, -0.127058, -0.018883, 0.073104], [-0.084081, 0.005154, -0.0356, 0.001717, -0.026214, 0.340076, -0.335739, -0.067147, -0.172706, -0.47486, 0.151269, 0.153073, 0.151076, 0.065126, -0.080642, 0.088455, -0.03445, -0.207439, -0.218555, -0.2959, -0.359002, 0.164396, 0.432105, 0.073264, 0.71742, 0.309168, 0.036004, 0.123484, -0.425039, 0.213203, 0.166184, 0.075371, -0.217853, 0.343792, -0.227575, 0.19841, 0.401742, -0.276439, -0.062984, -0.07774, -0.109123, -0.283331, -0.126211, 0.126853, -0.198329, -0.101243, 0.318686, 0.014309], [0.183832, 0.079079, 0.320464, 0.046837, 0.17866, 0.059724, 0.31107, -0.199767, 0.095384, 0.506337, 0.160748, -0.007845, -0.123321, -0.108678, -0.305666, 0.316227, 0.75097, 0.453127, 0.450633, 0.631038, 0.373022, 0.318266, 0.426446, -0.213636, 0.083122, 0.257254, 0.870919, 0.119557, 0.376623, -0.114695, 0.804131, 0.210088, 0.271048, 0.003611, 0.043907, 0.157644, -0.207432, 0.308194, -0.201065, -0.061119, 0.099712, 0.102144, 0.089869, 0.013678, 0.009967, -0.139621, 0.034405, -0.24022], [0.188459, -0.025132, 0.389783, 0.394912, -0.084536, 0.172233, -0.126144, 0.133849, -0.13178, 0.430813, -0.053267, 0.156446, -0.66529, 0.056486, -0.408404, -0.076324, -0.133733, -0.462929, 0.32163, 0.265649, 0.138444, -0.704027, -0.107893, -0.582691, -0.285441, -0.505703, 0.185427, -0.923961, 0.169222, -0.125346, -0.658781, -0.06242, 0.358628, -0.249802, 0.23024, 0.31744, -0.119014, 0.19701, 0.395674, 0.201272, 0.14863, 0.027233, -0.109742, -0.249648, -0.119812, -0.024146, 0.260891, 0.177695], [0.126983, 0.152935, -0.108623, 0.222503, -0.042584, 0.10446, 0.073643, 0.116818, 0.217822, 0.051684, 0.29943, 0.301019, -0.138812, 0.249958, 0.241873, -0.207747, 0.153695, 0.331617, 0.095045, 0.158957, -0.002435, 0.356313, -0.213506, 0.243192, -0.158143, 0.317871, 0.077218, 0.385383, -0.539104, -0.128747, 0.202901, 0.406637, -0.048985, -0.17863, 0.232545, 0.092281, -0.010348, 0.446185, -0.089472, 0.425422, 0.196148, 0.285352, 0.01799, -0.319069, 0.107485, -0.179167, 0.154151, 0.22367], [0.058093, -0.054915, 0.734425, 0.388813, -0.160562, 0.372557, -0.004766, 0.029011, -0.097657, 0.062524, -0.005616, 0.001, -0.462349, 0.175188, -0.338306, -0.041733, -0.345772, -0.312465, 0.329054, 0.226412, -0.01633, -0.308452, -0.21109, -0.128307, -0.297596, 0.072342, -0.05459, -0.48898, 0.188385, -0.466429, -0.372031, -0.416681, 0.198549, -0.266089, 0.289947, -0.046774, -0.218052, 0.378379, 0.37993, 0.143942, 0.322648, 0.119225, -0.083768, -0.427557, 0.127814, -0.270994, 0.338769, 0.229111], [-0.229768, -0.38826, -0.060082, 0.103442, 0.102582, -0.128855, -0.104766, 0.329642, -0.256116, 0.060894, 0.277872, -0.225111, -0.23182, -0.294417, 0.022864, -0.002087, 0.459381, -0.095476, 0.081541, -0.099454, 0.003186, 0.018086, 0.093888, 0.072644, -0.224834, 0.13078, 0.318607, 0.489447, -0.35678, -0.243009, 0.389801, 0.17702, -0.33269, 0.01019, 0.218741, -0.389935, -0.256031, 0.067008, -0.266117, 0.311036, 0.161161, 0.486232, 0.449964, -0.088298, -0.318668, 0.001819, 0.141139, -0.197139], [-0.043768, -0.140842, -0.023047, -0.076831, 0.531237, -0.014268, 0.347635, 0.237295, 0.261164, 0.248024, 0.3711, 0.114863, 0.144971, -0.013649, 0.081357, 0.226909, 0.932123, 0.498049, 0.469239, 0.24873, 0.255857, 0.571677, 0.663874, 0.185121, 0.368565, 0.670707, 0.439558, 0.777776, 0.525559, 0.230888, 0.630997, 0.347998, -0.142542, 0.2115, -0.062493, 0.027857, 0.021316, 0.072311, -0.03675, 0.205897, -0.172599, 0.330769, 0.215087, 0.012953, -0.237793, 0.131208, -0.041328, -0.334682], [-0.142829, 0.03846, -0.292855, -0.533507, -0.287425, -0.412535, 0.232049, -0.163822, -0.046665, -0.616542, -0.211727, -0.197343, 0.393126, -0.04849, -0.113951, -0.318529, -0.210471, -0.297951, -0.364905, -0.437546, -0.093133, 0.19157, -0.06879, -0.058584, -0.174478, 0.063154, -0.78404, -0.14438, 0.155593, 0.329272, -0.174831, 0.005523, 0.024845, -0.180414, -0.187307, 0.226696, 0.216044, -0.384922, -0.193677, -0.121167, -0.121072, -0.16576, -0.001566, 0.330388, -0.034947, 0.011256, -0.188787, 0.270688], [0.089326, 0.071525, -0.298697, -0.013155, -0.231562, -0.359199, 0.447459, -0.154652, 0.305942, 0.217607, 0.160402, 0.050818, -0.065251, 0.39366, 0.308571, -0.235866, 0.636932, 0.044932, 0.242862, 0.235606, 0.402763, 0.364328, -0.527939, 0.14479, -0.437772, 0.063273, 0.610993, 0.353923, 0.60289, 0.193403, 0.017865, -0.037914, 0.134295, -0.095189, -0.135929, 0.251794, -0.541626, 0.353339, -0.121254, -0.069962, -0.200305, 0.410831, 0.036215, -0.177683, 0.243737, -0.233102, -0.288165, 0.118181], [-0.132803, 0.07442, -0.312927, -0.407106, -0.047543, 0.050712, -0.243241, 0.079457, 0.140983, -0.038046, -0.225733, 0.066616, 0.306349, -0.183117, 0.135756, -0.118937, -0.16264, -0.05293, -0.583305, -0.411944, 0.047225, 0.31233, -0.524831, -0.109986, -0.563035, -0.5646, -0.429094, 0.101258, -0.391986, 0.213752, -0.419043, 0.0518, -0.242517, 0.135483, 0.148769, -0.227248, -0.078466, -0.381057, -0.142785, -0.023466, -0.119839, 0.003515, 0.201319, 0.190801, 0.037197, 0.292161, 0.088169, -0.044132], [-0.387074, -0.128416, 0.127369, 0.126881, 0.371063, 0.589802, -0.343644, 0.378973, -0.551121, 0.222903, -0.147055, -0.076278, -0.025644, -0.374384, -0.552152, 0.139225, -0.322148, 0.029968, -0.115713, 0.452799, -0.459588, -0.624048, -0.024008, -0.178423, -0.414778, -0.146839, 0.299827, -0.213217, -0.135233, -0.819875, -0.315481, -0.012795, -0.007814, -0.143547, 0.009984, -0.026171, 0.051868, 0.058295, 0.46978, 0.006342, 0.409423, 0.070751, 0.006367, -0.322458, -0.565309, -0.059283, 0.738572, -0.090931], [-0.199966, 0.058011, 0.230419, -0.127633, -0.221999, -0.110291, 0.078535, 0.069729, 0.154091, -0.184177, -0.337777, 0.043415, -0.031361, 0.033861, 0.085756, -0.420641, -0.55658, -0.195141, -0.324646, -0.204238, -0.329255, -0.507347, -0.433889, -0.483136, -0.496541, -0.660437, -0.688895, -0.533875, -0.492762, -0.20271, -0.494969, 0.056031, -0.02984, -0.023299, 0.128639, -0.040159, 0.128414, -0.010835, 0.215556, -0.128707, -0.051878, 0.205478, -0.247217, -0.215483, 0.098665, 0.093938, 0.098362, 0.109534]]
SEQ_BH = [0.235232, -0.054273, 0.084201, -0.085619, -0.046638, 0.132738, 0.101759, 0.042913, -0.030448, 0.179152, 0.273004, 0.174417, 0.185483, 0.086689, 0.065453, 0.181501, 0.774083, 0.282819, 0.564824, 0.304116, 0.587496, 0.419622, 0.826646, 0.630694, 0.37622, 0.596102, 0.626143, 0.721376, 0.445359, 0.329743, 0.496725, 0.275046, 0.181844, 0.017364, 0.09628, -0.043051, 0.026693, -0.022274, -0.285088, 0.043994, -0.155372, 0.154173, 0.207092, -0.16957, 0.022437, -0.086049, -0.117494, -0.276785]
SEQ_HEAD = [
    ([[-0.0292, 0.019757, -0.1616, -0.062611, 0.008844, -0.137696, 0.030681, 0.048934, -0.043918, 0.015041, 0.081878, -0.084135, -0.021973, -0.006065, 0.037755, 0.041182, 0.100279, 0.070402, -0.012812, -0.016804, -0.085346, -0.050849, 0.020548, 0.089361, -0.04866, 0.025624, -0.053537, -0.144498, -0.087338, -0.16103, 0.139764, -0.020743, -0.026023, 0.083699, -0.035302, -0.132179, 0.070814, 0.10733, -0.129799, -0.026611, 0.048856, -0.114826, 0.059614, 0.068699, -0.109242, 0.104285, 0.001639, 0.053958, 0.082857, -0.074248, -0.004735, 0.036098, -0.056575, -0.136983, -0.095487, -0.087541, 0.005909, -0.114721, -0.01922, -0.03338, 0.203138, -0.04407, -0.070979, 0.005008], [0.064629, 0.070759, -0.037702, 0.14525, 0.10376, -0.045162, -0.034194, -0.135575, 0.114319, -0.055784, -0.109191, 0.038006, -0.017423, -0.110415, -0.049152, 0.042138, 0.033919, 0.018821, -0.059939, 0.000765, -0.091855, -0.012154, -0.016442, -0.00751, 0.081557, -0.010154, -0.06544, -0.089639, 0.048079, 0.042161, -0.095017, 0.058818, 0.112547, 0.026891, 0.026498, 0.042284, 0.103929, -0.015437, -0.047592, 0.020238, 0.120301, 0.017402, -0.105863, 0.022216, -0.079859, 0.079296, 0.094748, 0.117863, -0.01557, -0.033808, -0.092271, -0.155169, -0.075232, 0.071909, 0.087358, -0.041197, -0.109704, 0.01864, 0.113709, -0.015052, -0.085529, -0.029157, -0.123962, -0.043196], [0.044482, 0.09919, -0.012735, 0.156714, 0.091981, -0.062497, -0.007995, -0.164804, 0.015089, -0.038991, -0.089662, -0.079009, -0.027388, -0.091526, -0.083274, -0.129744, -0.049641, -0.023893, 0.044542, 0.135334, 0.055926, 0.0375, 0.06376, -0.011399, 0.080711, -0.072307, -0.061795, 0.062367, 0.029455, 0.099824, 0.084476, 0.038562, -0.028931, -0.128362, -0.038417, 0.09238, 0.12028, -0.027431, 0.049709, 0.143587, -0.112319, 0.065614, 0.051078, -0.020459, 0.046497, -0.051686, 0.029496, 0.107407, 0.036939, 0.06029, 0.028564, -0.122868, -0.13094, 0.060057, 0.026258, -0.0458, 0.072131, -0.107323, 0.14167, -0.073335, 0.113865, -0.023278, -0.05933, 0.05427], [0.062322, -0.069897, -0.048554, -0.003142, -0.057741, -0.00707, 0.07737, -0.053319, 0.071959, 0.114971, -0.106397, 0.056218, -0.143749, -0.119876, 0.12188, -0.077082, -0.0202, -0.122987, 0.005689, 0.146058, 0.049505, -0.12628, -0.037504, -0.058643, 0.056431, 0.123164, -0.106273, -0.053141, 0.096965, -0.097746, 0.063283, -0.086857, 0.056266, -0.035939, 0.019004, -0.009622, 0.168315, 0.015273, 0.066386, -0.035481, -0.189473, -0.016669, 0.020323, -0.233824, -0.015085, 0.065105, -0.104818, -0.095571, 0.083877, -0.143861, 0.156886, -0.086452, -0.128317, 0.154893, 0.062446, 0.100191, 0.085319, 0.075265, 0.139063, -0.116095, -0.046518, 0.180635, -0.067763, 0.074765], [-0.043475, 0.021497, 0.108591, 0.137571, -0.133765, 0.029024, 0.062979, -0.159289, 0.075874, -0.166343, -0.098656, -0.086026, 0.043215, 0.203455, -0.01188, -0.137789, -0.065599, 0.177686, 0.018175, 0.150704, 0.052386, -0.053897, -0.006557, -0.054596, 0.017785, -0.100523, -0.082139, 0.059703, -0.001513, -0.313061, 0.018509, 0.10695, 0.174899, 0.092869, 0.083432, 0.077182, -0.024896, 0.126435, -0.020217, -0.017828, -0.211712, -0.077915, -0.076897, -0.237062, -0.104817, 0.017225, 0.053902, -0.060033, -0.119649, -0.06397, 0.076999, 0.045449, 0.092798, 0.037544, -0.093448, -0.045192, 0.202121, 0.172991, 0.169239, -0.122316, 0.087783, -0.004194, 0.052128, 0.130281], [0.056259, -0.027898, -0.046532, 0.141933, -0.003039, 0.117403, 0.002777, 0.058424, 0.01515, -0.021124, 0.002202, 0.053158, -0.068779, 0.122408, -0.101962, 0.093575, 0.066673, -0.106878, 0.069568, -0.080004, -0.016836, -0.044043, 0.130879, 0.05977, -0.078664, 0.077136, 0.145427, 0.071433, -0.054096, 0.006486, 0.008807, 0.094987, 0.144037, 0.043857, -0.000569, 0.07901, 0.166661, -0.074681, 0.087742, -0.005786, -0.036462, 0.052699, -0.108064, -0.084589, -0.096531, 0.004469, 0.061661, 0.064304, 0.138012, -0.035484, 0.085043, -0.128728, -0.038668, -0.043889, -0.064068, -0.009604, -0.104344, 0.006343, -0.103605, 0.110464, 0.02257, 0.154308, -0.01044, -0.02531], [0.069451, 0.054576, -0.113244, 0.091075, -0.183494, -0.181901, 0.168197, 0.031931, 0.237755, -0.055623, -0.041855, -0.038951, -0.171336, 0.306601, -0.194719, -0.107752, -3e-06, 0.021619, 0.04644, 0.167479, -0.028257, -0.0547, -0.021179, -0.097754, -0.016332, 0.069084, -0.052643, -0.172127, 0.193962, -0.028575, 0.11404, 0.07858, 0.030381, 0.063977, -0.201529, 0.045569, -0.056514, 0.125649, 0.145596, 0.035369, 0.038841, 0.04926, 0.025111, -0.149143, 0.095235, -0.263617, 0.117348, 0.129521, -0.22088, -0.029201, -0.025404, -0.053479, -0.025015, 0.031761, -0.181974, -0.030953, 0.014685, 0.051688, 0.101547, -0.095837, 0.037398, -0.010099, -0.046219, 0.083946], [-0.02228, -0.103795, -0.107992, 0.045856, 0.076812, 0.028854, -0.126919, -0.084989, -0.001809, 0.001993, 0.067459, 0.067954, -0.034623, 0.068524, -0.073782, -0.062668, 0.091674, -0.013471, 0.120644, 0.120602, 0.070225, -0.015872, -0.106125, -0.135916, 0.049892, 0.116366, 0.08971, 0.052219, 0.071477, -0.003438, -0.114018, -0.146331, 0.034013, 0.075062, -0.052206, -0.100721, -0.012838, -0.101259, -0.059067, -0.079602, -0.001758, -0.100813, 0.008624, 0.05984, -0.021228, 0.069865, 0.02796, 0.034794, 0.003628, 0.092592, 0.005305, -0.023859, -0.079731, 0.153719, 0.146424, -0.000872, -0.01836, 0.147736, 0.037272, 0.028046, 0.04234, 0.015293, -0.132156, 0.029326], [0.121726, 0.140946, 0.042893, 0.327159, -0.004081, -0.154605, 0.103652, -0.140815, 0.215148, -0.086992, 0.039193, -0.221841, -0.161655, 0.057477, -0.131562, 0.023386, -0.081587, 0.206576, -0.051215, -0.006673, -0.07024, 0.142725, -0.104798, -0.215408, 0.023203, 0.045576, -0.104506, -0.113172, 0.08749, 0.175068, 0.037457, 0.08226, -0.195178, 0.024305, -0.070905, -0.012462, -0.032453, 6.5e-05, 0.106986, -0.042262, 0.075527, 0.194203, 0.026982, 0.199421, -0.13305, -0.099831, 0.083838, 0.225612, -0.00733, 0.037916, -0.035669, -0.176564, 0.094449, -0.125356, -0.114038, -0.038982, -0.076147, -0.035571, 0.236922, 0.075208, 0.058877, -0.131024, -0.038926, 0.231569], [-0.10403, 0.076957, -0.022553, -0.03584, 0.050196, -0.027198, 0.083273, 0.222861, 0.098756, 0.054624, 0.115222, 0.026367, 0.078592, 0.063398, 0.07951, 0.279881, 0.079906, 0.071418, -0.095655, 0.210751, -0.193543, 0.115193, 0.067859, 0.095956, -0.033094, -0.136416, -0.021951, 0.085632, 0.029451, -0.051788, 0.07019, 0.010796, -0.207202, -0.173511, 0.002545, 0.040551, -0.078933, 0.194612, -0.081586, 0.087264, -0.239102, 0.114085, -0.138396, -0.072444, 0.072384, 0.074478, 0.162452, -0.135893, -0.064875, -0.069597, -0.202879, 0.001866, 0.007928, 0.03061, 0.227809, 0.000301, 0.07019, 0.047821, 0.166831, 0.013994, -0.062089, -0.069441, -0.265109, 0.025999], [0.027526, -0.026652, 0.005304, -0.054844, -0.123165, 0.098588, -0.042506, 0.003642, -0.048488, 0.016458, 0.166625, -0.10041, -0.035757, 0.079959, 0.002178, 0.000971, 0.023927, -0.157995, 0.046372, -0.093798, 0.053768, -0.101905, -0.070046, 0.130119, 0.091444, 0.049434, 0.016426, 0.005288, 0.015492, 0.0444, -0.041558, 0.169228, -0.013759, -0.129207, -0.013495, -0.049565, -0.081384, -0.041414, 0.034484, -0.025471, -0.028382, 0.084446, 0.036078, -0.015905, 0.070527, -0.054733, -0.086794, 0.114932, -0.054263, 0.059563, -0.096842, 0.128109, -0.067117, 0.105739, 0.193649, 0.115001, -0.009259, -0.056882, 0.068786, -0.004034, -0.092153, -0.042846, -0.16457, -0.069944], [0.10435, 0.08835, 0.117212, 0.070456, 0.052391, -0.17876, 0.075353, -0.28183, 0.200899, -0.096498, -0.122933, -0.171358, -0.148996, -0.065103, 0.082639, -0.225719, 0.048215, 0.289669, 0.14314, 0.047948, -0.199066, 0.08007, 0.007654, -0.001184, -0.094897, -0.249028, -0.183516, -0.078151, 0.006673, 0.022287, -0.081797, 0.027904, -0.197748, -0.227422, -0.161239, -0.112362, -0.115796, -0.336216, 0.139514, -0.073596, -0.142667, 0.208094, 0.096053, 0.114394, -0.192748, 0.116737, 0.191637, 0.306565, -0.049398, 0.024984, 0.000487, -0.209908, 0.06937, -0.016977, -0.078721, 0.003699, -0.039846, 0.093463, 0.133931, 0.09083, 0.234086, -0.122866, -0.075247, -0.063469], [-0.072057, 0.051237, 0.033624, 0.058742, 0.047524, -0.081547, 0.059197, -0.099983, -0.093069, 0.002132, 0.095066, 0.034638, -0.055259, -0.106769, -0.116751, 0.122554, 0.068852, 0.120259, -0.093914, 0.008704, -0.177109, 0.083227, 0.08704, -0.058404, 0.002576, 0.005024, 0.010367, -0.043584, -0.059159, 0.083033, -0.122459, -0.087071, -0.009843, -0.109952, -0.164462, -0.033198, 0.033117, 0.085795, -0.06074, 0.051221, 0.009699, 0.048796, 0.292836, 0.038213, -0.074235, -0.132358, -0.087629, 0.075319, 0.01223, -0.018678, -0.146597, -0.038673, -0.014355, 0.030828, 0.113033, 0.033198, 0.007829, -0.151589, 0.008746, 0.014325, 0.009025, -0.128667, -0.188235, -0.123166], [-0.136103, 0.050236, 0.00517, 0.007162, 0.038377, 0.032343, -0.063934, -0.067325, 0.050866, -0.10778, 0.084724, -0.024, 0.012035, 0.09856, -0.14474, -0.036949, -0.025126, 0.322466, -0.182468, 0.006459, -0.123804, 0.018614, 0.030437, -0.054005, 0.143396, -0.013325, 0.066052, -0.077058, -0.072247, 0.032, -0.007422, 0.019916, 0.153123, 0.03801, 0.090353, 0.032824, -0.00235, 0.238152, -0.074602, -0.073786, -0.022912, -0.173205, -0.073573, -0.008902, -0.091037, -0.009618, -0.060369, -0.075911, -0.062668, 0.064619, 0.126614, 0.019142, -0.067371, 0.060669, -0.102591, 0.167218, 0.046912, -0.054567, -0.032048, -0.168201, -0.051336, 0.076096, 0.069634, 0.048657], [0.032017, 0.028833, 0.112304, 0.026244, 0.103179, -0.062129, -0.060769, -0.034919, -0.10953, -0.061926, -0.055884, 0.010529, 0.142706, -0.128472, 0.189696, -0.17514, 0.051012, -0.036677, -0.030905, 0.035307, -0.116747, -0.092073, 0.109673, 0.113915, 0.040286, -0.066326, -0.046009, 0.020554, -0.222522, 0.05884, -0.176326, 0.038659, -0.169871, -0.01941, -0.078024, -0.063468, 0.06639, 0.068043, -0.141383, 0.084274, 0.052221, 0.04808, -0.163006, 0.028568, -0.124341, -0.062193, -0.087269, 0.062722, -0.018616, 0.040792, -0.062059, -0.043597, 0.047136, 0.120626, 0.155727, -0.024193, 0.039987, -0.213599, -0.043063, 0.05964, -0.075334, 0.198105, 0.05281, -0.044022], [-0.037762, 0.056668, 0.062501, 0.074735, 0.007805, -0.231338, 0.178503, 0.052549, 0.033919, 0.033991, -0.063019, -0.104988, 0.083074, 0.03095, 0.024681, 0.034991, -0.089403, 0.155671, -0.051239, -0.102853, -0.050342, -0.033729, -0.063154, 0.110656, -0.07534, 0.012573, -0.025906, 0.055338, -0.084374, -0.044499, -0.013967, 0.083984, -0.042526, 0.018637, -0.084205, -0.033857, -0.028796, -0.172238, -0.043292, -0.023383, 0.051828, 0.032214, 0.121656, -0.051877, 0.024672, -0.03773, 0.002429, 0.101508, 0.145699, -0.065282, 0.062102, -0.007876, -0.058004, -0.16037, 0.070279, 0.002563, 0.048475, -0.193604, 0.07548, -0.092595, 0.084623, 0.078997, -0.047482, 0.024619], [0.134465, 0.096938, 0.142751, -0.048092, 0.03227, -0.21038, 0.107019, 0.155304, 0.086764, -0.217132, -0.040553, 0.026497, -0.043448, -0.02347, -0.145141, -0.255317, 0.104891, 0.077972, -0.028878, 0.165272, 0.060252, 0.229086, -0.242537, 0.087475, -0.107292, -0.220315, -0.050226, -0.04124, -0.007195, -0.295171, 0.064849, 0.178915, 0.067843, 0.141801, 0.079433, -0.094896, -0.033961, -0.070298, -0.285744, -0.049696, -0.157651, -0.176237, -0.078215, 0.122478, -0.234374, -0.068055, 0.081752, -0.077396, 0.007336, 0.067702, 0.067099, -0.15792, -0.069027, -0.160743, -0.06982, 0.026564, 0.230438, -0.025279, 0.199733, 0.04688, 0.152017, 0.101924, 0.069001, 0.233583], [0.201608, -0.085701, -0.055245, -0.039721, -0.125419, -0.368633, -0.122479, 0.121701, -0.101663, 0.003895, 0.041154, 0.017384, 0.121588, -0.095771, 0.055813, 0.246372, -0.107871, 0.097066, -0.098081, 0.006052, 0.365351, -0.117043, -0.030352, 0.064764, 0.078543, 0.416111, -0.022202, 0.040529, -0.065665, 0.042705, -0.119412, -0.107219, 0.107199, -0.06102, 0.087807, -0.178502, -0.06125, -0.096354, -0.162552, 0.043985, -0.065643, 0.008288, -0.047063, -0.367587, 0.141398, 0.053395, -0.125123, 0.081287, -0.040026, 0.193264, -0.272995, -0.019311, -0.258659, -0.019427, 0.080501, -0.113331, 0.020977, 0.041761, -0.124205, 0.060259, 0.222248, 0.100705, -0.155678, -0.116858], [-0.014402, -0.032112, 0.048724, -0.029387, -0.047181, -0.045869, 0.095639, 0.024359, 0.027661, -0.088528, -0.195286, -0.046744, -0.10932, 0.131592, 0.019738, 0.002918, 0.005002, 0.001667, 0.072985, 0.051253, 0.025795, 0.083248, -0.00893, -0.080477, 0.003878, 0.028764, 0.10999, -0.035274, 0.080244, -0.04788, 0.161745, 0.088926, 0.042369, 0.103579, -0.075057, 0.059719, -0.135829, 0.114601, 0.016734, 0.014198, -0.037702, -0.059613, -0.130228, 0.109562, -0.092949, -0.116991, -0.024254, -0.106177, -0.121002, 0.018725, -0.130008, 0.070562, -0.042658, -0.015418, 0.03585, -0.039836, 0.005809, 0.018648, 0.096661, -0.080183, -0.055348, -0.060542, 0.103275, 0.068607], [0.148068, 0.123767, -0.092382, 0.040501, -0.042309, -0.098051, 0.038607, 0.068267, 0.127037, -0.006271, -0.228817, -0.148775, -0.23447, 0.228204, -0.356433, 0.025966, -0.103768, 0.044505, 0.014254, -0.110725, 0.052658, -0.004857, -0.050925, -0.291573, 0.186803, -0.054919, 0.298472, -0.009697, 0.484497, -0.054965, 0.106146, -0.016459, 0.112498, -0.10548, -0.240506, -0.107061, 0.002464, -0.020672, -0.091351, -0.188217, 0.060362, -0.035366, 0.102643, -0.067462, 0.119872, 0.027531, 0.194888, 0.021383, -0.046611, 0.216168, 0.000331, 0.052017, -0.001467, -0.130014, 0.017738, 0.037892, -0.371188, -0.008426, 0.172313, -0.185625, 0.119036, -0.190867, -0.065231, 0.095788], [0.071725, -0.127438, 0.11667, 0.039558, -0.093172, -0.151561, 0.042485, -0.02077, 0.030632, 0.171188, -0.163418, -0.072586, 0.046361, 0.09744, -0.131416, 0.0436, 0.134151, 0.045643, -0.108477, 0.030292, -0.150315, -0.004973, 0.013903, -0.022721, 0.060495, -0.053842, 0.187159, 0.16085, 0.020267, 0.126198, -0.225125, 0.001641, -0.033865, 0.031643, 0.024699, 0.12994, -0.050512, 0.064547, 0.129562, 0.00088, -0.028488, 0.050361, -0.056049, 0.01982, -0.109745, 0.140436, 0.048265, 0.038386, 0.077427, -0.030274, -0.026849, -0.053898, -0.069037, -0.048437, 0.168995, 0.011393, -0.321636, 0.097882, -0.017255, 0.020336, -0.002441, -0.177057, -0.060891, -0.03233], [0.003544, -0.079979, 0.042014, 0.029231, 0.080367, 0.057917, -0.192829, -0.046646, -0.147748, -0.026461, -0.054108, 0.125673, 0.022743, -0.009791, -0.09618, -0.096341, -0.010619, -0.138028, 0.004708, -0.049351, -0.033833, -0.163722, -0.303667, 0.022712, -0.081159, -0.111193, 0.130245, -0.005535, 0.084672, 0.030539, -0.039209, -0.069167, 0.15323, -0.121753, 0.036372, -0.162399, -0.003344, -0.037564, 0.244585, -0.065853, -0.047546, 0.121665, -0.026201, -0.017506, 0.030455, 0.199524, -0.053066, -0.087031, 0.033969, -0.119392, 0.030747, 0.005013, 0.043401, -0.185123, -0.009378, -0.323026, 0.116516, -0.132581, 0.086247, 0.046692, 0.032125, 0.027597, -0.081212, -0.02276], [-0.007076, 0.13204, 0.056638, -0.054635, 0.252656, -0.079881, -0.014676, 0.201083, 0.104802, 0.165964, 0.111549, 0.167053, 0.112198, 0.02056, 0.023204, -0.089961, 0.117814, 0.079449, -0.14169, -0.043875, 0.077757, -0.116513, 0.175245, 0.189233, -0.12838, 0.001493, -0.291164, 0.067118, 0.069526, 0.029074, -0.048857, 0.132548, 0.252364, 0.227727, 0.106087, 0.070603, 0.127008, -0.002491, -0.172479, 0.08481, -0.182361, 0.025061, 0.002343, 0.060663, -0.01917, -0.015542, -0.005292, 0.021536, 0.11496, -0.026106, -0.158959, -0.172989, -0.119225, 0.156978, 0.022225, -0.153287, -0.027611, 0.012611, 0.133911, 0.139793, 0.0183, 0.207752, 0.094497, 0.051594], [0.057589, 0.057952, -0.089384, -0.1254, -0.104604, -0.151616, -0.14737, -0.064214, -0.079251, 0.075695, -0.093902, -0.073939, 0.026303, 0.061842, -0.043154, 0.013306, -0.136435, 0.035766, -0.119549, 0.123313, -0.0871, -0.216043, 0.092553, -0.165723, 0.043742, -0.252848, 0.059851, -0.00298, -0.023365, -5e-05, -0.134102, -0.042055, -0.155061, -0.223522, -0.180998, 0.032151, -0.030558, -0.114988, -0.114783, 0.01278, 0.034202, -0.111665, -0.078663, -0.044924, -0.195168, 0.005636, 0.058392, -0.09199, -0.076698, 0.011168, 0.068049, -0.105876, -0.016804, -0.181063, 0.009773, -0.108685, 0.03815, -0.101768, -0.085289, -0.013493, -0.145281, -0.110342, -0.049292, -0.064005], [-0.049332, -0.138169, 0.127873, 0.095613, 0.158949, 0.266841, -0.035555, 0.09941, -0.06969, -0.005549, -0.027862, -0.131891, 0.106291, -0.091083, 0.084049, 0.100584, 0.105503, 0.104162, -0.020897, -0.050197, 0.074438, -0.21078, 0.190859, 0.077922, -0.241395, -0.003405, -0.16374, 0.196087, 0.098297, 0.039731, -0.189818, -0.034133, -0.005966, -0.105579, 0.021001, 0.082903, -0.045966, 0.281111, 0.074605, 0.095399, 0.171825, 0.079059, 0.059856, -0.090669, 0.118604, -0.230379, 0.042019, 0.012532, -0.214454, 0.031884, 0.116602, 0.170938, -0.105215, 0.283481, 0.041031, 0.042951, -0.242039, -0.058807, -0.074878, 0.000807, 0.059911, -0.092351, 0.044331, -0.107575], [0.093066, -0.090931, 0.020725, -0.04959, -0.05741, -0.063964, -0.211009, 1.1e-05, -0.059491, 0.141627, 0.091169, 0.135103, 0.096309, 0.005767, 0.01791, 0.036116, 0.017361, -0.140185, -0.013251, -0.035732, 0.192041, -0.087892, 0.008238, -0.03761, -0.095418, 0.013892, -0.104256, -0.030761, 0.018328, -0.157081, -0.447227, -0.255835, 0.116091, 0.131284, 0.072823, -0.07342, -0.079162, -0.062977, 0.026846, -0.143553, -0.131997, -0.081352, 0.101542, -0.250133, -0.082398, -0.014619, -0.13642, 0.079742, 0.172566, -0.147856, 0.054787, -0.184115, -0.215772, 0.055674, 0.115365, -0.132652, -0.189659, 0.120965, -0.066784, 0.119349, -0.21762, -0.065165, 0.02862, -0.19858], [0.107094, -0.088654, 0.134673, -0.082476, -0.175906, -0.133853, -0.214107, 0.109806, 0.082109, 0.072478, -0.049326, -0.101534, -0.050338, -0.0555, -0.113405, -0.057406, -0.010835, -0.281155, 0.122084, 0.049003, 0.161171, -0.074544, -0.027444, 0.007596, 0.145452, 0.066096, 0.109519, 0.029314, -0.036339, 0.059008, -0.05306, 0.104551, 0.102352, 0.04414, -0.049899, -0.109025, -0.035698, -0.219916, 0.047534, 0.02703, 0.047313, 0.055273, -0.153619, 0.169572, 0.088593, 0.178203, -0.00227, -0.105797, 0.057046, -0.151981, -0.149591, -0.067109, 0.036105, -0.010162, 0.104885, -0.156348, 0.166073, 0.0322, -0.053991, 0.12084, -0.116145, 0.114714, -0.156881, -0.072971], [0.119235, 0.06756, 0.002735, 0.028615, 0.047334, 0.018643, 0.203874, 0.0119, 0.107462, -0.049852, 0.044307, 0.195174, -0.051468, 0.134921, 0.027587, 0.106633, 0.13374, 0.130272, 0.03586, -0.211548, -0.091743, -0.101816, 0.10878, -0.033427, -0.260321, 0.010208, -0.306026, -0.050189, 0.096999, -0.023014, -0.045972, -0.101333, 0.115811, 0.055643, 0.155119, 0.054324, -0.063877, 0.086113, 0.035884, 0.151271, -0.123589, -0.099586, -0.036984, -0.106085, 0.041513, -0.058043, 0.004071, 0.135206, -0.122829, 0.031742, 0.112263, 0.017794, -0.19153, 0.174721, -0.076513, -0.112308, -0.239749, 0.038253, -0.023259, -0.071053, -0.015159, 0.079069, 0.079398, 0.168141], [0.098775, 0.028595, 0.120986, 0.182692, 0.279191, 0.408202, -0.10085, 0.003613, -0.100624, 0.312711, -0.079907, 0.248782, 0.117356, 0.233078, 0.038754, 0.209168, 0.260118, -0.028807, -0.127285, -0.077743, 0.148761, 0.098009, 0.100247, 0.222339, -0.050526, -0.003021, -0.308811, 0.2292, 0.142192, 0.092941, 0.03594, 0.112594, 0.124431, 0.139286, 0.238466, 0.063682, 0.33583, 0.082761, -0.09598, 0.173821, -0.003816, -0.005495, -0.014711, 0.11663, -0.017452, 0.16592, 0.13397, -0.062937, 0.155637, -0.035384, -0.125306, 0.042483, -0.068821, 0.343258, 0.109809, -0.035843, -0.158692, 0.11042, 0.005607, 0.019885, 0.143765, 0.035842, -0.028121, 0.152935], [0.351689, 0.053805, -0.052393, 0.073611, 0.119076, 0.005837, 0.174967, 0.154534, 0.199741, -0.080335, -0.029803, 0.122893, 0.084965, 0.038104, 0.155839, -0.076475, -0.037547, 0.124071, 0.01483, -0.114588, 0.011297, 0.025451, 0.031051, -0.186255, -0.224447, -0.14211, -0.274576, -0.236049, -0.029614, 0.102144, -0.056904, 0.209039, 0.005608, -0.211064, -0.169108, 0.049033, 0.082395, -0.17939, 0.056851, 0.017881, 0.093855, 0.286941, 0.05492, 0.028476, 0.15829, -0.142565, -0.061547, 0.338004, -0.091042, 0.047048, 0.206681, 0.178204, -0.072259, -0.017648, -0.162104, 0.179169, -0.284844, -0.036268, -0.053303, 0.093982, 0.270487, -0.143441, 0.176513, 0.354981], [0.011792, 0.143638, 0.074403, 0.062228, 0.055915, 0.134849, 0.043774, 0.216998, -0.01195, 0.026245, -0.022477, 0.267976, 0.021233, 0.219689, 0.09075, 0.148377, 0.186464, 0.194331, -0.011339, 0.044342, -0.002245, -0.009403, 0.165584, -0.037316, -0.012228, 0.04096, -0.254246, 0.267917, 0.220129, 0.286762, 0.141586, 0.144106, 0.074497, -0.066793, 0.02394, 0.069602, -0.03763, 0.250773, -0.216295, 0.222917, 0.048687, 0.029249, -0.002732, 0.071407, 0.06982, 0.035277, -0.021811, 0.028158, 0.117685, 0.406572, -0.022756, -2.2e-05, -0.007841, 0.397702, -0.034445, -0.034931, 0.025279, 0.029308, 0.058703, 0.150992, 0.097578, 0.098946, -0.005813, 0.110262], [0.179452, 0.223224, 0.017026, 0.130743, 0.003838, 0.089466, 0.357566, 0.021696, 0.313927, -0.103611, 0.120167, 0.05819, 0.035703, 0.018657, 0.059175, -0.035846, -0.071474, 0.200235, 0.121929, 0.116365, -0.18603, -0.042286, -0.08745, -0.086662, -0.219399, 0.035774, -0.114286, -0.239676, -0.092602, 0.144385, 0.147532, 0.236042, -0.138609, 0.04792, -0.099776, -0.002035, -0.041615, 0.22666, 0.059505, 0.1045, 0.009838, 0.283803, -0.128076, 0.236976, 0.247786, -0.195005, 0.077205, 0.127187, -0.138272, 0.223625, 0.023281, 0.006303, 0.108666, -0.011184, -0.185622, -0.101139, -0.054203, 0.016154, 0.176725, -0.031413, 0.158256, -0.238065, 0.081796, 0.242605], [0.062304, 0.11882, 0.044003, -0.217488, -0.255144, -0.118275, 0.133986, 0.021656, 0.082061, -0.28539, -0.081528, -0.044033, -0.154655, 0.140818, -0.04509, -0.152476, -0.102721, -0.028278, 0.232451, -0.141773, -0.070388, -0.048042, 0.049733, -0.080351, -0.090034, -0.26388, -0.154395, -0.204114, 0.224558, 0.084314, 0.125716, -0.047056, -0.197314, -0.263983, -0.161501, -0.104044, 0.020759, 0.103961, 0.064715, -0.00218, -0.222561, 0.007899, -0.203976, 0.008415, 0.192434, -0.243956, 0.135789, -0.030891, -0.161349, 0.172258, 0.138776, -0.298319, -0.028011, -0.228558, -0.068784, -0.084417, -0.202253, 0.063342, 0.027574, -0.031325, -0.10907, -0.082711, -0.091034, 0.166105], [-0.154345, -0.198294, 0.02009, 0.029391, -0.139333, -0.044736, -0.092325, -0.064854, -0.077679, -0.151132, 0.110314, -0.18541, 0.053753, -0.173116, -0.144602, -0.135472, -0.200065, 0.047075, -0.163383, -0.017048, 0.070136, 0.158362, 0.017403, -0.103209, 0.140756, -0.038712, 0.201572, 0.110997, -0.072005, -0.109042, 0.082281, -0.077347, 0.142685, 0.209949, -0.072877, 0.000898, -0.053149, 0.028798, -0.025465, 0.013977, -0.012339, -0.126115, -0.021165, -0.10439, -0.167185, 0.116696, -0.157358, -0.127037, -0.049305, -0.254777, 0.031289, 0.080722, -0.017862, -0.098309, -0.059743, -0.104492, 0.180591, -0.111396, -0.130255, -0.119308, -0.136637, -0.099537, 0.08888, -0.12594], [-0.159505, -0.09844, -0.011431, -0.070121, 0.060291, 0.102841, 0.029014, 0.098044, -0.008272, 0.008208, 0.199354, -0.054943, -0.036212, -0.024421, 0.135602, -0.036493, -0.073968, 0.090689, -0.17123, -0.061966, -0.18351, -0.100594, 0.123188, 0.100299, -0.075695, -0.016441, -0.017914, 0.076923, -0.099959, -0.238765, 0.0068, -0.013778, 0.024756, 0.018157, 0.074101, -0.060144, -0.222582, 0.243515, -0.272551, 0.036698, 0.006158, -0.240069, 0.144485, -0.11846, -0.142147, 0.01109, -0.081703, -0.048379, -0.06789, -0.118533, -0.013296, 0.007012, -0.145735, -0.170687, 0.013734, 0.100055, -0.088328, -0.035859, -0.095509, -0.05109, 0.071017, -0.066292, -0.04321, 0.031323], [-0.112994, -0.06253, -0.078735, 0.136161, -0.094006, -0.005505, -0.069516, -0.136292, -0.007293, -0.037913, 0.016084, -0.222982, -0.093088, -0.206574, -0.225964, -0.032833, -0.100873, -0.14202, -0.12135, -0.041228, -0.091599, 0.140005, -0.087135, -0.079195, 0.084644, -0.037993, 0.170824, -0.150119, -0.017307, 0.180195, 0.046385, -0.163803, -0.203919, -0.076368, -0.183272, -0.140545, -0.168813, 0.011296, 0.026517, 0.061131, 0.188292, 0.041794, 0.095657, 0.153669, 0.016331, 0.002777, -0.097729, 0.079387, -0.040193, -0.137992, 0.063185, 0.136576, 0.159381, -0.246858, -0.104865, 0.156315, 0.051826, -0.196407, -0.004207, -0.129958, 0.060167, -0.003491, 0.072604, -0.207583], [0.029172, 0.232816, 0.118151, -0.161493, 0.271201, -0.021588, 0.070557, 0.003945, 0.145712, 0.102935, -0.169665, -0.036264, -0.13071, 0.155948, -0.00216, 0.008889, 0.216527, 0.080226, 0.21241, 0.016847, -0.291889, 0.064191, -0.131547, -0.019457, -0.188561, -0.078616, -0.344813, 0.176034, 0.241661, 0.206352, 0.221634, 0.194839, -0.061755, -0.109209, 0.059477, 0.002508, 0.070352, -0.082002, -0.154836, -0.107091, 0.032071, -0.027923, -0.162295, 0.241699, 0.120893, 0.28129, 0.049549, -0.099877, 0.215952, 0.293681, 0.084433, -0.085384, 0.193639, 0.106621, 0.042312, -0.109283, 0.075862, 0.148433, 0.219342, -0.087837, 0.000923, 0.107161, -0.141482, 0.262667], [0.037044, 0.052538, -0.007082, 0.220981, 0.224444, 0.095985, -0.003193, 0.069483, -0.11848, -0.005555, 0.08947, 0.0266, 0.104884, -0.154341, 0.027687, 0.026525, 0.043657, 0.062375, -0.001578, 0.104924, 0.089912, 0.219446, 0.093426, 0.048252, 0.242836, 0.109281, 0.204453, 0.026174, -0.00359, 0.025477, 0.131229, -0.062417, 0.165494, 0.078833, 0.029659, 0.039847, 0.140757, -0.04019, 0.017618, 0.110415, 0.176095, -0.013474, 0.08284, -0.093892, 0.062068, 0.01496, -0.154275, 0.016586, 0.09904, -0.058034, -0.02307, 0.292609, -0.118404, 0.036581, -0.011995, 0.061186, -0.055517, 0.016022, -0.082356, 0.088584, 0.023554, -0.088135, 0.185374, -0.101447]], [0.108709, -0.113843, -0.010404, -0.162389, -0.149672, -0.189412, 0.058802, -0.040203, -0.099555, 0.087543, 0.072733, 0.160458, -0.115526, 0.043079, 0.113158, -0.066993, 0.022452, -0.082197, -0.003026, -0.133708, -0.03615, -0.264007, 0.042673, -0.06026, -0.182049, -0.12792, 0.014751, -0.106571, 0.057389, -0.072791, -0.220399, 0.042392, -0.010513, -0.106804, 0.140751, -0.102148, 0.049362, 0.065616, -0.11615, -0.123339, -0.049339, -0.036498, 0.073856, -0.019623, 0.004199, 0.02401, 0.00101, -0.160098, -0.061144, -0.069692, 0.064951, -0.276617, -0.16355, -0.150788, -0.034779, 0.06187, -0.156816, 0.024659, -0.034974, 0.10467, -0.188255, 0.026496, 0.019381, -0.115968]),
    ([[0.079989, -0.032924, 0.013129, 0.067861, -0.005443, -0.146748, 0.042518, -0.065804, -0.043312, 0.036179, -0.05586, -0.028249, -0.01094, -0.001159, 0.114668, -0.039705, 0.01238, -0.055055, 0.137214, 0.106304, 0.017769, -0.114069, 0.048069, 0.079545, 0.037, 0.091263, 0.065673, -0.024994, 0.060816, -0.134748, -0.074447, 0.088079], [0.008442, 0.103072, 0.020241, 0.008717, -0.068502, 0.060934, 0.015801, 0.15568, -0.060431, 0.10336, 0.018878, 0.009262, 0.016093, -0.080837, -0.006292, 0.122313, 0.08262, -0.16227, 0.103375, 0.091257, -0.171883, 0.128084, -0.101779, 0.020664, 0.019549, -0.003163, 0.136285, -0.0073, -0.01853, -0.043348, -0.116226, -0.08342], [0.071264, -0.065244, 0.100888, -0.018474, -0.11344, -0.003183, 0.05231, 0.094126, 0.049888, 0.035802, 0.052673, 0.035034, -0.034732, 0.001466, 0.049656, -0.033202, 0.096845, 0.061576, 0.122548, -0.036404, -0.086572, 0.073, 0.092233, 0.113424, -0.083614, 0.015302, 0.001143, -0.041729, 0.030773, 0.08416, 0.105881, -0.007763], [-0.005007, 0.145019, 0.141187, 0.052279, 0.010172, 0.118546, -0.134236, 0.083891, -0.20967, 0.123704, 0.034646, 0.010048, 0.013914, -0.028207, 0.045674, 0.097117, -0.180351, 0.087729, 0.036181, -0.017645, -0.012087, 0.056062, -0.006167, -0.004056, -0.097365, -0.007239, 0.081523, -0.044634, -0.081894, -0.001428, -0.02537, 0.082288], [0.029376, 0.151958, -0.086151, 0.060632, -0.204703, 0.107364, 0.144173, -0.164421, 0.144323, -0.141105, 0.167264, 0.071582, 0.011821, -0.037946, -0.092504, -0.033364, 0.013727, 0.066065, -0.026235, 0.109193, -0.1074, -0.109371, 0.124497, -0.128443, 0.042353, -0.092625, -0.197147, 0.018133, 0.139785, 0.104696, 0.165323, 0.016601], [-0.015541, 0.136524, -0.113108, 0.005901, -0.08999, 0.028938, 0.18372, -0.027972, 0.030976, 0.001929, 0.159624, 0.038375, 0.114054, -0.114059, 0.057178, -0.059645, 0.14615, 0.057907, -0.065237, 0.036644, -0.085053, 0.103854, 0.064074, 0.267447, 0.224261, 0.136684, 0.054431, 0.077981, -0.016799, 0.233737, 0.157406, -0.072594], [0.07242, -0.072953, 0.053755, 0.076633, 0.0336, 0.034789, 0.048358, 0.080319, -0.104182, -0.042271, -0.161541, -0.092098, -0.005239, 0.020579, 0.019985, 0.084193, 0.065981, -0.105873, 0.017996, -0.138636, 0.008516, -0.047048, -0.059631, 0.133167, -0.178765, 0.108095, 0.031855, -0.134733, 0.033502, -0.030882, -0.105221, 0.093603], [0.045523, 0.102632, 0.053566, 0.117096, -0.021467, -0.00599, 0.149449, 0.110265, 0.109092, 0.110957, 0.083109, 0.077928, 0.090891, -0.027531, -0.026117, 0.072482, 0.087262, 0.025879, 0.156815, 0.093846, -0.083734, 0.062589, 0.087703, 0.246897, 0.191205, 0.204349, 0.120178, 0.000413, 0.090463, 0.119505, 0.10622, -0.12439], [-0.00597, 0.009031, 0.046664, 0.102726, 0.026303, -0.009514, 0.02312, -0.024255, -0.061363, 0.118801, -0.034611, -0.036975, 0.024129, -0.064199, 0.077371, 0.014908, 0.071966, 0.047319, 0.028861, 0.008668, -0.167691, 0.030514, 0.00016, 0.088113, -0.125712, 0.099391, 0.144626, -0.000489, -0.078113, -0.095861, 0.043947, -0.014524], [0.023015, 0.001008, -0.033542, -0.018787, -0.072832, 0.151529, 0.067893, 0.04175, 0.104756, -0.010946, 0.088645, 0.121689, -0.025704, 0.040788, -0.003233, 0.080191, 0.087015, 0.153065, 0.086358, 0.054044, 0.078724, -0.069674, 0.11188, -0.172473, 0.047438, -0.076424, -0.066583, -0.064315, 0.056518, 0.061645, -0.013659, -0.024465], [-0.04089, 0.134614, 0.114682, -0.046168, 0.049443, -0.193598, 0.006747, -0.091766, 0.139129, -0.049697, 0.002007, 0.08775, -0.130194, -0.077079, -0.053024, -0.176404, 0.086806, 0.110131, -0.050736, 0.097109, -0.004206, -0.11193, -0.043298, -0.019749, 0.077959, -0.05801, -0.068916, -0.028068, 0.093908, -0.048188, -0.039209, 0.057086], [-0.146773, -0.059454, 0.008049, -0.027274, -0.076983, 0.036419, -0.001373, 0.009802, 0.104298, -0.178644, 0.079002, 0.090454, 0.036497, 0.018714, -0.021873, -0.114247, 0.034878, -0.009223, -0.066896, -0.002802, -0.079743, -0.064078, -0.024074, -0.202981, -0.009715, 0.029024, -0.080317, -0.028751, 0.051826, 0.015213, 0.107665, -0.083315], [0.044177, 0.131491, 0.156491, -0.098774, 0.037871, 0.025207, 0.033223, -0.081745, 0.129939, 0.034733, 0.014697, 0.049341, 0.02477, 0.045755, 0.007957, -0.153402, 0.126393, -0.041365, -0.100847, -0.003454, -0.095113, -0.108091, -0.016873, -0.022947, 0.103797, 0.016028, -0.001165, 0.022158, 0.111047, 0.109748, -0.013723, 0.043177], [0.048653, 0.051908, -0.218866, 0.006108, -0.004515, -0.053716, -0.215087, 0.117632, -0.105533, -0.005366, 0.05416, 0.023387, 0.096097, -0.112903, -0.03757, -0.030114, -0.153643, 0.018247, 0.128728, -0.098826, -0.025752, -0.023169, -0.04849, 0.050154, -0.128072, -0.025213, 0.114461, -0.065132, 0.069291, -0.22268, 0.085001, -0.139482], [-0.108171, 0.099835, 0.13159, -0.085771, -0.033477, 0.106989, 0.104409, -0.063383, 0.136493, -0.161959, 0.061804, 0.080284, 0.047804, 0.065676, 0.011715, -0.165058, 0.024459, -0.070848, -0.115837, -0.007226, -0.108138, -0.004396, 0.048958, -0.336755, 0.028288, -0.15547, -0.138816, -0.015912, 0.126923, 0.08528, -0.033753, 0.04835], [0.094137, 0.092738, 0.013059, 0.01783, 0.06245, -0.074139, 0.02995, 0.108256, 0.112775, 0.073125, 0.137909, 0.000897, 0.053297, 0.112842, 0.035041, 0.010709, -0.015285, 0.064037, -0.023627, 0.021026, -0.084055, -0.025037, 0.139521, 0.178554, 0.061553, 0.098357, 0.099326, -0.092881, 0.161828, 0.112834, 0.038671, -0.132469], [0.004031, 0.006482, -0.135725, 0.075277, -0.128128, 0.053053, 0.067362, -0.089156, 0.100479, 0.001847, 0.074035, 0.089509, 0.044047, -0.008227, -0.0402, 0.044357, 0.121237, -0.037832, -0.077539, -0.057729, -0.034167, 0.049165, -0.000742, -0.042866, -0.031753, -0.046378, 0.052077, -0.016404, 0.134017, 0.126185, 0.061296, 0.004428], [0.074903, -0.015327, 0.171939, -0.033586, -0.068972, -0.12203, 0.136075, 0.191797, -0.188668, 0.027117, -0.112726, -0.013092, 0.049259, 0.176188, 0.084819, -0.014754, 0.043951, -0.136238, 0.131435, -0.176567, -0.065517, 0.18164, -0.103353, 0.145215, -0.185058, -0.023949, 0.023997, 0.074419, 0.008305, 0.009155, 0.008212, 0.009308], [-0.120084, -0.125687, -0.020089, -0.018275, -0.145471, -0.103443, 0.009846, 0.046059, -0.033492, 0.014945, 0.016757, -0.073876, 0.135459, -0.069777, 0.091959, 0.150636, 0.021857, -0.016073, 0.090947, 0.01139, 0.029512, 0.102242, 0.087086, -0.027581, -0.119282, 0.002926, 0.103697, 0.142068, -0.01822, -0.091047, -0.106991, -0.078345], [0.076749, -0.012897, 0.100426, 0.121213, 0.075823, 0.145246, 0.052235, -0.058216, -0.095107, -0.006127, 0.09488, 0.00487, 0.112965, -0.02513, 0.095255, 0.038158, 0.012782, 0.078742, 0.050667, 0.046191, 0.003208, 0.061797, -0.036005, 0.08619, 0.119642, -0.028, 0.12016, -0.072003, -0.145953, 0.057647, -0.039611, 0.16141], [-0.117144, 0.048508, -0.227194, -0.155764, 0.000342, 0.146767, 0.028029, -0.085167, 0.079917, -0.090937, 0.104626, 0.111862, 0.079119, -0.181687, -0.096105, -0.073613, -0.023294, 0.184646, -0.109174, 0.010462, 0.098067, -0.147723, 0.145591, -0.108628, 0.128266, -0.057779, -0.043023, -0.046856, 0.046077, 0.150837, 0.081985, -0.077333], [0.051328, -0.116925, 0.096078, 0.166871, -0.026375, 0.085758, 0.024401, 0.187723, -0.152173, 0.163534, -0.167323, -0.088289, 0.109008, -0.009005, 0.083306, 0.120741, -0.022328, 0.003492, 0.03574, -0.053308, 0.050267, 0.095802, 0.015214, 0.195405, -0.080299, 0.066838, 0.003961, 0.182084, -0.035066, 0.000482, -0.114816, -0.057147], [-0.201857, 0.031056, -0.061166, -0.12449, -0.020964, 0.011707, 0.092928, -0.052, -0.035822, 0.003354, 0.067, -0.040726, -0.139403, -0.00272, -0.090057, 0.063921, 0.050629, -0.106776, -0.144161, 0.072041, 0.129622, -0.138318, 0.074689, -0.152365, 0.032109, -0.073683, -0.055202, -0.157792, 0.102381, -0.028046, 0.015745, -0.05867], [-0.079628, 0.100468, 0.090459, 0.05965, -0.041464, 0.178894, 0.01332, 0.046286, 0.11217, -0.06252, 0.042022, 0.000865, -0.046225, 0.082446, 0.027147, -0.085401, 0.091755, 0.023944, 0.004728, 0.028004, 0.03255, -0.018238, 0.062113, -0.160094, -0.05603, -0.162484, -0.255739, 0.121579, 0.052285, 0.0108, -0.004903, -0.036747], [-0.016551, 0.093668, 0.045025, 0.022342, 0.040792, 0.025587, -0.047183, -0.183585, -0.086128, -0.117968, -0.131568, -0.005438, -0.044802, 0.037978, -0.121414, -0.089941, 0.033628, 0.087813, -0.061193, -0.029357, 0.06813, -0.216683, 0.069584, -0.146643, -0.22552, -0.126342, -0.025623, 0.118824, 0.03349, -0.044823, 0.062835, 0.119785], [-0.101257, -0.018937, 0.088777, -0.100283, -0.002774, -0.013283, 0.125107, -0.164694, -0.022671, 0.036778, -0.029715, 0.098213, 0.016877, -0.018194, -0.084082, -0.092888, 0.112493, 0.138708, -0.113223, 0.106127, 0.082434, -0.072441, -0.00874, -0.268037, 0.077589, -0.053992, -0.104225, 0.092548, 0.125579, 0.112818, 0.13488, 0.045275], [-0.098715, 0.110894, -0.0651, -0.172704, 0.089108, -0.032399, -0.052237, -0.10999, -0.076173, -0.19283, -0.010718, 0.075882, -0.079433, -0.066525, -0.050283, -0.263618, 0.081434, 0.023696, -0.034722, -0.064317, 0.171232, -0.200409, 0.038698, -0.437673, 0.088767, -0.375464, 0.015999, -0.191198, 0.117418, 0.021195, 0.090647, 0.076122], [0.017266, 0.065937, -0.238174, 0.005353, 0.037124, 0.104751, -0.006535, -0.006419, 0.086226, -0.025184, 0.044201, 0.067656, -0.085271, 0.045417, -0.077486, 0.117293, 0.041264, -0.009221, -0.002984, 0.125215, -0.019011, 0.022136, 0.113035, 0.034218, 0.081926, 0.216855, 0.013533, 0.011128, 0.067784, 0.133451, -0.014437, -0.040536], [-0.068906, 0.024459, -0.056461, -0.039738, 0.115621, -0.113256, -0.211811, 0.100431, -0.059027, 0.075358, 0.06437, 0.049382, -0.002208, -0.009724, -0.041592, -0.05062, -0.168473, 0.04803, 0.054123, 0.071082, 0.034777, -0.021613, -0.074406, 0.007843, -0.231006, 0.105641, -0.029759, 0.027748, -0.007659, -0.315394, -0.080561, -0.095176], [0.222565, 0.031969, 0.011336, 0.105158, 0.134845, 0.148849, 0.076614, 0.159943, -0.00392, 0.204675, 0.042503, 0.016697, -0.106792, -0.012938, 0.129148, 0.07027, 0.072406, 0.108521, 0.046568, 0.095856, -0.031578, 0.025179, 0.023008, -0.088393, -0.026263, 0.123291, 0.060303, -0.070808, -0.045885, -0.001572, -0.037366, 0.108697], [0.111461, -0.125437, 0.193657, 0.212694, 0.076861, -0.196708, 0.042384, 0.041709, -0.131853, 0.176821, -0.204479, -0.057489, 0.098128, -0.139455, 0.128979, 0.014271, 0.000912, -0.050029, 0.015937, 0.053778, -0.143549, 0.110317, -0.070639, 0.202912, -0.031507, 0.168993, 0.015658, 0.215027, 0.01343, -0.140026, -0.072121, -0.050078], [0.038392, -0.071655, -0.000666, -0.027769, 0.059442, 0.057408, 0.050748, -0.040103, -0.022335, 0.04374, -0.043389, -0.051418, 0.094956, -0.139492, 0.113609, 0.103556, 0.016289, -0.098484, 0.002437, -0.021937, -0.108543, -0.035502, -0.029349, 0.001088, -0.122649, 0.011616, 0.113235, -0.080785, -0.031541, -0.010855, -0.01355, -0.090605], [-0.118696, 0.04704, -0.267059, -0.074609, 0.016043, 0.028293, -0.068693, -0.216202, 0.006553, -0.050749, 0.032175, 0.05537, 0.008985, -0.140113, 0.012022, -0.049091, -0.071863, -0.052573, 0.001036, -0.121014, -0.098597, -0.147738, -0.04873, -0.151755, -0.009294, -0.078643, -0.038225, -0.000542, -0.057486, -0.039927, 0.042423, -0.19173], [-0.019541, 0.133438, -0.200217, -0.019644, -0.140436, -0.040032, -0.037632, 0.032811, 0.164698, -0.135453, 0.079481, 0.091163, 0.007113, -0.046523, -0.008703, -0.090399, 0.040348, 0.086429, -0.068263, -0.063037, 0.046664, 0.115948, -0.065203, 0.088271, 0.000287, 0.121356, 0.051216, -0.199921, 0.105939, 0.063421, 0.095187, -0.088201], [-0.235692, -0.03126, -0.065246, -0.083535, -0.025617, -0.015128, 0.078315, -0.047059, 0.100903, -0.141378, 0.136027, 0.128838, -0.026175, 0.007712, -0.155011, -0.192892, -0.0427, 0.125654, -0.048644, -0.047326, -0.055504, -0.016842, 0.042272, -0.072269, -0.06736, -0.148448, -0.072615, -0.07577, 0.142579, 0.061657, 0.101655, -0.097018], [-0.027417, 0.101021, -0.12337, -0.053606, -0.157073, -0.00775, 0.003877, 0.00795, 0.051897, 0.088618, 0.077798, -0.000352, -0.011301, 0.02549, -0.073371, -0.01764, -0.034058, -0.015475, -0.04413, -0.036723, 0.001147, -0.037934, 0.10893, 0.15032, -0.005528, 0.007494, 0.078021, 0.175567, -0.006054, 0.117977, 0.070598, -0.051193], [-0.082674, 0.096894, -0.016125, 0.116898, -0.003104, 0.160134, 0.044133, -0.040065, 0.067357, -0.014383, 0.062139, 0.041038, 0.050306, -0.058729, 0.057723, 0.04018, -0.059166, 0.06541, 0.048303, -0.075692, -0.139168, -0.066733, 0.025548, 0.092816, 0.019987, 0.104272, 0.059074, 0.074701, 0.072101, 0.106797, 0.070189, 0.116787], [0.04242, 0.079842, -0.208513, -0.127744, -0.263336, -0.040119, -0.007359, 0.128147, -0.027277, -0.111165, 0.124687, -0.053057, 0.082832, 0.061927, -0.073999, 0.106136, 0.069131, 0.04546, -0.008853, 0.095717, -0.066867, 0.022885, 0.018649, -0.079801, 0.220991, -0.00869, 0.083457, 0.040362, 0.111053, 0.134447, -0.00367, 0.022859], [0.037542, -0.007832, 0.117454, 0.160053, -0.040822, -0.072549, -0.016851, 0.120128, 0.009763, 0.12835, -0.083332, 0.115414, -0.034333, 0.06216, 0.197178, 0.042821, 0.035944, -0.003675, 0.115766, 0.040973, 0.026655, -0.027053, 0.05127, 0.051688, -0.343172, 0.15205, 0.015468, -0.009296, -0.061357, -0.116583, 0.037773, -0.058515], [-0.088048, 0.09131, 0.062934, -0.014433, 0.044538, 0.13364, 0.102404, -0.089746, 0.076788, -0.049987, 0.029133, 0.024549, 0.074847, 0.03129, 0.018831, -0.040588, 0.044639, 0.055652, 0.056572, -0.017458, 0.011464, 0.029245, -0.026676, 0.109852, -0.016381, -0.060263, 0.070631, -0.040811, 0.006364, 0.144027, -0.013343, 0.064385], [0.211368, 0.04486, -0.00948, 0.086629, -0.264355, -0.06784, 0.079584, 0.025596, -0.020204, 0.123521, 0.003631, 0.064927, -0.021109, -0.006051, 0.057985, -0.041623, -0.044629, 0.045897, -0.060217, 0.044127, 0.067028, -0.030896, 0.097256, -0.081488, 0.18499, -0.10605, 0.034238, 0.062316, 0.066631, 0.059708, -0.03519, 0.127117], [0.066343, -0.122055, 0.060886, 0.090433, -0.030626, -0.056584, 0.015499, 0.122307, 0.131422, -0.026927, -0.033169, -0.101133, -0.067081, -0.088149, 0.155853, 0.010997, 0.12452, -0.016881, 0.071445, 0.013964, -0.061, 0.034969, -0.016385, 0.057343, 0.113682, -0.006616, -0.015581, -0.051154, 0.088416, 0.093481, -0.021339, 0.034316], [-0.049942, -0.102093, -0.041279, -0.091221, 0.092558, -0.164548, -0.058839, 0.048887, -0.10598, 0.022757, -0.057379, -0.004396, 0.050584, -0.102791, 0.062369, 0.01743, 0.04995, -0.108863, -0.062713, -0.091501, 0.225265, -0.073831, -0.040567, 0.027587, -0.01125, 0.083345, -0.118377, -0.085904, -0.070615, -0.006418, -0.063763, -0.002581], [0.257046, -0.062966, 0.064447, -0.015061, -0.089851, 0.117163, -0.049662, 0.130975, -0.06598, 0.137306, 0.082011, 0.09747, -0.051389, 0.022485, 0.089672, 0.007663, -0.01633, 0.098429, 0.09484, 0.082853, 0.0257, -0.033293, 0.08725, 0.227485, 0.094644, 0.009234, 0.104564, -0.004871, -0.023443, 0.052571, 0.092852, 0.058213], [-0.014593, 0.009983, -0.017497, 0.069375, -0.214562, -0.134912, 0.083223, 0.100501, 0.02621, 0.099967, -0.027792, -0.051764, 0.055859, -0.003865, 0.154793, 0.102372, 0.015718, 0.004618, 0.158828, 0.060463, -0.005844, 0.021637, 0.03641, -0.013398, 0.16339, 0.059125, 0.15416, -0.001732, 0.070045, -0.035011, 0.086418, -0.046424], [-0.194056, -7e-06, -0.03004, -0.014511, 0.076625, 0.092115, -0.09907, -0.149565, 0.118731, -0.021614, 0.01693, 0.025288, 0.078456, 0.017832, -0.045553, 0.038877, -0.085444, 0.062895, -0.003532, -0.027657, -0.034156, 0.064611, -0.018124, -0.041338, -0.011165, -0.015455, -0.072805, 0.02205, 0.061401, -0.061518, -0.014821, -0.004127], [0.078495, 0.011135, -0.060327, -0.025872, 0.067184, -0.050291, -0.014581, 0.100355, 0.163442, 0.093981, 0.077013, 0.035083, -0.01815, -0.075135, 0.069164, 0.010198, -0.065492, -0.028312, 0.111256, 0.127638, 0.068147, 0.112127, 0.084237, 0.081346, -0.019429, 0.078124, 0.037933, 0.06875, -0.027194, -0.092632, -0.087189, 0.066791], [0.127608, -0.081813, 0.247498, 0.022384, -0.046706, -0.127113, 0.066878, 0.012914, -0.039654, 0.149466, -0.06582, 0.024743, 0.048228, 0.079746, 0.057339, 0.055499, 0.074397, -0.145422, 0.013587, -0.060794, 0.060987, -0.03998, -0.005415, 0.057215, -0.086817, 0.054483, 0.084842, -0.019596, 0.067284, -0.094736, -0.051622, 0.122113], [0.008481, 0.134193, -0.076563, -0.104874, -0.052192, 0.143956, -0.039713, -0.173033, 0.083387, 0.011558, 0.068366, 0.159809, 0.038571, -0.012555, 0.113038, -0.037209, 0.127772, 0.084186, -0.100842, 0.085354, -0.038579, -0.049891, 0.047959, -0.010445, 0.125331, 0.009039, 0.038878, -0.096371, 0.085783, 0.04777, 0.083725, 0.07096], [0.085308, -0.021204, -0.044278, 0.046338, 0.015023, -0.001651, -0.070164, 0.082654, 0.006344, 0.099578, -0.109197, -0.058202, 0.083528, -0.137009, 0.053057, 0.02608, 0.027071, -0.085124, 0.068393, 0.045718, 0.108094, 0.075499, -0.051495, 0.123903, -0.034603, 0.033517, 0.027507, -0.006748, -0.028235, 0.030016, 0.084626, 0.027782], [-0.04505, -0.067359, -0.019179, -0.055037, 0.027864, 0.036439, -0.07754, -0.070622, -0.196638, 0.121778, -0.139498, -0.048074, 0.068942, -0.040419, -0.027058, 0.001815, -0.017387, -0.190888, -0.059628, -0.262757, -0.106586, -0.006022, -0.168232, -0.040176, -0.386094, 0.078181, 0.065817, 0.077375, 0.040567, -0.113023, 0.106776, -0.00969], [0.019118, 0.197668, 0.147488, 0.026491, -0.161773, 0.035583, 0.131958, 0.017063, 0.182245, 0.09842, 0.114907, 0.128689, -0.162122, 0.108229, 0.001622, -0.026949, 0.170934, 0.034463, 0.010195, 0.094905, -0.252752, -0.020437, 0.113103, -0.19765, 0.239568, -0.148292, -0.144287, -0.0661, 0.179104, 0.130663, 0.135467, 0.11244], [0.111116, 0.035164, 0.084834, 0.128507, -0.156113, -0.107986, 0.011065, -0.009485, 0.107771, 0.110234, 0.020679, -0.001199, -0.048525, 0.07063, 0.072269, 0.104739, 0.068094, -0.038599, 0.092815, 0.020908, 0.063887, 0.125185, -0.032296, 0.145242, 0.082341, -0.071314, 0.030255, 0.15586, -0.057914, 0.058854, 0.069643, 0.052121], [-0.127116, 0.203379, -0.119, -0.112489, 0.015141, 0.241782, 0.11163, -0.020042, 0.067345, -0.092658, 0.113624, 0.063072, 0.005908, -0.093664, -0.222438, -0.015288, 0.114891, 0.203464, -0.062877, 0.012232, 0.090908, -0.146133, 0.188415, -0.127433, -0.027494, 0.088901, -0.050751, -0.124708, 0.02676, 0.202163, 0.074206, -0.084376], [0.044322, -0.022799, -0.221797, 0.024025, 0.021758, 0.081714, 0.031825, -0.070464, 0.152083, -0.061601, -0.025773, -0.088811, 0.016408, -0.135515, 0.101986, 0.11004, 0.035456, 0.143158, 0.114341, 0.125829, 0.02967, -0.038814, 0.161248, 0.007791, 0.122248, 0.016303, 0.079461, -0.03114, 0.07129, 0.068453, -0.07995, 0.104676], [-0.050672, 0.081908, -0.104169, -0.065965, 0.041013, -0.122652, -0.091571, -0.02579, -0.089898, -0.097676, -0.115255, 0.072669, 0.053026, -0.016374, -0.0045, 0.004798, 0.002436, -0.148104, -0.019747, 0.014579, 0.063418, 0.058948, -0.076514, -0.272291, -0.068885, -0.069082, 0.023309, 0.092097, 0.015658, -0.177587, -0.056668, 0.023954], [-0.131295, -0.038702, 0.253923, 0.177833, 0.197235, -0.096707, -0.032457, 0.010863, 0.000892, -0.106303, -0.060381, -0.155858, 0.155726, -0.101016, -0.208898, -0.085333, -0.185848, -0.119778, 0.04269, -0.247357, 0.03069, 0.121674, -0.299998, -0.272139, -0.098941, -0.329532, -0.166986, 0.162972, -0.038527, -0.142574, -0.133356, -0.091155], [0.015839, 0.002174, -0.109069, 0.075301, 0.040386, 0.088217, -0.070698, 0.017011, 0.082683, 0.133284, 0.054207, 0.11907, 0.105813, -0.07129, -0.046437, 0.050284, -0.140554, 0.085401, 0.110444, -0.040356, 0.062755, -0.067225, 0.112932, 0.052333, -0.258098, 0.102793, 0.13304, -0.050431, -0.094008, 0.048532, 0.046326, 0.057348], [0.146128, 0.038478, 0.024915, 0.013411, 0.019956, 0.008698, -0.11775, 0.100319, 0.08558, 0.013133, -0.136786, -0.083346, 0.068698, -0.07026, 0.026542, 0.076254, -0.076912, 0.05405, 0.093565, -0.006026, -0.111555, 0.119724, -0.070211, 0.030865, 0.037286, 0.100713, -0.003523, 0.057076, -0.100553, 0.039556, -0.024283, -0.004049], [-0.009064, 0.040245, 0.087039, 0.033212, -0.091575, -0.039733, 0.003342, -0.019536, 0.057695, 0.014718, -0.063235, 0.073352, -0.08916, 0.06964, -0.06089, 0.079839, 0.084516, 0.094584, 0.069298, 0.08148, -0.023601, 0.057422, 0.075376, -0.336338, -0.074648, -0.167871, -0.086599, -0.031436, 0.098289, -0.071167, 0.099614, 0.058981], [0.214058, -0.029607, 0.1825, 0.038422, -0.059348, 0.012301, -0.069298, 0.095461, -0.044794, 0.17371, -0.083807, -0.064629, 0.071803, -0.059772, 0.084341, -0.013503, -0.110655, -0.089045, -0.013243, 0.020306, 0.043298, 0.166003, 0.062479, 0.090226, 0.118426, 0.036227, 0.145793, -0.017453, -0.068358, 0.127224, 0.04785, 0.015713], [-0.227347, -0.007753, 0.012652, 0.031195, -0.036959, 0.096358, 0.083668, -0.184029, -0.053654, -0.189804, -0.088339, 0.066547, 0.028874, -0.025958, 0.017859, -0.03406, -0.040451, 0.063378, -0.058074, -0.027307, -0.049988, -0.087651, -0.07873, -0.134626, 0.070252, -0.163896, -0.045594, 0.105129, 0.005199, -0.043484, -0.056624, 0.017645], [0.039867, 0.080973, -0.02033, -0.023644, -0.102982, -0.077736, 0.136342, -0.044782, 0.053428, -0.077161, 0.104009, 0.126865, -0.071729, 0.065216, 0.072584, -0.029489, 0.124653, -0.011083, -0.020642, 0.118147, 0.085254, -0.069499, 0.028992, -0.227434, -0.008979, -0.052048, -0.053448, 0.002641, 0.000202, 0.09258, 0.075986, 0.01862], [0.000488, 0.067499, 0.013945, -0.044486, -0.068875, 0.004824, -0.127901, 0.030171, -0.106831, 0.114336, 0.026765, 0.045858, 0.036554, -0.064825, 0.028851, 0.071942, 0.000776, -0.124171, 0.060686, -0.168366, -0.066893, 0.072348, -0.276902, 0.120724, -0.330629, -0.066086, 0.057841, -0.163854, 0.034599, -0.249604, -0.049484, -0.09314]], [-0.181819, 0.068166, -0.203107, -0.061696, 0.025517, -0.008755, 0.125672, -0.071413, 0.058275, -0.090919, 0.022334, 0.081788, 0.056603, -0.134176, -0.035274, 0.077858, 0.075459, -0.140916, 0.072798, 0.064186, -0.013908, -0.073138, -0.09523, -0.152941, -0.14374, -0.018776, 0.001537, -0.002942, 0.144943, -0.071342, 0.070595, 0.046909]),
    ([[0.194692], [-0.101923], [0.28782], [0.054273], [-0.144625], [-0.201177], [-0.122725], [0.170645], [-0.12698], [0.162851], [-0.050263], [-0.050857], [0.074427], [0.137315], [0.106898], [0.083471], [-0.052949], [-0.078065], [0.126096], [-0.064557], [0.137653], [0.171432], [-0.21314], [0.168214], [-0.18281], [0.145864], [0.160851], [0.041451], [-0.111301], [-0.134364], [-0.097588], [0.155319]], [0.059227]),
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

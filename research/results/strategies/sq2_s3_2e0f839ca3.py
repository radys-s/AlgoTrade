"""mm_r3_sq2 (home, R3): exp_r3_msqs with the GRU retrained by research/diag/seq2_r3.py (stream TBPTT s3).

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
SEQ_WI = [[0.057077, 0.049442, -0.307273, -0.80109, -0.244386, -0.127083, 0.110115, -0.476425, -0.213846, 0.021668, 0.156713, 0.208901, -0.460479, -0.824868, -0.056307, -0.79752, -0.02343, -0.11686, -0.193445, -0.154929, -0.336192, -0.119021, -0.338729, -0.074764, 0.011991, -0.028508, 0.492127, -0.143454, 0.281972, 0.069451, 0.584038, 0.052232, 0.185074, 0.072811, -0.116487, -0.094466, 0.375443, 0.062106, 0.407138, 0.027886, -0.611191, 0.024515, -0.321625, -0.423548, -0.119453, -0.004359, -0.071425, -0.112464], [-0.002168, 0.169525, -0.001841, -0.039844, 0.010455, 0.021856, -0.04334, -0.048211, -0.581652, -0.010044, -0.136624, 0.101257, 0.299165, 0.091314, 0.06708, 0.102772, 0.213206, -0.228356, -0.017418, -0.081355, -0.430653, -0.219117, 0.701335, -0.348913, 0.161832, 0.468001, 0.111894, -0.159089, 0.050555, 0.419833, -0.442279, 0.312403, -0.232205, -0.32515, -0.100707, 0.187337, 0.218532, 0.129852, -0.401815, -0.117938, -0.24956, -0.644154, -0.022275, -0.044649, -0.236406, 0.282142, 0.466616, -0.063719], [-0.064503, -0.056238, -0.265415, -0.063575, 0.176091, 0.20899, 0.409734, 0.176013, -0.337626, 0.216422, 0.710227, -0.057506, 0.194136, -0.323429, 0.275785, 0.341485, 0.161872, 0.294, -0.155722, 0.599021, 0.039959, -0.332553, 0.465064, 0.429406, -0.396336, 0.004768, 0.326147, 0.266605, 0.269367, -0.00049, -0.002017, -0.39162, -0.175216, 0.452271, 0.205538, 0.037929, -0.103329, 0.208471, 0.295291, -0.149373, 0.140176, 0.369673, -0.010735, 0.323245, 0.26289, -0.248718, 0.113446, 0.032282], [-0.001392, -0.024529, -0.298399, 0.026676, 0.005709, 0.322551, -0.430021, 0.097756, -0.553586, 0.144795, 0.164299, 0.141253, 0.248039, -0.277187, 0.164782, 0.06157, 0.171485, -0.050275, -0.233366, 0.547655, -0.093886, -0.15172, 0.604488, -0.176004, 0.068085, 0.067385, 0.04481, 0.400503, 0.171331, 0.017046, -0.20603, -0.116572, -0.201614, -0.034915, 0.068757, -0.03264, 0.355431, 0.207795, 0.284904, -0.058581, -0.197735, -0.029972, 0.261614, 0.182639, -0.08875, -0.146141, 0.190698, -0.097218], [-0.326214, 1.134844, -0.166908, 0.107839, 0.188468, -0.48193, -0.207305, -0.152167, 0.197099, -0.36344, -0.162646, -0.432682, 0.232173, 0.663147, -0.206847, -0.082729, 0.649887, -0.435906, -0.205095, -0.099038, -0.609309, -0.278574, -0.110942, -0.425576, 0.117967, -0.131954, 0.047294, 0.516732, -0.003326, -1.210525, -0.260417, 0.02141, -0.151508, -0.572912, -0.283831, -0.130689, 0.526148, 0.240522, -0.090608, -0.040214, 0.172548, 0.304277, -0.391416, 0.032584, 0.40995, 0.790714, 0.240383, -0.305426], [-0.684066, 0.414069, -0.196641, 0.444494, 0.680728, 0.086802, -0.137575, -0.365645, -0.381199, -0.182837, -0.299681, 0.354355, -0.184347, 0.450548, 0.380017, -1.305851, 0.015894, 0.027797, 0.075596, 0.127304, -0.400853, 0.182442, 0.07793, -0.171057, 0.065126, 0.421789, -0.163297, -0.244138, 0.916863, -0.290639, -0.295377, -1.044161, 0.338118, -0.107025, 0.104736, 0.206781, 0.04432, -0.038538, -0.027502, 0.032964, -0.069021, -0.049364, -0.396313, -0.610224, 0.167522, 0.133244, 0.123392, -0.850114], [0.381341, 0.032273, 0.06055, -0.225771, 0.013416, 0.063743, 0.466195, 0.350929, 0.089027, -0.125585, 0.016483, 0.004455, 0.222234, 0.404344, -0.221823, -0.2218, -0.254716, -0.181561, -0.357136, -0.083434, 0.183987, 0.232554, -0.264612, 0.030386, 0.354273, 0.297237, -0.074998, -0.242526, -0.174691, -0.355979, 0.015582, 0.166548, -0.129497, 0.208568, -0.326294, 0.17375, 0.152002, -0.011086, 0.016716, -0.078173, 0.195958, 0.218636, -0.362469, -0.028777, 0.004913, -0.030911, -0.112156, 0.175928], [0.415012, 0.102991, -0.084712, -0.339708, -0.275162, -0.367397, 0.111792, 0.213386, 0.171437, -0.20183, 0.228335, -0.255214, 0.108059, 0.175948, -0.162766, -0.150343, -0.186102, 0.011265, -0.269298, 0.132257, 0.233049, 0.133165, -0.159866, 0.040561, 0.419154, 0.117211, -0.228737, -0.257183, 0.150103, -0.227888, -0.033713, 0.32071, 0.189349, 0.050204, -0.223622, -0.01046, -0.15879, -0.308935, 0.065028, -0.073615, -0.031218, -0.016918, 0.118112, 0.113648, -0.121663, 0.250451, -0.03244, 0.265306], [0.36485, -0.081107, 0.015225, -0.062153, 0.036663, -0.283953, 0.371263, 0.105013, -0.246386, -0.083512, -0.022475, -0.064462, -0.1485, 0.572739, 0.251985, 0.057486, -0.243958, -0.372728, -0.521174, -0.247066, 0.289028, 0.267419, 0.173104, 0.02886, 0.592392, 0.376356, -0.110312, -0.265975, 0.06074, -0.112586, -0.08855, 0.443861, 0.012257, 0.046272, 0.093072, -0.22793, -0.101982, 0.097673, -0.058985, -0.073664, 0.134605, 0.095017, -0.258262, -0.244512, 0.125714, 0.132955, -0.0187, -0.155341], [0.20575, -0.004038, 0.057671, 0.261117, 0.216841, 0.046243, 0.082489, 0.031845, -0.371026, 0.101132, -0.218934, 0.299042, -0.248189, 0.170851, -0.401149, 0.158894, -0.088442, -0.275251, 0.047734, 0.742216, -0.140137, 0.007245, -0.002429, 0.316165, 0.120267, 0.134403, -0.784223, -0.105301, -0.038832, 0.287565, -0.098633, -0.218684, -0.179736, 0.190647, 0.411534, -0.335495, 0.351417, -0.209553, -0.330062, 0.593645, -0.322259, -0.109788, -0.133068, -0.096652, 0.293531, 0.270772, -0.178831, 0.123738], [0.25249, -0.537491, -0.096338, 0.450265, -0.035147, 0.145151, -0.536817, -0.151359, 0.055661, 0.094331, -0.352722, 0.246569, 0.331201, 0.02163, 0.16127, -0.197474, 0.122475, -0.022536, 0.130059, 0.121044, -0.227843, -0.713966, -0.240829, -0.394895, -0.392944, -0.204617, -0.223261, -0.216446, -0.239827, 0.057425, -0.193065, -0.033039, 0.089415, -0.051088, -0.168213, -0.109512, -0.071971, 0.069449, 0.039923, -0.096269, -0.293549, 0.179841, -0.16438, -0.059759, -0.343879, -0.166567, -0.014577, -0.213096], [0.272404, -0.366776, -0.124939, -0.19205, -0.122457, 0.27696, -0.213727, 0.00168, -0.253163, 0.048532, -0.194067, 0.185524, 0.01431, 0.201419, 0.152161, -0.18618, 0.052929, -0.132858, -0.136742, 0.222536, -0.398005, -0.326729, 0.192234, -0.000663, -0.59207, 0.187993, 0.001745, -0.739434, 0.328927, -0.118236, -0.247739, -0.265907, 0.001694, -0.086428, 0.016315, -0.020098, 0.12704, 0.275715, -0.137246, 0.194463, 0.150091, -0.044306, -0.125463, -0.133647, 0.07595, 0.062249, 0.032508, 0.273025], [-0.088082, -0.321746, -0.171987, 0.196313, -0.120117, 0.032584, -0.173226, -0.161371, 0.402224, 0.048159, 0.123581, -0.22744, -0.004314, 0.077657, 0.114158, 0.005483, 0.23737, 0.382609, 0.267833, -0.005144, -0.139443, -0.249257, -0.147127, -0.237239, 0.392497, -0.12122, -0.255946, 0.241574, -0.583026, 0.019287, 0.042236, 0.09515, -0.155718, 0.307602, 0.108589, 0.023363, -0.223105, -0.254966, 0.318285, 0.13943, -0.200794, 0.273693, 0.393754, -0.232913, -0.186966, 0.225045, -0.182572, -0.062463]]
SEQ_BI = [0.063182, -0.177959, 0.159206, -0.090576, -0.201867, 0.138787, -0.055202, 0.1741, 0.202104, 0.157813, 0.341792, 0.238403, 0.1079, 0.139386, 0.108473, 0.052375, 0.88943, 0.29218, 0.835807, 0.591685, 0.44547, 0.713014, 0.703929, 0.737237, 0.530479, 0.568412, -0.012082, 0.886856, 0.593673, 0.579163, 0.467999, 0.596122, 0.081219, -0.135976, 0.024134, 0.119203, 0.326372, 0.019246, -0.179257, 0.261683, 0.103426, 0.22926, 0.383565, 0.124479, -0.245188, 0.017156, 0.408099, -0.081803]
SEQ_WH = [[-0.049309, 0.176702, -0.246478, -0.359686, 0.350058, 0.310513, 0.09302, -0.422422, 0.154084, 0.527239, -0.248662, -0.411351, -0.011857, -0.074318, -0.14672, -0.677576, -0.192568, -0.163479, 0.065936, 0.165194, 0.841987, 0.166144, 0.204165, -0.009551, -0.210724, 0.439347, 0.065185, 0.050351, 0.052144, 0.406945, -0.025116, -0.272208, 0.372907, 0.140703, 0.204731, 0.044209, -0.226972, 0.729752, 0.14384, 0.437328, 0.37696, 0.30089, -0.206161, -0.185374, -0.113037, 0.003881, 0.054543, -0.08107], [0.361336, -0.349476, 0.226962, -0.207796, 0.278373, -0.646458, 0.010561, -0.131188, -0.382895, 0.085456, -0.247294, 0.305332, 0.119183, 0.007888, -0.000794, 0.163342, -0.710153, 0.025568, -0.530112, -0.040862, -0.393981, -0.580374, -0.700483, -0.14809, 0.106018, -0.134047, -0.345919, -0.84749, -0.895122, 0.231017, -0.507376, -0.596391, -0.272522, 0.073471, -0.366771, 0.328659, 0.015068, 0.149377, 0.12356, -0.069838, 0.063915, 0.129363, -0.262188, 0.421719, 0.041359, -0.107783, 0.364009, 0.032879], [-0.658966, 0.212651, -0.437155, 0.077571, 0.551391, -0.098847, 0.056849, -0.317692, 0.005796, 0.083204, 0.04287, -0.380679, -0.346585, 0.045568, 0.01906, -0.062002, -0.818076, -0.624888, -0.609411, 0.191721, 0.57444, 0.062101, 0.422321, -0.24701, 0.221875, -0.379257, -0.611221, 0.181115, -0.198912, 0.189792, -0.590672, -0.211021, 0.097333, -0.270038, 0.317711, 0.311149, 0.182795, -0.514329, -0.100667, 0.439384, -0.323252, -0.383461, 0.375109, -0.274048, 0.013069, -0.180153, -0.071446, -0.26807], [0.090971, 0.069333, -0.011598, 0.009545, 0.352589, 0.023133, -0.567257, -0.10192, 0.018492, 0.180722, -0.155843, -0.205536, -0.31166, -0.18286, 0.219794, 0.068292, -0.427554, -0.226435, -0.265427, -0.008022, 0.73122, 0.148926, 0.071907, -0.141685, -0.189283, -0.145867, 0.240253, -0.123325, -0.038066, 0.644948, -0.118881, -0.499693, -0.008272, 0.379171, -0.189612, 0.2903, -0.365234, -0.016318, 0.458752, -0.020718, 0.184999, -0.040987, -0.006696, -0.174944, -0.064326, 0.008422, 0.141032, -0.103735], [-0.022336, -0.021925, -0.50641, -0.001916, -0.224767, 0.245666, 0.593955, -0.243444, -0.148209, 0.069422, -0.261949, 0.277989, -0.121928, 0.026951, 0.188919, -0.376621, 0.491835, 0.689921, 0.156054, -0.033359, 0.520913, 0.302841, -0.126015, 0.303682, 0.402657, 0.120044, -0.345282, 0.59627, 0.48245, 0.037993, 0.635681, 0.41051, 0.053929, -0.157106, 0.045668, -0.297812, 0.552264, -0.183477, -0.389521, -0.086127, -0.321426, 0.396233, -0.069236, -0.012844, 0.254907, 0.56638, 0.240202, -0.323999], [0.260094, 0.441961, 0.186759, 0.18365, -0.450954, 0.355484, -0.127974, -0.005148, 0.190525, -0.076077, -0.132438, -0.038918, 0.239632, 0.22904, 0.103759, -0.152697, 0.917032, 0.568772, 0.598706, 0.203969, 0.508438, 0.32096, 0.287682, -0.288648, -0.382013, 0.051905, 0.284622, 0.050217, 0.436908, 0.422933, 0.153819, 0.382147, 0.16142, -0.153722, -0.305053, -0.267556, 0.018778, 0.474666, 0.020955, 0.06327, 0.203681, 0.023946, 0.097735, -0.428521, -0.255146, 0.363588, 0.288022, 0.01304], [0.173115, -0.240205, 0.072223, -0.188356, -0.069227, 0.04628, 0.007636, -0.476634, -0.276763, -0.049659, -0.204857, 0.055767, -0.02679, -0.148822, 0.278444, 0.137899, -0.427354, 0.017596, -0.439692, -0.372301, 0.126296, -0.525087, -0.281496, -0.356592, 0.05442, -0.857209, -0.393192, -0.191329, -0.338555, 0.639075, -0.192292, -0.004814, 0.006917, 0.420066, 0.027917, -0.068498, -0.03627, 0.209543, 0.128655, -0.403813, 0.339956, -0.133853, -0.207153, -0.232973, -0.174979, 0.032733, 0.244853, -0.10361], [-0.051134, -0.304113, -0.112825, 0.105586, 0.481556, -0.068949, 0.137656, -0.110843, 0.020805, 0.323708, 0.113824, -0.13559, -0.237811, -0.229402, -0.154012, -0.65163, -0.06117, 0.36467, 0.097592, 0.459189, 0.272218, 0.226529, 0.189497, 0.032845, -0.158506, 0.631628, 0.361408, 0.286518, -0.250361, 0.478607, 0.25919, 0.131807, 0.067542, 0.247671, 0.202636, 0.232837, 0.178264, -0.052587, -0.049483, 0.12517, -0.022669, -0.007575, 0.049056, 0.178576, 0.247597, -0.093636, -0.084042, 0.22953], [-0.048809, 0.336123, 0.372039, -0.556153, -0.214301, 0.119583, -0.104242, 0.36779, -0.256053, 0.09196, -0.159963, -0.384756, -0.242923, -0.315599, 0.033337, -0.202767, 0.117711, 0.693821, 0.189289, -0.310154, 0.672592, 0.7454, 0.561752, 0.336031, -0.462442, 0.125495, 0.428267, 0.133739, -0.060861, 0.410365, 0.596845, 0.133759, -0.046282, -0.091641, 0.18315, 0.172318, -0.199066, 0.279659, 0.269771, -0.023394, 0.025278, 0.052663, -0.263732, -0.022738, 0.170197, 0.186167, 0.094157, 0.474962], [0.195045, -0.08535, -0.291514, 0.062483, -0.213957, -0.144975, 0.059061, -0.168714, -0.248701, 0.348987, -0.298299, -0.025413, -0.334349, -0.297062, -0.198151, -0.251766, 0.274745, 0.330442, 0.311042, 0.187593, -0.019619, 0.641756, 0.403571, 0.649639, 0.222604, 0.020534, -0.555817, 0.152009, 0.039446, 0.21764, 0.44967, -0.05434, 0.035772, 0.123048, -0.190058, 0.021701, 0.45945, 0.25052, 0.256479, 0.090203, -0.032825, 0.643684, -0.055946, -0.014925, 0.209431, 0.283804, 0.09573, 0.231305], [-0.310353, 0.005989, -0.015249, 0.18315, -0.032543, 0.175015, -0.036218, 0.002459, 0.385055, 0.054184, 0.631473, -0.022388, -0.088717, 0.238689, 0.062107, 0.240161, 0.871752, 0.284402, 0.348864, 1.090001, 0.956321, 0.792453, 0.63836, 0.454359, 0.981593, 0.392468, 0.20696, 0.947486, 0.483013, 0.883683, 0.190403, 0.362292, 0.154823, -0.214181, 0.299125, 0.104725, 0.005475, -0.216323, 0.114593, -0.068192, -0.055474, -0.010288, 0.441935, -0.062105, -0.18884, -0.107051, 0.248152, -0.022997], [-0.3021, -0.136066, 0.082511, -0.428485, -0.195376, -0.712856, -0.507858, 0.630898, 0.274089, -0.631504, 0.332322, -0.099057, 0.456537, -0.408713, 0.113714, 0.214401, 0.691735, 0.055314, 0.426262, 0.067359, -0.102915, 0.012573, -0.168183, 0.28713, -0.102539, -0.438077, 0.099654, -0.015762, 0.113878, 0.165107, -0.203737, 0.103954, -0.495001, 0.39325, -0.112534, 0.175322, 0.062167, -0.41889, -0.087958, -0.378919, 0.415612, -0.246627, 0.207449, 0.096856, -0.345077, -0.045327, 0.23507, 0.593248], [-0.260747, 0.209044, -0.022249, 0.094372, 0.104732, -0.239241, 0.920146, 0.085956, -0.221738, -0.096958, -0.288376, 0.260803, -0.39992, -0.030877, -0.531934, -0.199085, -0.394668, 0.149479, -0.626233, -0.167442, -0.345353, -0.605289, -0.407408, -0.493873, -0.462671, -0.873717, -0.479818, -0.438222, -0.527573, 0.206792, -0.203196, -0.95843, -0.238789, -0.223107, 0.250647, -0.254295, -0.096566, -0.201893, -0.468378, -0.24428, -0.145317, 0.081506, -0.467417, -0.068776, 0.627218, 0.124283, -0.133474, 0.126397], [-0.173424, 0.085166, -0.07282, 0.13823, -0.34366, 0.089892, 0.333062, 0.138573, -0.096233, 0.250578, -0.305154, 0.013825, -0.453722, 0.019544, -0.083262, 0.214069, 0.608268, 0.763281, 0.690239, 0.018377, 0.267246, 0.25336, 0.473629, 0.457314, 0.486226, -0.017, 0.046049, 0.357385, 0.105133, 0.285652, 0.445973, 0.244387, 0.022373, -0.316045, -0.16135, -0.234614, 0.592317, -0.047358, -0.334437, -0.190076, -0.042113, 0.297379, -0.243334, 0.262324, 0.280522, 0.57449, -0.127356, 0.04476], [0.079296, -0.039949, 0.20154, -0.246353, 0.068266, 0.367074, 0.081676, 0.272127, 0.348448, -0.021926, 0.185226, 0.144133, 0.26974, -0.108934, 0.317572, -0.080915, 0.553289, 0.481235, 0.656518, 0.524316, 0.634603, 0.457703, 0.703332, 0.114057, 0.223207, 0.500748, -0.10079, 0.548099, 0.460147, 0.763018, 0.44005, 0.349752, 0.050385, -0.150157, 0.255927, -0.111025, 0.069679, 0.17351, 0.189147, 0.032656, -0.103628, 0.274316, 0.284695, -0.24177, -0.13824, -0.014474, 0.311338, -0.035993], [-0.094205, -0.038998, -0.036409, 0.071833, -0.219051, -0.334194, 0.244458, 0.24428, -0.057655, -0.382937, -0.451016, 0.012685, -0.162851, 0.123438, -0.02893, 0.257643, 0.373304, 0.008962, 0.367261, -0.022223, -0.179714, 0.281893, -0.081087, 0.652813, -0.118261, -0.209219, -0.634715, 0.20661, -0.681418, 0.215755, 0.333304, -0.481637, -0.035229, 0.045466, -0.151306, 0.066796, 0.029555, -0.167399, 0.047469, -0.322963, 0.064843, -0.052015, -0.014938, 0.368537, 0.38557, 0.315704, -0.272436, 0.391811]]
SEQ_BH = [-0.074497, 0.206778, -0.041861, 0.209372, 0.100613, 0.304092, 0.105587, 0.000756, -0.14047, 0.309931, 0.211781, -0.135776, 0.095589, 0.192174, -0.044467, -0.069529, 0.808736, 0.556248, 0.742552, 0.559087, 0.706381, 0.94339, 0.66151, 0.685098, 0.660397, 0.669567, 0.178953, 0.518885, 0.611437, 0.708519, 0.211803, 0.733517, 0.110526, -0.296103, -0.041935, -0.150708, -0.178096, 0.309935, -0.171545, 0.200892, 0.280084, 0.161753, 0.434757, -0.131715, -0.349249, 0.060677, 0.4051, 0.025022]
SEQ_HEAD = [
    ([[-0.037422, -0.129193, -0.131674, -0.100271, -0.271186, 0.022823, -0.033723, 0.036321, -0.089237, -0.087457, 0.010675, -0.081649, 0.029624, -0.103506, -0.17187, -0.101386, -0.235898, 0.082669, 0.104299, 0.16592, 0.166139, -0.07323, -0.016177, 0.012259, 0.209251, -0.027385, -0.016508, 0.142584, -0.081715, -0.003308, -0.189327, -0.028557, 0.051572, -0.113867, 0.062185, -0.016481, -0.129661, 0.118303, 0.180208, -0.110133, 0.063115, -0.017168, -0.068106, -0.072711, 0.26111, -0.000335, 0.361454, 0.116821, 0.137769, 0.129799, 0.052884, -0.114747, -0.022873, 0.027352, 0.105128, -0.207224, 0.07391, 0.115191, 0.115736, -0.22984, -0.127936, -0.030194, -0.170338, -0.11225], [-0.017017, 0.119758, 0.141037, 0.148639, -0.091581, -0.061732, 0.034997, 0.17259, 0.081973, -0.008603, 0.037146, -0.08594, 0.16788, -0.043511, -0.018616, 0.119058, -0.256286, 0.056104, -0.04885, -0.011891, -0.070859, -0.058763, 0.173276, 0.0319, -0.002731, -0.11502, 0.154584, -0.086819, 0.028775, -0.10387, -0.119953, 0.086646, 0.062995, 0.01038, -0.090191, 0.166967, 0.09101, -0.06528, -0.095488, -0.068346, 0.13797, -0.003002, 0.021595, 0.134503, -0.051755, 0.038194, 0.028405, -0.067694, 0.063366, 0.155878, -0.009938, 0.057504, 0.020529, -0.139788, 0.156942, -0.133721, -0.136874, -0.100636, -0.061651, 0.185207, 0.097585, -0.040541, -0.112667, -0.108956], [0.146141, -0.097413, -0.028536, 0.16337, 0.031873, -0.052518, -0.02376, 0.047292, -0.014033, -0.026817, -0.142666, -0.110602, 0.029506, 0.096831, 0.088455, -0.021589, -0.083045, 0.18894, -0.044133, 0.155477, 0.015235, -0.002067, -0.05223, -0.185397, 0.060106, -0.117296, -0.071487, 0.003125, 0.030467, -0.110856, 0.22852, 0.087119, 0.036227, 0.038615, -0.120523, -0.133567, 0.139399, 0.065088, 0.077485, 0.056914, 0.090419, 0.161251, -0.151144, -0.02731, -0.063727, -0.072896, -0.096565, 0.073747, -0.051854, 0.094275, -0.136758, -0.058378, 0.100148, -0.081897, 0.125889, -0.068673, -0.171949, -0.095049, 0.031069, 0.025631, 0.120834, 0.116928, -0.077118, 0.152818], [-0.051982, -0.206407, 0.155905, -0.055812, 0.229212, 0.034667, -0.060487, -0.031895, -0.015139, -0.11406, -0.061685, 0.096719, -0.112398, 0.084178, -0.113846, -0.085549, 0.205325, 0.055873, 0.026895, -0.135168, 0.060906, 0.047626, 0.042642, -0.135208, -0.219791, 0.08107, -0.085692, -0.082908, -0.020196, 0.122467, 0.105302, 0.033756, -0.141846, 0.19624, -0.104608, -0.125944, -0.131962, -0.007996, 0.019281, -0.135827, 0.002433, 0.163302, 0.002967, -0.052771, -0.201714, 0.111625, -0.290088, -0.05477, -0.138264, -0.072685, 0.071805, 0.035049, -0.176508, -0.201976, -0.22611, -0.083787, 0.029045, 0.178399, 0.015654, -0.131187, -0.135994, 0.03342, 0.140318, 0.028178], [0.026074, 0.094034, -0.033569, -0.025994, 0.192545, -0.14327, 0.016088, -0.024612, -0.083146, 0.135859, 0.06975, 0.167203, -0.163567, 0.196712, -0.008238, 0.010801, 0.218923, 0.200402, -0.011709, 0.034596, -0.012448, -0.115215, 0.041005, 0.122338, 0.038916, -0.193235, -0.053821, -0.048698, 0.068765, -0.091075, 0.277986, 0.094672, -0.079916, 0.143323, -0.079923, 0.097557, -0.177819, -0.003701, -0.017532, -0.146037, -0.12468, 0.141134, 0.066894, -0.137224, -0.06593, -0.02236, -0.137772, -0.110287, -0.200852, -0.062995, -0.013556, 0.152396, -0.173133, -0.223008, -0.080351, -0.002519, 0.048134, -0.045988, -0.062218, -0.127318, 0.136152, -0.184423, -0.048135, 0.176581], [-0.179564, 0.037836, 0.086448, -0.03472, -0.125687, -0.05851, 0.066811, 0.098222, -0.009531, 0.0998, -0.119129, -0.021297, -0.117472, -0.127498, 0.173048, 0.032948, 0.09817, -0.091656, -0.028893, 0.118563, -0.082053, -0.200306, 0.050575, 0.092948, -0.06509, 0.082674, 0.018668, -0.00431, -0.08237, -0.110065, 0.121975, 0.03307, -0.115965, -0.015069, 0.025117, -0.024, -0.074795, 0.106699, -0.185006, 0.147327, 0.069561, -0.004792, 0.135865, -0.093588, -0.138736, 0.018301, -0.106241, 0.018101, -0.09104, 0.004323, -0.018102, 0.000959, 0.01035, 0.088749, 0.097255, -0.046209, -0.174732, 0.044689, 0.06493, 0.094117, 0.03875, 0.117458, -0.080216, -0.143674], [-0.124158, 0.193973, 0.025655, 0.057941, -0.325154, -0.085033, 0.16343, -0.01336, -0.215826, 0.081627, -0.003399, -0.006342, 0.225487, 0.093686, -0.319699, 0.075721, -0.430829, -0.008753, 0.349792, 0.160229, -0.002788, -0.108067, 0.105586, 0.309859, -0.143409, -0.066298, -0.190605, -0.180672, 0.217178, -0.300429, 0.246127, 0.122736, -0.187423, 0.03781, -0.549361, 0.119218, 0.049012, 0.162603, -0.063153, -0.029868, -0.12282, 0.176845, -0.028414, 0.298909, -0.089226, 0.043225, 0.726613, -0.150279, -0.17357, 0.137911, 0.012988, -0.266327, -0.28681, 0.002359, -0.364065, -0.150148, -0.110457, -0.18076, -0.02784, -0.133421, -0.116364, -0.026473, -0.155504, 0.02351], [0.073148, -0.103755, 0.129475, 0.096796, -0.053705, 0.032023, -0.002902, -0.032092, -0.023987, -0.020422, 0.068438, -0.154619, -0.058506, -0.204979, 0.002098, -0.067149, 0.0625, -0.057968, 0.014863, -0.023059, -0.016975, -0.081246, -0.092289, -0.125211, 0.036179, 0.108779, 0.127413, -0.111487, -0.026531, 0.039879, -0.004473, 0.031802, 0.04381, 0.000534, -0.027261, 0.00999, -0.075718, -0.129329, 0.079533, 0.065376, -0.049718, 0.034029, 0.071988, 0.055634, -0.060496, -0.013953, -0.108294, -0.062461, 0.049449, 0.101302, 0.007922, 0.006375, -0.117562, -0.010614, 0.087779, 0.087938, -0.08875, 0.004921, -0.158653, -0.005405, 0.13831, -0.112475, -0.105675, -0.097676], [0.108898, 0.019081, -0.037176, 0.1793, 0.020397, 0.041025, 0.143469, 0.236289, -0.137222, 0.068295, -0.064965, 0.144033, 0.357502, 0.182697, -0.061411, -0.086301, -0.12595, 0.187297, 0.185949, -0.004418, 0.178068, 0.009638, 0.373577, 0.272081, -0.0221, -0.217299, -0.089265, 0.045587, 0.257313, -0.126229, 0.035748, -0.042519, -0.169964, -0.120545, 0.037163, -0.014761, -0.070493, -0.097984, 0.169558, -0.123908, 0.054736, -0.06987, -0.289798, 0.173733, 0.07117, 0.069308, 0.050805, -0.161403, 0.154146, 0.172072, -0.231694, -0.21636, 0.049325, -0.093801, -0.181834, -0.083718, -0.013828, 0.016721, -0.159361, -0.239252, 0.23116, 0.157406, -0.069402, -0.067647], [-0.020408, -0.042065, 0.233664, 0.021992, 0.02562, -0.228979, 0.094732, -0.051569, -0.007716, -0.116705, -0.19939, 0.127775, 0.083055, 0.087445, 0.137382, -0.142939, -0.365719, -0.207975, 0.207719, -0.182539, -0.046349, -0.032089, -0.027532, 0.086549, 0.093483, -0.057439, 0.034408, -0.00142, -0.090288, -0.358468, 0.21349, 0.008601, -0.352809, 0.047973, -0.027943, 0.019803, -0.08189, 0.111389, 0.077602, -0.046673, -0.188087, -0.115382, 0.073414, 0.026442, 0.137095, 0.106675, -0.225217, 0.040635, 0.151754, 0.059797, 0.05375, 0.228613, -0.123762, 0.081134, 0.229717, 0.015135, 0.164571, 0.108599, 0.061526, 0.299063, 0.205568, 0.090245, 0.032096, -0.121543], [-0.090265, 0.130492, 0.094153, 0.043215, 0.049701, -0.103499, -0.125082, 0.05875, -0.004982, -0.097932, -0.101325, -0.013782, 0.070924, -0.113631, -0.063154, 0.131313, -0.197698, 0.082212, -0.150473, -0.008886, 0.035706, 0.039346, -0.155029, 0.039864, 0.059732, 0.043802, 0.179722, 0.016048, 0.154758, 0.032207, -0.120179, 0.059238, 0.122466, 0.073261, 0.146981, -0.149059, -0.125368, -0.063348, -0.004177, 0.005241, -0.147027, -0.019965, -0.109593, -0.069376, 0.028117, 0.076619, 0.248823, -0.010761, 0.114775, 0.029411, -0.097157, -0.202793, -0.040652, 0.244373, -0.01352, 0.077696, 0.126513, 0.07581, -0.030077, 0.258138, 0.05376, 0.041132, -0.054137, 0.030905], [0.195958, 0.07228, 0.167901, -0.120686, -0.125753, 0.232668, 0.164502, -0.128535, -0.026915, 0.091397, -0.3077, 0.035961, 0.305529, 0.073666, 0.017141, -0.201674, 0.057869, 0.102244, 0.112578, 0.319246, -0.039317, 0.244765, 0.254413, -0.002691, 0.020251, -0.187307, -0.001441, 0.005877, 0.049875, -0.065107, 0.179629, 0.047377, 0.296121, -0.067871, 0.132127, -0.018097, -0.31446, 0.124588, 0.146703, -0.248635, -0.153993, 0.03354, 0.021032, 0.098037, -0.227122, 0.125639, -0.137783, -0.095338, -0.045866, 0.25594, -0.068745, -0.211341, 0.168195, -0.281533, -0.052683, -0.249128, 0.097298, -0.105727, -0.253775, -0.046043, -0.128387, 0.108034, -0.144261, 0.014979], [0.10482, -0.22085, -0.016778, -0.312447, 0.060914, 0.01177, -0.160288, 0.154816, 7.3e-05, 0.152651, -0.153251, -0.062995, -0.18934, 0.247583, 0.361375, -0.080811, 0.003923, -0.162921, 0.112689, -0.02766, 0.22878, 0.162644, 0.156944, 0.003405, -0.025535, 0.13556, -0.108714, 0.062176, -0.041446, 0.07802, 0.08045, -0.210669, 0.053673, -0.124599, 0.095378, 0.193482, 0.009953, -0.062584, 0.099677, -0.139151, -0.086186, 0.059372, -0.200009, 0.219218, -0.094979, 0.093017, -0.032752, -0.023528, -0.145825, 0.026633, 0.009333, 0.109703, 0.031541, -0.064854, -0.14785, 0.14633, -0.205514, -0.142229, 0.167492, 0.389744, -0.116442, -0.175058, 0.0597, -0.246804], [0.069821, -0.125351, -0.155857, -0.085166, -0.071935, 0.04739, -0.088503, -0.106607, -0.184302, -0.117417, -0.133292, 0.051474, 0.047871, -0.084705, 0.167126, -0.08841, -0.115532, -0.059599, 0.118145, -0.092901, 0.04107, 0.079416, 0.184649, 0.039446, 0.049185, -0.020383, -0.026715, -0.208457, 0.012246, 0.015736, 0.090309, -0.05145, -0.133688, 0.049223, -0.053174, 0.020923, 0.171356, -0.182796, 0.193602, 0.053088, -0.130719, 0.225954, 0.038535, -0.09165, 0.103365, 0.003351, 0.005766, -0.325004, -0.147501, 0.068446, -0.015022, -0.177724, -0.030682, 0.18177, -0.013699, 0.159413, 0.049418, -0.087035, 0.393979, 0.057024, 0.093902, -0.079509, -0.074078, 0.064001], [-0.11857, -0.045891, 0.177194, -0.094411, -0.046274, -0.170598, -0.273405, 0.010966, 0.003831, 0.167235, 0.003204, -0.22336, -0.28515, -0.12611, -0.122522, 0.022493, 0.048891, -0.028137, -0.101046, -0.081079, -0.053052, 0.091374, 0.010764, -0.090748, -0.303106, -0.13254, 0.099792, 0.01015, -0.125383, -0.016356, -0.106452, 0.022003, -0.051004, 0.141779, 0.091002, 0.146767, 0.153893, -0.107864, 0.035106, -0.153578, 0.137529, -0.208576, 0.060578, -0.174149, 0.00841, -0.139341, 0.029002, 0.007142, -0.069446, 0.085721, 0.014949, 0.006807, -0.050535, 0.040465, 0.206593, -0.10897, 0.150157, 0.145916, 0.286516, -0.026546, 0.00964, 0.085458, -0.037614, -0.093665], [-0.049851, 0.043183, -0.052447, -0.126371, 0.206542, -0.105856, 0.067893, -0.122975, -0.030149, -0.038391, -0.174386, 0.149222, -0.406997, 0.034844, -0.290387, -0.225634, 0.158341, -0.052338, 0.075382, 0.105187, 0.097244, 0.138042, 0.05054, -0.016716, -0.017057, -0.054765, 0.097171, 0.070611, -0.035382, -0.190546, 0.117702, 0.119115, -0.03687, -0.1735, 0.059438, -0.177055, -0.058329, -0.088363, 0.074302, 0.031863, 0.182331, -0.131344, 0.155696, -0.341685, 0.083171, 0.054611, -0.012261, -0.00653, -0.184661, 0.078664, -0.16753, 0.013276, -0.042746, -0.147597, -0.245854, 0.019543, -0.086046, -0.150085, -0.069241, -0.009503, -0.011262, -0.065189, -0.03435, 0.073254], [-0.032566, 0.125666, 0.120565, 0.070263, 0.012426, -0.107834, -0.040514, -0.18636, -0.228399, -0.272971, 0.061304, 0.005569, -0.083754, 0.170838, -0.135056, 0.225612, 0.162542, -0.144478, 0.233613, 0.125383, -0.491724, 0.292143, 0.063944, -0.006557, 0.366339, -0.16097, -0.037372, 0.128116, 0.144225, 0.016277, -0.103654, -0.13903, -0.080085, -0.203412, -0.245694, -0.215712, -0.081738, 0.169037, 0.17882, 0.1159, 0.079846, -0.204943, 0.169965, 0.330825, 0.185282, 0.159636, -0.127381, -0.102007, -0.11908, -0.073136, -0.091931, -0.180651, 0.173552, 0.156921, -0.17076, 0.01097, -0.110956, -0.115478, -0.081604, -0.225479, 0.131823, -0.160045, -0.282749, -0.087086], [-0.067821, -0.165691, 0.32541, -0.01732, -0.589048, 0.321894, -0.057697, -0.28599, 0.167564, -0.232745, -0.122883, -0.078747, 0.141235, 0.040974, -0.173127, -0.120427, -0.0465, 0.083248, 0.039684, 0.149648, 0.225358, -0.120197, 0.18767, -0.067669, 0.17973, -0.113723, 0.079624, 0.077015, 0.149602, -0.138619, -0.076555, -0.198891, -0.043452, 0.125465, -0.03135, -0.137257, -0.0677, -0.052253, -0.042744, -0.05637, 0.454574, 0.203117, -0.060624, -0.256588, -0.090745, 0.018119, -0.02598, 0.29052, -0.023827, 0.113504, 0.220735, 0.117051, -0.081177, 0.131426, 0.138306, -0.070858, 0.078173, -0.134698, -0.033323, -0.043757, -0.012541, 0.086118, 0.000854, 0.07953], [0.120456, -0.046563, 0.02776, -0.047839, 0.00284, -0.002207, 0.145779, -0.054169, 0.028783, 0.200232, 0.111093, 0.1228, -0.007516, 0.03984, 0.008313, 0.124523, 0.00727, 0.033665, 0.02819, 0.009663, 0.108358, -0.208171, -0.105829, 0.049914, -5e-06, 0.04439, 0.063212, -0.043421, 0.058394, 0.093798, 0.030757, -0.026481, -0.030039, -0.123032, -0.090614, 0.100897, 0.005675, -0.029507, 0.06935, 0.108501, 0.087172, 0.124325, 0.062606, -0.037255, 0.108664, 0.007014, -0.053841, 0.057086, -0.137737, -0.131857, -0.100948, 0.01139, 0.034484, 0.062222, -0.31455, 0.132535, -0.071338, 0.004421, 0.034946, -0.018775, -0.052041, 0.043315, 0.01625, 0.065716], [0.432037, 0.255367, -0.047125, 0.219466, -0.092213, -0.050726, 0.281935, -0.120132, -0.251934, 0.288258, 0.081816, 0.422637, 0.103865, 0.007305, -0.235341, -0.089716, 0.037654, -0.039204, -0.038207, 0.087117, -0.035012, -0.092427, -0.259326, 0.133379, -0.07863, -0.072497, -0.165827, -0.349119, 0.371216, 0.2005, -0.070999, -0.042683, 0.133787, -0.244572, -0.191699, -0.05815, -0.042003, 0.172006, 0.196336, 0.040863, -0.071317, 0.165158, -0.145926, 0.253954, -0.007038, -0.178059, -0.045433, 0.005694, -0.20132, 0.079769, -0.013331, 0.04223, -0.1491, -0.013639, -0.076953, -0.112738, -0.246649, 0.156108, -0.329064, 0.058423, 0.097269, 0.328868, -0.121179, -0.118079], [0.100926, 0.095479, 0.11962, 0.141183, 0.131051, 0.094107, -0.161797, 0.106625, -0.167215, 0.20838, 0.089316, 0.054882, -0.000402, 0.117239, -0.000524, -0.035103, 0.118422, 0.006512, -0.131751, -0.045297, 0.152949, -0.204165, -0.094049, -0.241135, 0.025817, -0.160779, 0.18524, -0.006732, 0.01951, 0.060104, -0.002967, -0.236008, 0.145206, 0.095128, 0.026429, 0.023148, -0.127355, 0.13418, 0.043523, -0.174876, -0.024427, -0.100122, 0.010987, 0.211504, 0.139025, -0.196111, -0.099939, -0.018079, 0.093905, 0.033614, -0.079853, 0.16822, 0.00128, 0.025673, -0.187496, 0.095752, 0.130516, 0.183156, 0.120553, 0.034806, 0.037359, 0.056113, -0.019786, -0.146961], [-0.260487, 0.082982, -0.029831, 0.035622, 0.0316, 0.110703, -0.08311, -0.112446, -0.058323, 0.251938, -0.08314, -0.273045, -0.123484, 0.158096, 0.236389, 0.083484, 0.016973, -0.033979, 0.123906, -0.039172, -0.372116, -0.068068, 0.178428, 0.190625, -0.282965, -0.18772, 0.28569, -0.096615, -0.048825, 0.189626, -0.016156, 0.171517, 0.041877, -0.417885, 0.025145, 0.161254, 0.197754, -0.140086, -0.029375, -0.167148, 0.080968, 0.09033, 0.33559, -0.09555, 0.077135, 0.333846, 0.061898, -0.011642, -0.116009, 0.103826, -0.042379, -0.051416, 0.297579, -0.115874, 0.091597, 0.143557, -0.232423, 0.236566, -0.021583, -0.058446, -0.120525, -0.03067, -0.090163, 0.036438], [-0.25325, -0.176483, 0.148871, 0.152134, 0.181795, -0.010404, -0.329087, -0.312054, -0.117233, -0.046264, 0.126543, -0.316304, -0.491691, 0.141441, -0.23218, 0.019394, -0.47408, -0.027349, -0.315363, -0.106377, 0.220333, -0.051994, 0.298172, -0.26594, 0.022929, 0.166144, -0.191933, 0.089885, -0.098387, 0.302371, -0.016112, -0.366187, -0.054903, -0.112059, -0.209606, -0.067806, -0.100972, -0.108132, -0.298897, -0.001216, 0.031284, 0.156874, -0.098942, 0.196964, 0.018209, 0.124765, -0.031662, 0.164346, -0.096583, -0.338538, 0.127867, 0.015312, -0.127166, 0.011041, -0.141778, 0.043735, -0.11807, 0.187221, -0.091853, -0.162882, -0.189515, -0.032324, -0.003604, 0.026709], [-0.122032, 0.31888, 0.300887, 0.244479, -0.216237, 0.021292, 0.041091, 0.139852, 0.175237, 0.168557, -0.05097, 0.185797, 0.231878, 0.172227, 0.203411, 0.163555, 0.116542, 0.104471, 0.271037, 0.144846, 0.088349, 0.123337, -0.182113, -0.042583, 0.100184, 0.185114, -0.014885, 0.024777, 0.12428, -0.063432, 0.151464, -0.006404, -0.010388, 0.177308, 0.206415, 0.133319, -0.133275, -0.017378, 0.253845, -0.003953, 0.047826, 0.245397, 0.009125, 0.118213, 0.065334, -0.115773, -0.091792, -0.002657, 0.192883, 0.096828, 0.13791, -0.036913, 0.228805, 0.021528, 0.174459, 0.017899, 0.153796, -0.142215, -0.053498, 0.037926, 0.008005, 0.090506, 0.142529, -0.05695], [-0.050197, -0.139194, -0.362281, 0.174669, 0.376001, 0.03418, -0.118383, 0.008172, 0.08849, -0.080867, 0.115021, 0.044057, 0.114466, 0.175526, -0.140262, 0.012488, 0.121162, -0.073192, -0.14594, -0.021294, 0.182494, -0.07437, -0.288407, -0.181055, -0.340711, -0.036321, 0.215319, 0.011788, 0.244303, -0.033746, -0.07509, 0.127271, -0.257197, -0.07764, 0.05401, 0.132095, 0.037706, -0.192431, -0.073117, 0.062283, 0.103896, 0.150061, 0.180851, 0.161295, -0.027363, 0.214744, -0.366182, 0.107455, 0.075891, -0.243454, 0.064909, 0.013475, -0.02381, 0.061202, 0.194917, 0.013908, 0.227035, 0.32264, -0.095258, 0.021332, -0.097613, 0.029739, 0.069942, -0.066649], [-0.110862, 0.00443, -0.124405, 0.257368, 0.118257, 0.058739, -0.083529, 0.26889, -0.04591, -0.157156, 0.167711, -0.095524, 0.13877, 0.305668, 0.309792, 0.306538, -0.218786, 0.088184, -0.149117, 0.166458, 0.123568, -0.359476, 0.027904, -0.366275, -0.330224, 0.287781, 0.059173, 0.000396, 0.395855, 0.148018, 0.081396, -0.090006, -0.088137, 0.079183, 0.301782, 0.340798, 0.183291, -0.08254, 0.02403, 0.196883, 0.081442, 0.296036, 0.223844, 0.113726, 0.076398, -0.267411, 0.037868, 0.293968, 0.013036, 0.261027, 0.154156, 0.146427, -0.411669, 0.087963, 0.433053, 0.177399, 0.374253, -0.042661, 0.022574, -0.02207, 0.030382, 0.006363, 0.317676, 0.142376], [0.023434, -0.093568, -0.209389, -0.086986, -0.233979, 0.272397, 0.014719, -0.240499, -0.203624, 0.113786, -0.440618, -0.078364, 0.000588, -0.02347, -0.243377, -0.449381, -0.24578, -0.209958, 0.035406, -0.091296, 0.116457, 0.157063, 0.105225, 0.216258, -0.012837, -0.139549, 0.183597, -0.019581, -0.234394, 0.18052, -0.10716, -0.179258, 0.072153, -0.296892, -0.004646, -0.114937, -0.238938, -0.012755, -0.225595, -0.291478, -0.20664, -0.182966, -0.088541, 0.098071, -0.353086, -0.006102, -0.129126, -0.457926, -0.021251, -0.090019, -0.139392, -0.313969, 0.110749, -0.338168, -0.390254, -0.265251, -0.378502, -0.057358, 0.211937, 0.045348, -0.148843, -0.145737, -0.451688, -0.149381], [0.065804, -0.150492, 0.065107, -0.050932, -0.247476, 0.138531, -0.133255, -0.412016, 0.010802, 0.00089, 0.001247, -0.05366, -0.588329, -0.007114, -0.131813, 0.121692, 0.016381, 0.131737, -0.196544, -0.167986, -0.005491, -0.067837, 0.207779, -0.242416, -0.210956, -0.01712, -0.309638, -0.034299, -0.443946, 0.223501, 0.068076, -0.022059, 0.189871, -0.230674, -0.17739, 0.088361, -0.19105, 0.039069, -0.105299, -0.061688, -0.302558, 0.159967, -0.044153, 0.037009, -0.153996, 0.025947, 0.339653, -0.095339, 0.053496, -0.081831, -0.036522, -0.242368, -0.127195, -0.10354, 0.02391, -0.059866, 0.019984, 0.160316, -0.165104, -0.302438, 0.233127, -0.089658, 0.039327, -0.069207], [-0.062433, -0.044458, 0.15023, 0.186131, 0.357954, 0.042666, 0.079005, 0.036595, -0.144494, -0.08127, -0.186071, -0.031285, 0.052672, 0.154362, -0.002745, 0.123277, 0.172189, 0.102401, -0.193659, 0.178926, 0.095167, 0.041277, 0.141943, -0.089404, -0.103902, 0.053028, -0.118864, 0.041062, 0.03588, 0.240037, 0.187282, -0.12647, 0.216442, -0.095209, 0.425072, 0.032576, -0.014544, 0.01968, -0.133871, -0.151631, -0.193935, 0.123678, 0.13446, -0.018142, 0.143239, -0.082011, 0.067727, 0.206167, 0.033851, 0.192017, -0.044978, 0.075107, 0.237055, -0.098887, 0.027762, 0.09772, 0.175759, -0.087148, -0.159624, 0.06198, 0.031221, 0.235721, -0.085836, -0.046278], [-0.023876, 0.082247, 0.182781, -0.106305, -0.158651, -0.129908, -0.376079, -0.136745, 0.078413, 0.102283, 0.124817, -0.262823, 0.189995, -0.196358, 0.006772, 0.015243, -0.225775, -0.084228, -0.215455, -0.242914, -0.004142, -0.315473, -0.201819, -0.127655, -0.095681, 0.247624, 0.226149, 0.193912, -0.125671, -0.246625, -0.187817, -0.121673, -0.288569, 0.246549, -0.149904, 0.054168, -0.008371, -0.082425, -0.061922, -0.03845, -0.270942, -0.092553, 0.25987, 0.089544, 0.154476, -0.18629, -0.133527, -0.105995, 0.120182, -0.356976, 0.383722, -0.08084, -0.274913, 0.14093, 0.025409, -0.144907, 0.109856, 0.224888, 0.4048, 0.108699, -0.283021, -0.093886, -0.123168, 0.121999], [0.118515, -0.012008, 0.009298, -0.018175, 0.039436, 0.098298, 0.027877, -0.135471, -0.10274, -0.003534, -0.041304, -0.032929, 0.035902, 0.073624, -0.035507, 0.103183, -0.292452, 0.115392, -0.011511, 0.153047, 0.120832, -0.171607, 0.137662, -0.002135, 0.043898, 0.07249, 0.051696, -0.032442, -0.055443, 0.225687, -0.069531, -0.080717, 0.078248, -0.177806, -0.137203, -0.159063, -0.040321, 0.113834, 0.060032, -0.028345, -0.309916, -0.120154, 0.10602, 0.137536, 0.044773, -0.061163, 0.156153, -0.169283, -0.032027, 0.226703, -0.032714, -0.08533, 0.133125, 0.067477, 0.16077, -0.212847, 0.154201, 0.006769, 0.149185, -0.256849, -0.039935, -0.027102, 0.136421, -0.086653], [-0.226398, -0.10778, -0.128212, 0.159755, -0.315189, 0.202695, 0.005825, -0.061191, 0.115103, 0.269476, -0.249998, -0.111792, 0.049749, 0.01184, -0.148707, 0.115642, -0.55094, 0.009669, 0.027209, 0.108632, -0.079866, 0.152653, -0.040441, 0.014723, 0.159602, -0.174328, -0.237582, -0.080038, -0.054439, 0.076111, 0.005573, 0.076599, -0.071269, -0.266137, 0.154667, -0.765287, -0.139072, 0.028627, -0.181755, -0.044057, -0.091036, -0.351132, -0.408492, 0.011187, -0.090954, 0.236748, 0.151999, -0.056695, -0.233472, 0.067373, -0.121677, 0.01046, 0.116682, -0.000308, -0.275151, -0.184355, -0.2251, -0.048817, 0.105139, -0.18862, 0.0519, 0.019336, -0.166469, -0.218087], [0.116534, 0.181747, -0.174066, 0.060833, -0.11545, 0.06512, 0.000808, 0.02103, 0.152012, -0.045183, 0.069334, -0.056746, 0.111042, -0.230689, -0.077941, -0.020315, 0.066114, -0.052981, -0.125721, 0.176009, -0.092121, 0.022745, -0.308064, 0.00206, -0.108626, 0.027223, -0.04971, -0.004313, 0.136526, -0.244204, -0.186971, -0.14918, 0.142052, 0.001269, 0.206486, 0.113528, -0.007742, -0.03704, -0.078676, 0.018474, 0.186797, 0.028919, 0.166367, 0.036489, 0.118549, -0.195239, -0.06567, 0.170481, -0.003644, 0.123425, -0.107209, 0.192099, -0.158102, -0.02386, 0.002788, -0.227844, 0.041124, 0.059476, -0.208591, 0.000698, -0.020769, -0.139125, -0.085752, -0.123161], [0.030934, 0.366689, -0.011467, -0.045171, -0.152949, 0.15142, 0.170797, 0.110286, 0.022657, 0.196771, -0.046016, 0.170438, 0.127482, -0.011657, 0.247959, -0.064625, 0.313809, 0.212979, 0.183932, 0.210979, -0.185372, -0.082236, 0.070404, 0.018974, -0.197812, 0.230062, -0.184639, 0.04991, 0.26697, 0.046493, -0.166569, 0.151044, 0.061079, 0.146054, 0.076994, 0.197574, 0.02444, 0.197441, 0.196257, 0.110803, -0.039362, -0.330638, 0.102364, 0.0326, 0.035743, -0.281111, 0.100965, 0.164603, 0.196917, 0.162168, 0.178464, 0.062283, 0.1622, -7.1e-05, 0.097265, 0.034741, 0.05112, -0.443049, 0.081652, -0.057553, 0.205837, 0.113677, -0.029488, -0.018501], [0.000467, -0.160262, 0.104514, 0.345241, -0.303577, 0.152697, 0.042535, -0.064787, 0.060886, -0.025427, -0.241499, 0.095504, -0.094987, 0.054553, -0.168267, -0.293225, 0.00672, -0.131783, 0.036732, 0.171071, -0.077712, 0.127048, -0.026422, 0.375579, 0.096129, 0.056277, 0.354604, -0.008256, -0.134849, -0.188862, 0.03494, 0.156865, -0.128997, 0.134954, 0.019067, -0.124491, 0.05953, 0.011127, -0.133199, -0.01252, -0.269891, 0.110436, -0.175189, -0.124617, -0.082454, 0.172599, 0.246671, -0.215861, 0.275778, -0.030565, 0.089932, -0.035516, 0.238752, -0.104081, 0.101589, -0.11364, -0.082131, 0.144927, -0.00617, -0.063366, -0.04894, 0.060106, -0.034653, 0.116837], [0.056263, -0.009184, -0.123925, -0.150225, -0.266009, -0.095867, 0.096588, -0.035965, 0.101451, 0.272203, -0.419768, 0.091994, -0.208863, 0.103452, -0.122698, -0.567856, -0.237663, -0.239936, 0.138302, 0.077903, -0.080714, 0.056799, 0.261634, 0.141114, 0.09039, -0.259449, -0.016815, -0.180453, -0.046123, -0.00052, 0.098683, 0.154434, 0.061458, -0.535652, 0.072573, -0.234747, -0.133013, -0.078681, -0.111999, -0.068355, -0.317382, 0.004648, -0.282498, -0.196318, -0.001061, 0.120791, -0.114844, -0.459231, -0.033969, -0.05107, -0.28028, -0.072121, 0.202423, -0.114714, -0.102209, 0.013199, -0.168645, 0.058131, 0.13269, -0.21358, -0.066046, -0.206728, -0.214551, 0.046824], [-0.022032, -0.047547, -0.051742, -0.053404, 0.050779, -0.02844, -0.039101, -0.253169, 0.060931, 0.13733, -0.003146, -0.058543, -0.021774, -0.126939, -0.037878, 0.080417, 0.117211, -0.125971, 0.060852, -0.109545, -0.015128, 0.042166, -0.057171, -0.279649, -0.227676, -0.182761, -0.146997, 0.062242, 0.001114, -0.061908, -0.063142, -0.073634, 0.154579, 0.061077, -0.058701, -0.152366, -0.076152, 0.087479, 0.084257, -0.188598, 0.205777, -0.046278, -0.083226, -0.033063, 0.102173, -0.105245, -0.032214, -0.123337, -0.131794, 0.025725, 0.121929, 0.009804, -0.094026, -0.214448, -0.125509, -0.307783, -0.20964, -0.138854, -0.033857, -0.238015, 0.040203, 0.008196, -0.21235, 0.123421], [0.089207, 0.108803, 0.154404, 0.103405, -0.112981, 0.205997, 0.014241, 0.125654, 0.059792, 0.05677, -0.024457, 0.122108, -0.07307, -0.055079, 0.322941, -0.09425, 0.062312, 0.01772, 0.421879, 0.391841, 0.121618, 0.04789, -0.002313, -0.039894, 0.107795, 0.053283, -0.024496, -0.026398, 0.022388, -0.307403, 0.284344, 0.354134, 0.013692, -0.097914, -0.045061, 0.094336, 0.162701, 0.364651, 0.338418, -0.044191, -0.15595, -0.236274, 0.175111, 0.05879, 0.029368, -0.279257, 0.194305, -0.158773, 0.072977, 0.133755, 0.143249, -0.207519, -0.109686, -0.037251, 0.087247, -0.078004, 0.010415, -0.028068, -0.451396, 0.009989, 0.17932, -0.032434, -0.058833, 0.135474]], [0.127802, 0.076609, -0.163346, -0.066038, -0.089732, 0.116362, -0.154054, -0.061043, 0.047012, 0.048887, -0.148883, 0.001217, 0.013558, -0.129522, 0.051717, -0.071117, -0.035461, -0.116619, 0.024232, 0.139155, -0.130994, -0.250642, -0.191007, -0.212651, -0.130284, -0.053585, -0.075497, 0.075259, 0.002149, 0.007782, -0.12461, 0.066581, -0.001597, 0.070921, -0.112296, -0.176602, 0.013036, 0.086124, -0.121068, 0.06093, 0.096489, 0.057932, 0.115853, -0.02212, -0.138951, -0.040447, -0.21993, -0.103026, -0.125898, -0.107655, 0.127057, 0.129502, -0.164625, -0.178085, -0.025116, -0.034739, -0.021362, -0.142165, 0.151727, 0.067333, -0.070095, 0.135302, -0.167654, 0.020649]),
    ([[0.031616, -0.200301, -0.06421, 0.082338, -0.029599, 0.03815, -0.198662, -0.013296, -0.143184, 0.105183, -0.059107, -0.103988, -0.02899, -0.04288, -0.141235, 0.084534, 0.083434, -0.321003, -0.100711, -0.353724, -0.265778, -0.085565, 0.104699, 0.039498, 0.014785, -0.034197, 0.018796, 0.144878, 0.213012, -0.042673, 0.06175, -0.22967], [0.035029, -0.023937, -0.02464, 0.072747, 0.029674, 0.08054, -0.135976, -0.042104, -0.052788, -0.053829, 0.129592, 0.043595, 0.102217, -0.154406, -0.029567, -0.084918, 0.090656, -0.141085, -0.002004, -0.058205, 0.028055, 0.015286, -0.008102, 0.121751, 0.066739, -0.038064, 0.084052, 0.130524, -0.019107, 0.068793, 0.170369, -0.435965], [0.167273, 0.02798, -0.107326, 0.144739, 0.077974, -0.04855, 0.310821, -0.070773, 0.02345, 0.053914, -0.078952, 0.075316, 0.040333, 0.277615, 0.039897, -0.086994, 0.053619, 0.034129, 0.126773, 0.098591, 0.282733, 0.05336, 0.041759, 0.057307, -0.176028, 0.053643, 0.041822, 0.059607, -0.014862, -0.10406, 0.078291, 0.344125], [0.0167, -0.125008, 0.126843, 0.006721, -0.084841, 0.059035, 0.074983, -0.156087, -0.413036, 0.041727, -0.049279, 0.084631, 0.085833, 0.123491, -0.050443, 0.018041, 0.053901, -0.104013, 0.09036, -0.273394, -0.211284, -0.085953, 0.061999, 0.0541, 0.041658, 0.028395, -0.027646, -0.175089, 0.212888, -0.155587, -0.010629, 0.105583], [0.25562, 0.006594, 0.078605, 0.493364, -0.151494, 0.339442, 0.089504, 0.176943, 0.063505, 0.468492, 0.254453, 0.14726, 0.157107, -0.04413, 0.231115, 0.171115, 0.062873, 0.19504, -0.018588, 0.170841, 0.092571, 0.159016, 0.069427, 0.195094, -0.048482, 0.295546, 0.214009, -0.051085, -0.036307, 0.096714, 0.229555, -0.000845], [-0.063075, -0.074638, 0.064621, -0.33244, -0.156415, 0.025725, -0.096091, 0.039569, 0.049365, -0.155139, -0.041119, -0.03696, -0.159611, 0.114865, 0.094378, -0.069444, -0.076895, -0.11519, 0.054483, 0.015162, 0.08199, -0.134603, -0.084172, -0.265788, -0.097882, -0.152349, 0.0955, 0.09446, -0.021767, 0.064288, 0.00741, 0.019665], [-0.08039, 0.02636, -0.017004, -0.030615, 0.084058, 0.032513, -0.104578, 0.06876, -0.021825, 0.084748, 0.166458, 0.030586, -0.103204, -0.16888, -0.163899, 0.060502, -0.039001, -0.038875, -0.119093, -0.244955, -0.18981, 0.008822, 0.034932, 0.095243, -0.051678, -0.060827, 0.010896, 0.157646, -0.015523, 0.068753, 0.097988, 0.190174], [-0.064753, 0.059734, -0.04565, -0.008741, 0.029726, 0.025918, 0.003326, -0.098561, 0.077091, 0.201946, -0.063871, 0.104196, -0.199857, 0.184287, 0.072534, 0.133721, 0.013432, 0.111833, -0.016263, 0.047204, 0.019902, 0.065407, 0.107426, 0.107596, 0.013876, 0.017125, 0.021597, 0.053399, 0.038669, 0.030545, 0.125587, 0.151822], [-0.198215, 0.133507, -0.041831, -0.335144, 0.02312, -0.202714, 0.099801, 0.122727, 0.02364, -0.230059, 0.031487, 0.076467, -0.081256, 0.157704, 0.026623, -0.146851, -0.014919, 0.039605, -0.08647, 0.11184, -0.075676, 0.193714, 0.058692, 0.112143, -0.057923, 0.134835, 0.041905, -0.00741, -0.107939, 0.008581, -0.127463, 0.02087], [-0.079412, -0.126275, -0.101816, -0.104896, -0.098644, -0.111822, -0.008943, 0.188478, -0.184778, -0.156187, 0.094316, -0.030029, 0.024652, -0.130494, -0.269726, 0.061033, 0.142173, 0.073125, 0.071148, -0.092596, -0.156563, 0.094013, 0.097933, -0.021068, 0.028801, 0.062886, -0.052166, -0.010499, 0.019942, 0.103588, 0.168275, -0.096603], [-0.000525, -0.040229, -0.16953, -0.080743, -0.005265, 0.141329, 0.043464, -0.165746, 0.029176, 0.044434, 0.047804, -0.026486, 0.033628, -0.076153, -0.027099, 0.0539, -0.073863, 0.085129, -0.043588, 0.104474, 0.122654, 0.013904, 0.080733, 0.201743, 0.172379, 0.202014, 0.119202, 0.004522, 0.005048, 0.114351, 0.067782, 0.105499], [-0.029642, 0.047791, -0.134023, 0.152677, -0.090097, 0.144437, 0.021578, 0.116819, -0.142388, 0.133992, 0.010281, 0.084622, 0.164556, -0.015677, -0.16565, 0.028093, -0.01493, -0.175552, 0.109225, -0.168999, -0.133486, -0.058251, -0.033465, 0.055251, 0.093987, 0.068108, -0.052364, 0.119247, 0.212845, -0.004358, 0.171545, -0.028265], [-0.274569, -0.027836, -0.267476, -0.066914, 0.07702, 0.033611, 0.01695, -0.12904, 0.175531, 0.034585, 0.274235, 0.003603, -0.119415, 0.020495, 0.1224, 0.043176, 0.188926, -0.154131, 0.008583, 0.117045, 0.114143, -0.041748, 0.018273, 0.199945, 0.012508, -0.043552, 0.066504, 0.174688, -0.171915, -0.133205, -0.189417, 0.181441], [0.10355, 0.072108, -0.060564, 0.15113, -0.056485, 0.104344, 0.124521, 0.140578, -0.09661, 0.151893, -0.02155, 0.005144, 0.067975, -0.071382, -0.061618, 0.105428, 0.070568, 0.078821, 0.024275, -0.031972, -0.027795, 0.030637, -0.011139, -0.048036, 0.013726, 0.117524, 0.012409, 0.062074, 0.033299, 0.057816, 0.091263, -0.223207], [0.11807, 0.084988, -0.090244, 0.052897, -0.135923, -0.080091, 0.038377, -0.009899, 0.037853, 0.028207, -0.036713, -0.030122, -0.043905, 0.036424, 0.136006, -0.196839, -0.117241, 0.117395, 0.120366, 0.16617, 0.168699, -0.07178, 0.070452, -0.131659, 0.052558, -0.195257, -0.246734, -0.065162, -0.129871, 0.018446, -0.141508, 0.184317], [-0.155943, -0.109419, -0.059788, -0.153742, -0.089178, -0.134011, 0.149376, -0.157295, 0.073821, -0.129275, -0.129464, -0.004389, -0.015912, 0.102133, 0.195888, -0.128157, -0.082676, -0.026862, 0.073738, 0.024772, -0.033533, 0.025192, 0.026105, -0.112826, 0.174241, 0.023044, -0.012685, -0.213614, -0.233539, 0.027562, -0.244149, -0.034109], [0.128345, 0.171219, -0.176772, 0.059875, -0.06832, 0.116475, 0.205514, -0.021591, 0.05607, -0.01294, 0.057236, -0.039192, 0.028442, 0.041572, 0.31455, 0.128374, -0.03578, 0.398941, -0.053284, 0.222584, 0.19216, 0.134816, -0.123981, 0.117203, -0.058755, 0.083043, 0.010188, 0.098759, -0.37296, 0.03301, -0.060992, 0.119478], [0.107606, 0.056152, -0.04189, 0.110133, 0.154221, -0.079476, 0.104939, 0.098165, 0.035052, 0.015941, 0.158384, -0.060983, -0.127171, 0.16545, 0.033165, 0.08601, 0.006838, 0.17391, 0.001507, 0.114635, 0.091556, -0.064924, 0.018149, 0.113736, -0.089731, 0.037421, 0.049827, 0.037229, -0.18262, 0.051771, 0.099904, -0.046649], [-0.012136, 0.068109, 0.108186, 0.244677, -0.088789, 0.060928, -0.072581, 0.126214, 0.065883, 0.023607, 0.034841, 0.094162, -0.098383, 0.116956, 0.229115, 0.226722, 0.157284, -0.094139, 0.125055, 0.19071, -0.016405, 0.09944, -0.009541, 0.056511, -0.097395, -0.007238, -0.094642, 0.082002, -0.178223, -0.172949, 0.032518, -0.107176], [0.174718, -0.10668, 0.164266, 0.108722, -0.026571, 0.038351, -0.129263, 0.032663, 0.056937, -0.022736, 0.140499, 0.112326, -0.010931, 0.01521, -0.03396, -0.050479, 0.138296, -0.153503, 0.051835, 0.076125, -0.109551, 0.146432, -0.130476, 0.027233, 0.024048, 0.064065, 0.041934, -0.032103, -0.251675, -0.056482, 0.080207, 0.024332], [-0.20177, -0.218175, -0.180576, -0.111363, -0.07931, -0.205515, -0.159784, 0.077455, -0.278706, -0.126632, -0.04676, -0.075271, -0.134168, -0.01897, -0.026387, -0.018173, -0.060528, -0.003761, -0.248106, -0.102824, -0.023873, -0.188076, 0.129879, -0.189099, 0.08182, -0.221694, -0.133978, 0.078444, 0.175545, -0.03057, -0.087065, -0.319656], [0.062499, 0.007025, 0.139263, -0.044621, -0.089845, -0.007323, 0.035212, -0.022595, 0.046739, -0.230967, -0.12056, -0.005474, 0.043601, -0.093528, 0.005453, 0.073777, -0.050552, -0.36194, -0.070504, -0.177141, -0.073006, -0.072736, 0.066661, 0.092561, -0.132324, -0.010529, 0.021255, -0.022832, 0.139173, -0.163418, 0.017849, -0.169337], [0.132342, 0.157345, 0.055129, 0.15836, -0.102519, 0.153088, 0.031749, 0.08366, -0.381878, 0.042709, 0.016886, 0.04336, -0.040004, -0.142221, 0.023361, -0.044302, 0.032244, -0.01713, -0.120396, -0.278388, -0.130643, -0.197416, 0.0813, 0.13561, -0.024066, 0.023699, 0.0488, -0.139212, 0.122374, 0.047478, 0.067504, -0.109619], [0.068165, -0.087557, 0.164935, 0.20136, -0.092252, -0.097392, -0.297704, 0.029294, 0.053051, 0.227504, 0.148545, 0.13576, -0.088372, -0.002139, -0.102833, -0.032748, 0.131873, -0.14403, -0.038216, 0.041293, -0.056041, 0.086189, -0.053043, 0.102984, 0.026177, 0.275541, 0.23065, -0.13447, -0.000627, 0.062328, -0.085308, 0.004171], [-0.087094, -0.185003, 0.277914, 0.024666, -0.116504, 0.063686, -0.168882, 0.095893, -0.010015, 0.068778, -0.103433, 0.042361, -0.130607, 0.12906, -0.111315, 0.153363, -0.015636, -0.192159, -0.20454, -0.087101, -0.05265, -0.041539, -0.203077, -0.142281, -0.178133, -0.032535, -0.095878, 0.062368, -0.134305, -0.11327, 0.098149, -0.076392], [0.209342, -0.054452, -0.014056, 0.041291, -0.140063, 0.065775, 0.089266, -0.04878, 0.126093, -0.200242, 0.086217, -0.043152, 0.126439, 0.038396, 0.096997, 0.116354, -0.06867, -0.041011, 0.087841, 0.138181, 0.113472, -0.17429, -0.111031, -0.069517, 0.026903, -0.046943, 0.00114, -0.016686, -0.030158, 0.162128, 0.13361, 0.080404], [-0.050501, 0.124474, -0.254899, -0.029128, 0.020751, -0.00098, 0.041028, 0.038868, -0.079163, -0.040919, 0.0589, -0.008262, 0.170277, 0.020991, -0.136763, -0.082121, -0.058948, 0.106805, 0.072525, 0.165235, 0.135465, 0.201925, 0.22745, -0.115722, 0.09717, 0.030749, -0.158391, -0.217377, 0.304327, -0.006376, -0.093619, 0.172903], [-0.101211, 0.057704, 0.050628, -0.250272, -0.100339, -0.086244, -0.075297, 0.111275, 0.108171, -0.386805, -0.244145, 0.168718, 0.071864, -0.099139, 0.007268, 0.083719, -0.038438, -0.146521, 0.107916, 0.112348, 0.044718, 0.038307, 0.052308, -0.063841, 0.083562, -0.100658, -0.071947, -0.102848, -0.104287, -0.002749, 2.2e-05, 0.020118], [0.110106, -0.284794, -0.061822, 0.025323, 0.083641, -0.088459, -0.258162, 0.025907, 0.027979, -0.084042, 0.075021, -0.052332, 0.034292, -0.09287, -0.0555, 0.060306, 0.084761, 0.090263, -0.045492, -0.205292, -0.217229, 0.107828, -0.000107, 0.013159, -0.050587, 0.00307, -0.107758, -0.037049, -0.029624, -0.175354, -0.094293, -0.327263], [-0.155704, 0.026502, 0.160547, -0.27768, -0.075569, -0.214392, -0.069461, -0.080139, 0.119576, -0.330377, -0.028764, -0.145849, 0.054277, -0.09864, -0.128949, -0.03828, 0.149914, 0.166062, 0.085242, -0.001993, -0.077215, -0.096548, 0.083057, -0.238769, 0.0743, -0.315496, -0.123736, 0.078867, -0.030106, 0.108871, -0.076892, -0.031632], [0.009907, 0.033225, -0.088478, 0.024173, -0.047585, 0.208794, 0.183957, 0.164279, -0.036982, -0.036439, -0.03915, 0.080192, -0.125123, 0.123599, -0.137564, 0.082438, 0.148472, 0.335082, 0.043774, 0.025931, 0.12292, -0.011296, -0.19027, 0.13985, -0.050328, 0.136253, 0.13526, 0.146423, -0.24586, -0.237402, 0.113345, 0.167337], [-0.107564, -0.094807, -0.075768, -0.066981, -0.066447, 0.014264, -0.04791, 0.144133, -0.005551, 0.098885, 0.107546, 0.123501, -0.266942, -0.063566, -0.094059, -0.104479, -0.085072, -0.00045, 0.051132, 0.076414, 0.015922, 0.103951, -0.191351, -0.029227, 0.064237, 0.072686, -0.012806, 0.038186, -0.210089, -0.103051, 0.006937, -0.267054], [0.106981, -0.143058, -0.003586, 0.035444, -0.150336, 0.058556, -0.204417, 0.160298, 0.154895, 0.175366, 0.091547, -0.042138, 0.049893, -0.238188, 0.023729, -0.049065, 0.177942, -0.292089, 0.044788, -0.161385, -0.267268, -0.069119, -0.030077, -0.033137, 0.010664, -0.036999, 0.123635, 0.132058, 0.060126, 0.13991, 0.100563, -0.100252], [0.07976, 0.117444, -0.061019, -0.044614, -0.025725, -0.014551, 0.176713, 0.015919, 0.062006, -0.070239, 0.013724, -0.185019, -0.162635, 0.107977, 0.148501, -0.004737, -0.303472, 0.214316, 0.134678, 0.019169, 0.1813, -0.21173, -0.029027, -0.089239, -0.026728, -0.299591, -0.074931, -0.100659, 0.144159, -0.104793, 0.060897, 0.117222], [-0.190146, -0.024704, 0.137479, -0.239162, -0.157695, -0.257924, -0.144954, -0.025029, -0.12056, -0.294363, -0.024598, -0.05484, -0.195247, -0.066255, 0.113326, -0.049665, 0.041628, -0.068195, -0.127864, -0.15677, 0.060478, -0.005535, 0.029116, -0.218706, 0.058437, -0.126224, -0.062568, -0.100839, -0.144725, -0.099027, -0.081718, 0.107911], [-0.00871, 0.109686, -0.025273, -0.312436, 0.044542, -0.086898, 0.061056, -0.226025, -0.056465, -0.355435, 0.09007, -0.064238, 0.038665, 0.134404, 0.122015, 0.096862, 0.083592, 0.245287, 0.116035, 0.023711, -0.008277, -0.341054, -0.030998, -0.267512, 0.06093, -0.158536, 0.088409, -0.107453, -0.336796, 0.044151, -0.129072, 0.274756], [-0.186531, 0.095756, -0.034386, -0.297518, -0.035218, 0.058461, 0.053955, -0.03511, 0.041246, -0.400953, -0.27989, -0.109569, 0.114596, -0.074998, -0.07203, 0.029673, 0.007139, 0.146369, -0.018734, -0.023095, 0.027707, 0.127916, -0.013395, 0.049521, 0.077005, 0.056965, 0.137569, -0.103622, 0.10525, -0.056415, -0.03443, 0.084224], [-0.063526, 0.014781, 0.092687, 0.158382, -0.121194, 0.055384, 0.069813, 0.065403, 0.051288, -0.01087, 0.037991, 0.133833, -0.064364, -0.01732, -0.025294, 0.031964, -0.071585, -0.064365, -0.009882, -0.111578, -0.051158, 0.065127, 0.057745, -0.05916, -0.107544, 0.0436, 0.084713, -0.007356, -0.028487, 0.021196, 0.156683, -0.012311], [0.131743, -0.031446, -0.051964, 0.029961, 0.018998, 0.167563, -0.170945, 0.124947, 0.063441, 0.158436, -0.030616, 0.063677, -0.004782, -0.059978, 0.060357, 0.074971, 0.130013, -0.083891, -0.072041, 0.151885, 0.149477, 0.080823, 0.050357, 0.043895, -0.065496, -0.038566, 0.158144, 0.143957, -0.154026, -0.091274, -0.051376, -0.11697], [-0.075441, 0.075974, 0.004089, 0.076763, -0.137519, 0.049555, 0.068716, 0.052564, 0.033532, 0.008909, 0.16432, 0.044409, 0.079156, 0.069948, 0.013706, 0.188486, 0.001791, 0.077004, 0.01894, 0.037774, 0.041469, -0.00828, -0.102934, 0.148399, 0.092334, 0.13692, 0.008803, 0.089527, 0.066818, 0.161568, -0.101806, -0.053517], [0.006008, 0.147731, -0.087351, 0.00561, 0.097501, 0.142007, -0.099419, -0.161403, 0.132516, 0.096724, -0.119242, -0.092364, -0.154059, -0.066474, 0.195568, 0.034814, -0.076317, -0.205523, 0.161374, 0.074305, 0.184405, -0.017163, -0.005044, 0.018538, 0.021564, -0.044899, 0.130712, -0.135711, -0.279229, -0.134267, -0.049828, 0.244782], [-0.189735, -0.037063, 0.077036, -0.153504, 0.060678, -0.127422, 0.136165, 0.109747, -0.094108, 0.037831, 0.038057, 0.048283, 0.055721, -0.036339, -0.100249, -0.183576, -0.113214, 0.153334, -0.109204, -0.128071, -0.115392, -0.073401, -0.081563, -0.049937, -0.089515, 0.032645, -0.189578, -0.030104, 0.135729, -0.088451, -0.120131, 0.193662], [-0.0098, 0.145723, -0.067756, -0.027017, -0.074855, 0.007027, -0.058659, -0.066862, 0.064648, -0.110742, -0.146741, 0.0378, -0.042443, -0.130902, 0.003825, 0.202283, -0.077383, -0.011829, 0.096783, 0.170315, 0.155378, 0.183092, -0.039974, 0.157834, -0.055796, 0.189025, 0.038205, -0.14273, -0.397472, 0.14296, 0.128306, -0.02421], [-0.14366, -0.191957, -0.243157, -0.419782, -0.019415, 0.086682, -0.060604, -0.044485, 0.034217, -0.260106, -0.044822, -0.254295, -0.010696, 0.079746, -0.0928, 0.169543, 0.053215, -0.189482, 0.001986, -0.082162, -0.043619, -0.175905, 0.095602, -0.087538, 0.095828, -0.186037, -0.015911, -0.000836, -0.067348, 0.03172, 0.050767, -0.18003], [-0.091024, -0.035356, 0.07095, 0.162136, -0.166008, -0.025804, -0.063218, -0.076812, -0.019449, 0.204668, -0.00759, -0.054602, -0.037814, -0.030783, -0.039947, 0.052396, 0.035787, 0.107031, 0.013937, 0.150504, 0.166625, -0.074461, -0.087346, 0.024989, 0.146297, 0.032935, 0.146239, 0.072622, -0.144137, 0.091592, 0.073744, -0.080374], [-0.057317, 0.161694, -0.071122, -0.004232, 0.042899, -0.02768, -0.131798, 0.156022, -0.227579, -0.043419, -0.061633, 0.046062, -0.04312, -0.032611, -0.054244, -0.133627, 0.055432, -0.2161, -0.158289, -0.176409, 0.051944, 0.014936, 0.038867, 0.228691, 0.035996, 0.130337, -0.006307, -0.034575, 0.035678, -0.162776, -0.162597, -0.196789], [0.317187, 0.027903, 0.258898, 0.406745, 0.053265, -0.076926, 0.108156, 0.144955, -0.067408, 0.479146, 0.180819, 0.075355, 0.190253, 0.1817, -0.057892, -0.05128, -0.112995, 0.14411, -0.003167, -0.011408, 0.106459, 0.087818, 0.027257, 0.054705, 0.114343, -0.180273, -0.10044, -0.068551, 0.199948, 0.009686, 0.08559, -0.136533], [-0.230666, -0.000591, -0.170331, -0.086295, -0.047459, 0.022223, -0.013322, -0.113449, 0.042277, -0.204622, -0.173165, 0.042769, 0.071715, -0.00129, 0.111521, 0.023166, 0.102223, -0.109965, 0.000241, 0.026687, 0.135669, -0.101666, -0.003123, -0.177265, 0.079029, -0.145769, 0.026869, -0.062774, -0.040526, 0.0157, -0.053266, 0.009771], [0.110377, -0.064104, 0.21206, -0.359547, -0.089575, 0.032709, 0.092416, 0.103468, 0.1425, -0.026346, -0.124588, 0.06496, -0.049121, 0.05831, -0.012454, -0.095991, 0.019927, 0.06616, 0.070861, 0.077941, 0.091683, -0.194676, 0.132767, -0.043113, 0.057596, -0.000161, -0.147484, 0.106396, 0.001253, -0.100045, 0.006161, 0.186265], [0.189339, -0.003566, 0.129267, 0.056831, -0.003575, 0.08024, 0.068689, 0.127005, 0.160787, 0.173356, -0.092788, 0.136755, 0.052882, -0.115474, 0.129687, 0.019516, 0.101571, 0.002348, 0.005853, -0.104678, -0.032223, -0.049099, -0.062484, 0.103557, 0.116238, -0.093099, 0.140809, 0.031978, -0.004864, 0.10698, 0.07728, 0.081465], [0.008452, 0.130867, -0.195799, -0.13602, -0.026337, -0.054864, 0.046946, -0.035263, -0.077242, 0.105619, 0.103773, -0.261607, -0.080994, 0.148203, 0.005502, 0.072774, -0.120813, -0.148201, -0.091747, -0.001193, 0.03985, 0.063632, 0.022883, -0.072716, -0.004761, 0.041331, -0.102523, -0.104404, -0.063693, 0.120285, 0.004873, 0.003572], [-0.006852, 0.101647, -0.145865, 0.077055, -0.087116, -0.003387, 0.053929, 0.004455, 0.025031, 0.109479, 0.049807, 0.070267, -0.075797, -0.164617, 0.047738, 0.003736, -0.012373, 0.004683, -0.028636, 0.064787, 0.104883, -0.082062, 0.169435, 0.056688, 0.066861, 0.064301, 0.056789, 0.032134, -0.007866, 0.122889, 0.094029, -0.140482], [-0.025874, -0.04975, 0.217021, 0.120424, -0.163287, -0.135903, -0.164557, 0.081163, -0.123212, -0.047113, -0.110213, -0.014722, -0.104543, -0.114219, -0.112724, -0.035109, 0.072752, -0.001027, -0.045786, -0.086306, -0.116661, 0.022248, 0.027887, 0.045366, -0.032481, 0.012201, 0.041147, 0.108358, -0.016445, -0.149939, -0.144018, 0.052923], [-0.200254, -0.012052, -0.145968, 0.340576, 0.021179, -0.057554, 0.188286, 0.027855, -0.005509, 0.287637, 0.012019, -0.135711, 0.183103, 0.161667, -0.055843, 0.006016, 0.049936, 0.114307, -0.035489, 0.1651, 0.196679, -0.095912, 0.052573, -0.030103, 0.129602, 0.031391, 0.012692, 0.125923, -0.307993, 0.146289, -0.042678, 0.044763], [0.191856, 0.176255, 0.11273, 0.132925, -0.023508, 0.080187, 0.230663, 0.003943, 0.107539, 0.072166, 0.123454, -0.1204, 0.1974, 0.169234, 0.179965, 0.052251, -0.026353, 0.188447, 0.200143, 0.19747, 0.163143, 0.098081, 0.12646, 0.132861, -0.064381, 0.176095, 0.049741, -0.097967, 0.021926, 0.117589, 0.129266, 0.02772], [0.112612, 0.031221, 0.133391, -0.036562, 0.025416, -0.10863, 0.047791, 0.033263, -0.050802, 0.131805, 0.055854, -0.088147, -0.043457, -0.06172, 0.059083, -0.119221, -0.066533, 0.213866, -0.042156, 0.149849, 0.133739, -0.198591, -0.062512, -0.296028, 0.015746, -0.230423, -0.108503, 0.102843, -0.07345, -0.017932, 0.019872, 0.07766], [0.094878, -0.045227, 0.086686, -0.156899, -0.065093, -0.069978, 0.160928, -0.130404, -0.019918, -0.290682, -0.122698, 0.088858, 0.004995, 0.005625, 0.128899, -0.128586, -0.070231, -0.083535, 0.06056, 0.068832, -0.024467, -0.075806, 0.136388, -0.16223, 0.11884, -0.237945, -0.277846, 0.032399, -0.151484, -0.024718, -0.133605, 0.075469], [-0.003492, -0.076821, 0.065973, -0.182342, 0.03798, -0.058814, 0.023242, 0.06309, -0.110796, -0.107982, -0.058094, 0.064294, 0.122602, -0.124729, -0.118542, -0.20853, -0.065547, 0.039954, 0.035069, -0.077682, 0.042622, -0.115309, 0.077992, -0.131674, 0.050808, -0.027421, 0.071786, -0.081937, 0.139776, 0.045955, -0.134356, -0.069324], [-0.02168, 0.116625, 0.019242, -0.353943, -0.046718, -0.035391, -0.061065, 0.05159, -0.11748, -0.170397, -0.454441, 0.071347, -0.088626, 0.117224, 0.034401, -0.164923, 0.068161, -0.041669, -0.014464, -0.08785, 0.08447, 0.087138, -0.028744, -0.432135, 0.041248, 0.005416, -0.33359, -0.129908, -0.15105, 0.113206, 0.024684, -0.155381], [0.059407, 0.202529, -0.286906, -0.087266, -0.132295, -0.052247, 0.133918, -0.062689, 0.085501, 0.232994, 0.078482, -0.061033, 0.074277, 0.257313, 0.080359, 0.105011, -0.008989, 0.145472, -0.083492, -0.032516, 0.065072, 0.018436, 0.168257, 0.12668, 0.02923, -0.092948, -0.006285, 0.04454, 0.015203, -0.153845, -0.108363, -0.100302], [0.018211, -0.01701, -0.102907, -0.045413, -0.024527, 0.059918, -0.187881, -0.0154, -0.233983, -0.082105, 0.047857, 0.097093, 0.083426, 0.16019, 0.036864, 0.045517, 0.131016, -0.07236, 0.057861, -0.032429, -0.172674, -0.007331, -0.074776, -0.032315, -0.079267, 0.057656, 0.118393, -0.068071, 0.111347, 0.047261, 0.046126, -0.136552], [0.151077, -0.098511, 0.023844, 0.088935, 0.002848, -0.128488, -0.095932, -0.025475, -0.027926, 0.075444, -0.003708, -0.074376, -0.174523, -0.010271, -0.04883, -0.003853, 0.097694, -0.163912, -0.021475, 0.019766, -0.229471, -0.07635, 0.177688, -0.101602, -0.082584, 0.063158, 0.02488, -0.038383, 0.195342, -0.145367, -0.106961, 0.086048], [0.24367, 0.064686, 0.141329, -0.128074, -0.122947, 0.020344, 0.007209, -0.025221, -0.064198, -0.229148, 0.057119, -0.118177, 0.172903, -0.052116, 0.140721, -0.200609, -0.01169, 0.078098, 0.084617, 0.11526, 0.090739, 0.025911, 0.00985, -0.190684, 0.005859, -0.226414, -0.209071, -0.081852, -0.124526, -0.028844, -0.05931, -0.13617], [-0.164244, 0.01982, 0.048466, -0.235184, -0.025934, -0.028991, 0.082613, -0.002255, -0.013635, -0.174774, -0.035135, 0.156488, 0.033307, 0.003857, -0.034162, -0.021016, -0.031253, -0.137771, 0.079879, -0.060946, -0.055754, 0.1327, 0.085567, 0.070652, 0.114027, 0.149444, -0.026425, -0.133247, -0.317257, 0.091725, 0.019077, -0.0036]], [-0.170431, 0.137673, -0.158101, -0.117598, -0.16013, 0.052018, -0.124667, 0.025712, 0.183241, -0.109824, -0.022497, -0.148416, -0.035002, -0.075356, 0.121402, 0.068144, 0.043472, -0.120117, 0.049432, 0.123736, 0.053568, 0.096266, 0.082362, -0.125179, 0.186784, 0.051492, 0.093391, -0.013637, 0.028612, 0.079334, 0.138731, -0.113495]),
    ([[0.235847], [-0.09602], [0.226989], [0.327348], [-0.01057], [0.133307], [-0.204125], [0.1387], [-0.135283], [0.220113], [0.153145], [0.081406], [-0.110548], [-0.12353], [-0.158607], [0.150772], [0.161558], [-0.35946], [-0.02096], [-0.154845], [-0.171592], [0.112814], [-0.099449], [0.077265], [-0.108363], [0.109417], [0.140184], [0.108675], [-0.241076], [-0.150013], [0.15159], [-0.088848]], [-0.006993]),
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
        'gate_thr': 11.0,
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

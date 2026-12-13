"""mm_r3_sq2 (home, R3): exp_r3_msqs with the GRU retrained by research/diag/seq2_r3.py (stream TBPTT s2).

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
SEQ_WI = [[-0.523156, -0.102299, -7.6e-05, -0.362528, -0.217287, -0.654776, 0.304245, -0.493226, -0.161219, -0.054666, -0.648431, 0.029901, -0.58205, -0.090405, 0.192705, -0.296671, -0.116334, -0.242917, 0.246504, 0.451066, -0.008718, -0.113825, -0.214475, -0.647946, -0.075291, -0.339806, -0.268579, -0.08908, -0.107167, 0.092569, -7.5e-05, -0.007654, 0.307496, 0.114135, 0.024188, -0.027703, 0.1691, 0.046057, -0.216444, 0.114488, -0.095366, 0.241042, 0.185513, -0.25404, 0.324518, 0.043708, 0.174023, 0.027124], [0.411734, -0.130391, -0.409672, -0.129614, 0.058908, 0.517811, 0.12749, 0.541426, -0.182065, -0.267579, 0.175658, 0.379068, -0.252251, -0.552659, 0.428786, -0.191863, -0.335611, 0.405085, 0.45516, -0.466523, -0.081351, -0.676465, 0.081425, -0.361606, 0.577926, 0.241999, -0.19309, -0.137172, -0.110278, 0.40981, -0.002057, -0.407134, 0.199944, -0.237251, 0.107464, -0.014839, 0.224314, 0.090632, -0.144681, 0.09184, 0.012676, 0.501022, 0.231377, -0.129258, -0.155149, 0.033222, -0.149554, 0.451286], [0.044461, 0.263294, 0.097401, 0.23383, -0.090173, -0.650031, 0.460673, -0.175123, 0.263317, -0.221789, -0.316132, 0.10141, 0.5674, 0.087963, -0.534207, 0.221841, -0.040234, -0.077227, -0.36836, -0.039478, 0.365361, -0.087331, 0.480595, -0.235024, -0.064511, -0.634814, -0.013245, 0.077438, -0.017233, 0.146127, -0.512529, -0.088589, -0.28213, 0.36117, -0.101631, -0.104086, -0.411859, 0.11252, 0.006149, 0.446811, 0.161027, 0.202489, 0.40484, 0.122736, -0.086496, -0.334133, -0.036195, 0.214939], [0.02768, -0.061496, -0.275907, 0.032761, -0.021785, -0.288684, 0.369693, 0.504054, 0.018111, -0.026834, -0.226069, -0.08755, -0.001597, -0.130626, -0.039258, 0.053925, -0.177724, -0.077455, 0.207041, -0.437547, 0.36345, -0.154917, 0.175448, -0.056657, 0.41162, -0.03505, -0.423875, 0.486335, -0.353848, 0.417412, -0.1098, -0.341044, -0.236442, 0.306964, 0.179679, -0.18319, 0.032273, -0.323978, -0.181368, 0.391192, -0.196387, -0.174192, 0.270625, 0.164163, 0.113504, -0.161339, 0.018005, 0.254074], [0.012465, -0.017932, -0.270399, -0.59624, 0.041529, 0.210607, 0.587741, 0.020372, -0.504922, 0.697402, 0.144379, 0.286407, -0.306205, -0.497222, -0.214998, -0.47653, -0.804809, 0.389592, -0.20291, -0.067715, -0.370827, 0.138871, -0.442504, 0.045591, -0.252298, 0.09364, 0.363224, -0.098514, -0.031009, -0.075932, -0.31624, -0.55681, 0.548012, -0.068386, 0.052333, 0.167524, 0.183519, 0.153748, -0.127198, -0.22711, -0.305004, 0.109652, -0.024482, -0.117955, -0.031969, -0.089806, 0.043746, 0.563353], [-0.097426, -0.181323, 0.031358, 0.5603, -0.060854, -0.256215, 0.742277, -0.289412, -0.153352, -0.375335, 0.163977, 0.23674, 0.17516, 0.006985, 0.19897, -0.159348, 0.089683, -0.179965, -0.020041, -0.238055, 0.444209, 0.175431, -0.367607, 0.175494, -0.068432, -0.015587, 0.244319, -0.35291, 0.097302, -1.502907, -0.336499, 0.691612, 0.026222, 0.182983, -0.059598, 0.131247, -0.005388, -0.079431, -0.650976, 0.29617, 0.08968, -0.100428, 0.147004, -0.298822, -0.116987, 0.774885, 0.369491, -0.2472], [0.049815, -0.038552, 0.58371, -0.078827, 0.502427, 0.180803, 0.177148, 0.154685, -0.044289, 0.378368, 0.559499, 0.168457, 0.338646, 0.00069, 0.020191, -0.175046, -0.373313, 0.297378, -0.370303, 0.13788, -0.262541, -0.165419, 0.381907, 0.648966, 0.38267, 0.190777, 0.042386, -0.44017, -0.3158, -0.054541, 0.111245, 0.484423, 0.21708, 0.116523, -0.807376, -0.013743, 0.005159, 0.125667, 0.352627, -0.133216, -0.418207, 0.032302, 0.254259, 0.177399, -0.279219, 0.088567, 0.092126, -0.167842], [-0.18392, -0.492619, 0.690215, -0.094853, 0.607098, -0.197521, 0.097275, 0.228788, -0.264515, 0.371558, 0.227163, 0.513595, 0.078663, -0.177462, -0.200897, -0.093884, -0.051983, 0.188384, 0.008411, 0.201426, -0.118222, -0.120355, 0.164078, 0.430385, 0.272148, 0.250395, -0.263452, 0.019842, -0.281205, -0.100922, 0.169254, 0.173212, -0.00539, 0.065576, -0.525405, -0.323626, 0.043389, -0.183833, 0.28209, -0.013761, -0.104991, 0.040324, 0.230944, 0.046757, 0.009957, 0.144275, -0.192167, -0.053311], [0.064925, -0.209265, 0.150009, -0.256468, 0.136102, 0.013189, 0.127673, 0.211632, -0.254019, 0.004357, 0.591606, 0.309556, 0.323152, 0.064312, -0.01046, -0.073145, -0.101842, -0.041505, -0.279117, 0.647494, 0.017049, -0.351749, 0.492396, 0.055024, -0.050306, 0.41111, -0.346153, -0.349374, 0.190877, -0.148229, 0.477133, 0.332952, 0.159048, -0.316979, 0.049331, -0.288911, -0.118119, 0.279634, 0.178433, -0.128792, 0.240178, 0.151118, -0.0137, 0.178153, 0.023613, 0.498868, -0.035342, -0.07434], [-0.182649, 0.21938, -0.326558, 0.540974, 0.034552, -0.151002, 0.240022, -0.147346, -0.109312, 0.107574, 0.112692, -0.026716, -0.04945, 0.008874, -0.526519, -0.073814, -0.306971, -0.218806, 0.061021, 0.354721, -0.108669, 0.397469, -0.494556, 0.04297, 0.227489, -0.240582, -0.319477, 0.224795, 0.178259, 0.250541, 0.119863, -0.103363, 0.013537, -0.211909, 0.41663, 0.262143, -0.119542, -0.095849, -0.11183, 0.243678, -0.406717, -0.350454, -0.043457, -0.424683, 0.145436, 0.209155, -0.209048, -0.113418], [-0.12733, 0.218867, 0.237462, 0.219143, 0.162546, 0.033014, -0.36552, 0.343452, -0.250461, 0.004831, -0.102291, 0.02125, -0.098561, 0.107931, 0.201582, 0.186551, -0.171853, -0.31734, -0.012686, 0.206891, -0.179918, -0.172525, -0.065257, 0.021078, 0.103307, -0.096351, -0.457863, -0.135974, -0.427778, -0.133268, 0.173485, -0.082994, -0.018481, -0.186163, -0.0451, -0.079371, 0.318951, 0.033384, -0.05439, 0.118595, 0.071968, -0.116796, 0.128267, 0.112596, -0.213065, -0.047938, -0.188464, -0.074999], [-0.178735, 0.080564, -0.077799, 0.259626, 0.470598, -0.054256, -0.022187, -0.326647, -0.254095, 0.008596, -0.132564, -0.130001, -0.119414, -0.372332, -0.013798, -0.064739, -0.039029, -0.249729, -0.315109, 0.36225, -0.244314, -0.283891, -0.622555, -0.160997, -0.103431, 0.105389, 0.039799, -0.160014, -0.263769, -0.379727, -0.035647, -0.141652, 0.032902, -0.136707, -0.069188, 0.054355, -0.075866, -0.211772, 0.321892, 0.279339, 0.17417, -0.085204, 0.126737, -0.134278, -0.066472, 0.130024, 0.020291, 0.263466], [0.046303, 0.170944, -0.018248, 0.140791, 0.033186, -0.203042, -0.241488, 0.370396, -0.039262, -0.623285, 0.342522, 0.00479, 0.04853, 0.04236, 0.068898, 0.039647, -0.306114, -0.056584, 0.406664, -0.114356, -0.118607, 0.028753, 0.247925, -0.039505, 0.052198, -0.185641, -0.29949, 0.056207, -0.026419, 0.085634, 0.193934, 0.040008, -0.034867, -0.00756, 0.091873, -0.2159, 0.175683, -0.146059, -0.222089, 0.023412, 0.008701, 0.034788, 0.034693, 0.218221, 0.104166, -0.016695, -0.249531, -0.001412]]
SEQ_BI = [0.200227, 0.163615, 0.073951, 0.062474, 0.435787, 0.22781, -0.137482, 0.162668, -0.167136, 0.220977, -0.212303, 0.17663, 0.108508, 0.37524, 0.151834, 0.052509, 0.702946, 0.722425, 0.29755, 0.573065, 0.386629, 0.438938, 0.852439, 0.767266, 0.578614, 0.87572, 0.42306, 0.262184, 0.580953, 0.971495, 0.670046, 0.829255, 0.163503, 0.179844, 0.241377, 0.059073, -0.025144, -0.232109, 0.091587, -0.380946, -0.148485, -0.13296, -0.350329, -0.073598, -0.261468, 0.233273, 0.332711, 0.118931]
SEQ_WH = [[-0.509993, 0.076667, -0.230311, -0.360218, 0.540517, -0.192823, 0.373353, 0.255848, -0.566065, 0.182139, -0.477063, -0.039671, -0.273167, -0.306252, 0.310714, -0.003405, 0.483915, 0.108757, 0.096565, 0.369214, 1.23839, -0.032577, 0.590134, -0.10732, -0.584467, 0.491967, 0.074674, 0.617984, 0.29833, 0.039743, 0.595078, -0.54655, 0.34196, -0.440515, 0.137136, 0.022803, -0.249297, 0.051168, 0.012754, -0.612409, -0.531029, 0.049549, 0.350574, -0.197745, -0.523564, -0.198435, 0.310579, 0.458789], [-0.574234, -0.24768, 0.204826, 0.17145, -0.348488, -0.321439, -0.148437, -0.055701, 0.322674, 0.110394, -0.244894, 0.451601, -0.274149, -0.0007, 0.391903, -0.469113, -0.064577, -0.021874, -0.28142, -0.018682, -0.662884, 0.086653, -0.015295, -0.322199, 0.154458, -0.543407, -0.202068, 0.222377, -0.196835, -0.851588, -0.185465, 0.383953, -0.020271, 0.286817, 0.076634, -0.036867, 0.605802, -0.178072, 0.174051, 0.204887, 0.179039, 0.323642, -0.040132, -0.267807, -0.035686, -0.314042, 0.129523, 0.045785], [-0.276122, -0.143966, -0.355726, -0.288779, 0.352083, 0.067149, -0.028915, -0.500623, -0.173762, -0.011267, 0.038199, -0.158035, -0.136798, 0.375453, -0.35696, 0.122692, 0.101875, 0.265225, -0.634812, 1.468406, 0.397207, 0.010166, 0.378912, 0.303227, 0.278449, 0.206058, 0.404611, 0.413901, 0.074262, 0.826898, -0.18843, 0.030102, 0.471796, -0.370195, 0.146185, 0.136057, -0.021774, 0.215097, -0.482951, -0.202793, -0.201959, -0.231474, 0.036018, -0.019671, 0.136229, 0.103692, 0.129565, -0.054182], [0.493603, -0.066931, 0.059034, 0.187539, 0.046696, 0.167385, 0.22783, -0.0615, -0.13079, 0.281478, 0.319292, -0.197637, -0.234332, 0.003311, -0.410794, 0.061039, 0.235666, 0.419335, -0.20544, -0.051481, 0.185043, 0.075423, -0.168315, 0.224043, -0.017162, 0.076733, 0.387853, 0.065986, -0.029442, -0.040675, 0.568173, 0.28806, -0.205622, -0.091893, 0.177532, -0.208489, 0.164777, -0.243896, -0.031951, -0.207381, 0.164806, -0.118963, 0.008253, -0.053005, 0.132809, 0.05847, 0.158019, -0.237596], [-0.077328, -0.110112, 0.334061, 0.149332, 0.107411, -0.205669, -0.019563, 0.248559, -0.097044, 0.18814, 0.067605, 0.189151, -0.022398, -0.139301, -0.061203, 0.125749, -0.314831, 0.254526, -0.649809, -0.21155, 0.107069, 0.217199, -0.069538, 0.220628, -0.651485, -0.390762, -0.130581, -0.203438, -0.295787, 0.446157, 0.120185, 1.05266, -0.060545, 0.542152, 0.03307, -0.138266, 0.519923, -0.547309, -0.136836, -0.081265, -0.295742, 0.195522, -0.133374, -0.200896, 0.098773, -0.093551, 0.176051, 0.4733], [0.110005, -0.476346, 0.190345, -0.059349, -0.211279, -0.384776, 0.245272, -0.148123, -0.00166, -0.345722, -0.214712, -0.175958, 0.22414, -0.411451, 0.369215, -0.470556, -0.042702, -0.928048, -0.661349, -0.357596, -0.16273, -0.264507, -0.178068, -0.386083, -0.81205, -0.186385, -0.515187, 0.077625, -0.157931, -0.350601, -0.408964, -0.589866, 0.235465, 0.034087, 0.158771, -0.105119, -0.317415, 0.129795, 0.263949, 0.351214, -0.106142, -0.147079, 0.069005, -0.040988, 0.021754, -0.480655, -0.065576, 0.313366], [0.285117, 0.031051, -0.121872, -0.010977, -0.033661, -0.071885, -0.188655, -0.200211, -0.098952, 0.310453, -0.208865, 0.105681, 0.283851, -0.360912, 0.180528, -0.264516, 0.531424, -0.239166, -0.063828, 0.23054, 0.153573, -0.266602, 0.064636, -0.396876, -0.144235, 0.143058, 0.138989, 0.606265, 0.20922, -0.185983, -0.533872, -0.309883, 0.000321, -0.487964, -0.141945, -0.228432, -0.219056, 0.478833, 0.02865, 0.331958, -0.272804, 0.288169, 0.068366, 0.397085, 0.100064, -0.131495, 0.057208, 0.419534], [0.390736, -0.034146, 0.216173, 0.119609, -0.293637, -0.125056, -0.238814, -0.489031, -0.025836, -0.051119, 0.482277, -0.03708, 0.149657, 0.07488, -0.206082, -0.002549, -0.752106, -0.716475, -0.123837, -0.819953, -0.962887, -0.399228, -0.613795, -0.366064, -0.141289, 0.051533, -0.077272, -0.33222, -0.193568, -0.775264, 0.535678, -0.599343, -0.373776, 0.381072, 0.035345, 0.234009, 0.267279, -0.132849, 0.261914, 0.442085, 0.04047, -0.126519, -0.348727, 0.017186, -0.075819, -0.229089, -0.483865, -0.155684], [0.12551, -0.095383, 0.076632, 0.129476, 0.272369, 0.135127, -0.298538, 0.293621, 0.26704, -0.235335, 0.14981, 0.050438, 0.247833, -0.330898, -0.191239, -0.095442, -0.19556, -0.246077, -0.028153, -0.025576, -0.352197, -0.005766, 0.071476, 0.269962, -0.040869, -0.602738, 0.227772, -0.585668, -0.623252, -0.086802, -0.445072, 0.385227, -0.627372, 0.162775, -0.055654, -0.001548, 0.288152, 0.119301, 0.085392, 0.185444, 0.42926, 0.365621, -0.271152, -0.175901, 0.266898, 0.2388, -0.26036, -0.16377], [-0.092888, -0.119181, -0.121908, 0.047409, 0.012487, -0.642842, -0.470576, -0.227826, 0.362586, -0.100566, 0.01614, 0.165412, 0.096615, -0.08396, 0.355658, 0.05191, 0.213878, -0.402902, 0.272986, -0.431415, -0.370477, -0.712441, 0.107002, -0.409067, -0.199735, 0.068959, -0.382955, -0.368696, -0.384521, -0.386079, -0.13035, 0.0881, -0.026811, 0.090125, -0.19473, -0.12146, 0.160732, -0.099468, 0.020768, 0.379949, 0.053487, 0.209462, 0.247841, 0.344035, -0.229991, -0.347726, 0.372901, 0.108801], [-0.239464, -0.025357, -0.288384, 0.069358, 0.141376, 0.003114, 0.185887, -0.240914, -0.163243, 0.131528, -0.023014, 0.08248, -0.066894, -0.273822, 0.008081, -0.140488, -0.364624, -0.389801, 0.708407, -1.026557, 0.236202, -0.469451, -0.510129, -0.498167, -0.579696, 0.289438, -0.066185, -0.207613, 0.0027, -0.399266, 0.06538, -0.41526, 0.121316, 0.174534, 0.070941, -0.161335, -0.104554, 0.481377, 0.146368, 0.155656, -0.020017, -0.230156, 0.34447, -0.204207, -0.051003, -0.497905, -0.202505, 0.083898], [-0.099678, 0.239147, 0.157193, -0.006767, -0.343761, 0.145859, -0.316409, 0.050115, 0.281295, -0.593314, 0.212762, -0.152364, 0.402554, -0.082254, 0.719174, 0.153983, -0.312525, -0.447126, -0.011938, -0.09369, 0.22555, -0.156737, -0.123664, -0.198118, 0.215661, -0.025112, -0.30795, -0.14617, 0.565072, -0.399002, -0.141648, -0.347579, -0.05094, -0.095112, 0.187881, -0.192239, -0.226021, 0.253172, 0.808144, -0.032255, -0.330101, 0.045864, -0.189502, 0.688543, 0.027177, -0.156, 0.510561, -0.262976], [0.253411, -0.036153, 0.192385, 0.013941, -0.376356, -0.488297, 0.001964, -0.541161, 0.220622, 0.200982, 0.051865, -0.392518, -0.008655, 0.35022, -0.165147, -0.434485, -0.309856, -0.191575, 0.013971, -0.057771, -0.894601, -0.038051, -0.618771, -0.253337, 0.107008, -0.875679, -0.694235, -0.403518, -0.342707, -0.363613, -0.471452, -0.558944, 0.006467, -0.159239, 0.247998, 0.077396, -0.072219, -0.261624, -0.017772, 0.163174, -0.124056, 0.150193, 0.171043, -0.259403, 0.523968, 0.266178, -0.244035, -0.246427], [0.000963, 0.399716, -0.237913, 0.099655, 0.262135, 0.7585, 0.172939, 0.120947, -0.180318, 0.21067, -0.000988, -0.199216, 0.102733, 0.669735, -0.419945, 0.377385, 0.215341, 0.62411, 0.524169, 0.133489, 0.072678, 0.066003, 0.250622, 0.225925, 0.396142, 0.294341, 0.516403, 0.075788, 0.398458, 0.68733, 0.756497, 0.619531, 0.151937, -0.374521, -0.197184, 0.230394, -0.122079, -0.455019, -0.176063, -0.322913, -0.108193, 0.053624, -0.237005, -0.248442, -0.015088, 0.31827, -0.080783, -0.38716], [-0.064871, -0.263276, -0.069445, 0.032806, -0.06734, 0.240078, -0.178658, 0.456444, 0.258192, 0.127037, -0.268201, -0.176804, -0.083142, 0.120349, 0.22854, 0.088804, 0.875603, 0.354991, -0.506237, 0.476343, 0.487403, 0.012927, 0.373915, -0.064492, 0.232617, 0.203448, 0.525809, 0.69922, 0.017781, -0.026807, 0.359167, 0.733204, 0.299126, -0.192483, 0.001459, -0.225106, -0.07519, -0.291766, 0.119025, -0.402375, 0.048775, 0.27983, 0.006931, 0.253956, -0.095236, -0.08128, 0.048626, 0.189147], [-0.596387, 0.031369, 0.039482, -0.165253, 0.576499, -0.072258, 0.216172, 0.006808, -0.158259, -0.025214, -0.616442, 0.764509, -0.099918, -0.294444, 0.275342, -0.033764, 0.443623, -0.141423, 0.378539, -0.314272, 1.012022, -0.332363, 0.454539, -0.239612, -0.339808, 0.227054, 0.299905, 0.712952, 0.094217, 0.098494, -0.262711, -0.090158, 0.184244, 0.448324, 0.302373, 0.020516, 0.607897, 0.080575, -0.299118, -0.431856, -0.130982, -0.069952, 0.025848, -0.107367, -0.370768, -0.377323, 0.087943, 0.439852]]
SEQ_BH = [-0.056134, 0.410795, -0.05881, -0.140445, 0.218858, 0.510952, -0.117661, 0.271005, 0.059147, 0.239831, 0.142739, 0.177778, 0.18195, 0.251657, 0.304312, 0.035992, 0.872176, 0.641467, 0.535374, 0.820241, 0.476034, 0.323796, 0.400378, 0.518033, 0.422002, 0.882319, 0.262668, 0.427581, 0.600716, 0.592093, 0.608192, 0.708012, -0.137533, 0.058157, -0.166003, 0.117287, 0.040438, -0.408628, 0.137444, -0.370536, 0.241537, -0.078274, -0.111194, -0.171657, 0.073057, 0.19013, 0.23982, -0.117071]
SEQ_HEAD = [
    ([[0.076629, -0.091676, -0.245198, -0.122966, -0.040071, -0.001298, -0.098471, 0.014383, 0.19102, 0.170956, -0.022487, -0.310122, -0.023683, 0.047733, -0.199503, 0.160249, 0.060668, 0.052096, 0.085847, -0.135798, 0.045457, -0.020097, 0.001304, 0.129004, -0.138128, -0.106087, -0.039522, 0.407044, 0.052197, -0.078046, -0.164854, 0.009294, 0.038404, 0.078606, -0.063308, 0.205189, -0.08039, 0.024484, 0.085501, 0.021287, -0.092765, -0.003619, 0.053967, 0.073778, 0.150566, -0.024807, 0.028215, 0.030532, 0.136276, -0.033576, 0.091878, -0.176718, 0.068404, -0.012655, 0.009582, -0.197308, 0.041573, 0.098084, 0.070825, -0.026376, -0.042014, 0.234981, 0.105096, -0.087694], [-0.162996, 0.107661, 0.037433, 0.099791, -0.142778, -0.043887, -0.164138, 0.062811, -0.058813, -0.132535, 0.153097, 0.107411, -0.11433, 0.10953, -0.08165, 0.08942, 0.149953, -0.018601, -0.114276, 0.100444, -0.011036, 0.00714, -0.05559, 0.107359, -0.081156, 0.006818, 0.118057, -0.062176, 0.091824, 0.092158, -0.033837, 0.03887, -0.136345, -0.180981, -0.109343, -0.011478, 0.036374, -0.133163, -0.079648, 0.119167, -0.008352, -0.087215, 0.144194, 0.095545, -0.127409, 0.002115, -0.02471, 0.000732, 0.036438, -0.050601, -0.06493, 0.071911, -0.065021, -0.051761, 0.140017, -0.042486, -0.043196, 0.04035, -0.060731, -0.058076, -0.166136, -0.080799, -0.130378, 0.059863], [0.11985, -0.044547, -0.030466, -0.011826, -0.027257, -0.019989, -0.093552, -0.013749, 0.112569, 0.011747, 0.148691, 0.051251, -0.080699, 0.097802, 3.2e-05, -0.136469, 0.152235, -0.081459, 0.037019, -0.094389, -0.129822, 0.187801, 0.154893, -0.104064, -0.228152, 0.022443, -0.147522, 0.066641, 0.054625, 0.106046, 0.046313, -0.165143, -0.021254, -0.032733, -0.062609, 0.085354, 0.114228, 0.040383, -0.123489, 0.118126, -0.026988, 0.041948, 0.181604, 0.08276, -0.056204, 0.071785, 0.064062, 0.088465, -0.027856, 0.061406, 0.070834, 0.126617, 0.145976, -0.131173, 0.043194, 0.109925, -0.14584, -0.152079, -0.047068, 0.031573, -0.039328, -0.148798, 0.057232, -0.132607], [0.178009, 0.142943, 0.221326, 0.065397, 0.082294, -0.004889, -0.014616, 0.162521, -0.048909, 0.047812, 0.028855, 0.325994, 0.035558, 0.103528, 0.090112, 0.051181, -0.065451, 0.021597, -0.051441, 0.131438, 0.126533, 0.067581, -0.104473, -0.077537, -0.121868, -0.007614, 0.033683, -0.017326, -0.061886, -0.068928, 0.131011, -0.038454, -0.14045, -0.128298, -0.084257, -0.020611, 0.114274, 0.034945, -0.144305, 0.068899, -0.164723, -0.140624, 0.113106, -0.001889, -0.090571, -0.165275, 0.092252, -0.111077, -0.147643, 0.099111, -0.161216, -0.106254, 0.002387, -0.110383, -0.111105, 0.1877, -0.01955, -0.202654, 0.12799, 0.206008, 0.119113, -0.190107, -0.186281, -0.162826], [-0.03487, -0.147367, 0.14683, 0.043893, 0.133829, 0.096895, -0.046511, -0.07783, -0.0605, -0.109171, -0.028219, 0.271084, -0.09255, 0.022041, 0.100539, -0.074695, 0.116471, -0.116318, -0.118001, -0.12287, 0.001886, 0.018542, -0.201689, 0.132824, 0.117088, 0.20388, -0.191111, -0.236513, -0.094085, -0.099272, -0.001113, -0.095478, 0.102199, 0.26304, -0.113, 0.008862, -0.034518, -0.043069, -0.169619, 0.129239, -0.127842, 0.083109, 0.126154, 0.183761, -0.037342, 0.007568, 0.090503, -0.201754, 0.121616, 0.04307, 0.148512, -0.040628, -0.133041, -0.132868, -0.194628, 0.058296, -0.203674, -0.135305, 0.067263, -0.062087, -0.109382, 0.011945, -0.238925, 0.108476], [-0.013477, -0.057911, 0.041059, 0.108927, 0.050475, -0.045009, -0.014532, -0.001057, -0.125418, 0.110619, -0.093122, 0.117406, 0.059198, 0.08905, -0.037264, 0.143477, 0.091645, 0.056929, 0.024442, 0.102399, 0.18198, -0.146254, 0.010886, -0.107933, -0.163268, 0.101168, -0.183934, -0.053088, -0.110734, -0.004789, 0.12321, 0.047708, -0.082574, 0.004205, 0.166067, -0.054284, -0.030675, -0.052754, -0.123918, -0.058791, 0.052936, 0.086856, 0.051002, -0.08004, -0.178071, 0.10947, 0.024823, 0.021093, -0.103945, -0.060563, -0.121157, 0.127891, 0.094177, 0.088809, 0.133765, -0.148709, 0.035549, -0.126658, -0.109784, -0.035828, -0.06893, -0.08951, -0.009909, -0.046087], [0.043856, -0.318692, 0.162444, 0.086012, -0.131006, 0.097948, 0.091599, 0.261971, -0.157568, 0.238443, -0.064386, 0.026115, -0.036772, 0.119057, -0.055437, 0.061342, 0.132366, 0.16808, -0.212923, -0.345482, 0.006423, 0.024456, 0.056492, 0.217853, -0.110418, 0.096069, 0.017346, 0.237405, -0.081781, 0.002416, 0.252965, -0.161547, 0.011027, -0.151731, -0.069062, 0.079845, -0.143885, -0.013434, -0.042061, 0.042511, 0.01952, -0.162539, -0.002296, 0.160054, -0.150769, 0.101194, 0.210339, -0.271702, -0.231583, 0.082793, -0.092172, 0.201826, 0.024624, -0.077487, -0.291913, 0.246238, -0.032215, -0.005715, 0.028149, -0.514211, 0.052162, 0.504353, -0.199619, 0.094234], [0.07012, -0.005927, -0.041076, -0.102151, 0.033899, -0.040095, 0.032581, 0.004918, -0.109609, -0.176633, -0.132214, 0.132919, -0.096341, -0.003276, -0.042576, 0.054118, -0.039165, 0.003262, 0.125718, 0.100187, -0.172813, 0.02517, 0.142319, -0.031038, 0.087778, 0.025626, 0.001949, 0.036617, 0.090811, -0.011381, 0.085306, -0.076808, -0.125089, -0.006745, 0.048547, -0.109966, -0.077851, 0.087805, 0.016273, -0.084426, -0.086392, -0.063307, -0.067001, 0.075759, 0.107881, 0.021661, 0.086883, 0.034804, 0.065398, 0.120582, -0.214795, -0.011839, -0.142702, 0.146275, -0.002077, -0.16544, -0.037122, -0.103646, -0.154951, 0.143289, 0.092901, -0.138899, -0.113005, 0.007666], [-0.185762, -0.051487, -0.04194, 0.075241, -0.20067, 0.155409, -0.154824, -0.097599, 0.152404, 0.204978, 0.188964, -0.031787, -0.116294, 0.029922, -0.083087, 0.086725, -0.024299, 0.210526, -0.14351, -0.028776, -0.266505, 0.075181, 0.075595, 0.140483, -0.063505, -0.042581, 0.072408, 0.098252, -0.331164, 0.109816, 0.149439, 0.022091, -0.175361, 0.17649, 0.102735, 0.097955, 0.195975, -0.092886, 0.025572, -0.152832, -0.224445, -0.114857, 0.037347, 0.184303, -4e-05, 0.120883, -0.143959, -0.085053, -0.191351, 0.098747, -0.103897, 0.158125, 0.030205, -0.003835, -0.061311, -0.018686, -0.048087, -0.157776, -0.004095, 0.053531, -0.150874, 0.136603, -0.001227, 0.219894], [-0.002208, 0.335269, -0.080922, 0.070334, -0.008386, 0.027984, -0.137672, -0.069222, -0.164319, -0.014981, 0.026502, -0.048001, 0.154118, 0.032743, -0.026967, 0.042178, -0.221331, 0.082343, -0.101787, 0.341052, -0.237015, -0.350858, -0.190329, 0.070148, 0.016032, 0.162096, -0.159058, -0.205872, -0.097609, 0.185756, -0.197574, 0.037897, 0.306228, 0.141376, -0.033024, -0.082663, -0.134483, -0.076872, -0.006183, 0.03541, -0.176525, -0.091937, -0.021698, -0.091511, 0.120075, 0.306681, 0.000363, 0.051869, 0.106576, 0.141892, 0.082515, 0.111401, 0.056208, 0.036599, 0.15183, -0.322835, -0.141754, -0.134196, -0.004733, 0.025638, 0.027712, -0.127833, -0.235692, 0.113484], [-0.058937, 0.188008, 0.020508, 0.026662, -0.135563, 0.11059, -0.020521, -0.120555, 0.165644, -0.070623, 0.023397, -0.035266, 0.050945, 0.05318, 0.072063, -0.128281, -0.034591, 0.141697, 0.086501, -0.000656, 0.050155, -0.008024, -0.004412, -0.047858, 0.064164, -0.042459, -0.047199, -0.003282, -0.181415, -0.094349, 0.074505, -0.023359, 0.001867, -0.05962, -0.186385, -0.115258, -0.088276, 0.10172, 0.226805, 0.058049, 0.096788, 0.041257, -0.036485, -0.034102, -0.050288, -0.083478, -0.046048, -0.09828, -0.006831, -0.137008, -0.094796, -0.145587, 0.025461, -0.012949, 0.060168, 0.244832, 0.019621, 0.115802, -0.065933, 0.012113, 0.022112, 0.01851, 0.142343, -0.012229], [-0.185376, -0.166571, -0.176887, 0.173367, -0.143479, 0.112154, -0.307164, -0.047524, 0.077034, 0.03313, 0.123589, 0.101464, 0.115904, 0.169154, -0.078792, 0.40175, 0.246018, 0.219084, -0.08277, 0.047114, -0.290183, 0.089824, 0.240739, 0.12229, -0.203, 0.042039, 0.260481, -0.077951, 0.101258, 0.025761, -0.303352, -0.242488, -0.187544, 0.005572, -0.023462, 0.102841, 0.0183, 0.211322, 0.226174, 0.101964, -0.351297, -0.149157, 0.350252, -0.023925, -0.172832, 0.001594, -0.096207, 0.178638, -0.151265, 0.168242, 0.096971, 0.057522, -0.102691, -0.191706, -0.110956, -0.251143, -0.263477, -0.291618, 0.029328, 0.213825, 0.043209, -0.036912, 0.040165, 0.212706], [0.091874, 0.351746, -0.075541, -0.022256, -0.19081, -0.163768, 0.030048, -0.14894, -0.015133, 0.035324, 0.056476, -0.093693, -0.027873, 0.008183, -0.065339, -0.0222, 0.057804, 0.106297, -0.18517, 0.002515, -0.059053, -0.30872, -0.003141, -0.043739, -0.018517, 0.123596, 0.138943, 0.022967, -0.06525, 0.126284, 0.14459, -0.079699, -0.113862, 0.050924, 0.109466, -0.102478, -0.035964, 0.105743, 0.09277, -0.040399, -0.0673, 0.065659, -0.135465, 0.195187, -0.107641, -0.04781, 0.237556, -0.165469, 0.036851, -0.195946, 0.09363, -0.023943, 0.182549, -0.160799, 0.213936, -0.058927, 0.11266, -0.012709, 0.021537, -0.036883, 0.166661, -0.191267, 0.08962, -0.035942], [-0.131566, 0.030921, 0.027171, 0.135111, -0.084459, -0.261006, -0.106389, 0.131022, -0.169931, 0.082468, -0.165389, -0.129188, -0.188104, -0.000799, -0.0641, 0.10782, 0.071264, -0.002061, -0.149477, -0.037379, 0.266828, 0.08269, -0.029937, 0.022962, 0.007959, 0.123862, 0.230228, 0.027227, 0.154173, 0.133353, -0.011796, -0.169012, -0.001684, 0.206524, -0.01659, -0.032615, 0.038486, 0.017734, -0.087892, 0.165823, 0.127226, 0.050146, -0.182124, -0.123543, -0.014688, -0.111513, 0.344043, -0.052338, 0.020579, -0.053688, -0.014774, -0.023385, 0.155551, 0.024836, 0.001115, -0.203594, 0.096395, 0.024655, -0.097703, -0.108565, 0.094328, -0.075496, 0.141057, -0.102039], [0.082516, 0.205983, 0.032417, -0.017715, 0.141336, 0.036287, -0.075763, -0.001429, 0.117083, 0.139762, 0.044063, 0.055263, 0.230056, -0.076166, 0.055203, -0.088257, -0.205725, 0.066707, 0.113213, 0.062878, 0.053956, -0.133642, -0.215039, -0.25861, 0.02771, -0.004255, 0.019539, -0.028542, -0.049938, 0.041315, -0.198829, 0.043779, -0.298073, -0.10468, 0.04538, -0.049952, -0.105676, 0.164409, 0.037964, -0.022958, 0.095111, 0.217223, 0.05775, -0.116475, -0.107833, -0.10536, -0.197315, 0.14626, -0.019479, -0.070272, -0.017903, -0.122867, 0.180548, 0.081557, 0.066014, 0.009548, 0.14561, 0.172583, 0.013466, -0.029965, -0.071449, 0.060811, 0.13624, -0.07541], [-0.15828, -0.256307, 0.156124, 0.087955, -0.075471, -0.073239, -0.060447, -0.029513, 0.104301, 0.152106, 0.05336, 0.013113, -0.072313, -0.148924, -0.179965, 0.231673, 0.209161, 0.086294, 0.091509, 0.16222, 0.087104, 0.138715, 0.114714, 0.130788, -0.144814, 0.111192, 0.003073, 0.121163, 0.104385, -0.067181, 0.066332, -0.200882, 0.085698, 0.185084, 0.050294, 0.095749, -0.22776, 0.243873, 0.007612, 0.137346, -0.021221, 0.171827, 0.084276, -0.032792, -0.137228, 0.108556, 0.061494, 0.094108, -0.025076, -0.160043, -0.021158, -0.092292, -0.105291, 0.00404, 0.129489, 0.114116, -0.105299, 0.134412, 0.171768, 0.130572, -0.021268, -0.068222, 0.049913, -0.022012], [0.22718, -0.20099, -0.261467, 0.233331, -0.146536, -0.072059, 0.053582, -0.136291, 0.197012, 0.140724, 0.06051, -0.098015, -0.253433, 0.319462, 0.049598, 0.15073, -0.400802, 0.162742, 0.053527, -0.083613, 0.066106, -0.027872, -0.109789, -0.052248, -0.112861, 0.190592, 0.287075, -0.032401, -0.034619, -0.001095, -0.020173, -0.015082, 0.080995, 0.166298, -0.166615, 0.135698, -0.261702, 0.240496, -0.210395, -0.226088, -0.137267, 0.196799, -0.213171, -0.144421, -0.14338, 0.046864, 0.012346, -0.200508, -0.194543, 0.320052, 0.252951, -0.078963, -0.130027, -0.086954, 0.002046, -0.099729, 0.0556, -0.077692, -0.21095, 0.235297, -0.061305, 0.268339, -0.027035, -0.204403], [-0.026648, 0.03306, 0.288535, 0.142124, -0.012038, 0.060466, 0.353764, 0.059393, -0.205188, 0.185183, 0.064347, -0.223515, -0.047515, 0.06409, -0.384082, 0.089227, 0.130152, 0.009027, 0.007491, -0.095712, -0.083566, -0.489439, -0.059138, 0.20788, -0.135303, 0.035419, -0.06797, 0.302125, -0.024258, 0.178224, -0.143998, 0.038937, -0.020805, -0.111786, -0.025191, 0.293633, -0.308421, 0.04333, 0.03663, -0.202132, -0.021654, 0.000317, -0.196233, -0.194152, 0.162382, -0.031463, 0.094216, 0.100473, -0.124691, -0.030391, 0.054391, -0.089581, -0.106379, 0.102249, -0.080476, -0.50647, 0.072928, -0.127153, 0.111635, 0.372657, -0.127853, -0.316879, 0.092727, -0.16478], [-0.18483, -0.039247, 0.047004, 0.139773, 0.130041, 0.004244, -0.008287, 0.05632, 0.003147, 0.133366, 0.075888, 0.052341, -0.129853, -0.031237, 0.012323, -0.182059, 0.121102, -0.04674, 0.017407, 0.022679, -0.125745, -0.148635, -0.111369, 0.066088, -0.077002, 0.062328, -0.161585, 0.00259, -0.035001, -0.067642, 0.076134, -0.066944, 0.030805, -0.012879, -0.1537, -0.194043, -0.016146, 0.077691, -0.132965, -0.071806, 0.011046, -0.012054, 0.022953, -0.091333, -0.063537, 0.156052, -0.161334, -0.077487, -0.049747, -0.029653, -0.05398, 0.028841, 0.054818, -0.086039, -0.107961, 0.019974, 0.079847, 0.022004, -0.009218, 0.119549, 0.133111, -0.105765, 0.062019, 0.07562], [-0.286745, -0.039152, -0.069325, 0.057054, -0.164432, -0.177325, 0.050971, -0.059496, -0.044156, 0.016489, 0.159234, -0.204997, -0.314762, 0.055163, 0.085749, -0.05942, -0.335678, 0.176867, -0.001023, -0.057671, -0.242825, 0.055357, 0.04783, 0.148477, -0.096806, 0.121551, -0.12035, 0.140364, -0.196524, -0.110029, 0.057135, -0.178462, 0.06882, 0.202318, -0.094028, -0.007078, -0.156944, 0.100418, -0.175291, 0.162146, -0.103284, -0.19728, -0.044803, 0.036752, -0.178066, -0.081339, -0.056445, -0.166846, 0.10218, 0.361297, -0.165453, 0.630969, -0.106763, -0.189727, -0.116999, 0.0826, 0.253856, -0.028365, -0.252189, 0.004983, -0.111326, 0.166484, 0.206753, 0.263398], [-0.138094, -0.045884, 0.150277, 0.149358, 0.159006, -0.142127, -0.056202, -0.062742, 0.00055, 0.150008, -0.054253, 0.053653, -0.081616, 0.003176, 0.010012, 0.13443, -0.134877, -0.165212, 0.213392, 0.223939, 0.001228, 0.131035, 0.003376, -0.070982, 0.020359, -0.014956, -0.157985, -0.183968, -0.188904, -0.055552, -0.184564, 0.172126, -0.163388, -0.142146, 0.135828, 0.016654, -0.083533, 0.14814, 0.098276, 0.221671, -0.068264, -0.108369, -0.04439, -0.167739, -0.009972, -0.198648, 0.052763, 0.117482, 0.012101, -0.011077, -0.159167, 0.200104, 0.142415, -0.115772, 0.149913, 0.076363, 0.107162, 0.0798, -0.164346, -0.003875, -0.161148, -0.303607, 0.094283, 0.064665], [-0.096472, -0.215418, -0.079218, -0.005703, 0.202308, 0.186123, -0.004319, 0.236731, 0.091051, 0.04966, -0.056632, 0.113232, -0.15983, -0.007092, 0.008633, -0.057485, 0.169106, 0.217452, -0.088662, 0.129102, -0.094502, -0.079237, 0.029908, -0.11906, 0.098924, -0.241352, -0.141828, -0.014861, -0.084819, -0.251305, 0.005291, 0.033296, -0.127499, -0.243185, 0.322507, 0.021578, -0.04194, -0.15049, 0.045226, 0.134736, -0.065478, 0.077315, -0.086048, 0.125036, 0.074812, 0.172437, 0.227778, -0.226591, 0.36469, -0.037716, 0.044252, -0.290058, -0.350772, -0.02499, -0.060501, -0.055097, -0.012738, 0.047847, -0.253023, 0.224392, -0.058806, 0.061762, 0.005774, -0.04839], [-0.215707, 0.036764, -0.151475, -0.044832, -0.226285, 0.165611, -0.273395, 0.0214, 0.054434, -0.090043, -0.160887, 0.052874, 0.13206, -0.171487, -0.076367, 0.043302, -0.063106, 0.059606, 0.041129, 0.096315, 0.072704, 0.081996, 0.004165, -0.117857, -0.395022, 0.095262, 0.111356, -0.109137, 0.147856, -0.355718, 0.088641, -0.139383, -0.186848, 0.036392, 0.191243, -0.031666, -0.151235, 0.006046, 0.252545, -0.090312, -0.331684, 0.129684, 0.098513, 0.207838, -0.282812, 0.237469, 0.322238, -0.004945, -0.215949, 0.100191, 0.235189, -0.228463, -0.046141, -0.264069, -0.073012, 0.178044, 0.156056, -0.172917, -0.065655, 0.292957, -0.217306, 0.149682, 0.203473, 0.18986], [0.170591, 0.074152, 0.627701, -0.171441, 0.077584, -0.091598, 0.094084, -0.184423, 0.243662, -0.076799, 0.0376, -0.136941, 0.07387, -0.16872, 0.137455, 0.060064, 0.316835, -0.226618, -0.019072, -0.02196, 0.001991, -0.033683, -0.173382, -0.269254, 0.191305, -0.121347, 0.160108, -0.164063, 0.304465, 0.253364, 0.19426, 0.139594, -0.010174, -0.062007, -0.075536, -0.194113, 0.050967, -0.078133, 0.146875, 0.007566, 0.19944, -0.108979, 0.070875, -0.255754, 0.16621, -0.024959, -0.067299, -0.12445, 0.334428, -0.106012, 0.006848, -0.065162, 0.081394, 0.00692, -0.090588, -0.188918, 0.345014, 0.114599, -0.027509, -0.099544, 0.173349, -0.122767, 0.331603, -0.337745], [-0.178259, -0.322679, -0.310705, 0.089996, 0.111391, 0.207482, -0.101614, 0.014021, 0.049433, 0.308392, 0.136174, 0.030019, -0.119304, -0.065589, 0.043013, 0.15264, -0.017507, 0.133949, -0.362446, -0.083145, -0.201693, 0.026884, -0.10223, 0.077903, 0.100888, 0.144015, 0.145496, -0.031475, 0.073452, 0.156, -0.175876, -0.048901, 0.165211, 0.035992, 0.189525, 0.136501, -0.102286, -0.142843, 0.039534, -0.134804, 0.184036, 0.036041, 0.195318, -0.067771, 0.150501, -0.17366, -0.179189, -0.193538, -0.014239, 0.04869, 0.082466, 0.040088, 0.093548, -0.024132, 0.055712, 0.165902, 0.126293, 0.174928, -0.007882, -0.295691, -0.049747, -0.091091, 0.241505, 0.053688], [0.010781, -0.096424, -0.087915, -0.184199, 0.180147, -0.003265, -0.011167, -0.110931, -0.134897, -0.332965, -0.263028, 0.201921, -0.085913, -0.284017, -0.186908, -0.34845, -0.115993, -0.234039, 0.087186, -0.048466, -0.112005, 0.025074, 0.019017, -0.066348, -0.081942, -0.223955, -0.186242, -0.1963, -0.200718, 0.10536, -0.220252, -0.003455, -0.032343, -0.149033, 0.129355, 0.122611, 0.025294, -0.238603, -0.228678, 0.122267, -0.066661, 0.047786, -0.189817, 0.089541, 0.098488, -0.05374, 0.350228, 0.196384, -0.060769, 0.091757, -0.166293, -0.030734, 0.066553, -0.083569, 0.202313, -0.092596, -0.170071, -0.058144, -0.045786, 0.215398, -0.149493, -0.004601, -0.112928, -0.139757], [-0.077339, -0.200221, 0.210584, -0.179827, -0.088964, -0.12446, 0.065702, 0.062262, 0.261596, -0.423998, -0.415581, -0.305477, -0.042374, 0.030691, 0.372816, -0.145025, 0.017754, -0.311327, -0.038731, -0.230406, 0.297693, -0.203552, 0.007376, -0.431921, 0.210338, -0.276967, 0.187407, -0.357276, 0.354515, -0.11171, 0.397534, 0.116536, 0.156197, -0.317941, -0.029968, -0.067507, -0.211951, -0.140719, -0.141091, 0.184654, 0.175277, -0.048523, -0.069807, -0.047388, 0.069783, -0.006073, 0.113135, -0.097164, 0.005417, -0.269034, -0.208267, -0.029999, 0.15324, -0.048412, -0.10837, -0.301314, 0.497445, 0.147053, -0.152702, 0.021919, -0.080531, -0.117266, -0.150885, -0.237721], [-0.07939, 0.08458, 0.168441, 0.007725, -0.032872, 0.453996, 0.135171, 0.127257, -0.094368, 0.380675, 0.230094, -0.084633, 0.097585, 0.23505, 0.04958, 0.209929, 0.021504, 0.152232, 0.046184, 0.018424, 0.067105, 0.118355, 0.063052, 0.369183, 0.218169, 0.122708, 0.095135, 0.263308, -0.035227, -0.173608, 0.020843, -0.014581, 0.190889, 0.190616, 0.129081, 0.016474, 0.174735, 0.126016, -0.031495, 0.223521, 0.264992, -0.00108, 0.13486, 0.051018, -0.110137, 0.123324, 0.015224, 0.025525, 0.066818, 0.160851, 0.212537, -0.13818, 0.018915, -0.229653, 0.032898, 0.228799, 0.119236, 0.118493, 0.04361, 0.249216, 0.038818, 0.03493, 0.363696, 0.056403], [0.036356, -0.04844, -0.018206, 0.255455, -0.078649, 0.084164, 0.162323, -0.119124, -0.306304, 0.174938, -0.046368, -0.043642, 0.099934, 0.078317, 0.113353, 0.247041, 0.058823, 0.072645, 0.028775, 0.037229, -0.084755, 0.289585, 0.078116, 0.006655, -0.040834, -0.018387, -0.153103, 0.124326, -0.164715, -0.095178, -0.096647, 0.087987, 0.08358, 0.183892, 0.072405, 0.049793, -0.092579, 0.133882, -0.264306, -0.152813, 0.197483, -0.2044, 0.159633, 0.246548, 0.158814, 0.029399, 0.014531, -0.016835, 0.029931, 0.052099, 0.025608, 0.246272, -0.037338, -0.077228, -0.242474, 0.017521, 0.027144, -0.075691, 0.247305, 0.329025, 0.167444, 0.082382, 0.121766, -0.043353], [-0.009514, 0.142032, 0.092873, -0.001441, 0.248151, -0.101626, -0.026326, 0.059023, -0.079476, -0.016964, -0.112798, 0.238982, -0.085656, 0.046972, 0.081103, 0.094497, 0.158683, -0.111126, 0.201476, 0.147548, -0.004079, -0.060111, 0.0106, -0.027659, 0.146045, -0.00599, -0.103723, -0.045987, 0.055203, -0.100284, -0.003291, -0.100872, -0.089165, -0.193416, -0.218228, 0.375567, -0.015164, 0.137133, 0.086783, 0.081461, 0.146447, -0.169431, -0.005022, 0.110397, -0.132364, 0.039718, 0.015373, 0.257432, -0.050596, -0.029471, 0.105063, -0.082085, 0.102098, 0.042464, 0.084267, 0.174074, 0.089146, 0.116477, -0.000731, 0.303574, -0.180704, 0.016712, 0.10252, -0.040038], [0.127061, 0.254857, -0.035984, 0.004453, 0.127642, -0.625151, 0.108566, -0.366358, -0.080702, -0.083453, -0.020795, 0.180892, 0.146497, 0.248406, -0.073279, 0.055446, 0.07186, 0.054559, -0.042231, -0.013528, -0.136009, -0.124926, 0.261861, -0.027349, 0.226788, 0.034326, 0.082024, 0.060933, -0.205586, 0.164833, 0.071511, 0.013319, -0.022496, 0.031476, -0.198804, 0.051996, 0.27281, 0.101203, -0.284769, -0.039873, 0.159127, -0.112555, 0.027811, 0.177331, -0.025009, -0.277457, 0.089685, 0.123704, 0.068674, -0.219412, -0.130325, -0.019773, 0.05061, 0.218023, 0.100382, -0.088858, -0.067693, 0.170129, 0.047647, -0.215259, 0.100423, 0.014196, -0.113223, -0.265961], [0.167146, 0.155093, 0.268312, 0.070327, -0.088991, -0.024791, -0.014696, -0.277843, 0.25519, 0.021343, 0.054924, -0.103096, 0.240246, 0.208026, 0.058663, 0.059846, 0.049051, -0.085102, 0.079382, 0.024116, -0.148417, 0.130382, -0.177372, 0.087159, -0.028446, -0.152163, -0.098156, -0.075041, -0.015597, -0.12425, 0.426031, 0.01072, 0.044922, -0.160371, -0.048829, -0.002257, 0.059664, -0.093167, -0.106624, -0.226194, 0.013889, -0.033777, -0.038956, 0.06759, 0.059788, -0.281471, -0.033854, -0.124663, 0.2456, -0.101087, 0.120332, 0.076054, -0.056331, 0.183602, -0.091652, -0.040023, 0.457352, -0.105123, 0.167497, -0.035914, 0.242729, 0.208874, 0.15212, -0.100672], [-0.171109, 0.208049, -0.04404, 0.075737, -0.233349, 0.072507, 0.031643, -0.19147, -0.065752, -0.107245, -0.015533, 0.004798, -0.03734, -0.13623, -0.136171, -0.039886, -0.036975, 0.21677, -0.13642, 0.006821, 0.174783, 0.080953, 0.196708, 0.08639, -0.045766, -0.039758, 0.180212, 0.133833, -0.093794, -0.052179, 0.016058, -0.165032, -0.135348, 0.037061, 0.026147, -0.06606, -0.089518, 0.142984, 0.202821, 0.053366, -0.04417, -0.023498, 0.089579, -0.002417, 0.027005, 0.193117, -0.094883, -0.030316, -0.132331, -0.020659, 0.191063, 0.005057, -0.194658, -0.059364, -0.046334, -0.015398, -0.143055, -0.163167, 0.046587, 0.347274, -0.107556, 0.112734, 0.284074, -0.118312], [0.082307, 0.104176, -0.014666, 0.367168, -0.366952, -0.024562, -0.036225, -0.051798, 0.074323, 0.002332, 0.082846, 0.119612, 0.009984, -0.060932, 0.158739, 0.006901, -0.008336, 0.236988, 0.03197, -0.091244, 0.098115, 0.136897, -0.220746, 0.306197, 0.068693, 0.236242, -0.048753, -0.059031, -0.156201, -0.112032, 0.13157, 0.101229, -0.05593, 0.134967, 0.051428, 0.242792, -0.031787, 0.305178, 0.278318, -0.146803, -0.004488, -0.335538, 0.108681, 0.02928, -0.032864, -0.056146, 0.042392, -0.144356, 0.004838, 0.066371, 0.036154, 0.269122, 0.189149, -0.073182, -0.093068, 0.206141, 0.109615, -0.241227, 0.168984, 0.176028, 0.049303, -0.003996, 0.124089, 0.219691], [0.115086, -0.051404, 0.011491, -0.153133, 0.281631, 0.00933, -0.038719, -0.234515, 0.021486, 0.083084, -0.179499, 0.13085, -0.218589, 0.156402, 0.002026, -0.11971, 0.03444, -0.115737, 0.209252, 0.083705, -0.099904, 0.035247, 0.05998, -0.08465, 0.172187, -0.205695, -0.171057, 0.135803, -0.214287, 0.135167, -0.135771, 0.175629, 0.089276, -0.170116, 0.206686, 0.346417, 0.02141, -0.089093, 0.053697, 0.174315, 0.166003, -0.00699, 0.10377, 0.206782, 0.277176, -0.032987, -0.016728, 0.139456, -0.029684, -0.015964, -0.245053, 0.199441, -0.102702, 0.080217, 0.209085, -0.048139, -0.02497, 0.244264, -0.159568, 0.339177, -0.247285, 0.006453, -0.044029, -0.144714], [0.243584, -0.180652, -0.011085, -0.371636, 0.106707, -0.342292, -0.299255, -0.094879, -0.023596, 0.03038, -0.190769, 0.277622, -0.199198, -0.456669, -0.059806, -0.370923, -0.090812, -0.08925, 0.001102, -0.063377, -0.066063, -0.198557, -0.134164, 0.003245, -0.270174, -0.140585, -0.108852, 0.132358, 0.088556, -0.131015, 0.062843, 0.059851, -0.316058, -0.099832, 0.011114, 0.20092, -0.014117, -0.362563, 0.016855, -0.042241, -0.053062, 0.158617, -0.581306, 0.035236, -0.034872, -0.181324, 0.235593, 0.074625, -0.349723, 0.033206, -0.263663, -0.076355, -0.024082, 0.128784, 0.154498, 0.045165, -0.271171, -0.167175, 0.079493, 0.011874, -0.021193, -0.125139, -0.412147, 0.022987], [-0.036842, -0.582079, -0.189715, 0.176416, -0.057319, -0.117262, -0.197069, -0.099439, 0.009237, 0.114742, 0.012129, 0.026876, -0.141424, -0.156065, -0.123899, 0.113594, -0.088786, -0.023015, -0.321273, -0.267372, -0.139874, 0.071239, 0.138012, -0.044853, -0.108514, 0.155366, -0.063413, -0.232282, -0.07259, -0.139078, -0.099423, 0.029865, -0.102712, -0.180957, 0.101575, 0.002031, -0.167983, 0.03842, -0.066441, -0.093584, -0.130067, -0.044073, -0.103776, -0.113511, -0.052355, -0.019869, -0.006354, -0.204697, 0.093512, 0.065762, -0.11468, -0.236593, -0.292757, -0.088806, -0.396689, -0.0837, -0.074825, -0.177039, 0.006029, -0.028262, -0.003722, 0.186378, -0.080368, 0.004599], [-0.157665, -0.235723, -0.189345, 0.099879, -0.193402, 0.056191, 0.137982, 0.085197, 0.298721, 0.012289, 0.071935, -0.312776, -0.145823, 0.126447, 0.0442, -0.028487, 0.331844, -0.035025, -0.09187, -0.013016, 0.329023, 0.166208, 0.079537, -0.142034, -0.105271, -0.197217, 0.331401, -0.269378, 0.708837, -0.089985, -0.067124, -0.209194, 0.043451, -0.069446, 0.027274, -0.256883, -0.203791, -0.070888, 0.05333, -0.074773, 0.081752, 0.121554, 0.027741, -0.229852, -0.112124, -0.174302, -0.11316, 0.018983, -0.089663, -0.068894, 0.265157, -0.114022, 0.053331, -0.062264, -0.310736, -0.099897, 0.12526, -0.316188, -0.257116, 0.150525, -0.02768, 0.147822, 0.371295, -0.0773]], [0.175774, -0.080082, -0.107819, 0.144798, 0.050536, -0.187391, -0.221912, -0.027429, 0.13151, -0.031328, -0.109782, 0.035346, -0.039603, -0.232495, -0.127164, -0.200595, 0.022946, -0.118959, -0.12677, -0.128723, -0.207399, 0.01507, 0.07998, -0.099275, -0.204578, 0.046637, -0.199002, -0.129059, -0.120352, 0.111981, -0.187691, 0.082895, -0.095413, -0.089459, 0.147953, -0.076905, -0.157019, 0.041636, -0.14007, -0.231182, -0.238554, 0.159535, -0.050334, -0.194, -0.093113, -0.245149, 0.050697, -0.098369, -0.22971, -0.057185, -0.155709, 0.079778, 0.068929, 0.183992, -0.056383, -0.205702, -0.050225, -0.105937, 0.233623, -0.192551, 0.090831, -0.163616, -0.080776, 0.106107]),
    ([[0.049479, -0.026473, -0.063836, 0.199603, -0.016952, -0.326874, 0.093628, -0.088923, 0.036585, -0.092827, 0.074276, -0.103769, -0.378565, 0.12751, -0.060188, -0.178113, 0.058191, -0.113215, -0.110916, 0.102991, -0.054132, -0.090642, -0.278454, 0.172674, 0.094739, -0.024905, 0.104483, 0.03613, 0.017096, 0.104311, -0.109848, 0.046985], [-0.23756, 0.071266, 0.076269, 0.028193, 0.201634, -0.12534, 0.118651, -0.114393, 0.034117, 0.139696, 0.17371, -0.013552, -0.125342, 0.108992, -0.121565, -0.034096, 0.121398, -0.169741, 0.149679, 0.201362, -0.041339, 0.02319, -0.042455, 0.15328, 0.122222, -0.169928, 0.246406, 0.010325, -0.226692, 0.101953, -0.083923, 0.045255], [0.142353, 0.288973, 0.08389, 0.186639, -0.049286, 0.036759, -0.05382, 0.086001, 0.317625, 0.08068, 0.074772, -0.112013, -0.399877, -0.056852, -0.100375, 0.054808, -0.018652, 0.018218, 0.102742, 0.417111, -0.113782, 0.118489, -0.024815, 0.16878, 0.256246, -0.107773, 0.070199, -0.05657, -0.102055, -0.011019, 0.258135, -0.06863], [0.087256, -0.031638, -0.034619, -0.084039, -0.014427, -0.033664, 0.035667, 0.047956, -0.139107, -0.075018, -0.147933, 0.053443, -0.07594, -0.024918, -0.024172, 0.135133, -0.111342, 0.017356, 0.157313, -0.083188, -0.053094, 0.098565, 0.049033, -0.095997, -0.067483, 0.087502, -0.010108, 0.035186, -0.2715, 0.139045, -0.141829, 0.07653], [-0.013701, 0.038987, 0.069049, -0.02813, -0.026763, 0.077395, -0.03442, 0.087856, -0.018607, 0.09669, 0.115787, 0.01381, -0.217644, 0.100801, -0.03143, -0.023683, 0.144007, -0.027263, -0.086004, 0.036133, 0.01162, -0.094507, -0.045837, 0.187177, -0.018678, -0.087572, -0.008395, 0.076373, -0.525983, -0.020723, -0.044873, -0.048679], [0.238108, -0.131143, -0.126975, -0.053631, 0.025375, 0.185637, -0.237607, -0.064946, 0.066519, -0.132366, -0.018401, -0.088472, 0.058242, 0.077407, 0.061785, 0.153617, 0.108658, -0.002987, -0.025075, -0.184484, 0.148684, 0.044126, -0.013039, -0.191911, 0.012763, 0.072721, -0.13988, -0.10553, -0.128837, -0.049429, -0.11824, 0.224656], [-0.161618, 0.033027, -0.083605, 0.075931, 0.002679, 0.010266, -0.035186, 0.015852, 0.061659, 0.011068, 0.044585, 0.110964, 0.01395, 0.016424, 0.002294, -0.000127, 0.024593, -0.167134, 0.220581, -0.03146, 0.117699, 0.02233, 0.115077, 0.180512, 0.070805, 0.148894, -0.012732, 0.000677, -0.022991, 0.037651, -0.047087, -0.000198], [-0.068323, -0.055029, 0.065493, -0.154738, -0.09193, -0.071842, -0.004731, 0.050488, -0.139481, -0.086366, 0.064553, 0.038879, 0.098247, -0.060098, 0.02346, -0.03784, 0.014056, 0.055947, -0.190347, -0.200825, -0.01089, -0.08914, -0.003425, -0.014607, -0.005334, -0.184096, -0.019443, -0.059863, 0.06933, 0.011725, 0.044479, 0.170049], [0.02606, -0.173613, -0.09205, -0.044116, -0.04018, -0.123283, -0.127149, -0.086286, -0.048145, 0.081905, -0.07655, 0.116644, -0.216329, 0.123534, 0.075371, 0.087223, 0.204133, 0.045029, 0.096297, -0.274787, 0.013295, 0.013842, -0.002615, -0.158071, -0.026887, 0.042465, -0.010086, 0.121889, -0.031866, -0.046693, -0.230166, -0.090646], [0.070059, -0.005079, -0.15093, -0.151043, -0.155578, 0.007877, 0.114074, 0.0308, 0.018909, -0.026163, 0.095824, -0.049533, 0.147353, -0.049811, -0.147078, -0.04554, -0.135414, 0.109859, -0.012705, -0.030922, -0.031515, 0.353391, 0.095725, -0.095241, -0.01777, 0.076944, 0.146897, 0.162949, -0.22228, -0.070091, -0.054545, 0.122712], [0.115137, -0.1333, -0.050319, -0.078941, 0.011497, 0.054513, 0.013774, 0.127443, -0.195165, 0.009642, 0.096429, -0.046962, -0.04951, -0.00536, 0.054275, 0.016095, 0.09016, 0.078218, 0.003249, -0.073395, 0.118823, -0.006275, 0.095351, 0.028713, 0.072647, 0.07743, -0.000709, 0.00176, -0.257178, -0.078213, -0.054383, -0.284897], [0.154645, 0.010019, -0.093472, 0.185165, -0.063041, 0.127047, 0.129869, 0.019265, -0.008439, 0.014417, 0.050737, -0.155893, 0.101159, 0.024193, 0.019246, 0.141441, -0.010442, 0.143675, 0.018198, 0.085443, 0.039222, 0.215491, 0.101615, 0.153521, 0.070194, 0.021187, 0.065618, 0.123421, -0.510179, -0.056546, 0.005722, -0.179838], [-0.014198, -0.058478, 0.119383, -0.027818, 0.036672, -0.299552, 0.019308, -0.214566, 0.039499, 0.030002, 0.144913, 0.058459, 0.009027, -0.042181, 0.002248, -0.021007, -0.095878, 0.022329, -0.395071, 0.070981, -0.038744, -0.024362, -0.051717, 0.116025, 0.066862, 0.119701, -0.04729, 0.097491, -0.201844, -0.025126, 0.053316, -0.086407], [0.076575, 0.195414, -0.069544, -0.040017, -0.05945, 0.082705, 0.040443, -0.032143, -0.332883, -0.049921, 0.099911, -0.084211, 0.054672, -0.143173, -0.10486, -0.056679, -0.123203, 0.01959, 0.145495, -0.133408, -0.053805, -0.27033, 0.061994, 0.161111, -0.093318, -0.066484, 0.094661, -0.179729, -0.030448, -0.073184, 0.151027, -0.089662], [-0.015827, -0.064875, -0.019673, -0.046827, -0.103759, 0.251246, 0.068195, 0.2085, 0.103176, -0.117847, -0.012797, 0.077855, 0.178795, -0.046316, -0.058236, 0.011535, 0.118097, 0.014449, 0.215872, 0.055887, 0.103623, 0.02994, 0.152011, -0.092707, 0.126663, -0.024592, 0.043744, 0.017277, 0.154665, 0.008569, -0.117227, 0.047038], [0.134933, 0.0331, -0.077042, 0.015917, -0.097665, 0.122707, 0.071623, 0.101715, 0.08475, -0.031009, -0.119765, -0.050276, 0.059085, 0.0223, 0.087208, 0.134, -0.047658, 0.090952, 0.127262, -0.004938, 0.063383, -0.033901, 0.153749, 0.078542, -0.149985, 0.116881, -0.132498, 0.031392, -0.074298, -0.006858, -0.130215, -0.104125], [-0.025169, 0.209595, 0.013376, 0.14257, 0.00879, -0.028156, 0.012563, 0.00458, -0.105808, -0.095558, 0.050833, 0.090948, 0.084978, -0.143721, -0.090793, 0.128647, -0.026428, -0.055002, 0.032347, -0.093452, -0.073605, -0.533576, 0.114363, -0.014336, -0.293825, 0.17564, 0.072166, -0.119738, 0.007804, -0.181493, 0.160765, -0.253217], [0.118803, -0.115422, -0.135867, 0.000478, 0.065071, 0.124851, -0.084973, -0.068271, -0.248029, -0.081723, -0.009275, -0.0963, 0.062762, 0.08746, -0.09724, 0.086069, 0.153573, 0.010072, 0.114059, -0.002503, -0.095856, -0.070415, 0.075658, -0.046668, -0.134465, 0.06531, 0.112192, 0.022566, 0.130008, 0.042675, -0.018839, 0.009772], [-0.036216, 0.010189, 0.175066, 0.041981, -0.071858, -0.015145, 0.063561, 0.04898, 0.004417, 0.069572, -0.093892, -0.066286, 0.015665, -0.068429, -0.022826, 0.152705, 0.004065, 0.026224, 0.047659, 0.235123, 0.10774, 0.14711, -0.057386, -0.042171, 0.111569, 0.123391, 0.041887, 0.02148, 0.348423, -0.158407, -0.137206, -0.116088], [0.035364, 0.066886, 0.136096, 0.112451, 0.137918, 0.196082, -0.125192, -0.057874, 0.2136, 0.149481, -0.073905, -0.006616, 0.070881, 0.116916, 0.004022, 0.125216, 0.134034, -0.022335, 0.144085, 0.266848, 0.169718, -0.05151, 0.127645, 0.126318, 0.232146, -0.002486, -0.071544, 0.080512, 0.082117, -0.135946, 0.084192, 0.047358], [-0.105828, 0.134943, -0.135004, 0.092215, 0.041464, -0.039238, -0.043642, -0.082702, -0.048623, 0.021803, -0.12598, 0.161818, -0.221254, -0.256655, -0.012164, -0.162974, -0.031327, -0.225445, -0.121108, -0.123823, 0.062507, -0.130615, -0.166958, -0.007273, -0.247872, 0.030346, 0.075941, 0.054715, -0.167217, 0.117201, 0.095646, 0.165103], [0.025126, -0.142498, -0.130002, -0.180029, -0.156909, -0.059658, -0.035684, -0.078091, -0.221562, -0.180915, 0.060224, -0.173517, 0.051125, -0.120513, -0.044616, -0.034516, -0.237251, 0.098557, 0.014714, -0.251678, -0.070739, -0.01719, 0.168045, -0.061949, 0.00516, -0.037118, -0.044527, -0.140196, -0.010179, -0.308084, 0.020105, 0.081007], [-0.021859, -0.08362, -0.066405, -0.286832, -0.114323, -0.008629, 0.024378, -0.077107, -0.058632, -0.132402, 0.01773, 0.048837, -0.150944, -0.093401, 0.110098, 0.079499, -0.135114, 0.102098, 0.050975, 0.051665, 0.018696, 0.112247, 0.170902, 0.026303, 0.053656, 0.090806, 0.044092, 0.07017, -0.270213, -0.077791, 0.002825, 0.037373], [-0.070938, -0.134338, -0.089527, -0.018564, -0.163232, 0.100659, 0.074883, 0.100318, 0.234117, -0.082748, 0.0995, -0.003251, 0.168214, 0.076472, 0.08668, 0.084147, 0.067148, 0.117356, 0.180265, 0.085997, 0.188926, 0.082576, 0.04717, 0.002626, 0.205644, 0.065798, -0.073065, -0.04772, -0.286871, -0.078088, -0.118466, -0.151504], [-0.001308, 0.056732, 0.156788, 0.067938, -0.075904, 0.010562, -0.006119, -0.09291, 0.083097, 0.116392, 0.159399, -0.055719, 0.02425, -0.065042, -0.05219, -0.17199, 0.012944, -0.154544, -0.123977, 0.204664, 0.104824, 0.110961, 0.070531, 0.169276, 0.084643, 0.115988, -0.041774, 0.073199, -0.080309, -0.011874, 0.087355, 0.263932], [0.047187, -0.073077, -0.179875, -0.031075, 0.147238, 0.135278, -0.038348, 0.141139, -0.098852, -0.109072, 0.085239, -0.050055, 0.023633, -0.1776, -0.116474, 0.159297, -0.232222, 0.104477, 0.045081, 0.052069, -0.069742, -0.216866, 0.080427, -0.01564, -0.184199, 0.105952, 0.07602, -0.024397, -0.294113, -0.119866, 0.057918, 0.038844], [0.093549, -0.246907, -0.03697, -0.085512, 0.192338, -0.127237, -0.135003, 0.258659, -0.092611, 0.060684, -0.161756, 0.059414, -0.252247, -0.112193, -0.192585, -0.146653, -0.060249, -0.003451, -0.003745, -0.2408, 0.031725, -0.108294, -0.153501, -0.116517, -0.233466, 0.158703, -0.021472, -0.096767, -0.041172, 0.115852, -0.104584, -0.20458], [0.024247, -0.109586, -0.018202, 0.049069, -0.075596, -0.056549, 0.080637, 0.100257, 0.199188, 0.013884, 0.120271, -0.099222, 0.170235, 0.081591, -0.021385, 0.190703, 0.052712, 0.127536, 0.094611, 0.303443, 0.05846, 0.079275, 0.089945, 0.139412, 0.285219, 0.008431, -0.037698, 0.040515, -0.159669, -0.038583, 0.006042, 0.1033], [0.03217, 0.018275, -0.272071, -0.631455, -0.006444, 0.03135, 0.01424, 0.05718, 0.061835, 0.088838, -0.002443, 0.148315, -0.084495, -0.194492, -0.204271, -0.068605, -0.041408, -0.08241, 0.044476, -0.436181, -0.119532, -0.084021, -0.030353, -0.135715, -0.111762, 0.052592, 0.022981, 0.038057, 0.14813, -0.151633, -0.016784, 0.154065], [0.079096, -0.086372, 0.103814, 0.053695, -0.139084, -0.113324, -0.080741, 0.169479, 0.144628, 0.068199, 0.087908, -0.025375, -0.094454, 0.071561, 0.096415, -0.023302, 0.0733, 0.091902, 0.169471, -0.080889, -0.039812, 0.070279, -0.190306, -0.054093, 0.079272, -0.033971, 0.096111, 0.080085, 0.212562, -0.122869, -0.063034, -0.131861], [-0.041562, 0.071513, 0.063367, -0.021024, -0.024373, -0.118962, -0.10263, -0.13832, 0.123019, 0.041276, 0.171765, -0.029983, -0.336732, -0.156442, 0.05331, -0.151703, -0.059657, 0.060467, -0.115527, 0.152856, -0.201472, -0.07632, -0.188415, 0.081793, 0.005488, -0.090073, 0.040513, -0.00859, -0.295745, -0.181034, 0.155322, 0.001736], [-0.103068, 0.127758, 0.071435, 0.101998, 0.029897, 0.014771, 0.083874, -0.084986, 0.123846, 0.048572, -0.08213, 0.043939, -0.054676, 0.028044, 0.102737, 0.019097, -0.081892, -0.026444, -0.105999, 0.059982, 0.08523, 0.141503, -0.089655, -0.026759, 0.07679, -0.088829, 0.102044, 0.153837, -0.124787, -0.111713, -0.033017, 0.007596], [0.104935, 0.113942, 0.019045, -0.278066, -0.085299, 0.195479, 0.010522, 0.068603, 0.058252, -0.060158, 0.105813, 0.141411, 0.058121, 0.112703, -0.040758, 0.052264, 0.064748, 0.195988, 0.447306, 0.064238, -0.079667, 0.134783, 0.016298, -0.072867, -0.034458, -0.009244, -0.000619, -0.08631, 0.182158, -0.061867, 0.063974, 0.009343], [-0.053829, -0.22364, -0.065236, -0.119143, 0.009924, 0.076178, 0.072254, 0.213452, -0.013223, -0.035069, -0.026416, 0.004783, 0.274016, -0.050455, -0.02726, 0.169108, -0.128621, 0.158125, 0.136841, 0.115033, 0.09743, 0.118568, 0.177435, -0.027011, -0.139019, 0.284309, 0.053303, -0.059028, 0.050601, -0.103916, -0.253705, 0.167859], [-0.004429, 0.026031, 0.017919, 0.071063, -0.144862, -0.051531, 0.027209, -0.104788, -0.048607, -0.024762, -0.047759, 0.028776, -0.280149, 0.040882, -0.008368, 0.047964, -0.01909, -0.127984, -0.092394, -0.115618, -0.035769, -0.117366, -0.0384, -0.06495, -0.062481, -0.132483, -0.091579, -0.074067, 0.064014, -0.021946, -0.012664, 0.124971], [-0.147612, 0.061979, 0.038795, 0.016308, -0.12726, -0.002857, 0.099128, 0.002028, 0.099799, 0.029924, -0.121869, -0.218946, 0.253991, 0.111327, -0.135841, 0.041909, 0.126229, 0.026598, -0.028435, -0.042268, -0.052229, 0.232626, -0.028818, 0.068567, -0.012134, -0.176268, -0.030636, -0.030471, -0.288346, -0.076437, 0.019312, -0.178057], [-0.109646, -0.084217, -0.001418, 0.034436, 0.13222, 0.186463, 0.115775, 0.107733, 0.160114, 0.023802, 0.050038, 0.016925, -0.043547, 0.024395, 0.101209, 0.077841, -0.057099, -0.080354, 0.104575, 0.15935, -0.056029, 0.124886, 0.04111, 0.011067, 0.095498, -0.06133, -0.046936, 0.089776, -0.174703, -0.061836, 0.033441, -0.15585], [-0.002227, -0.158562, -0.162693, -0.015105, -0.06835, 0.054364, -0.150306, 0.137426, -0.025428, 0.123191, 0.091989, 0.114932, -0.033568, 0.012875, 0.066929, 0.113181, -0.224627, 0.112192, 0.03947, 0.078992, -0.105713, 0.059018, 0.029583, -0.085281, -0.16256, 0.026418, -0.001334, -0.055791, 0.020133, -0.00858, -0.017951, -0.193023], [0.103891, -0.122239, -0.07234, 0.169337, 0.120273, 0.003497, 0.112192, -0.166402, -0.005391, -0.083709, -0.090823, -0.178348, -0.082871, 0.046946, 0.026114, 0.000958, -0.02902, -0.044043, -0.407834, -0.067107, -0.094251, 0.02162, -0.100784, -0.100036, -0.066294, 0.099319, -0.075354, -0.099391, 0.125211, -0.145027, -0.144546, -0.292127], [0.083435, 0.107068, 0.115596, 0.180638, 0.041793, -0.010126, -0.178809, 0.044176, -0.005707, -0.060023, -0.139407, -0.326677, 0.043571, -0.132778, 0.09702, -0.010031, -0.004121, -0.017962, 0.100865, 0.052655, 0.055662, -0.37011, -0.087109, 0.142638, -0.146643, -0.07053, -0.033691, -0.063781, 0.058663, -0.129526, 0.213831, 0.075599], [0.024245, 0.061083, -0.056412, -0.290273, 0.007764, -0.102293, -0.063704, 0.012339, 0.145673, 0.023016, -0.088878, -0.065185, 0.093007, -0.108847, -0.123685, -0.094265, -0.077883, -0.094415, -0.323902, 0.065254, 0.102882, 0.049179, -0.081856, 0.160529, -0.038914, 0.151428, 0.043219, 0.119137, -0.223371, 0.01109, 0.025232, 0.204645], [0.103856, 0.082766, 0.009484, 0.060362, -0.129659, -0.169919, 0.083723, -0.033536, -0.201569, -0.081341, 0.006074, -0.086011, -0.296308, -0.099597, -0.120774, -0.115119, -0.023435, -0.021652, -0.164316, -0.144931, 0.071622, 0.028548, -0.25614, -0.023872, -0.239328, -0.173031, 0.040807, 0.044322, -0.158593, -0.073591, -0.1354, -0.079595], [0.024563, 0.038122, 0.08212, -0.075654, -0.000602, 0.175137, 0.070875, 0.18712, 0.188739, 0.00756, -0.064117, -0.067926, -0.066349, 0.093822, 0.055123, 0.069968, 0.062779, 0.129319, 0.075338, 0.032828, 0.011908, 0.118387, 0.108885, -0.023927, 0.133383, 0.147779, -0.111466, -0.064253, -0.274084, -0.093988, -0.067497, -0.223655], [0.058577, 0.105978, 0.064854, 0.13704, 0.157516, 0.139351, -0.008989, 0.054777, 0.162316, 0.071485, -0.138065, -0.13177, 0.436641, 0.040331, 0.072419, 0.115085, -0.15967, -0.016218, -0.134879, 0.05472, -0.22326, -0.037022, 0.179946, 0.137261, 0.095622, 0.0868, 0.066703, 0.085658, -0.001458, 0.014139, -0.010023, -0.082149], [0.100472, 0.106373, -0.05202, -0.006936, -0.075384, -0.019412, 0.124292, -0.017709, 0.100542, -0.038581, -0.070872, -0.022348, -0.116937, -0.07339, 0.057049, 0.036999, 0.077931, -0.210576, -0.079791, 0.034904, -0.01732, 0.095115, -0.059892, -0.032118, 0.053362, -0.128125, -0.012344, 0.079078, 0.175227, 0.028476, 0.081708, -0.015467], [0.251631, -0.00446, 0.1301, -0.01741, 0.027891, 0.09041, 0.015891, 0.029549, -0.087484, -0.062287, 0.023201, -0.13375, 0.217979, -0.0632, 0.015544, 0.211673, 0.058525, 0.155575, 0.029591, -0.154138, -0.129588, 0.000614, -0.085969, -0.174929, -0.021317, 0.007899, 0.068537, -0.185576, 0.088261, 0.043246, -0.093333, -0.066284], [-0.210387, 0.108411, -0.102169, 0.188733, 0.001459, 0.098088, 0.124965, 0.204572, -0.03662, 0.100805, -0.092688, 0.011874, 0.190375, 0.034417, 0.047269, 0.052505, -0.091747, -0.072608, -0.142357, 0.024076, -0.163813, 0.010733, -0.06496, -0.067071, -0.021939, -0.008482, -0.036122, 0.110169, 0.114292, -0.137394, 0.106641, -0.164484], [0.014279, -0.096996, -0.020173, 0.168751, -0.052826, -0.172515, -0.022542, 0.040016, -0.072561, 0.11738, 0.118995, -0.129838, -0.237813, 0.140614, 0.104587, -0.122488, -0.042854, 0.082807, -0.104336, 0.098506, -0.090069, -0.030659, 0.083645, 0.078772, 0.141913, 0.169314, 0.098915, 0.016555, -0.1162, -0.023455, 0.022539, 0.10395], [-0.190765, 0.032852, 0.090846, -0.117816, 0.104485, -0.419592, 0.143821, -0.156782, 0.029974, -0.071333, 0.024617, 0.156875, -0.108751, 0.090725, -0.006888, -0.119733, 0.159513, -0.037916, -0.321991, 0.219836, 0.20538, 0.034153, -0.021694, -0.02363, 0.063177, -0.031016, -0.060248, -0.072406, 0.071755, 0.11885, 0.122158, 0.03363], [-0.002168, 0.136217, 0.123111, 0.037117, 0.055973, 0.022686, 0.037808, -0.027595, -0.183836, -0.032139, 0.00298, -0.082308, 8.7e-05, -0.180685, -0.085116, 0.149021, -0.005279, 0.104183, -0.044085, -0.339215, -0.095076, -0.030017, 0.152346, 0.082502, -0.031703, 0.038066, -0.088187, 0.022813, -0.001867, -0.174023, 0.103432, -0.152975], [0.121031, -0.040953, 0.059652, -0.054344, 0.058949, -0.143744, 0.069291, 0.198435, -0.055643, -0.056031, -0.148466, -0.105504, -0.002497, -0.0652, -0.106474, -0.063542, -0.129466, 0.034449, -0.02702, 0.093742, -0.201214, -0.13119, -0.128945, -0.026246, 0.095122, 0.16351, -0.023777, -0.018347, 0.074007, -0.029632, -0.092852, -0.371007], [-0.070205, -0.154247, 0.02959, 0.020677, 0.095143, -0.040656, -0.087652, 0.00506, -0.164488, 0.068377, -0.087367, -0.077587, -0.04519, -0.056656, 0.089733, -0.057331, -0.296231, -0.103752, 0.050039, -0.283316, -0.1459, -0.503334, -0.009398, 0.046884, -0.317177, 0.065037, -0.014152, -0.197197, 0.084501, 0.032498, 0.107276, 0.099499], [-0.155923, -0.092435, 0.133682, -0.206813, -0.238504, -0.229409, 0.009275, -0.212071, 0.007326, -0.049504, 0.04143, -0.141745, -0.333709, 0.061246, 0.025313, -0.02173, -0.070143, -0.164611, -0.196184, 0.044578, 0.071971, 0.056337, -0.036524, -0.024202, 0.075742, 0.056024, 0.007232, 0.019167, 0.069707, -0.025382, 0.02679, 0.006078], [-0.072131, -0.024871, -0.078113, -0.060512, -0.086217, -0.142375, 0.023904, -0.041088, 0.0925, 0.126635, -0.017675, 0.006526, -0.061762, 0.107852, -0.099484, -0.102715, 0.092808, -0.17625, -0.093558, 0.070699, 0.02019, 0.037715, 0.088891, 0.048054, 6.8e-05, -0.075255, 0.111427, 0.140536, -0.033666, -0.138814, 0.07393, 0.079977], [0.012367, -0.085191, 0.139912, 0.150922, 0.059397, 0.06867, 0.024597, 0.114128, -0.074259, 0.023903, 0.07547, -0.128146, -0.07443, -0.01615, -0.096601, 0.057536, 0.098595, 0.157528, 0.075793, 0.115618, -0.152817, 0.107527, -0.180091, -0.028889, -0.086418, 0.007136, -0.015849, 0.043908, 0.310808, 0.017086, -0.022913, 0.049077], [0.086337, 0.039027, -0.04312, -0.114249, -0.011996, 0.135241, 0.016144, 0.20539, 0.10342, 0.102189, 0.011151, 0.102188, 0.330534, 0.119972, 0.057428, 0.124342, 0.142556, 0.134697, 0.260177, -0.069006, 0.032175, 0.07296, 0.266588, -0.142199, -0.067462, 0.065033, 0.111415, 0.026848, -0.170997, -0.087781, 0.055209, 0.086093], [-0.091407, 0.008237, -0.007026, 0.031601, 0.053379, -0.432118, 0.066214, -0.336102, -0.071738, 0.077028, 0.064121, 0.006367, -0.510168, -0.103236, -0.011371, -0.203297, -0.012442, -0.112657, -0.463088, -0.100222, 0.040516, -0.061751, -0.106693, 0.172995, 0.056058, -0.070754, 0.026596, 0.013386, -0.254404, 0.009374, -0.064772, 0.126326], [0.045201, 0.145882, -0.017206, -0.014261, 0.006835, -0.143154, 0.159972, -0.087483, 0.060639, -0.017163, 0.134718, 0.108187, 0.042898, 0.110264, -0.135318, -0.015758, 0.089298, -0.198966, -0.22061, -0.026853, 0.127094, 0.109283, -0.05662, 0.074596, 0.055809, 0.075959, -0.021833, 0.074799, -0.460005, -0.10908, 0.127004, 0.158578], [-0.127919, -0.109093, -0.126558, -0.075478, 0.089262, -0.285011, 0.115142, -0.223643, -0.102153, -0.034011, 0.082933, -0.111506, -0.195498, 0.076041, -0.061167, -0.022818, -0.114556, -0.205876, -0.201596, 0.12111, 0.120222, -0.002668, -0.078664, 0.108718, -0.109803, 0.072052, 0.061938, 0.087945, -0.119559, 0.05247, 0.032961, -0.216064], [-0.023016, 0.183469, 0.175675, 0.190726, -0.073414, 0.137156, 0.083383, -0.066238, 0.379998, 0.040933, 0.093373, -0.014394, 0.070286, 0.190023, 0.047596, 0.08596, 0.043382, 0.109877, 0.099142, 0.278082, -0.034399, 0.201551, 0.04805, 0.130063, 0.452721, 0.130014, 0.134758, 0.055611, 0.138472, 0.063656, 0.185322, 0.224237], [-0.088523, -0.023143, 0.002542, 0.024905, 0.068525, -0.238385, -0.017033, -0.217479, 0.041048, -0.05476, 0.109464, 0.060534, -0.056776, -0.081571, -0.002571, -0.109971, 0.097999, -0.052837, -0.109672, 0.054572, 0.08747, 0.055427, -0.102158, 0.092201, 0.032287, 0.207918, 0.057947, 0.118236, 0.186181, -0.07739, -0.023639, -0.165167], [-0.010587, 0.068962, -0.082252, -0.184567, 0.025747, 0.140432, -0.057106, 0.169753, -0.046633, -0.097157, -0.041593, 0.004267, 0.253787, -0.051976, -0.168941, 0.116171, 0.038071, 0.26097, 0.231554, -0.111958, 0.124385, 0.093673, 0.058832, 0.016334, 0.035369, 0.215368, -0.00862, 0.070478, -0.004128, 0.045733, -0.033199, 0.14454], [0.150033, -0.249939, -0.034718, 0.048541, 0.088502, -0.176034, -0.053157, -0.23399, -0.236624, -0.058809, 0.015611, 0.047036, 0.077696, -0.110537, -0.117284, -0.072957, -0.183433, 0.117827, -0.107285, -0.131739, -0.261535, -0.261607, 0.011664, -0.080542, -0.255003, 0.050264, 0.032308, -0.132573, -0.334772, -0.111844, -0.122416, -0.249564], [-0.005964, -0.203527, 0.155247, 0.034953, -0.091164, 0.179978, -0.123466, -0.098711, -0.185873, 0.074646, -0.145919, -0.094257, 0.072399, 0.042741, -0.012006, 0.079154, -0.045786, 0.123275, -0.101491, -0.078666, 0.054739, -0.138209, 0.214589, -0.10876, -0.183059, 0.01061, -0.038128, -0.129131, 0.138221, -0.166886, -0.117626, -0.027122]], [0.002757, -0.023149, -0.031639, -0.051091, 0.177458, -0.043908, 0.111019, -0.12407, -0.096598, -0.001584, -0.038651, -0.012928, -0.173252, 0.110287, -0.13529, 0.102969, 0.144413, 0.091253, -0.059266, -0.044584, 0.128385, 0.033744, 0.093536, 0.049272, -0.068649, -0.252853, -0.022446, 0.16137, 0.128999, -0.174547, -0.058231, -0.058787]),
    ([[0.094], [-0.084102], [-0.206055], [-0.222583], [-0.087554], [0.076997], [-0.040045], [0.176012], [-0.211064], [-0.043625], [-0.0374], [-0.022619], [0.368577], [-0.155076], [-0.016974], [0.111081], [-0.034693], [0.130138], [0.267936], [-0.17924], [-0.171334], [-0.199988], [0.16245], [-0.212673], [-0.098255], [0.048807], [-0.041552], [-0.183995], [-0.227319], [0.118449], [-0.023903], [-0.228592]], [0.134979]),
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

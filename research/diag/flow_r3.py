"""Order-flow tokens for the streaming GRU (seq_r3.py training, new token sets).
    %USERPROFILE%/torch-env/Scripts/python -X utf8 research/diag/flow_r3.py --set flow --hidden 16 --epochs 6
--set flow  : order-flow tokens only (+ dt); --set both : flow tokens concatenated with seq_r3's 13 LITE tokens.
One token per tape row = one public snapshot. Everything is what the strategy can see online in its snapshots:
  a new resting order id that appeared within public_depth ticks (side, price - previous mid, price - own touch, qty),
  a vanished order without a trade (cancel: side, price - previous mid, qty, age since it first appeared),
  the trade fields (signed volume, price - previous mid, levels swept), and the id gap (inserts never seen).
Approximations vs the online view (small): a cancel shows the order's original qty (online: remaining qty) and a far
order that drifts into the window later is not counted as a new id."""
from __future__ import annotations

import sys
import numpy as np


sys.path.insert(0, '.')
import research.diag.seq_r3 as S  # noqa: E402

DEPTH = 20
SET = 'flow'
_cache = {}


def flow_tokens(name):
    d = np.load(f'data/features/{name}.npz')
    n = len(d['ts_us'])
    ts = d['ts_us'].astype(np.int64)
    bp = d['bid_px'].astype(np.float64); ap = d['ask_px'].astype(np.float64)
    ok = (bp > 0) & (ap > 0) & (ap > bp)
    k = np.where(ok, np.arange(n), 0); k = np.maximum.accumulate(k)
    bp = bp[k]; ap = ap[k]
    mid = (bp + ap) / 2
    prev = lambda x: np.r_[x[:1], x[:-1]]
    pmid = prev(mid); pbb = prev(bp); pba = prev(ap)
    et = d['ev_type']; es = d['ev_side'].astype(np.float64); eq = d['ev_qty'].astype(np.float64); ex = d['ev_px'].astype(np.float64)
    tv = d['trade_vol'].astype(np.float64); tc = d['trade_cnt'].astype(np.float64); ltp = d['last_trade_px'].astype(np.float64)
    oid = np.load(f"data/features/flow_{name}_oid.npz")["oid"]
    assert len(oid) == n
    ins = et != 2
    base = oid[ins].min()
    t_ins = np.zeros(oid.max() - base + 1, np.int64); t_ins[oid[ins] - base] = ts[ins]
    # resting insert (limit order with volume left after its own trades) visible within DEPTH of its side's best
    rest = (et == 0) & (eq - np.abs(tv) > 0)
    own_best = np.where(es > 0, bp, ap)
    vis_ins = rest & (np.abs(ex - own_best) < DEPTH)
    rq = np.where(vis_ins, eq - np.abs(tv), 0.0)
    pown = np.where(es > 0, pbb, pba)
    vis_can = (et == 2) & (np.abs(ex - pown) < DEPTH)
    age = np.where(et == 2, (ts - t_ins[np.clip(oid - base, 0, len(t_ins) - 1)]) / 1000.0, 0.0)
    # id gap: inserts never seen (no resting view, no trade) since the last insert we did see
    seen = vis_ins | (ins & (tc > 0))
    unseen_c = np.cumsum(ins & ~seen)
    last = np.where(seen, unseen_c, 0); last = np.maximum.accumulate(last)
    gap = np.where(seen, unseen_c - prev(last) * (np.arange(n) > 0), 0.0).astype(np.float64)
    off = np.clip(ex - pmid, -DEPTH, DEPTH)
    # aggressiveness vs own touch (+ = inside / better than own best), signed so that + means more aggressive
    agg = np.clip(np.where(es > 0, ex - pbb, pba - ex), -DEPTH, DEPTH)
    # distance to the far touch (clamped orders sit right next to it)
    far = np.clip(np.where(es > 0, pba - ex, ex - pbb), 0, DEPTH)
    b = es > 0; a_ = es < 0
    buy = (tc > 0) & (tv > 0); sell = (tc > 0) & (tv < 0)
    sw = np.zeros(n); sw[buy] = np.clip(ltp[buy] - pba[buy] + 1, 0, 11); sw[sell] = -np.clip(pbb[sell] - ltp[sell] + 1, 0, 11)
    dt = np.r_[0, np.diff(ts)].astype(np.float64)
    f = lambda m, v: np.where(m, v, 0.0)
    T = np.column_stack([
        np.log1p(dt / 100.0),
        f(vis_ins & b, 1), f(vis_ins & b, off), f(vis_ins & b, agg), f(vis_ins & b, far), f(vis_ins & b, np.log1p(rq)),
        f(vis_ins & a_, 1), f(vis_ins & a_, off), f(vis_ins & a_, agg), f(vis_ins & a_, far), f(vis_ins & a_, np.log1p(rq)),
        f(vis_can & b, 1), f(vis_can & b, off), f(vis_can & b, np.log1p(eq)), f(vis_can & b, np.log1p(age)),
        f(vis_can & a_, 1), f(vis_can & a_, off), f(vis_can & a_, np.log1p(eq)), f(vis_can & a_, np.log1p(age)),
        S.slog(tv), sw, np.where(tc > 0, np.clip(ltp - pmid, -10, 10), 0.0),
        np.log1p(gap), np.clip(mid - pmid, -5, 5),
    ]).astype(np.float32)
    print(name, 'vis_ins', vis_ins.mean().round(3), 'vis_can', vis_can.mean().round(3), 'gap>0', (gap > 0).mean().round(3), flush=True)
    return T


_orig_tokens = S.tokens


def tokens(name):
    T = flow_tokens(name)
    if SET == 'both':
        S.LITE = True
        T = np.hstack([_orig_tokens(name), T])
    return T


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='flow')
    ap.add_argument('--T', type=int, default=64); ap.add_argument('--hidden', type=int, default=16)
    ap.add_argument('--seq', type=int, default=1); ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch', type=int, default=2048); ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--wd', type=float, default=1e-3)
    ap.add_argument('--out', default='logs/flow_ho.npy'); ap.add_argument('--save', default='')
    a = ap.parse_args(); SET = a.set
    S.tokens = tokens
    S.main(a)

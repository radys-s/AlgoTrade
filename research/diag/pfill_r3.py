"""Passive-fill markout split by the GRU taker prediction at fill time.

    python -X utf8 -m research.diag.pfill_r3 strategies/mm_r3_gru2.py data/round3.csv logs/pgru_pfill_r3.npz
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from research.run import load_strategy_class, simulation_config
from simulator.simulator import ExchangeSimulator


def record(cls):
    class Rec(cls):
        def __init__(self):
            super().__init__()
            self.rf, self.rm = [], []

        def on_order_book_change(self, snapshot, trades):
            super().on_order_book_change(snapshot, trades)
            if snapshot.bids and snapshot.asks:
                b = next((v.price for v in snapshot.bids if v.owner == 'market'), 0)
                a = next((v.price for v in snapshot.asks if v.owner == 'market'), 0)
                if b and a and a - b <= 3:
                    self.rm.append((snapshot.timestamp_us, (a + b) / 2.0))

        def on_private_order_update(self, event):
            o = self.orders.get(event.order_id)
            if o is not None and event.filled_quantity > 0 and not o.ioc:
                self.rf.append((event.timestamp_us, o.sign, event.fill_price, event.filled_quantity,
                                self.pred_sig, self.pred_raw, self.fair_sig, o.slot))
            super().on_private_order_update(event)
    return Rec


def main():
    cls = record(load_strategy_class(sys.argv[1]))
    s = cls()
    sim = ExchangeSimulator(strategy=s, config=simulation_config(None))
    res = sim.run(Path(sys.argv[2]))
    print('pnl', res.pnl, 'passive fills', len(s.rf))
    np.savez(sys.argv[3], fills=np.array(s.rf, float), mids=np.array(s.rm, float))


def analyze(path):
    d = np.load(path)
    f, m = d['fills'], d['mids']
    t, sg, px, q, ps, pr, fs = f[:, 0], f[:, 1], f[:, 2], f[:, 3], f[:, 4], f[:, 5], f[:, 6]
    mt, mm = m[:, 0], m[:, 1]
    def at(T):
        return mm[np.clip(np.searchsorted(mt, T, side='right') - 1, 0, len(mm) - 1)]
    m0 = at(t)
    print(f'passive fills {len(f)} lots {q.sum():.0f}')
    mk = {h: sg * (at(t + h * 1e6) - px) for h in (0.0, 0.1, 1.0)}
    for name, x in (('GRU pred_sig', ps), ('pred_raw (500ms MLP)', pr), ('fair_sig', fs)):
        ag = sg * x
        print(f'-- split by {name} * fill side (ticks; >0 = agrees with fill side)')
        print(f'{"bucket":>14} {"lots":>8} {"spread0":>8} {"mk100ms":>8} {"mk1s":>8} {"pnl1s":>9}')
        edges = [-9, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, 9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            s_ = (ag >= lo) & (ag < hi)
            if s_.sum() == 0:
                continue
            w = q[s_]
            print(f'{lo:>6}..{hi:<6} {w.sum():8.0f} {np.average(mk[0.0][s_], weights=w):8.3f} {np.average(mk[0.1][s_], weights=w):8.3f} '
                  f'{np.average(mk[1.0][s_], weights=w):8.3f} {(mk[1.0][s_] * w).sum():9.0f}')
    print(f'ALL: mk100 {np.average(mk[0.1], weights=q):.3f} mk1s {np.average(mk[1.0], weights=q):.3f} pnl1s {(mk[1.0] * q).sum():.0f}')


if __name__ == '__main__':
    if sys.argv[1].endswith('.npz'):
        analyze(sys.argv[1])
    else:
        main()

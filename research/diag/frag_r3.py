"""Diagnostic only: touch fragility (order-age based expected thinning of the best levels) as a predictor of the next 200 ms mid move.

    python -X utf8 -m research.diag.frag_r3 strategies/mm_r3_gru2.py data/round3.csv [H_ms]
Lifetime law (lognormal mu, sigma) is fitted on the first 75 % of the tape's inserts (cancel time - insert time of G orders).
Ages come from the strategy-visible stream only: id -> time map built from the snapshot (max id seen so far vs. snapshot time).
"""
from __future__ import annotations

import sys
from array import array
from bisect import bisect_right
from math import erfc, log, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simulator.simulator import ExchangeSimulator  # noqa: E402
from research.run import load_strategy_class, simulation_config  # noqa: E402


def fit_lifetimes(csv):
    import pandas as pd
    d = pd.read_csv(csv)
    ins = d[(d.Operation == 'Insert') & (d.Lifespan == 'G')][['OrderId', 'Time']]
    can = d[d.Operation == 'Cancel'][['OrderId', 'Time']].rename(columns={'Time': 'Tc'})
    m = ins.merge(can, on='OrderId')
    m = m[m.Time <= d.Time.quantile(0.75)]
    life = (m.Tc - m.Time).values
    life = life[life > 0]
    l = np.log(life)
    return float(l.mean()), float(l.std())


def record(strat, csv, H_us, mu, sg):
    cls = load_strategy_class(Path(strat))
    R = {k: array('d') for k in ('ts', 'mid', 'pred', 'fair', 'fq', 'fe', 'fq12', 'fe12')}
    inv_s = 1.0 / (sg * sqrt(2.0))

    def surv(t):  # lognormal survival, t in seconds
        return 0.5 * erfc((log(t) - mu) * inv_s) if t > 1e-6 else 1.0

    class Rec(cls):
        def __init__(self):
            super().__init__()
            self._mx = 0
            self._idt = array('q'); self._ts = array('q')

        def _age_us(self, oid, now):
            i = int(oid)
            k = bisect_right(self._idt, i) - 1
            if k < 0:
                return 0
            return max(now - self._ts[k], 0)

        def _side(self, views, now):
            """-> (alive share l1, p_empty l1, alive share l1+l2, p_empty l1+l2)"""
            p1 = None
            lv = []
            for v in views:
                if v.owner != 'market':
                    continue
                if p1 is None:
                    p1 = v.price
                if len(lv) == 0 or v.price != lv[-1][0]:
                    if len(lv) == 2:
                        break
                    lv.append((v.price, [], []))
                a = self._age_us(v.order_id, now) * 1e-6
                s0 = surv(a)
                al = surv(a + H_us * 1e-6) / s0 if s0 > 1e-12 else 0.0
                lv[-1][1].append(v.quantity); lv[-1][2].append(al)
            out = []
            tq = ta = 0.0
            pe = 1.0
            res = []
            for j, (_, q, al) in enumerate(lv):
                sq = sum(q)
                sa = sum(x * y for x, y in zip(q, al))
                e = 1.0
                for y in al:
                    e *= (1.0 - y)
                if j == 0:
                    res += [sa / sq, e]
                tq += sq; ta += sa; pe *= e
            while len(res) < 2:
                res += [1.0, 0.0]
            res += [ta / tq if tq else 1.0, pe if lv else 0.0]
            return res

        def on_order_book_change(self, snapshot, trades):
            now = snapshot.timestamp_us
            mx = self._mx
            for side in (snapshot.bids, snapshot.asks):
                for v in side[:60]:
                    if v.owner == 'market':
                        i = int(v.order_id)
                        if i > mx:
                            mx = i
            if mx > self._mx:
                self._mx = mx
                self._idt.append(mx); self._ts.append(now)
            super().on_order_book_change(snapshot, trades)
            if not snapshot.bids or not snapshot.asks or self.fair_prev_mid2 <= 0:
                return
            b = self._side(snapshot.bids, now)
            a = self._side(snapshot.asks, now)
            R['ts'].append(now); R['mid'].append(self.fair_prev_mid2 / 2.0)
            R['pred'].append(self.pred_sig); R['fair'].append(self.fair_sig)
            R['fq'].append(b[0] - a[0]); R['fe'].append(a[1] - b[1])
            R['fq12'].append(b[2] - a[2]); R['fe12'].append(a[3] - b[3])

    res = ExchangeSimulator(strategy=Rec(), config=simulation_config()).run(Path(csv))
    out = {k: np.frombuffer(v, dtype=np.float64) for k, v in R.items()}
    out['pnl'] = float(res.pnl)
    return out


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def analyse(d, H_us):
    ts = d['ts']; mid = d['mid']
    j = np.minimum(np.searchsorted(ts, ts + H_us, side='right') - 1, len(ts) - 1)
    y = mid[j] - mid
    ok = ts + H_us <= ts[-1]
    n = len(ts); cut = int(np.searchsorted(ts, ts[0] + 0.75 * (ts[-1] - ts[0])))
    tr = ok.copy(); tr[cut:] = False
    te = ok.copy(); te[:cut] = False
    print(f"events {n}, train {tr.sum()}, test {te.sum()}, pnl {d['pnl']:,.0f}")
    print(f"{'feature':<8}{'corr_tr':>9}{'corr_te':>9}{'partial_te':>12}{'dR2_te%':>9}{'coef':>9}")
    P = d['pred']
    for k in ('fq', 'fe', 'fq12', 'fe12'):
        f = d[k]
        X = np.c_[np.ones(n), P, d['fair']]
        bet = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        r_tr = y - X @ bet
        # partial: residual of y on pred/fair vs residual of f on pred/fair (fit on train)
        bf = np.linalg.lstsq(X[tr], f[tr], rcond=None)[0]
        f_res = f - X @ bf
        X2 = np.c_[X, f]
        b2 = np.linalg.lstsq(X2[tr], y[tr], rcond=None)[0]
        r2 = y - X2 @ b2
        base = 1 - (r_tr[te] ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
        full = 1 - (r2[te] ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
        print(f"{k:<8}{corr(f[tr], y[tr]):>9.4f}{corr(f[te], y[te]):>9.4f}{corr(f_res[te], r_tr[te]):>12.4f}{100*(full-base):>9.3f}{b2[3]:>9.3f}")
    print(f"pred corr te {corr(P[te], y[te]):.4f}")
    # edge at the take threshold: among strong |pred|, does frag (aligned with pred) separate the move?
    thr = np.quantile(np.abs(P[te]), 0.95)
    for k in ('fq', 'fe', 'fq12'):
        s = np.sign(P) * d[k]
        m = te & (np.abs(P) >= thr)
        lo = m & (s <= np.quantile(s[m], 0.33)); hi = m & (s >= np.quantile(s[m], 0.67))
        print(f"top5% |pred| (n={m.sum()}), {k}: aligned move low-third {np.mean(np.sign(P[lo])*y[lo]):.3f}  high-third {np.mean(np.sign(P[hi])*y[hi]):.3f}")


def main():
    H = float(sys.argv[3]) if len(sys.argv) > 3 else 200.0
    mu, sg = fit_lifetimes(sys.argv[2])
    print(f"lognormal mu {mu:.3f} sigma {sg:.3f} median {np.exp(mu)*1000:.0f} ms")
    d = record(sys.argv[1], sys.argv[2], int(H * 1000), mu, sg)
    np.savez(Path(__file__).with_name('_frag_tmp_' + Path(sys.argv[2]).stem + '.npz'), **d)
    analyse(d, int(H * 1000))


if __name__ == '__main__':
    main()

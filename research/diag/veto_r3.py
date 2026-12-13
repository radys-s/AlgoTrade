"""Diagnostic only: record every fq taker decision of a strategy (state + outcome) for a learned take veto.

    python -X utf8 -m research.diag.veto_r3 rec strategies/mm_r3_gru2.py data/round3.csv out.npz
    python -X utf8 -m research.diag.veto_r3 fit a.npz b.npz
"""
from __future__ import annotations

import sys
from array import array
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def record(strat, csv, out):
    from simulator.simulator import ExchangeSimulator
    from research.run import load_strategy_class, simulation_config
    cls = load_strategy_class(Path(strat))
    U = {k: array('q') for k in ('ts', 'bb', 'ba')}
    X = []
    D = {k: array('q') for k in ('ts', 'sign', 'px', 'q', 'inv')}

    class Rec(cls):
        def __init__(self):
            super().__init__()
            self._now = 0
            self._snap = None
            self._slowv = 0.0
            self._last_take = -10**12
            self._in_fq = False

        def _slow(self, now, bb, ba):
            v = super()._slow(now, bb, ba)
            self._slowv = v
            return v

        def on_order_book_change(self, snapshot, trades):
            self._now = snapshot.timestamp_us
            self._snap = snapshot
            super().on_order_book_change(snapshot, trades)
            bb = ba = -1
            for v in snapshot.bids:
                if v.owner == 'market':
                    bb = v.price
                    break
            for v in snapshot.asks:
                if v.owner == 'market':
                    ba = v.price
                    break
            U['ts'].append(self._now); U['bb'].append(bb); U['ba'].append(ba)

        def _take(self, k, sign, side, px, q, cred):
            s = self._snap
            lv = s.asks if sign > 0 else s.bids
            touch = px - sign * self.fq_slip
            fq = sum(v.quantity for v in lv if v.owner == 'market' and v.price == touch)
            bb = ba = -1
            for v in s.bids:
                if v.owner == 'market':
                    bb = v.price
                    break
            for v in s.asks:
                if v.owner == 'market':
                    ba = v.price
                    break
            pts = self.gate_pts
            dr = (self.gate_mid2 - pts[0][1]) / 2.0 if pts else 0.0
            mid = self.fair_prev_mid2 / 2.0
            x = [sign * self.pred_sig, sign * self.pred_raw, sign * self.fair_sig, ba - bb, np.log1p(fq), self.hole[k],
                 np.log1p((self._now - self._last_take) / 1000.0), sign * self._slowv, sign * dr, sign * self.inv, q,
                 sign * (mid - touch)]
            x += list(np.asarray(self.sq_h, dtype=float))
            X.append(x)
            D['ts'].append(self._now); D['sign'].append(sign); D['px'].append(touch); D['q'].append(q); D['inv'].append(self.inv)
            self._last_take = self._now
            return super()._take(k, sign, side, px, q, cred)

    res = ExchangeSimulator(strategy=Rec(), config=simulation_config()).run(Path(csv))
    o = {k: np.frombuffer(v, dtype=np.int64) for k, v in U.items()}
    o.update({'d_' + k: np.frombuffer(v, dtype=np.int64) for k, v in D.items()})
    o['X'] = np.array(X)
    o['pnl'] = float(res.pnl)
    np.savez(out, **o)
    print('pnl', res.pnl, 'takes', len(X))


def outcomes(d, hz=(500_000, 1_000_000, 2_000_000)):
    ts = d['ts']; bb = d['bb'].astype(float); ba = d['ba'].astype(float)
    ok = (bb > 0) & (ba > 0) & (ba - bb <= 3)
    idx = np.where(ok, np.arange(len(ts)), 0)
    np.maximum.accumulate(idx, out=idx)
    rm = ((bb + ba) / 2)[idx]
    t = d['d_ts']; s = d['d_sign']; px = d['d_px']; q = d['d_q']
    res = {}
    for h in hz:
        j = np.minimum(np.searchsorted(ts, t + h), len(ts) - 1)
        res[h] = s * (rm[j] - px) * q
    # time to the next take in the opposite direction (whipsaw)
    nxt = np.full(len(t), 1e9)
    for i in range(len(t) - 1):
        for j in range(i + 1, min(i + 50, len(t))):
            if s[j] != s[i]:
                nxt[i] = (t[j] - t[i]) / 1e6
                break
    res['nxt'] = nxt
    return res


def fit(files):
    Xs, Ys, Hs, Ss = [], [], [], []
    for f in files:
        d = np.load(f)
        X = d['X']; o = outcomes(d)
        n = len(X); cut = int(n * 0.75)
        # holdout by tape time (last 25 % of the tape)
        tcut = d['ts'][0] + 0.75 * (d['ts'][-1] - d['ts'][0])
        h = d['d_ts'] >= tcut
        Xs.append(X); Ys.append(np.stack([o[500_000], o[1_000_000], o[2_000_000], o['nxt']], 1)); Hs.append(h); Ss.append(np.full(n, len(Ss)))
        print(f, 'takes', n, 'hold', h.sum(), 'sum mk1', o[1_000_000].sum(), 'hold mk1', o[1_000_000][h].sum(),
              'frac<0', (o[1_000_000] < 0).mean(), 'whipsaw<0.5s', (o['nxt'] < 0.5).mean())
    X = np.concatenate(Xs); Y = np.concatenate(Ys); H = np.concatenate(Hs); S = np.concatenate(Ss)
    X = np.nan_to_num(X)
    tr = ~H
    m = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
    Z = (X - m) / sd
    from sklearn.linear_model import LogisticRegression, Ridge
    for yi, yn in ((1, 'mk1'), (2, 'mk2'), (0, 'mk05')):
        y = Y[:, yi]
        for C in (0.01, 0.1, 1.0):
            clf = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr] < 0)
            p = clf.predict_proba(Z)[:, 1]
            line = f"{yn} logit C={C:<5}"
            for sname, sm in (('all', H), ('r3', H & (S == 0)), ('mir', H & (S == 1))):
                ph = p[sm]; yh = Y[sm, 1]
                gains = []
                for frac in (0.02, 0.05, 0.10, 0.20):
                    thr = np.quantile(ph, 1 - frac)
                    gains.append(-yh[ph >= thr].sum())
                line += f" | {sname} " + ' '.join(f"{g:>8,.0f}" for g in gains)
            print(line)
        r = Ridge(alpha=10.0).fit(Z[tr], y[tr])
        p = -r.predict(Z)
        line = f"{yn} ridge      "
        for sname, sm in (('all', H), ('r3', H & (S == 0)), ('mir', H & (S == 1))):
            ph = p[sm]; yh = Y[sm, 1]
            gains = []
            for frac in (0.02, 0.05, 0.10, 0.20):
                thr = np.quantile(ph, 1 - frac)
                gains.append(-yh[ph >= thr].sum())
            line += f" | {sname} " + ' '.join(f"{g:>8,.0f}" for g in gains)
        print(line)
    # 1-hidden-layer net on mk1 (sign of outcome)
    from sklearn.neural_network import MLPClassifier
    for a in (1e-2, 1e-1):
        net = MLPClassifier(hidden_layer_sizes=(16,), alpha=a, max_iter=500, random_state=0, early_stopping=True).fit(Z[tr], Y[tr, 1] < 0)
        p = net.predict_proba(Z)[:, 1]
        line = f"mk1 mlp a={a:<5} "
        for sname, sm in (('all', H), ('r3', H & (S == 0)), ('mir', H & (S == 1))):
            ph = p[sm]; yh = Y[sm, 1]
            line += f" | {sname} " + ' '.join(f"{-yh[ph >= np.quantile(ph, 1 - fr)].sum():>8,.0f}" for fr in (0.02, 0.05, 0.10, 0.20))
        print(line)
    # in-sample AUC-ish: feature correlations with mk1
    names = ['ps', 'praw', 'fs', 'spr', 'lfq', 'hole', 'ldt', 'slow', 'drift', 'inv', 'q', 'gap'] + [f'h{i}' for i in range(16)]
    c = [np.corrcoef(Z[tr, i], Y[tr, 1])[0, 1] if sd[i] > 1e-6 else 0 for i in range(Z.shape[1])]
    print('corr w mk1:', ' '.join(f"{n}:{v:+.3f}" for n, v in zip(names, c)))


if __name__ == '__main__':
    if sys.argv[1] == 'rec':
        record(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        fit(sys.argv[2:])

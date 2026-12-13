"""Generator reverse-engineering wave 2 (round 3): hidden fair F from limit-insert prices, D law, F process.

    .venv/Scripts/python.exe -X utf8 -m research.diag.gen2_r3 explore [data/round3.csv]
Writes logs/gen2_F_<stem>.npz (ts_us of each tape row, offline F at each row) in `build`.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def load(csv):
    csv = Path(csv)
    df = pd.read_csv(csv)
    z = np.load(Path('data/features') / (csv.stem + '.npz'))
    ts = z['ts_us'].astype(np.int64)
    b = z['bid_px'].astype(float); a = z['ask_px'].astype(float)
    pb = np.r_[0, b[:-1]]; pa = np.r_[0, a[:-1]]
    op = df.Operation.values
    G = (op == 'Insert') & (df.Lifespan.values == 'G')
    F = (op == 'Insert') & (df.Lifespan.values == 'F')
    C = op == 'Cancel'
    side = np.where(df.Side.values == 'B', 1, -1)
    px = df.Price.values.astype(float); vol = df.Volume.values.astype(float)
    oid = df.OrderId.values.astype(np.int64)
    return dict(df=df, ts=ts, b=b, a=a, pb=pb, pa=pa, G=G, F=F, C=C, side=side, px=px, vol=vol, oid=oid)


def win_stat(t_ev, v_ev, t_q, W, fn):
    lo = np.searchsorted(t_ev, t_q - W, 'left'); hi = np.searchsorted(t_ev, t_q + W, 'right')
    out = np.full(len(t_q), np.nan)
    for k in range(len(t_q)):
        if hi[k] > lo[k]:
            out[k] = fn(v_ev[lo[k]:hi[k]])
    return out


def explore(csv):
    d = load(csv)
    ts, G, side, px, pb, pa = d['ts'], d['G'], d['side'], d['px'], d['pb'], d['pa']
    two = (pb > 0) & (pa > 0)
    cl = np.where(side == 1, px >= pa - 1, px <= pb + 1)
    U = G & two & ~cl
    print('G', G.sum(), 'two', (G & two).sum(), 'clamped share', round((G & two & cl).sum() / (G & two).sum(), 4))
    # centre from medians over +-W, evaluated at a 10 ms grid
    for W in (20_000, 50_000):
        tq = np.arange(ts[0] + W, ts[-1] - W, 10_000)
        tb = ts[U & (side == 1)]; vb = px[U & (side == 1)]
        tA = ts[U & (side == -1)]; vA = px[U & (side == -1)]
        mb = win_stat(tb, vb, tq, W, np.max); mA = win_stat(tA, vA, tq, W, np.min)
        gap = mA - mb
        print(f'W={W/1000:.0f}ms min-unclamped-ask - max-unclamped-bid:', pd.Series(gap).value_counts(normalize=True).sort_index().head(12).round(4).to_dict())



def grid_env(d, Wms, use=None):
    """1 ms grid: rolling max of unclamped bid px and min of unclamped ask px over +-Wms (inclusive)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    ts, side, px, pb, pa, G = d['ts'], d['side'], d['px'], d['pb'], d['pa'], d['G']
    two = (pb > 0) & (pa > 0)
    cl = np.where(side == 1, px >= pa - 1, px <= pb + 1)
    U = G & two & ~cl if use is None else use
    t0 = ts[0] // 1000
    n = ts[-1] // 1000 - t0 + 1
    mb = np.full(n, -1e9); mA = np.full(n, 1e9)
    k = ts // 1000 - t0
    m = U & (side == 1); np.maximum.at(mb, k[m], px[m])
    m = U & (side == -1); np.minimum.at(mA, k[m], px[m])
    eb = maximum_filter1d(mb, 2 * Wms + 1, mode='nearest'); eA = minimum_filter1d(mA, 2 * Wms + 1, mode='nearest')
    return t0, eb, eA, U, cl


def dlaw(csv):
    d = load(csv)
    ts, side, px = d['ts'], d['side'], d['px']
    for W in (5, 10, 20):
        t0, eb, eA, U, cl = grid_env(d, W)
        k = ts // 1000 - t0
        ok = (eb[k] > -1e8) & (eA[k] < 1e8)
        # bids vs the ask envelope (self excluded automatically) and vice versa
        mB = U & (side == 1) & ok; mS = U & (side == -1) & ok
        hb = pd.Series(eA[k][mB] - px[mB]).value_counts(normalize=True).sort_index()
        hs = pd.Series(px[mS] - eb[k][mS]).value_counts(normalize=True).sort_index()
        print(f'W=+-{W}ms  ask_env - bid px:', hb[(hb.index >= 0) & (hb.index <= 14)].round(4).to_dict())
        print(f'          ask px - bid_env:', hs[(hs.index >= 0) & (hs.index <= 14)].round(4).to_dict())
        g = eA - eb; g = g[(eb > -1e8) & (eA < 1e8)]
        print('          env gap', pd.Series(g).value_counts(normalize=True).sort_index().loc[-2:8].round(4).to_dict(), 'coverage', round(len(g) / len(eb), 3))


def build(csv):
    """Offline F on a 1 ms grid: midpoint of the unclamped bid/ask envelopes over the smallest +-W that has both."""
    d = load(csv)
    F = None
    for W in (2, 4, 8, 16, 32, 64, 128):
        t0, eb, eA, U, cl = grid_env(d, W)
        f = np.where((eb > -1e8) & (eA < 1e8), (eb + eA) / 2.0, np.nan)
        F = f if F is None else np.where(np.isnan(F), f, F)
    F = pd.Series(F).ffill().bfill().values
    out = f'logs/gen2_F_{Path(csv).stem}.npz'
    np.savez(out, t0_ms=t0, F=F.astype(np.float32))
    print('saved', out, len(F))
    # F process
    for h in (1, 5, 20, 50, 150, 500, 2000):
        dF = F[h:] - F[:-h]
        a = np.abs(dF)
        print(f'h={h}ms var {dF.var():.3f} per-ms {dF.var()/h:.4f} |dF|>=5 {np.mean(a >= 5):.5f} >=10 {np.mean(a >= 10):.6f}')
    for h in (20, 150, 1000):
        x = F[::h]; dx = np.diff(x)
        print(f'non-overlap {h}ms lag-1 autocorr of increments {np.corrcoef(dx[:-1], dx[1:])[0, 1]:+.4f}')
    # vs mid
    ts = d['ts']; b, a = d['b'], d['a']
    ok = (b > 0) & (a > 0)
    k = ts // 1000 - t0
    mid = (b + a) / 2
    g = F[k] - mid
    print('F - mid at rows: q', np.round(np.quantile(g[ok], [.01, .05, .25, .5, .75, .95, .99]), 2), 'sd', round(g[ok].std(), 3))
    # does F - mid predict mid moves, and how much of the future move is F's own future path
    for h in (20, 50, 150, 500):
        kk = np.searchsorted(ts, ts + h * 1000, 'right') - 1
        dm = mid[kk] - mid
        m = ok & ok[kk] & (np.abs(dm) < 30)
        c1 = np.corrcoef(g[m], dm[m])[0, 1]
        kf = np.clip(k + h, 0, len(F) - 1)
        c2 = np.corrcoef((F[kf] - mid)[m], dm[m])[0, 1]
        print(f'h={h}ms corr(F_now - mid, dmid) {c1:.3f}   corr(F_(t+h) - mid, dmid) {c2:.3f}')


def build2(csv):
    """Offline F, v2: one-sided envelope estimates (unclamped bid max + g/2, unclamped ask min - g/2) each from its own
    smallest window, weighted 1/W, then clipped into the bounds given by ALL inserts (a clamped bid at ask-1 is still a
    lower bound on F - D). g = 3 (the modal envelope gap)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    d = load(csv)
    ts, side, px, pb, pa, G = d['ts'], d['side'], d['px'], d['pb'], d['pa'], d['G']
    two = (pb > 0) & (pa > 0)
    cl = np.where(side == 1, px >= pa - 1, px <= pb + 1)
    t0 = ts[0] // 1000; n = ts[-1] // 1000 - t0 + 1; k = ts // 1000 - t0
    def env(mask, sg, W):
        x = np.full(n, -1e9 if sg > 0 else 1e9)
        if sg > 0:
            np.maximum.at(x, k[mask], px[mask]); return maximum_filter1d(x, 2 * W + 1, mode='nearest')
        np.minimum.at(x, k[mask], px[mask]); return minimum_filter1d(x, 2 * W + 1, mode='nearest')
    est = {}
    for sg in (1, -1):
        e = np.full(n, np.nan); w = np.full(n, np.nan)
        for W in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            x = env(G & two & ~cl & (side == sg), sg, W)
            okx = np.abs(x) < 1e8
            new = np.isnan(e) & okx
            e[new] = x[new] - sg * 1.5; w[new] = 1.0 / (W + 1)
        est[sg] = (e, w)
    (eb, wb), (ea, wa) = est[1], est[-1]
    F = (np.nan_to_num(eb) * np.nan_to_num(wb) + np.nan_to_num(ea) * np.nan_to_num(wa)) / (np.nan_to_num(wb) + np.nan_to_num(wa) + 1e-12)
    # bounds from all inserts within +-2 ms (clamped included): F >= max bid + 1, F <= min ask - 1
    lo = env(G & two & (side == 1), 1, 2) + 1.0; hi = env(G & two & (side == -1), -1, 2) - 1.0
    F = np.where(lo > -1e8, np.maximum(F, lo), F); F = np.where(hi < 1e8, np.minimum(F, hi), F)
    F = pd.Series(np.where(F == 0, np.nan, F)).ffill().bfill().values
    out = f'logs/gen2_F2_{Path(csv).stem}.npz'
    np.savez(out, t0_ms=t0, F=F.astype(np.float32))
    print('saved', out)


def card(csv):
    """Generator card numbers against the offline F (logs/gen2_F_<stem>.npz from `build`)."""
    d = load(csv)
    ts, side, px, pb, pa, G, I, C, vol, oid = d['ts'], d['side'], d['px'], d['pb'], d['pa'], d['G'], d['F'], d['C'], d['vol'], d['oid']
    Fz = np.load(f'logs/gen2_F_{Path(csv).stem}.npz'); t0 = int(Fz['t0_ms']); FF = Fz['F'].astype(float); n = len(FF)
    k = np.clip(ts // 1000 - t0, 0, n - 1)
    two = (pb > 0) & (pa > 0)
    cl = np.where(side == 1, px >= pa - 1, px <= pb + 1)
    T = (ts[-1] - ts[0]) / 1e6
    print(f'rates /s: G {G.sum()/T:.1f} IOC {I.sum()/T:.2f} cancel {C.sum()/T:.1f}; clamped G share {(G & two & cl).sum() / (G & two).sum():.3f}')
    D = (side * (FF[k] - px))
    m = G & two & ~cl
    print('unclamped D = side*(F - px) quantiles', np.round(np.quantile(D[m], [.01, .05, .25, .5, .75, .95, .99]), 2), 'mean', round(D[m].mean(), 3))
    print('   hist (rounded)', pd.Series(np.clip(np.round(D[m]), -2, 14)).value_counts(normalize=True).sort_index().round(4).to_dict())
    # where would a clamped insert have gone: F relative to the far touch at clamped inserts
    mc = G & two & cl
    far = np.where(side == 1, pa, pb)
    print('clamped inserts: side*(F - far touch) quantiles', np.round(np.quantile((side * (FF[k] - far))[mc], [.05, .25, .5, .75, .95]), 2),
          ' unclamped:', np.round(np.quantile((side * (FF[k] - far))[m], [.05, .25, .5, .75, .95]), 2))
    # size vs distance
    for lo, hi in ((-9, 1), (1, 2), (2, 3), (3, 5), (5, 9), (9, 99)):
        mm = m & (D >= lo) & (D < hi)
        print(f'   D in [{lo},{hi}) n {mm.sum()} mean log size {np.log(vol[mm]).mean():.3f}')
    # cancels: lifetime vs staleness at cancel time
    ins = pd.DataFrame({'id': oid[G], 'k0': k[G], 's': side[G], 'p': px[G]})
    can = pd.DataFrame({'id': oid[C], 'k1': k[C]})
    mm = ins.merge(can, on='id', how='inner')
    st0 = mm.s * (FF[mm.k0] - mm.p); st1 = mm.s * (FF[mm.k1] - mm.p)
    life = (mm.k1 - mm.k0).values
    print('cancelled share of G', round(len(mm) / G.sum(), 3), 'life ms q', np.quantile(life, [.1, .5, .9]).tolist())
    print('   D at insert vs at cancel: mean', round(st0.mean(), 3), round(st1.mean(), 3), ' corr(life, D change)', round(np.corrcoef(life, (st1 - st0))[0, 1], 3))
    # hazard: is cancel more likely when the order became stale (F moved away, i.e. D grew) or crossed (D<0)?
    dd = (st1 - st0).values
    for lo, hi in ((-99, -2), (-2, -0.5), (-0.5, 0.5), (0.5, 2), (2, 99)):
        q = (dd >= lo) & (dd < hi)
        print(f'   D change at cancel in [{lo},{hi}): share {q.mean():.3f} median life {np.median(life[q]) if q.any() else 0:.0f} ms')
    # IOC
    mi = I & two
    print('IOC: limit - F quantiles', np.round(np.quantile((side * (px - FF[k]))[mi], [.05, .25, .5, .75, .95]), 2),
          ' limit - far touch', pd.Series(np.clip(side * (px - far), -3, 8)[mi]).value_counts(normalize=True).sort_index().round(3).to_dict())
    print('   IOC buy share when F - mid > 1:', round(np.mean(side[mi & ((FF[k] - (pb + pa) / 2) > 1)] > 0), 3),
          ' < -1:', round(np.mean(side[mi & ((FF[k] - (pb + pa) / 2) < -1)] > 0), 3))
    # id gaps
    vis = G | (I & (side * (px - far) >= 0))
    print('insert ids strictly consecutive in the tape:', bool(np.all(np.diff(oid[(d['df'].Operation.values == 'Insert')]) == 1)))


if __name__ == '__main__':
    cmd = sys.argv[1]; csv = sys.argv[2] if len(sys.argv) > 2 else 'data/round3.csv'
    globals()[cmd](csv)

"""T4 offline: compare hidden-fair estimators (corr with future mid move + maker pnl split at 1 s).

    uv run python -X utf8 -m research.diag.fair_est
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from research.diag.fill_decomp import robust_mid_fn

CSV = 'data/round2.csv'
NPZ = 'data/features/round2.npz'
TR = 'logs/r2-plain-logs/000_round2/trades.csv'


def load():
    df = pd.read_csv(CSV)
    z = np.load(NPZ)
    ts = z['ts_us'].astype(np.int64)
    bb = z['bid_px'].astype(float)
    ba = z['ask_px'].astype(float)
    bad = (bb <= 0) | (ba <= 0) | (ba <= bb)
    bb = pd.Series(np.where(bad, np.nan, bb)).ffill().bfill().values
    ba = pd.Series(np.where(bad, np.nan, ba)).ffill().bfill().values
    return df, ts, bb, ba


def ewma(idx, ts, x, w, tau_ms):
    """Time-decayed weighted mean after each event in idx."""
    dec = np.exp(-np.diff(ts[idx], prepend=ts[idx[0]]) / (tau_ms * 1e3))
    s = ww = 0.0
    out = np.empty(len(idx))
    for i in range(len(idx)):
        a = dec[i]
        s = s * a + x[i] * w[i]
        ww = ww * a + w[i]
        out[i] = s / ww if ww > 0 else 0.0
    return out


def rolling_median(x, n):
    return pd.Series(x).rolling(n, min_periods=1).median().values


def main():
    df, ts, bb, ba = load()
    N = len(df)
    mid = (bb + ba) / 2
    pm = np.r_[mid[0], mid[:-1]]
    pbb = np.r_[bb[0], bb[:-1]]
    pba = np.r_[ba[0], ba[:-1]]
    spread = pba - pbb
    px = df.Price.values.astype(float)
    sd = np.where(df.Side.values == 'B', 1, -1)
    vol = df.Volume.values.astype(float)
    isIns = (df.Operation.values == 'Insert')
    isG = isIns & (df.Lifespan.values == 'G')
    isF = isIns & (df.Lifespan.values == 'F')
    dist = np.where(sd > 0, pbb - px, px - pba)  # ticks behind the touch (<0 improves)
    ok = (spread <= 3)
    G = np.where(isG & ok)[0]
    at, _, _ = robust_mid_fn(NPZ)
    tr = pd.read_csv(TR, dtype={'taker_order_id': str, 'maker_order_id': str}, low_memory=False)
    ours = tr[tr.maker_owner == 'user']
    fsign = np.where(ours.taker_side == 'B', -1, 1)
    ft = ours.timestamp_us.values
    fq = ours.quantity.values
    fpx = ours.price.values.astype(float)
    mk1 = fsign * (at(ft + 1_000_000) - fpx)
    tG = ts[G]
    y100 = at(tG + 100_000) - at(tG + 5_000)
    y1s = at(tG + 1_000_000) - at(tG + 5_000)

    def report(name, idxarr, sigarr):
        full = np.full(N, np.nan)
        full[idxarr] = sigarr
        full = pd.Series(full).ffill().fillna(0).values
        s = full[G]
        c100 = np.corrcoef(s, y100)[0, 1]
        c1 = np.corrcoef(s, y1s)[0, 1]
        k = np.clip(np.searchsorted(ts, ft, side='left') - 1, 0, N - 1)
        sf = fsign * full[k]
        out = [f'{name:36s} c100 {c100:+.3f} c1s {c1:+.3f}']
        for thr in (0.3, 0.45):
            ag = sf < -thr
            fo = sf > thr
            out.append(f'thr{thr}: ag {fq[ag].sum()/1e3:4.0f}k {(mk1[ag]*fq[ag]).sum()/1e3:+5.0f}k for {fq[fo].sum()/1e3:4.0f}k {(mk1[fo]*fq[fo]).sum()/1e3:+5.0f}k')
        print(' | '.join(out), flush=True)
        return full

    print('total fills pnl at 1s', (mk1 * fq).sum() / 1e3, 'k lots', fq.sum() / 1e3, 'k')
    off = {1: np.mean((px - pm)[G][sd[G] == 1]), -1: np.mean((px - pm)[G][sd[G] == -1])}
    dev0 = px[G] - np.where(sd[G] > 0, off[1], off[-1]) - pm[G]
    one = np.ones(len(G))
    print('offsets', off)
    for tau in (10, 20, 50, 100, 200):
        report(f'(a) ewma tau {tau}', G, ewma(G, ts, dev0, one, tau))

    key_d = np.clip(dist, -2, 4)
    # dev = price - offset - mid is constant inside a (side, dist, spread) cell, so conditioning the offset on
    # the cell only makes sense as a LEARNED table: x = E[mid(t+h) - mid | cell] (h = 300 ms ~ where fair is).
    kd = pd.DataFrame({'s': sd[G], 'd': key_d[G], 'sp': np.clip(spread[G], 1, 3), 'x': at(tG + 300_000) - pm[G],
                       'q': np.digitize(np.where(sd[G] > 0, np.load(NPZ)['bid_qty'][G - 0, 0], np.load(NPZ)['ask_qty'][G - 0, 0]), [30, 150, 600])})
    kd['px'] = (px - pm)[G]
    tb = kd.groupby(['s', 'd', 'sp']).x.transform('mean').values
    tbq = kd.groupby(['s', 'd', 'sp', 'q']).x.transform('mean').values
    print('table sizes', kd.groupby(['s', 'd', 'sp']).ngroups, kd.groupby(['s', 'd', 'sp', 'q']).ngroups)
    devbs = tb
    for tau in (20, 50, 100):
        report(f'(b) table[s,d,sp] tau {tau}', G, ewma(G, ts, tb, one, tau))
    for tau in (20, 50):
        report(f'(b) table[s,d,sp,qtouch] tau {tau}', G, ewma(G, ts, tbq, one, tau))
    # blend: dev0 + table residual
    for tau in (20, 50):
        report(f'(b) 0.5*dev0+0.5*table tau {tau}', G, ewma(G, ts, 0.5 * dev0 + 0.5 * tb, one, tau))
    dd = dist[G]
    report('(c) w=log1p(size), dev0, tau 50', G, ewma(G, ts, dev0, np.log1p(vol[G]), 50))
    report('(c) w=size, dev0, tau 50', G, ewma(G, ts, dev0, vol[G], 50))
    report('(c) w=1/(1+max(d,0)), dev0, tau 50', G, ewma(G, ts, dev0, 1.0 / (1 + np.maximum(dd, 0)), 50))
    report('(c) w=1 d<=1 else .3, dev0, tau 50', G, ewma(G, ts, dev0, np.where(dd <= 1, 1.0, 0.3), 50))
    report('(c) w=1 d>=1 else .3, dev0, tau 50', G, ewma(G, ts, dev0, np.where(dd >= 1, 1.0, 0.3), 50))
    report('(c) dist<=2 only, dev0, tau 50', G[dd <= 2], ewma(G[dd <= 2], ts, dev0[dd <= 2], one[dd <= 2], 50))
    report('(c) dist>=1 only, dev0, tau 50', G[dd >= 1], ewma(G[dd >= 1], ts, dev0[dd >= 1], one[dd >= 1], 50))
    for n in (5, 10, 20):
        report(f'(e) median last {n} (dev0)', G, rolling_median(dev0, n))
    for n in (10, 20):
        report(f'(e) median last {n} (table)', G, rolling_median(tb, n))
    # winsorised dev0 (clip to +-3) EWMA
    report('(e) clip dev0 +-2, tau 50', G, ewma(G, ts, np.clip(dev0, -2, 2), one, 50))
    report('(e) clip dev0 +-4, tau 50', G, ewma(G, ts, np.clip(dev0, -4, 4), one, 50))

    # (d) cancels: price of the cancelled order vs mid now
    ins_px = pd.Series(px[isIns], index=df.OrderId.values[isIns])
    ins_sd = pd.Series(sd[isIns], index=df.OrderId.values[isIns])
    C = np.where((df.Operation.values == 'Cancel') & ok)[0]
    oid = df.OrderId.values[C]
    cpx = ins_px.reindex(oid).values
    csd = ins_sd.reindex(oid).values
    m = ~np.isnan(cpx)
    C = C[m]
    cpx = cpx[m]
    csd = csd[m]
    cdev_raw = cpx - pm[C]
    co = {1: cdev_raw[csd == 1].mean(), -1: cdev_raw[csd == -1].mean()}
    cdev = cdev_raw - np.where(csd > 0, co[1], co[-1])
    report('(d) cancels only tau 50', C, ewma(C, ts, cdev, np.ones(len(C)), 50))

    def merged(name, idx2, x2, wc, tau=50):
        allidx = np.r_[G, idx2]
        o = np.argsort(allidx, kind='stable')
        xs = np.r_[dev0, x2][o]
        ix = allidx[o]
        w = np.r_[one, np.full(len(idx2), wc)][o]
        report(f'{name} w {wc}', ix, ewma(ix, ts, xs, w, tau))

    for wc in (0.1, 0.25, 0.5):
        merged('(d) dev0 + cancels', C, cdev, wc)

    Fi = np.where(isF & ok)[0]
    fo = {1: np.mean((px - pm)[Fi][sd[Fi] == 1]), -1: np.mean((px - pm)[Fi][sd[Fi] == -1])}
    fdev = px[Fi] - np.where(sd[Fi] > 0, fo[1], fo[-1]) - pm[Fi]
    print('IOC offsets', fo, 'dev std', fdev.std(), 'G dev std b2', devbs.std())
    report('(d) IOC true limit only tau 50', Fi, ewma(Fi, ts, fdev, np.ones(len(Fi)), 50))
    for wc in (0.5, 1.0):
        merged('(d) dev0 + IOC true limit', Fi, fdev, wc)

    # visible IOC proxy: worst trade price reached by each IOC taker (lower bound of its limit)
    iocid = set(df.OrderId.values[isF].astype(str))
    t2 = tr[(tr.taker_owner == 'market') & tr.taker_order_id.isin(iocid)]
    g = t2.groupby('taker_order_id').agg(ts=('timestamp_us', 'first'), side=('taker_side', 'first'),
                                          hi=('price', 'max'), lo=('price', 'min'), q=('quantity', 'sum')).sort_values('ts')
    r = np.clip(np.searchsorted(ts, g.ts.values, side='left') - 1, 0, N - 1)
    sg = np.where(g.side.values == 'B', 1, -1)
    lastpx = np.where(sg > 0, g.hi.values, g.lo.values)
    vdev = lastpx - pm[r]
    vo = {1: vdev[sg == 1].mean(), -1: vdev[sg == -1].mean()}
    vdev = vdev - np.where(sg > 0, vo[1], vo[-1])
    print('visible IOC', len(g), 'offs', vo, 'std', vdev.std())
    report('(d) visible IOC only tau 50', r, ewma(r, ts, vdev, np.ones(len(r)), 50))
    for wc in (0.25, 0.5, 1.0):
        merged('(d) dev0 + visible IOC', r, vdev, wc)


def matched():
    """Lot-matched maker split: threshold chosen so that about the same lots are flagged 'against'."""
    df, ts, bb, ba = load()
    N = len(df)
    mid = (bb + ba) / 2
    pm = np.r_[mid[0], mid[:-1]]
    pbb = np.r_[bb[0], bb[:-1]]
    pba = np.r_[ba[0], ba[:-1]]
    spread = pba - pbb
    px = df.Price.values.astype(float)
    sd = np.where(df.Side.values == 'B', 1, -1)
    isG = (df.Operation.values == 'Insert') & (df.Lifespan.values == 'G')
    dist = np.where(sd > 0, pbb - px, px - pba)
    G = np.where(isG & (spread <= 3))[0]
    at, _, _ = robust_mid_fn(NPZ)
    tr = pd.read_csv(TR, dtype={'taker_order_id': str, 'maker_order_id': str}, low_memory=False)
    ours = tr[tr.maker_owner == 'user']
    fsign = np.where(ours.taker_side == 'B', -1, 1)
    ft = ours.timestamp_us.values
    fq = ours.quantity.values
    fpx = ours.price.values.astype(float)
    mk1 = fsign * (at(ft + 1_000_000) - fpx)
    k = np.clip(np.searchsorted(ts, ft, side='left') - 1, 0, N - 1)
    off = {1: np.mean((px - pm)[G][sd[G] == 1]), -1: np.mean((px - pm)[G][sd[G] == -1])}
    dev0 = px[G] - np.where(sd[G] > 0, off[1], off[-1]) - pm[G]
    one = np.ones(len(G))
    tG = ts[G]
    kd = pd.DataFrame({'s': sd[G], 'd': np.clip(dist[G], -2, 4), 'sp': np.clip(spread[G], 1, 3), 'x': at(tG + 300_000) - pm[G]})
    tb = kd.groupby(['s', 'd', 'sp']).x.transform('mean').values
    print(kd.groupby(['s', 'd', 'sp']).x.mean().round(2).to_dict())
    sigs = {'dev0 tau50': ewma(G, ts, dev0, one, 50), 'dev0 tau20': ewma(G, ts, dev0, one, 20),
            'table tau20': ewma(G, ts, tb, one, 20), 'table tau50': ewma(G, ts, tb, one, 50),
            'blend tau20': ewma(G, ts, 0.5 * dev0 + 0.5 * tb, one, 20),
            'dev0 w(d>=1 1 else .3) tau50': ewma(G, ts, dev0, np.where(dist[G] >= 1, 1.0, 0.3), 50)}
    total_flag = {}
    for name, sg in sigs.items():
        full = np.full(N, np.nan)
        full[G] = sg
        full = pd.Series(full).ffill().fillna(0).values
        sf = fsign * full[k]
        # thresholds from the fill-weighted distribution
        row = []
        for target in (100e3, 200e3, 300e3):
            o = np.argsort(sf)
            cum = np.cumsum(fq[o])
            j = np.searchsorted(cum, target)
            ag = np.zeros(len(sf), bool)
            ag[o[:j]] = True
            row.append(f'{target/1e3:.0f}k lots (thr {sf[o[j]]:+.2f}): pnl {(mk1[ag]*fq[ag]).sum()/1e3:+5.0f}k ({(mk1[ag]*fq[ag]).sum()/fq[ag].sum():+.2f}/lot)')
        print(f'{name:30s} ' + ' | '.join(row), flush=True)


if __name__ == '__main__':
    matched()

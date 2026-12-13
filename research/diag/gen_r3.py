"""Generator card: measure the tape generator (rates, sizes, lifetimes, placement vs touch and hidden fair F,
IOC limits, F process, spread/holes, time patterns) on one public tape.

    .venv/Scripts/python.exe -X utf8 -m research.diag.gen_r3 data/round3.csv [data/features/round3.npz]

F proxy: centred +-W ms window over the NON-clamped limit inserts, F = (mean bid px + mean ask px) / 2
(self excluded). Clamped = bid at ask_before - 1 or ask at bid_before + 1.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def q(x, qs=(.05, .25, .5, .75, .95)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return np.round(np.quantile(x, qs), 2).tolist() if len(x) else []


def vc(x, lo, hi):
    s = pd.Series(np.clip(np.round(x), lo, hi)).value_counts(normalize=True).sort_index()
    return {int(k): round(float(v) * 100, 1) for k, v in s.items()}


def centred_F(t, side, px, use, W):
    """centred mean of bid px and ask px over `use` inserts in [t-W, t+W], self excluded -> (bid+ask)/2."""
    out = np.full(len(t), np.nan)
    res = {}
    for sg in (1, -1):
        m = use & (side == sg)
        tt = t[m]; pp = px[m]
        cs = np.r_[0.0, np.cumsum(pp)]
        lo = np.searchsorted(tt, t - W, 'left'); hi = np.searchsorted(tt, t + W, 'right')
        s = cs[hi] - cs[lo]; n = (hi - lo).astype(float)
        self_ = m  # remove self
        s = s - np.where(self_, px, 0.0); n = n - self_
        res[sg] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    out = (res[1] + res[-1]) / 2
    return out


def main(csv, npz=None):
    stem = Path(csv).stem
    npz = npz or f'data/features/{stem}.npz'
    df = pd.read_csv(csv)
    z = np.load(npz)
    N = len(df); T = df.Time.values[-1]
    ts = df.Time.values
    bb = z['bid_px'].astype(float); ba = z['ask_px'].astype(float)
    bq = z['bid_qty'].astype(float); aq = z['ask_qty'].astype(float)
    bad = (bb <= 0) | (ba <= 0) | (ba <= bb)
    bbf = pd.Series(np.where(bad, np.nan, bb)).ffill().bfill().values
    baf = pd.Series(np.where(bad, np.nan, ba)).ffill().bfill().values
    pbb = np.r_[bbf[0], bbf[:-1]]; pba = np.r_[baf[0], baf[:-1]]
    pbq = np.r_[bq[0, 0], bq[:-1, 0]]; paq = np.r_[aq[0, 0], aq[:-1, 0]]
    op = df.Operation.values; life = df.Lifespan.values
    sd = np.where(df.Side.values == 'B', 1, np.where(np.isin(df.Side.values, ['S', 'A']), -1, 0))
    px = df.Price.values.astype(float); vol = df.Volume.values.astype(float)
    isG = (op == 'Insert') & (life == 'G'); isF = (op == 'Insert') & (life == 'F'); isC = op == 'Cancel'
    print(f'#### {stem}: rows {N:,} T {T:.0f}s')
    print('== 1 rates /s/side: G bid %.2f ask %.2f | IOC buy %.2f sell %.2f | cancel %.2f/s total; other ops %s' % (
        (isG & (sd > 0)).sum() / T, (isG & (sd < 0)).sum() / T, (isF & (sd > 0)).sum() / T, (isF & (sd < 0)).sum() / T,
        isC.sum() / T, sorted(set(op) - {'Insert', 'Cancel'})))
    # inter-arrival (Poisson check)
    for name, m in (('G', isG), ('IOC', isF)):
        dt = np.diff(ts[m])
        print(f'   {name} interarrival mean {dt.mean()*1e3:.2f} ms cv {dt.std()/dt.mean():.3f} (1 = Poisson); '
              f'dup timestamps {np.mean(dt == 0)*100:.2f}%')
    # == sizes
    print('== 2 sizes')
    for name, m in (('G', isG), ('IOC', isF)):
        v = vol[m]; lv = np.log(v)
        top = pd.Series(v).value_counts().head(8)
        print(f'   {name}: logmean {lv.mean():.3f} logsd {lv.std():.3f} min {v.min():.0f} q {q(v,(.01,.1,.5,.9,.99,.999))} max {v.max():.0f}')
        print(f'      top sizes {dict(zip(top.index.astype(int), (top.values / len(v) * 100).round(2)))}; '
              f'round (mult of 10) {np.mean(v % 10 == 0)*100:.1f}% mult 100 {np.mean(v % 100 == 0)*100:.2f}%')
        # mixture check: log-size histogram skew/kurtosis
        zz = (lv - lv.mean()) / lv.std()
        print(f'      log skew {np.mean(zz**3):+.3f} exkurt {np.mean(zz**4)-3:+.3f}')
    # == lifetimes
    print('== 3 lifetimes (G insert -> its cancel row)')
    ins = pd.DataFrame({'id': df.OrderId.values[isG], 't0': ts[isG], 'i': np.where(isG)[0]})
    can = pd.DataFrame({'id': df.OrderId.values[isC], 't1': ts[isC]})
    mm = ins.merge(can, on='id', how='left')
    lt = (mm.t1 - mm.t0).values * 1e3
    print(f'   G with a cancel row {np.isfinite(lt).mean()*100:.2f}%; lifetime ms q {q(lt,(.05,.1,.25,.5,.75,.9,.95,.99))} mean {np.nanmean(lt):.0f}')
    llt = np.log(lt[np.isfinite(lt) & (lt > 0)])
    print(f'   log-lifetime mean {llt.mean():.3f} sd {llt.std():.3f} (lognormal fit: median {np.exp(llt.mean()):.0f} ms); '
          f'zero-life {np.mean(lt == 0)*100:.2f}%')
    hist, edges = np.histogram(lt[np.isfinite(lt)], bins=[0, 10, 50, 100, 200, 300, 400, 500, 750, 1000, 2000, 5000, 1e9])
    print('   hist ms', dict(zip([f'<{int(e)}' for e in edges[1:]], (hist / hist.sum() * 100).round(1))))
    # does the iceberg / refill exist? next insert same side and price within 5ms of cancel
    # == placement
    print('== 4 placement vs touch')
    G = np.where(isG)[0]
    s = sd[G]; p = px[G]
    sp = (pba - pbb)[G]
    dist = np.where(s > 0, pbb[G] - p, p - pba[G])     # ticks behind own touch (<0 improves)
    cross = np.where(s > 0, p - pba[G], pbb[G] - p)    # >=0 marketable, -1 = at opp touch -1 (clamp)
    clamp = cross == -1
    print(f'   spread at insert {vc(sp, 1, 8)}')
    print(f'   dist behind own touch {vc(dist, -4, 10)}')
    print(f'   marketable G {np.mean(cross >= 0)*100:.2f}% | clamp (opp touch -1) {clamp.mean()*100:.1f}% | '
          f'clamp when spread 1 {clamp[sp == 1].mean()*100:.1f}% spread 2 {clamp[sp == 2].mean()*100:.1f}% spread>=3 {clamp[sp >= 3].mean()*100:.1f}%')
    print(f'   bid share of G {np.mean(s > 0)*100:.2f}%')
    # F proxy
    tG = ts[G]
    use = ~clamp & (cross < 0) & (sp <= 6)
    print('== 5 placement vs hidden F (centred proxy over non-clamped inserts)')
    for W in (0.15, 0.5):
        Fc = centred_F(tG, s, p, use, W)
        D = np.where(s > 0, Fc - p, p - Fc)
        ok = np.isfinite(D)
        print(f'   W +-{W*1e3:.0f} ms: D (F - bid / ask - F) all q {q(D[ok],(.01,.05,.25,.5,.75,.95,.99))}; non-clamped mean {np.nanmean(D[use]):.2f} sd {np.nanstd(D[use]):.2f}')
    Fc = centred_F(tG, s, p, use, 0.15)
    D = np.where(s > 0, Fc - p, p - Fc)
    # D tail shape (ticks): distribution of D rounded among non-clamped
    Du = D[use & np.isfinite(D)]
    h = pd.Series(np.clip(np.round(Du), -2, 12)).value_counts(normalize=True).sort_index()
    print('   D rounded (non-clamped)', {int(k): round(v * 100, 1) for k, v in h.items()})
    hv = h.values; ks = h.index.values
    tail = [(hv[i + 1] / hv[i]) for i in range(len(hv) - 1) if ks[i] >= 2 and ks[i] <= 8 and hv[i] > 0]
    print('   geometric tail ratio P(D=k+1)/P(D=k), k=2..8:', np.round(tail, 3).tolist())
    # F position vs touch
    Fin = np.where(s > 0, Fc - pbb[G], pba[G] - Fc)
    print(f'   F - own touch (ticks inside) q {q(Fin,(.05,.25,.5,.75,.95))}; F vs mid q {q(Fc - (pbb[G] + pba[G]) / 2, (.01,.05,.25,.5,.75,.95,.99))}')
    # size vs D, lifetime vs D / dist
    lv = np.log(vol[G])
    ltG = lt  # aligned with G order (merge keeps left order)
    tab = pd.DataFrame({'Dr': np.clip(np.round(D), -1, 8), 'dist': np.clip(dist, -2, 6), 'lv': lv, 'lt': ltG, 'clamp': clamp})
    print('   by D: n%, logsize mean, lifetime median ms')
    g = tab.groupby('Dr').agg(n=('lv', 'size'), lsz=('lv', 'mean'), lt=('lt', 'median'))
    g['n'] = (g.n / g.n.sum() * 100).round(1); print('   ' + g.round(2).to_string().replace('\n', '\n   '))
    g = tab.groupby('dist').agg(n=('lv', 'size'), lsz=('lv', 'mean'), lt=('lt', 'median'), lt90=('lt', lambda x: np.nanquantile(x, .9)))
    g['n'] = (g.n / g.n.sum() * 100).round(1); print('   by dist behind own touch:\n   ' + g.round(2).to_string().replace('\n', '\n   '))
    print(f'   lifetime median clamped {np.nanmedian(lt[clamp]):.0f} vs not {np.nanmedian(lt[~clamp]):.0f} ms; corr(log size, log life) '
          f'{np.corrcoef(lv[np.isfinite(lt) & (lt > 0)], np.log(lt[np.isfinite(lt) & (lt > 0)]))[0, 1]:+.3f}')
    # == IOC
    print('== 6 IOC limits')
    I = np.where(isF)[0]
    si = sd[I]; pi = px[I]
    thr = np.where(si > 0, pi - pba[I], pbb[I] - pi)  # ticks through the opposite touch (0 = at touch)
    print(f'   through opp touch {vc(thr, -3, 12)}')
    print(f'   through q {q(thr,(.5,.75,.9,.95,.99,.999))}; non-marketable (thr<0) {np.mean(thr < 0)*100:.1f}%')
    # vs F: F interpolated from the G proxy at IOC time
    Fg = pd.Series(Fc).ffill().values
    kI = np.clip(np.searchsorted(tG, ts[I]) - 1, 0, len(tG) - 1)
    FI = Fg[kI]
    dIF = np.where(si > 0, pi - FI, FI - pi)
    print(f'   IOC limit - F (signed, + = beyond F toward aggression) q {q(dIF,(.05,.25,.5,.75,.95))} mean {np.nanmean(dIF):.2f}')
    oq = np.where(si > 0, paq[I], pbq[I])
    tb = pd.DataFrame({'thr': thr, 'oq': pd.qcut(oq, 5, duplicates='drop'), 'lv': np.log(vol[I])})
    print('   through by opposite-touch qty quintile:', tb.groupby('oq', observed=True).thr.agg(['mean', 'median']).round(2).to_dict('index'))
    print('   corr(log IOC size, through)', round(np.corrcoef(tb.lv, np.clip(thr, -5, 50))[0, 1], 3),
          ' corr(log size, log opp qty)', round(np.corrcoef(tb.lv, np.log1p(oq))[0, 1], 3))
    # informed? IOC side vs future F move
    Fs = pd.Series(Fc).interpolate().bfill().ffill().values
    def F_at(t):
        k = np.clip(np.searchsorted(tG, t) - 1, 0, len(tG) - 1); return Fs[k]
    for h in (0.1, 1.0, 10.0):
        mv = si * (F_at(ts[I] + h) - F_at(ts[I]))
        print(f'   IOC side x F move +{h}s: mean {np.nanmean(mv):+.3f} ticks')
    # == F process on 1 s grid
    print('== 7 F process (1 s grid)')
    grid = np.arange(1, int(T))
    Fgrid = F_at(grid.astype(float))
    mid = np.where(np.abs(baf - bbf) <= 3, (baf + bbf) / 2, np.nan)
    mid = pd.Series(mid).ffill().bfill().values
    midg = mid[np.clip(np.searchsorted(ts, grid) - 1, 0, N - 1)]
    print(f'   F - robust mid at grid q {q(Fgrid - midg,(.01,.05,.5,.95,.99))}')
    d1 = np.diff(Fgrid)
    print(f'   dF 1s: sd {d1.std():.2f} mad-sd {1.4826*np.median(np.abs(d1-np.median(d1))):.2f} exkurt {np.mean(((d1-d1.mean())/d1.std())**4)-3:.1f} '
          f'|dF|>=10: {np.sum(np.abs(d1)>=10)} >=20: {np.sum(np.abs(d1)>=20)} >=50: {np.sum(np.abs(d1)>=50)}; net drift {Fgrid[-1]-Fgrid[0]:+.0f}')
    big = np.where(np.abs(d1) >= 15)[0]
    # merge consecutive seconds into one jump
    jumps = []
    for k in big:
        if jumps and k - jumps[-1][0] <= 2:
            jumps[-1][1] += d1[k]
        else:
            jumps.append([k, d1[k]])
    js = [round(j[1]) for j in jumps]
    print(f'   jumps (>=15/s, merged): {len(jumps)} sizes {js}')
    print(f'   jump times s {[int(grid[j[0]]) for j in jumps]}')
    rev = []
    for k, sz in jumps:
        if k + 31 < len(Fgrid) and k >= 1:
            rev.append(np.sign(sz) * (Fgrid[k + 31] - Fgrid[k + 1]))
    if rev:
        print(f'   after a jump: signed dF next 30 s mean {np.mean(rev):+.1f} (each {np.round(rev,0).tolist()})')
    # excluding jumps: variance ratio and autocorr
    d1x = d1.copy(); mask = np.abs(d1) < 10
    v1 = d1[mask].var()
    print(f'   no-jump dF 1s sd {np.sqrt(v1):.2f}')
    for k in (2, 5, 10, 30, 60):
        dk = Fgrid[k:] - Fgrid[:-k]
        okk = np.array([mask[i:i + k].all() for i in range(len(dk))])
        vr = dk[okk].var() / (k * v1)
        # lag-1 autocorr of non-overlapping k-s returns
        nk = Fgrid[::k]; r = np.diff(nk)
        r = r[np.abs(r) < 10 * np.sqrt(k) * np.sqrt(v1) + 10]
        ac = np.corrcoef(r[:-1], r[1:])[0, 1]
        print(f'   k {k:3d}s VR {vr:.3f} lag1 ac of k-s returns {ac:+.3f}')
    # F vs mid: does the mid revert to F? (F - mid) predicting mid change
    gap = Fgrid - midg
    for h in (1, 5, 30):
        dm = midg[h:] - midg[:-h]
        print(f'   corr(F - mid, mid move +{h}s) {np.corrcoef(gap[:-h], dm)[0, 1]:+.3f}  beta {np.polyfit(gap[:-h], dm, 1)[0]:+.3f}')
    # sub-second: F increments on 100 ms grid
    g100 = np.arange(1, T, 0.1)
    F100 = F_at(g100); d100 = np.diff(F100); d100 = d100[np.abs(d100) < 10]
    print(f'   dF 100ms sd {d100.std():.3f} -> x sqrt10 {d100.std()*np.sqrt(10):.2f} vs 1 s {np.sqrt(v1):.2f}')
    # == spread & holes
    print('== 8 spread & holes (per row, after)')
    spr = (ba - bb)
    okb = ~bad
    print(f'   one-sided/empty rows {bad.mean()*100:.2f}%; spread {vc(spr[okb], 1, 12)}')
    # time-weighted spread
    dtt = np.diff(ts, append=ts[-1])
    for k in (1, 2, 3):
        print(f'   time share spread=={k}: {dtt[okb & (spr == k)].sum() / T * 100:.1f}%', end='')
    print(f' | spread>=10: {dtt[okb & (spr >= 10)].sum() / T * 100:.2f}% ; episodes spread>=10: {np.sum(np.diff((okb & (spr >= 10)).astype(int)) == 1)}')
    nlev = (bq > 0).sum(1)
    print(f'   distinct bid levels within 20 ticks (of 5) {vc(nlev, 0, 5)}; touch qty median bid {np.median(bq[:,0]):.0f} ask {np.median(aq[:,0]):.0f}')
    print(f'   touch order count median {np.median(z["bid_cnt1"]):.0f}')
    # == time patterns
    print('== 9 time patterns / regimes (per 500 s chunk)')
    rows = []
    for c0 in range(0, int(T), 500):
        m = (ts >= c0) & (ts < c0 + 500)
        mg = m[G]; mi = m[I]
        gg = (grid >= c0) & (grid < c0 + 500)
        dd = np.diff(Fgrid[gg]); dd = dd[np.abs(dd) < 10]
        rows.append(dict(t=c0, G_s=(isG & m).sum() / 1000, IOC_s=(isF & m).sum() / 1000, bidsh=np.mean(s[mg] > 0),
                         lszG=np.log(vol[G][mg]).mean(), lszI=np.log(vol[I][mi]).mean(), lt_med=np.nanmedian(lt[mg]),
                         clamp=clamp[mg].mean(), D=np.nanmean(D[mg & use]), thr=np.mean(thr[mi] >= 2), sp1=np.mean(sp[mg] == 1),
                         dF1sd=dd.std(), drift=Fgrid[gg][-1] - Fgrid[gg][0]))
    print('   ' + pd.DataFrame(rows).round(3).to_string(index=False).replace('\n', '\n   '))
    # periodicity: insert counts per 100 ms -> FFT peaks
    cnt = np.bincount((ts[isG] * 10).astype(int))
    cnt = cnt - cnt.mean()
    sp_ = np.abs(np.fft.rfft(cnt)) ** 2
    fr = np.fft.rfftfreq(len(cnt), d=0.1)
    top = np.argsort(sp_[1:])[::-1][:6] + 1
    print(f'   G-count FFT top periods (s): {[round(1 / fr[k], 2) for k in top]} power/median {[round(sp_[k] / np.median(sp_[1:]), 1) for k in top]}')
    cntI = np.bincount((ts[isF]).astype(int)); cntI = cntI - cntI.mean()
    spI = np.abs(np.fft.rfft(cntI)) ** 2; frI = np.fft.rfftfreq(len(cntI), d=1.0)
    topI = np.argsort(spI[1:])[::-1][:6] + 1
    print(f'   IOC-count FFT (1 s bins) top periods (s): {[round(1 / frI[k], 1) for k in topI]} power/median {[round(spI[k] / np.median(spI[1:]), 1) for k in topI]}')
    # IOC clustering: dispersion of counts per second
    c1 = np.bincount(ts[isF].astype(int))
    print(f'   IOC per-second count var/mean {c1.var() / c1.mean():.2f} (1 = Poisson); G per-second var/mean '
          f'{np.bincount(ts[isG].astype(int)).var() / np.bincount(ts[isG].astype(int)).mean():.2f}')
    # same-timestamp bursts and OrderId gaps
    oid = df.OrderId.values[op == 'Insert']
    print(f'   OrderId step {pd.Series(np.diff(oid)).value_counts().head(3).to_dict()}')
    # IOC sweep size vs opp depth: share of IOCs larger than touch qty
    print(f'   IOC vol > opposite touch qty: {np.mean(vol[I] > oq)*100:.1f}%')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

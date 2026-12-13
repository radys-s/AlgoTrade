"""Diagnostic only, never shipped: which of the front-of-queue sim's extra passive fills are reachable.

    run:      .venv/Scripts/python.exe -X utf8 -m research.diag.frontq2_r3 run data/round3.csv --mode off|front --out x.pkl
    analyse:  .venv/Scripts/python.exe -X utf8 -m research.diag.frontq2_r3 an front.pkl off.pkl

Builds on research/diag/frontq_r3.py (imported: its simulator patches apply). Adds per order: market lots
ahead at insert (also in front mode), the cancel reason (which strategy rule pulled it), and per fill:
the taker event size, spread, the strategy's quote signal and time since our last IOC fill.
"""
from __future__ import annotations
import sys, json, pickle, time
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import research.diag.frontq_r3 as F
S = F.S

MQ = {}           # oid -> market lots ahead at insert (back-of-queue position)
CXL = {}          # oid -> (t_request, reason)
FX = []           # per fill: (ev_volume, spread_before, quote_sig, pred_sig, last_ioc_fill_t, inv)
CTX = []          # strategy method stack / reason
CUR = {'ev': 0, 'spr': 0}
LAST_IOC = [0]
SIM = [None]
_fq_ins = F.insert


def insert(self, order):
    if order.owner == 'user':
        levels = self._bids if order.side == S._BUY else self._asks
        level = levels.get(order.price)
        MQ[order.order_id] = 0 if level is None else sum(o.remaining_quantity for o in level.queue if o.owner != 'user')
    return _fq_ins(self, order)


_fq_pme = F.pme


def pme(self, event):
    CUR['ev'] = event.volume or 0
    bb, ba = F._touch(self.book)
    CUR['spr'] = ba - bb
    return _fq_pme(self, event)


_fq_notify = F.notify


def notify(self, order, qty, price):
    st = self.strategy if hasattr(self, 'strategy') else None
    ioc = order.order_type == S._IOC
    if ioc:
        LAST_IOC[0] = self.current_ts_us
        FX.append((0, 0, 0.0, 0.0, 0, 0))
    else:
        s = SIM[0]
        mid = 0.0
        qs = getattr(s, 'qs_f', 0.0) if s else 0.0
        bb, ba = F._touch(self.book)
        FX.append((CUR['ev'], CUR['spr'], qs, getattr(s, 'pred_sig', 0.0) if s else 0.0, LAST_IOC[0],
                   getattr(s, 'inv', 0) if s else 0))
    return _fq_notify(self, order, qty, price)


_fq_cancel = F.cancel_order


def cancel_order(self, oid):
    CXL[oid] = (self.current_ts_us, CTX[-1] if CTX else 'top')
    return _fq_cancel(self, oid)


S.OrderBook.insert = insert
S.ExchangeSimulator._process_market_event = pme
S.ExchangeSimulator._notify_fill = notify
S.ExchangeSimulator.cancel_order = cancel_order


def instrument(cls):
    """Wrap the strategy's pull paths so a cancel knows which rule sent it."""
    o_fq, o_pull, o_quote, o_slow, o_drift = cls._fq, cls._pull, cls._quote, cls._slow, cls._drift
    o_guard, o_ob = cls._guard, cls.on_order_book_change

    def _fq(self, now, bb, ba, fshift, pb, pa):
        r = o_fq(self, now, bb, ba, fshift, pb, pa)
        self._dbg = dict(now=now, pre=(pb, pa), bb=bb, ba=ba, bid=r[0], ask=r[1])
        return r

    def _slow(self, now, bb, ba):
        v = o_slow(self, now, bb, ba)
        self._sp = v
        return v

    def _drift(self, now, bb, ba):
        v = o_drift(self, now, bb, ba)
        self._dr = v
        return v

    def _pull(self, k):
        side = k & 1
        d = getattr(self, '_dbg', None)
        reason = 'pull?'
        if d is not None:
            now = d['now']
            sg = 1 if side == 0 else -1
            if d['pre'][side]:
                if self.rt_us > 0 and now - self.rt_t[side] < self.rt_us:
                    reason = 'rt'
                elif self.slw_on and getattr(self, '_sp', 0.0) * sg <= -self.slw_thr:
                    reason = 'slw'
                elif self.gate_thr > 0 and getattr(self, '_dr', 0.0) * sg <= -self.gate_thr:
                    reason = 'gate'
                else:
                    reason = 'pre_other'
            else:
                spr = d['ba'] - d['bb']
                behind = (d['bb'] - d['bid']) if side == 0 else (d['ask'] - d['ba'])
                if behind > self.fq_max_behind:
                    h = self.hole[side] >= self.hk_gap if self.hk_gap > 0 else False
                    reason = f'sig_sp{min(spr, 3)}' + ('_hole' if h else '')
                else:
                    reason = 'take'
        CTX.append(reason)
        try:
            return o_pull(self, k)
        finally:
            CTX.pop()

    def _quote(self, j, sign, side, px, now, size):
        k = j & 1
        if self.active[j] and self.quote_px[j] != px:
            CTX.append('reprice_back' if (px - self.quote_px[j]) * sign > 0 else 'reprice_up')
        else:
            CTX.append('quote')
        try:
            return o_quote(self, j, sign, side, px, now, size)
        finally:
            CTX.pop()

    def _guard(self):
        CTX.append('guard')
        try:
            return o_guard(self)
        finally:
            CTX.pop()

    def on_ob(self, snapshot, trades):
        SIM[0] = self
        return o_ob(self, snapshot, trades)

    cls._fq, cls._pull, cls._quote, cls._slow, cls._drift = _fq, _pull, _quote, _slow, _drift
    cls._guard, cls.on_order_book_change = _guard, on_ob
    return cls


def run(a):
    F.MODE['m'] = a.mode
    cls = instrument(F.with_params(F.load_strategy_class(a.strategy), json.loads(a.over)))
    t = time.perf_counter()
    sim = S.ExchangeSimulator(strategy=cls(), config=F.simulation_config(None))
    res = sim.run(Path(a.data))
    curve = sim.pnl_curve(res.pnl)
    t0, t1 = curve[0][0], curve[-1][0]
    out = dict(pnl=res.pnl, hold_start=t0 + 0.75 * (t1 - t0), META=F.META, FILLS=F.FILLS, FX=FX, MQ=MQ, CXL=CXL,
               MID_T=F.MID_T, MID_V=F.MID_V, secs=time.perf_counter() - t)
    Path(a.out).write_bytes(pickle.dumps(out))
    print(a.mode, round(res.pnl), 'secs', round(out['secs']))


def fills_table(d):
    mt = np.array(d['MID_T'], dtype=np.int64)
    mv = np.array(d['MID_V'])
    rows = []
    for (ts, oid, sd, q, px, ioc), fx in zip(d['FILLS'], d['FX']):
        if ioc:
            continue
        i = max(0, min(len(mt) - 1, np.searchsorted(mt, ts + 1_000_000, side='right') - 1))
        m = d['META'][oid]
        rows.append(dict(ts=ts, oid=oid, s=sd, q=q, px=px, mo=sd * (mv[i] - px) * q, mq=d['MQ'].get(oid, -1),
                         age=ts - m.get('at', m['t']), ev=fx[0], spr=fx[1], qsig=sd * (fx[2] - px), pred=sd * fx[3],
                         since_ioc=ts - fx[4], hold=ts >= d['hold_start']))
    return rows


def an(a):
    fr = pickle.loads(Path(a.front).read_bytes())
    of = pickle.loads(Path(a.off).read_bytes())
    F_rows = fills_table(fr)
    O_rows = fills_table(of)
    print('front pnl', round(fr['pnl']), 'off pnl', round(of['pnl']))
    print('passive mo1s: front', round(sum(r['mo'] for r in F_rows)), 'lots', sum(r['q'] for r in F_rows),
          '| off', round(sum(r['mo'] for r in O_rows)), 'lots', sum(r['q'] for r in O_rows))
    # base orders by (side, price): list of (activate t, end t, reason, mq, oid)
    by = defaultdict(list)
    for oid, m in of['META'].items():
        if m['ioc']:
            continue
        c = of['CXL'].get(oid)
        by[(m['s'], m['p'])].append((m.get('at', m['t']), c[0] if c else 1 << 62, c[1] if c else 'none', of['MQ'].get(oid, -1), oid))
    for v in by.values():
        v.sort()
    filled_off = defaultdict(int)
    for r in O_rows:
        filled_off[r['oid']] += r['q']
    # each front fill: "behind" = queued behind market lots at insert (would not be first in base)
    for r in F_rows:
        r['grp'] = 'front0' if r['mq'] == 0 else 'behind'
        lst = by.get((r['s'], r['px']), [])
        st = 'base_none'
        for at, end, rs, mq, oid in reversed(lst):
            if at > r['ts']:
                continue
            if end > r['ts']:
                st = 'base_live_' + ('filled' if filled_off.get(oid) else 'nofill')
            elif r['ts'] - end < 3_000_000:
                st = 'base_cxl:' + rs
            break
        r['base'] = st

    def tab(title, keyf, rows):
        agg = defaultdict(lambda: [0, 0, 0.0, 0.0])
        for r in rows:
            g = agg[keyf(r)]
            g[0] += 1; g[1] += r['q']; g[2] += r['mo']; g[3] += r['mo'] if r['hold'] else 0.0
        print(f'\n== {title}  (n, lots, mo1s, hold_mo1s)')
        for k, g in sorted(agg.items(), key=lambda x: -x[1][2]):
            print(f'  {str(k):34s} {g[0]:7d} {g[1]:8d} {g[2]:10.0f} {g[3]:9.0f}')

    tab('front fills by queue at insert', lambda r: r['grp'], F_rows)
    tab('off fills by queue at insert', lambda r: 'front0' if r['mq'] == 0 else 'behind', O_rows)
    B = [r for r in F_rows if r['grp'] == 'behind']

    def mqb(r):
        m = r['mq']
        return '0' if m == 0 else '<50' if m < 50 else '<200' if m < 200 else '<600' if m < 600 else '600+'
    tab('behind: mq at insert', mqb, B)

    def ageb(r):
        a_ = r['age'] / 1000
        return '<10ms' if a_ < 10 else '<50ms' if a_ < 50 else '<200ms' if a_ < 200 else '<1s' if a_ < 1000 else '<5s' if a_ < 5000 else '5s+'
    tab('behind: resting age at fill', ageb, B)
    tab('behind: base status at that price', lambda r: r['base'], B)
    tab('behind: taker event size', lambda r: '<=10' if r['ev'] <= 10 else '<=50' if r['ev'] <= 50 else '<=200' if r['ev'] <= 200 else '>200', B)
    tab('behind: spread before', lambda r: r['spr'], B)
    tab('behind: quote sig (fair - px, signed toward fill) ', lambda r: '<0' if r['qsig'] < 0 else '<0.3' if r['qsig'] < 0.3 else '<0.6' if r['qsig'] < 0.6 else '<1' if r['qsig'] < 1 else '1+', B)
    tab('behind: since last IOC fill', lambda r: '<200ms' if r['since_ioc'] < 2e5 else '<1s' if r['since_ioc'] < 1e6 else '<5s' if r['since_ioc'] < 5e6 else '5s+', B)
    tab('behind: mq x age', lambda r: mqb(r) + ' ' + ageb(r), B)
    tab('behind: ev x mq', lambda r: ('ev<=50' if r['ev'] <= 50 else 'ev>50') + ' ' + mqb(r), B)
    # base cancels overall: reasons and their count, and whether near front
    rc = defaultdict(lambda: [0, 0])
    for oid, (t, rs) in of['CXL'].items():
        m = of['META'].get(oid)
        if m is None or m['ioc']:
            continue
        rc[rs][0] += 1
        rc[rs][1] += 1 if of['MQ'].get(oid, 1) == 0 else 0
    print('\n== base cancel reasons (n, n with mq0 at insert)')
    for k, v in sorted(rc.items(), key=lambda x: -x[1][0]):
        print(f'  {k:20s} {v[0]:7d} {v[1]:7d}')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd')
    r = sp.add_parser('run')
    r.add_argument('data'); r.add_argument('--mode', default='off'); r.add_argument('--out', required=True)
    r.add_argument('--strategy', default='strategies/mm_r3_gru2.py'); r.add_argument('--over', default='{}')
    n = sp.add_parser('an')
    n.add_argument('front'); n.add_argument('off')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else an(a)


if __name__ == '__main__':
    main()

"""Diagnostic only, never shipped: front-of-queue ceiling + execution anatomy for a strategy on one tape.

    .venv/Scripts/python.exe -X utf8 -m research.diag.frontq_r3 data/round3.csv \
        --strategy strategies/mm_r3_gru2.py --mode off|front [--over '{...}'] [--out x.json]

Adapted from research/diag/sim_frontqueue.py. Monkey-patches the simulator in this process only.
mode=front puts every user resting order at the FRONT of its price level (behind our own earlier ones).
Both modes log every user order and fill and print: taker IOC fill rate (by spread at send, by whether
the touch moved against us during the 5 ms), passive/taker markouts at 100 ms / 1 s / 5 s split by queue
ahead at rest, and the counts of cancels / modifies (queue place lost).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import simulator.simulator as S
from research.run import load_strategy_class, with_params, simulation_config, chunk_metrics

MODE = {'m': 'off'}
STATS = {'front': 0, 'back': 0, 'cancels': 0, 'modifies': 0}
AHEAD = {}          # oid -> market qty ahead at rest
META = {}           # oid -> dict
FILLS = []          # (ts, oid, side(+1/-1), qty, price, ioc)
MID_T = []
MID_V = []
_NEXT = [0]
_orig_insert = S.OrderBook.insert
_orig_submit = S.ExchangeSimulator.submit_order
_orig_cancel = S.ExchangeSimulator.cancel_order
_orig_modify = S.ExchangeSimulator.modify_order
_orig_act = S.ExchangeSimulator._activate_order
_orig_notify = S.ExchangeSimulator._notify_fill
_orig_pme = S.ExchangeSimulator._process_market_event


def _touch(book):
    bb = book._bid_prices[-1] if book._bid_prices else 0
    ba = book._ask_prices[0] if book._ask_prices else 0
    return bb, ba


def insert(self, order):
    if order.owner != 'user':
        return _orig_insert(self, order)
    levels = self._bids if order.side == S._BUY else self._asks
    level = levels.get(order.price)
    mq = 0 if level is None else sum(o.remaining_quantity for o in level.queue if o.owner != 'user')
    AHEAD[order.order_id] = mq
    if MODE['m'] == 'off' or level is None:
        STATS['back' if mq else 'front'] += 1
        return _orig_insert(self, order)
    if order.order_id in self._orders:
        raise ValueError(f'Order {order.order_id} already exists')
    k = 0
    kv = 0
    for o in level.queue:
        if o.owner != 'user':
            break
        k += 1
        if o.remaining_quantity > 0:
            kv += 1
    self._orders[order.order_id] = order
    level.queue.insert(k, order)
    if level.views is not None and order.remaining_quantity > 0:
        level.views.insert(kv, S._view_of(order))
    self._user_quantity[order.side] += order.remaining_quantity
    self._bump_version(order.side)
    AHEAD[order.order_id] = 0
    STATS['front'] += 1


def submit_order(self, request):
    oid = _orig_submit(self, request)
    bb, ba = _touch(self.book)
    META[oid] = dict(t=self.current_ts_us, s=1 if request.side == S._BUY else -1, p=request.price,
                     q=request.quantity, ioc=request.order_type == S._IOC, bb=bb, ba=ba)
    return oid


def cancel_order(self, oid):
    STATS['cancels'] += 1
    return _orig_cancel(self, oid)


def modify_order(self, oid, q):
    STATS['modifies'] += 1
    return _orig_modify(self, oid, q)


def activate(self, item):
    m = META.get(item.order_id)
    if m is not None:
        m['abb'], m['aba'] = _touch(self.book)
        m['at'] = self.current_ts_us
    return _orig_act(self, item)


def notify(self, order, qty, price):
    FILLS.append((self.current_ts_us, order.order_id, 1 if order.side == S._BUY else -1, qty, price,
                  order.order_type == S._IOC))
    return _orig_notify(self, order, qty, price)


def pme(self, event):
    _orig_pme(self, event)
    t = event.timestamp_us
    if t >= _NEXT[0]:
        bb, ba = _touch(self.book)
        if bb and ba:
            MID_T.append(t)
            MID_V.append(0.5 * (bb + ba))
        _NEXT[0] = t + 5000


S.OrderBook.insert = insert
S.ExchangeSimulator.submit_order = submit_order
S.ExchangeSimulator.cancel_order = cancel_order
S.ExchangeSimulator.modify_order = modify_order
S.ExchangeSimulator._activate_order = activate
S.ExchangeSimulator._notify_fill = notify
S.ExchangeSimulator._process_market_event = pme


def analyse(hold_start):
    mt = np.array(MID_T, dtype=np.int64)
    mv = np.array(MID_V)
    f = FILLS
    ts = np.array([x[0] for x in f], dtype=np.int64)
    sd = np.array([x[2] for x in f])
    q = np.array([x[3] for x in f])
    px = np.array([x[4] for x in f], dtype=float)
    ioc = np.array([x[5] for x in f])
    ahead = np.array([AHEAD.get(x[1], -1) for x in f])
    out = {}

    def mo(h):
        i = np.searchsorted(mt, ts + h, side='right') - 1
        i = np.clip(i, 0, len(mt) - 1)
        return sd * (mv[i] - px) * q

    mk = {h: mo(h) for h in (100_000, 1_000_000, 5_000_000)}
    hold = ts >= hold_start

    def grp(mask, name):
        d = dict(n=int(mask.sum()), lots=int(q[mask].sum()))
        for h, v in mk.items():
            d[f'mo{h // 1000}ms'] = round(float(v[mask].sum()))
        d['hold_mo1s'] = round(float(mk[1_000_000][mask & hold].sum()))
        out[name] = d

    grp(ioc, 'taker')
    grp(~ioc, 'passive')
    for lo, hi in ((0, 1), (1, 100), (100, 300), (300, 800), (800, 10**9)):
        grp(~ioc & (ahead >= lo) & (ahead < hi), f'passive_ahead_{lo}_{hi}')
    # taker fill rate
    sent = defaultdict(lambda: [0, 0, 0])   # key -> [orders, lots sent, lots filled]
    filled = defaultdict(int)
    for x in f:
        if x[5]:
            filled[x[1]] += x[3]
    moved = [0, 0, 0]
    for oid, m in META.items():
        if not m['ioc']:
            continue
        spr = m['ba'] - m['bb']
        far = (m['p'] - m['ba']) if m['s'] > 0 else (m['bb'] - m['p'])   # how far past the touch we priced
        fl = filled.get(oid, 0)
        for key in (f'spread_{min(spr, 6)}', f'pastTouch_{max(-1, min(far, 4))}', 'all'):
            r = sent[key]
            r[0] += 1; r[1] += m['q']; r[2] += fl
        if 'aba' in m:
            mv_against = (m['aba'] > m['ba']) if m['s'] > 0 else (m['abb'] < m['bb'])
            if mv_against:
                moved[0] += 1; moved[1] += m['q']; moved[2] += fl
    out['ioc_fill'] = {k: dict(orders=v[0], sent=v[1], filled=v[2], rate=round(v[2] / max(1, v[1]), 3))
                       for k, v in sorted(sent.items())}
    out['ioc_touch_moved_against'] = dict(orders=moved[0], sent=moved[1], filled=moved[2])
    passive_orders = sum(1 for m in META.values() if not m['ioc'])
    out['passive_orders'] = passive_orders
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--strategy', default='strategies/mm_r3_gru2.py')
    ap.add_argument('--mode', default='off')
    ap.add_argument('--over', default='{}')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    MODE['m'] = a.mode
    cls = with_params(load_strategy_class(a.strategy), json.loads(a.over))
    t = time.perf_counter()
    sim = S.ExchangeSimulator(strategy=cls(), config=simulation_config(None))
    res = sim.run(Path(a.data))
    curve = sim.pnl_curve(res.pnl)
    cm = chunk_metrics(curve, 6, 0.25)
    t0, t1 = curve[0][0], curve[-1][0]
    out = dict(strategy=Path(a.strategy).stem, data=a.data, mode=a.mode, over=a.over, pnl=round(res.pnl, 1),
               fills=res.fills, lots=res.traded_volume, breach=round(res.breach_penalty, 1),
               hold=cm['hold_pnl'], stats=dict(STATS), secs=round(time.perf_counter() - t))
    out.update(analyse(t0 + 0.75 * (t1 - t0)))
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

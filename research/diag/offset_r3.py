"""Diagnostic: measure the implied-fair offset of unclamped G limit inserts (oracle_centf's hard-coded 1.42 on R2).

    python -X utf8 -m research.diag.offset_r3 data/round2.csv data/round3.csv ...
For each CSV prints mean side*(ref - price) over the same insert mask oracle_centf uses, where ref is the previous
mid and the robust mid h ms later (h = 0, 50, 100, 300). The variant that gives ~1.42 on round 2 is the R3 offset.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    for c in sys.argv[1:]:
        csv = Path(c)
        df = pd.read_csv(csv, usecols=['Operation', 'Lifespan', 'Side', 'Price'])
        z = np.load(Path('data/features') / (csv.stem + '.npz'))
        ts = z['ts_us']; b = z['bid_px'].astype(float); a = z['ask_px'].astype(float)
        pb = np.r_[0, b[:-1]]; pa = np.r_[0, a[:-1]]
        G = (df.Operation.values == 'Insert') & (df.Lifespan.values == 'G')
        side = np.where(df.Side.values == 'B', 1, -1); px = df.Price.values.astype(float)
        two = (pb > 0) & (pa > 0)
        cl = np.where(side == 1, px >= pa - 1, px <= pb + 1)
        m = G & two & ~cl
        ok = (b > 0) & (a > 0) & (a - b <= 3)
        idx = np.where(ok)[0]; rm = (b + a) / 2
        out = {'prev_mid': np.mean((side * ((pb + pa) / 2 - px))[m])}
        for h in (50, 100, 300, 1000, 3000, 10000):
            k = np.searchsorted(ts, ts + h * 1000, side='right') - 1
            j = np.clip(np.searchsorted(idx, np.maximum(k, 0), side='right') - 1, 0, None)
            fut = rm[idx[j]]
            out[f'rm+{h}ms'] = np.mean((side * (fut - px))[m])
        out['bid'] = np.mean(((pb + pa) / 2 - px)[m & (side == 1)])
        out['ask'] = np.mean((px - (pb + pa) / 2)[m & (side == -1)])
        print(csv.stem, int(m.sum()), {k: round(float(v), 3) for k, v in out.items()}, flush=True)


if __name__ == '__main__':
    main()

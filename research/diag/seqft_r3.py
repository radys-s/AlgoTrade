"""Fine-tune the exported streaming GRU (SEQ_* literals of a strategy) on ALL rows (tr + ho, round3 + mirror).
    torch-env/Scripts/python -X utf8 research/diag/seqft_r3.py --strategy strategies/mm_r3_gru2.py --lr 3e-4 --out logs/seqft_3e-4.txt
Normalisation constants stay as in the literals. --lr 0 only runs the reproduction check."""
from __future__ import annotations
import argparse
import sys
import time
import numpy as np
sys.path.insert(0, 'research/diag')
import seq_r3

NPZ = seq_r3.NPZ
SETS = seq_r3.SETS


def load_literals(path):
    L = open(path, encoding='utf-8').read().split('\n')
    i0 = next(i for i, l in enumerate(L) if l.startswith('SEQ_LITE = '))
    i1 = next(i for i, l in enumerate(L) if l.startswith('SEQ_HEAD = ['))
    i2 = next(i for i in range(i1 + 1, len(L)) if L[i].startswith(']'))
    ns = {}
    exec('\n'.join(L[i0:i2 + 1]), ns)
    return {k: v for k, v in ns.items() if k.startswith('SEQ_')}


def numpy_stream(S, tokn, X, idx):
    """independent numpy replay of the literals (what the strategy computes); tokens already normalised/clipped"""
    wi = np.array(S['SEQ_WI']); bi = np.array(S['SEQ_BI']); wh = np.array(S['SEQ_WH']); bh = np.array(S['SEQ_BH'])
    n = len(bh) // 3; h = np.zeros(n); H = np.empty((len(tokn), n))
    sg = lambda x: 1 / (1 + np.exp(-x))
    for t in range(len(tokn)):
        gi = tokn[t] @ wi + bi; gh = h @ wh + bh
        r = sg(gi[:n] + gh[:n]); zz = sg(gi[n:2 * n] + gh[n:2 * n]); c = np.tanh(gi[2 * n:] + r * gh[2 * n:])
        h = (1 - zz) * c + zz * h; H[t] = h
    a = np.concatenate([X, H[idx]], 1)
    for k, (W, b) in enumerate(S['SEQ_HEAD']):
        a = a @ np.array(W) + np.array(b)
        if k < 2:
            a = np.maximum(a, 0)
    return a[:, 0] * S['SEQ_YSC']


def main(a):
    import torch
    from torch import nn
    dev = 'cuda'
    S = load_literals(a.strategy)
    seq_r3.LITE = bool(S['SEQ_LITE'])
    tm = np.array(S['SEQ_TM']); tsd = np.array(S['SEQ_TSD']); xm = np.array(S['SEQ_XM']); xs = np.array(S['SEQ_XS']); ysc = S['SEQ_YSC']
    nh = len(S['SEQ_BH']) // 3; nf = len(tm)
    z = np.load(NPZ)
    tok = {s: seq_r3.tokens(s) for s in SETS}
    gtok_np = {s: np.clip((tok[s] - tm) / tsd, -8, 8).astype(np.float32) for s in SETS}
    gtok = [torch.tensor(np.vstack([np.zeros((a.T, nf), np.float32), gtok_np[s]]), device=dev) for s in SETS]
    nx = lambda X: torch.tensor(np.clip((X - xm) / xs, -8, 8), dtype=torch.float32, device=dev)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.gru = nn.GRU(nf, nh, batch_first=True)
            s.head = nn.Sequential(nn.Linear(22 + nh, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    net = Net().to(dev)
    T_ = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    sd = {'gru.weight_ih_l0': T_(S['SEQ_WI']).T, 'gru.bias_ih_l0': T_(S['SEQ_BI']), 'gru.weight_hh_l0': T_(S['SEQ_WH']).T, 'gru.bias_hh_l0': T_(S['SEQ_BH'])}
    for k, i in enumerate((0, 2, 4)):
        sd[f'head.{i}.weight'] = T_(S['SEQ_HEAD'][k][0]).T; sd[f'head.{i}.bias'] = T_(S['SEQ_HEAD'][k][1])
    net.load_state_dict(sd)

    def stream(tag):
        net.eval(); out = []
        with torch.no_grad():
            for j, s in enumerate(SETS):
                seq = gtok[j][a.T:]; h = None; H = []
                for c in range(0, len(seq), 4096):
                    o, h = net.gru(seq[c:c + 4096][None].contiguous(), h); H.append(o[0])
                H = torch.cat(H); i = torch.tensor(z[f'{s}_{tag}_idx'].astype(np.int64), device=dev)
                out.append(net.head(torch.cat([nx(z[f'{s}_{tag}_X'][:, :22]), H[i]], 1)).squeeze(1).cpu().numpy() * ysc)
        return out
    ps = stream('ho'); y = [z[f'{s}_ho_y200'] for s in SETS]
    for j, s in enumerate(SETS):
        sub = slice(0, 150000)
        last = int(z[f'{s}_ho_idx'][sub].max()) + 1
        pn = numpy_stream(S, gtok_np[s][:last].astype(np.float64), np.clip((z[f'{s}_ho_X'][sub, :22] - xm) / xs, -8, 8), z[f'{s}_ho_idx'][sub].astype(np.int64))
        print(f'REPRO {s}: corr(torch stream, numpy replay) {np.corrcoef(ps[j][sub], pn)[0, 1]:.6f} maxabs {np.abs(ps[j][sub] - pn).max():.5f} | corr(stream, y) {np.corrcoef(ps[j], y[j])[0, 1]:.4f}', flush=True)
    if a.lr <= 0:
        return
    X = []; tape = []; idx = []; yy = []
    for j, s in enumerate(SETS):
        for tag in ('tr', 'ho'):
            X.append(nx(z[f'{s}_{tag}_X'][:, :22])); idx.append(torch.tensor(z[f'{s}_{tag}_idx'].astype(np.int64), device=dev))
            tape.append(torch.full((len(idx[-1]),), j, device=dev)); yy.append(z[f'{s}_{tag}_y200'])
    X = torch.cat(X); tape = torch.cat(tape); idx = torch.cat(idx)
    ty = torch.tensor(np.clip(np.concatenate(yy) / ysc, -6, 6), dtype=torch.float32, device=dev)
    ar = torch.arange(a.T, device=dev)

    def window(tp, ix):
        out = torch.empty((len(ix), a.T, nf), device=dev)
        for j in range(len(SETS)):
            m = tp == j
            if m.any():
                out[m] = gtok[j][ix[m][:, None] + 1 + ar[None, :]]
        return out
    torch.manual_seed(a.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    nb = (len(ty) + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + np.cos(np.pi * min(i / nb, 1))))
    net.train(); order = torch.randperm(len(ty), device=dev); t0 = time.time(); run = 0
    for s in range(nb):
        b = order[s * a.batch:(s + 1) * a.batch]
        _, h = net.gru(window(tape[b], idx[b]))
        loss = nn.functional.mse_loss(net.head(torch.cat([X[b], h[0]], 1)).squeeze(1), ty[b])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if s % 200 == 0:
            print(f'step {s}/{nb} loss {run:.4f} {time.time() - t0:.0f}s', flush=True)
    ps2 = stream('ho')
    print('post-ft (in-sample) stream corr', [round(float(np.corrcoef(ps2[j], y[j])[0, 1]), 4) for j in range(2)], ' corr with base preds', [round(float(np.corrcoef(ps2[j], ps[j])[0, 1]), 4) for j in range(2)])
    pt = a.out.replace('.txt', '.pt')
    torch.save({'state': net.state_dict(), 'tm': tm, 'tsd': tsd, 'xm': xm, 'xs': xs, 'ysc': ysc, 'T': a.T, 'lite': bool(S['SEQ_LITE'])}, pt)
    seq_r3.export(pt, a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--strategy', default='strategies/mm_r3_gru2.py'); ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--wd', type=float, default=1e-3); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='logs/seqft.txt')
    main(ap.parse_args())

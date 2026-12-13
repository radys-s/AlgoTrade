"""GRU for the 500 ms quote target (exp_r3_qgru). Steps:
    .venv/Scripts/python.exe -X utf8 research/diag/seqq_r3.py build            # -> data/features/seqq_r3.npz (rows + idx + y500)
    torch-env python research/diag/seqq_r3.py head --out logs/seqq_head        # head on the frozen taker GRU's streaming states
    torch-env python research/diag/seqq_r3.py gru --hidden 16 --out logs/seqq_gru --save logs/seqq_gru.pt
    torch-env python research/diag/seqq_r3.py export logs/seqq_gru.pt logs/seqq_gru.py   # SEQ_* literals (separate GRU)
Rows/target = those of mlpq_r3.py (H 500, train first 75 % of round3 + mirror strided by 3, holdout last 25 %), plus the
row index into the event tape so the streaming GRU state can be read at the row. Tokens as in seq_r3.py (13 LITE)."""
from __future__ import annotations

import argparse
import sys
import time
import numpy as np

NPZ = 'data/features/seqq_r3.npz'  # --npz overrides (main reads the module global)
SETS = ('round3', 'round3_mirror')
H = 500


def build():
    sys.path.insert(0, '.')
    from research.diag import pred_rfit_r3, pred_r3
    from research.signals import LATENCY_US, value_before
    feats = list(pred_r3.LEAN)
    out = {}
    for name in SETS:
        ts, cols, rm, mid_ff = pred_rfit_r3.cols_for(name)
        e = value_before(ts, rm, ts + LATENCY_US + H * 1000)
        tgt = e - mid_ff
        tgt[ts + LATENCY_US + H * 1000 > ts[-1]] = np.nan
        valid = np.isfinite(tgt)
        for nm in feats:
            valid &= np.isfinite(cols[nm])
        t_end = ts[0] + 0.75 * (ts[-1] - ts[0])
        tri = np.where(valid & (ts + LATENCY_US + H * 1000 <= t_end))[0][::3]
        hoi = np.where(valid & (ts > t_end))[0]
        for tag, idx in (('tr', tri), ('ho', hoi)):
            out[f'{name}_{tag}_X'] = np.column_stack([cols[c][idx] for c in feats]).astype(np.float32)
            out[f'{name}_{tag}_y'] = tgt[idx].astype(np.float32)
            out[f'{name}_{tag}_idx'] = idx.astype(np.int64)
            out[f'{name}_{tag}_spread'] = cols['spread'][idx].astype(np.float32)
        print(name, len(tri), len(hoi), flush=True)
    np.savez(NPZ, names=np.array(feats), **out)


def build_long(hs, out):
    """Copy of NPZ with the target 'y' replaced by the mean move at t + 5 ms + hs (ms); rows whose horizon runs past the tape keep y500."""
    sys.path.insert(0, '.')
    from research.diag import pred_rfit_r3
    from research.signals import LATENCY_US, value_before
    z = dict(np.load(NPZ))
    for name in SETS:
        ts, cols, rm, mid_ff = pred_rfit_r3.cols_for(name)
        acc = np.zeros(len(ts))
        for h in hs:
            acc += value_before(ts, rm, ts + LATENCY_US + h * 1000) - mid_ff
        tw = acc / len(hs)
        tw[ts + LATENCY_US + max(hs) * 1000 > ts[-1]] = np.nan
        for tag in ('tr', 'ho'):
            idx = z[f'{name}_{tag}_idx']; y = tw[idx]; old = z[f'{name}_{tag}_y']
            bad = ~np.isfinite(y); y[bad] = old[bad]
            print(name, tag, 'corr with y500', round(float(np.corrcoef(y, old)[0, 1]), 4), 'std', round(float(y.std()), 3), 'filled', int(bad.sum()), flush=True)
            z[f'{name}_{tag}_y'] = y.astype(np.float32)
    np.savez(out, **z)


def strat_consts():
    """The baked literals of the strategy (MLPQ, SEQ_*) without importing it (torch-env has no pydantic)."""
    import types
    src = open('strategies/mm_r3_gru.py', encoding='utf8').read()
    i = src.index('MLPQ = {}'); j = src.index('from simulator.models')
    ns = {}; exec(src[i:j], ns)
    return types.SimpleNamespace(**ns)


def main(a):
    import torch
    from torch import nn
    sys.path.insert(0, '.'); sys.path.insert(0, 'research/diag')
    import seq_r3
    seq_r3.LITE = True
    dev = 'cuda'
    z = np.load(NPZ)
    tok = {s: seq_r3.tokens(s) for s in SETS}
    nf = tok[SETS[0]].shape[1]
    ytr = np.concatenate([z[f'{s}_tr_y'] for s in SETS]); ysc = float(ytr.std())
    Xtr = np.vstack([z[f'{s}_tr_X'] for s in SETS]); xm = Xtr.mean(0); xs = Xtr.std(0); xs[xs == 0] = 1
    nx = lambda X: torch.tensor(np.clip((X - xm) / xs, -8, 8), dtype=torch.float32, device=dev)
    torch.manual_seed(a.seed)
    if a.mode == 'head':
        st = strat_consts()
        tm = np.array(st.SEQ_TM); tsd = np.array(st.SEQ_TSD)
        n = len(st.SEQ_BH) // 3
        gru = nn.GRU(nf, n, batch_first=True).to(dev)
        with torch.no_grad():
            f = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=dev)
            gru.weight_ih_l0.copy_(f(st.SEQ_WI).T); gru.bias_ih_l0.copy_(f(st.SEQ_BI))
            gru.weight_hh_l0.copy_(f(st.SEQ_WH).T); gru.bias_hh_l0.copy_(f(st.SEQ_BH))
    else:
        allT = np.vstack([tok[s][::7] for s in SETS]); tm = allT.mean(0); tsd = allT.std(0); tsd[tsd == 0] = 1
        n = a.hidden
        gru = nn.GRU(nf, n, batch_first=True).to(dev)
    gtok = [torch.tensor(np.clip((tok[s] - tm) / tsd, -8, 8), dtype=torch.float32, device=dev) for s in SETS]
    nin = 22 + n
    head = nn.Sequential(nn.Linear(nin, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)).to(dev)

    def states(j):
        seq = gtok[j]; h = None; Hs = []
        with torch.no_grad():
            for c in range(0, len(seq), 8192):
                o, h = gru(seq[c:c + 8192][None].contiguous(), h); Hs.append(o[0])
        return torch.cat(Hs)

    def pack(tag):
        X = [nx(z[f'{s}_{tag}_X']) for s in SETS]
        idx = [torch.tensor(z[f'{s}_{tag}_idx'], device=dev) for s in SETS]
        y = [z[f'{s}_{tag}_y'] for s in SETS]
        return X, idx, y

    tr = pack('tr'); ho = pack('ho')
    ty = [torch.tensor(np.clip(y / ysc, -6, 6), dtype=torch.float32, device=dev) for y in tr[2]]
    ntr = [len(y) for y in ty]
    Ty = torch.cat(ty)

    if a.mode == 'head':
        Hs = [states(j) for j in range(2)]
        Ftr = torch.cat([torch.cat([tr[0][j], Hs[j][tr[1][j]]], 1) for j in range(2)])
        Fho = [torch.cat([ho[0][j], Hs[j][ho[1][j]]], 1) for j in range(2)]
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
        nb = (len(Ty) + a.batch - 1) // a.batch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb)
        t0 = time.time()
        for ep in range(a.epochs):
            head.train(); order = torch.randperm(len(Ty), device=dev)
            for s in range(nb):
                b = order[s * a.batch:(s + 1) * a.batch]
                loss = nn.functional.mse_loss(head(Ftr[b]).squeeze(1), Ty[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            head.eval()
            with torch.no_grad():
                ps = [head(Fho[j]).squeeze(1).cpu().numpy() * ysc for j in range(2)]
            print(f'ep {ep + 1} loss {loss.item():.4f} ho corr r3 {np.corrcoef(ps[0], ho[2][0])[0, 1]:.4f} mirror {np.corrcoef(ps[1], ho[2][1])[0, 1]:.4f} {time.time() - t0:.0f}s', flush=True)
        report(ps, ho[2], z)
        torch.save({'state': head.state_dict(), 'xm': xm, 'xs': xs, 'ysc': ysc}, a.out + '_head.pt')
        return
    # separate GRU: windows of T events ending at the row, then streaming eval
    T = a.T
    ar = torch.arange(T, device=dev)
    padded = [torch.cat([torch.zeros((T, nf), device=dev), g]) for g in gtok]
    params = list(gru.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    tape = torch.cat([torch.full((k,), j, device=dev) for j, k in enumerate(ntr)])
    Xa = torch.cat(tr[0]); Ia = torch.cat(tr[1])
    nb = (len(Ty) + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb)
    t0 = time.time()
    for ep in range(a.epochs):
        gru.train(); head.train(); order = torch.randperm(len(Ty), device=dev)
        for s in range(nb):
            b = order[s * a.batch:(s + 1) * a.batch]
            W = torch.empty((len(b), T, nf), device=dev)
            tb = tape[b]; ib = Ia[b]
            for j in range(2):
                m = tb == j
                if m.any():
                    W[m] = padded[j][ib[m][:, None] + 1 + ar[None, :]]
            _, hN = gru(W)
            loss = nn.functional.mse_loss(head(torch.cat([Xa[b], hN[0]], 1)).squeeze(1), Ty[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        gru.eval(); head.eval()
        with torch.no_grad():
            ps = [head(torch.cat([ho[0][j], states(j)[ho[1][j]]], 1)).squeeze(1).cpu().numpy() * ysc for j in range(2)]
        print(f'ep {ep + 1} loss {loss.item():.4f} STREAM ho corr r3 {np.corrcoef(ps[0], ho[2][0])[0, 1]:.4f} mirror {np.corrcoef(ps[1], ho[2][1])[0, 1]:.4f} {time.time() - t0:.0f}s', flush=True)
    report(ps, ho[2], z)
    state = {'gru.' + k: v for k, v in gru.state_dict().items()}; state.update({'head.' + k: v for k, v in head.state_dict().items()})
    torch.save({'state': state, 'tm': tm, 'tsd': tsd, 'xm': xm, 'xs': xs, 'ysc': ysc, 'T': T, 'lite': True}, a.save or a.out + '.pt')


def report(ps, ys, z):
    """Holdout corr of the new prediction vs the baked 500 ms quote MLP on the same rows."""
    sys.path.insert(0, '.')
    st = strat_consts()
    mean, scale, layers = st.MLPQ[500]
    mean = np.array(mean); scale = np.array(scale)
    for j, s in enumerate(SETS):
        g = np.clip((z[f'{s}_ho_X'].astype(np.float64) - mean) / scale, -8, 8)
        for w, b in layers[:-1]:
            g = np.maximum(g @ np.array(w) + np.array(b), 0.0)
        pm = (g @ np.array(layers[-1][0]) + np.array(layers[-1][1]))[:, 0]
        c = lambda p: np.corrcoef(p, ys[j])[0, 1]
        print(f'{s:14s} new {c(ps[j]):.4f}  MLP500 {c(pm):.4f}  blend {c(0.5 * ps[j] + 0.5 * pm):.4f}')
    np.save('logs/seqq_last_ho.npy', np.concatenate(ps))


def export_head(pt, out):
    """Head on the frozen taker GRU state -> SEQQ_* literals (input = 22 normalised quote features + the taker state)."""
    import torch
    c = torch.load(pt, weights_only=False); st = {k: v.cpu().numpy().astype(np.float64) for k, v in c['state'].items()}
    lst = lambda x: repr(np.round(np.asarray(x, np.float64), 6).tolist())
    nl = chr(10)
    with open(out, 'w') as fh:
        fh.write(f"SEQQ_XM = {lst(c['xm'])}{nl}SEQQ_XS = {lst(c['xs'])}{nl}SEQQ_YSC = {float(c['ysc'])!r}{nl}SEQQ_HEAD = [{nl}")
        for i in (0, 2, 4):
            fh.write(f"    ({lst(st[f'{i}.weight'].T)}, {lst(st[f'{i}.bias'])}),{nl}")
        fh.write(']' + nl)
    print('wrote', out)


def export(pt, out):
    sys.path.insert(0, 'research/diag')
    import seq_r3
    seq_r3.export(pt, out)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(); sys.exit()
    if sys.argv[1] == 'build_long':  # build_long <out.npz> <h1,h2,...>
        build_long([int(x) for x in sys.argv[3].split(',')], sys.argv[2]); sys.exit()
    if sys.argv[1] == 'export_head':
        export_head(sys.argv[2], sys.argv[3]); sys.exit()
    if sys.argv[1] == 'export':
        export(sys.argv[2], sys.argv[3]); sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('--T', type=int, default=128); ap.add_argument('--hidden', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=6); ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=3e-3); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--wd', type=float, default=1e-3); ap.add_argument('--out', default='logs/seqq'); ap.add_argument('--save', default='')
    ap.add_argument('--npz', default='')
    a = ap.parse_args()
    if a.npz:
        NPZ = a.npz
    main(a)

"""seqe: ensembles of streaming GRU taker predictors (research/diag/seq_r3.py / seq2_r3.py checkpoints + the GRU exported
into strategies/mm_r3_gru2.py's SEQ_* tables), scored offline on the STREAM holdout (one state carried over each tape).
    $USERPROFILE/torch-env/Scripts/python -X utf8 research/diag/seqe_r3.py ens logs/seq2_s2.pt logs/seq2_s3.pt ...
        (BASE = the exported GRU is always member 0; prints corr / edge sums of every subset average)
    $USERPROFILE/torch-env/Scripts/python -X utf8 research/diag/seqe_r3.py lit logs/seq2_s2.pt 2 logs/seqe_lit2.py
        (python literals SEQ2_* for strategies/exp_r3_ens2.py)
Rows, split, targets: data/features/mlp2_r3.npz (holdout = last 25 % of round3 + mirror)."""
from __future__ import annotations

import ast
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, '.')
from research.diag import seq_r3  # noqa: E402

STRAT = 'strategies/mm_r3_gru2.py'
SETS = ('round3', 'round3_mirror')


def base_ckpt():
    """The exported GRU, rebuilt from the strategy's SEQ_* literals as a checkpoint dict (numpy, torch layout)."""
    lit = {}
    for ln in open(STRAT, encoding='utf8').read().split('\nSEQ_HEAD = [')[0].splitlines():
        if ln.startswith('SEQ_') and ' = ' in ln:
            k, v = ln.split(' = ', 1); lit[k] = ast.literal_eval(v)
    src = open(STRAT, encoding='utf8').read()
    head = ast.literal_eval('[' + src.split('\nSEQ_HEAD = [', 1)[1].split('\n]', 1)[0] + ']')
    st = {'gru.weight_ih_l0': np.array(lit['SEQ_WI']).T, 'gru.bias_ih_l0': np.array(lit['SEQ_BI']),
          'gru.weight_hh_l0': np.array(lit['SEQ_WH']).T, 'gru.bias_hh_l0': np.array(lit['SEQ_BH'])}
    for j, (w, b) in zip((0, 2, 4), head):
        st[f'head.{j}.weight'] = np.array(w).T; st[f'head.{j}.bias'] = np.array(b)
    return {'state': st, 'tm': np.array(lit['SEQ_TM']), 'tsd': np.array(lit['SEQ_TSD']), 'xm': np.array(lit['SEQ_XM']),
            'xs': np.array(lit['SEQ_XS']), 'ysc': float(lit['SEQ_YSC'])}


def load(pt):
    import torch
    if pt == 'BASE':
        return base_ckpt()
    c = torch.load(pt, weights_only=False)
    c['state'] = {k: v.cpu().numpy() for k, v in c['state'].items()}
    return c


def stream_preds(c, tok, z):
    """Holdout predictions (ticks) of one checkpoint run streaming over each whole tape."""
    import torch
    from torch import nn
    dev = 'cuda'
    st = c['state']; nh = st['gru.weight_hh_l0'].shape[1]; nf = st['gru.weight_ih_l0'].shape[1]
    gru = nn.GRU(nf, nh, batch_first=True).to(dev)
    head = nn.Sequential(nn.Linear(st['head.0.weight'].shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)).to(dev)
    with torch.no_grad():
        for k, v in st.items():
            mod, name = (gru, k[4:]) if k.startswith('gru.') else (head, k[5:])
            dict(mod.named_parameters())[name].copy_(torch.tensor(np.asarray(v), dtype=torch.float32))
    out = []
    with torch.no_grad():
        for s in SETS:
            seq = torch.tensor(np.clip((tok[s] - c['tm']) / c['tsd'], -8, 8), dtype=torch.float32, device=dev)
            h = None; H = []
            for i in range(0, len(seq), 8192):
                o, h = gru(seq[i:i + 8192][None].contiguous(), h); H.append(o[0])
            H = torch.cat(H)
            idx = torch.tensor(z[f'{s}_ho_idx'].astype(np.int64), device=dev)
            X = torch.tensor(np.clip((z[f'{s}_ho_X'][:, :22] - c['xm']) / c['xs'], -8, 8), dtype=torch.float32, device=dev)
            out.append(head(torch.cat([X, H[idx]], 1)).squeeze(1).cpu().numpy() * c['ysc'])
    return np.concatenate(out)


def score(p, y, spr, n0):
    c = (np.corrcoef(p[:n0], y[:n0])[0, 1], np.corrcoef(p[n0:], y[n0:])[0, 1])
    e = []
    for thr in (0.2, 0.5, 1.0):
        hit = np.abs(p) >= spr / 2 + thr
        e.append((np.sign(p[hit]) * y[hit]).sum())
    return c, e


def ens(pts):
    z = np.load(seq_r3.NPZ)
    seq_r3.LITE = True
    tok = {s: seq_r3.tokens(s) for s in SETS}
    y = np.concatenate([z[f'{s}_ho_y200'] for s in SETS]); spr = np.concatenate([z[f'{s}_ho_spread'] for s in SETS])
    n0 = len(z['round3_ho_idx'])
    names = ['BASE'] + pts; P = []
    for n in names:
        cache = f'logs/seqe_cache_{os.path.basename(n)}.npy'
        if os.path.exists(cache):
            P.append(np.load(cache))
        else:
            P.append(stream_preds(load(n), tok, z)); np.save(cache, P[-1].astype(np.float32))
        c, e = score(P[-1], y, spr, n0)
        print(f'{n:28s} corr {c[0]:.4f} {c[1]:.4f}  edge {e[0]:.0f} {e[1]:.0f} {e[2]:.0f}', flush=True)
    rows = []
    for k in range(2, min(5, len(names)) + 1):
        for sub in itertools.combinations(range(len(names)), k):
            if 0 not in sub and k > 3:
                continue
            p = np.mean([P[i] for i in sub], 0); c, e = score(p, y, spr, n0)
            rows.append((min(c), sub, c, e))
    rows.sort(key=lambda r: -r[0])
    for _, sub, c, e in rows[:25]:
        print('+'.join(os.path.basename(names[i]).replace('.pt', '') for i in sub).ljust(48),
              f'corr {c[0]:.4f} {c[1]:.4f}  edge {e[0]:.0f} {e[1]:.0f} {e[2]:.0f}')


def lit(pt, k, out):
    c = load(pt); st = c['state']
    lst = lambda x: repr(np.round(np.asarray(x, np.float64), 6).tolist())
    p = f'SEQ{k}_'
    with open(out, 'w') as fh:
        fh.write(f"{p}TM = {lst(c['tm'])}\n{p}TSD = {lst(c['tsd'])}\n{p}XM = {lst(c['xm'])}\n{p}XS = {lst(c['xs'])}\n{p}YSC = {float(c['ysc'])!r}\n")
        fh.write(f"{p}WI = {lst(st['gru.weight_ih_l0'].T)}\n{p}BI = {lst(st['gru.bias_ih_l0'])}\n")
        fh.write(f"{p}WH = {lst(st['gru.weight_hh_l0'].T)}\n{p}BH = {lst(st['gru.bias_hh_l0'])}\n{p}HEAD = [\n")
        for i in (0, 2, 4):
            fh.write(f"    ({lst(st[f'head.{i}.weight'].T)}, {lst(st[f'head.{i}.bias'])}),\n")
        fh.write(']\n')
    print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1] == 'ens':
        ens(sys.argv[2:])
    elif sys.argv[1] == 'lit':
        lit(sys.argv[2], int(sys.argv[3]), sys.argv[4])

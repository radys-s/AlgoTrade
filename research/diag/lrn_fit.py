import pickle, numpy as np, sys
rows, mids, pnl = pickle.load(open('logs/lrn/a.pkl','rb'))
mt = np.array([m[0] for m in mids]); mv = np.array([m[1] for m in mids], float)/2
t = np.array([r[0] for r in rows]); s = np.array([r[1] for r in rows]); px = np.array([r[2] for r in rows], float)
trig = np.array([r[3] for r in rows]); X = np.array([r[5] for r in rows], float)
def fut(h):
    i = np.searchsorted(mt, t+h, side='right')-1
    return mv[np.clip(i,0,len(mv)-1)]
y = s*(0.5*fut(150000)+0.5*fut(1000000)-px)
cut = t.min()+0.75*(t.max()-t.min())
tr = t<=cut; ho = ~tr
print('rows',len(t),'trig',trig.sum(),'trig train',trig[tr].sum(),'hold',trig[ho].sum())
print('mean edge trig',y[trig==1].mean(),'near',y[trig==0].mean())
w0 = np.array((0.33621,0.35298,-0.13085,0.08787,-0.06731,-0.07166,-0.02034,-0.05597,0.04044,0.01135,0.00098,-0.00014,0.0224,0.00119,0.10873))
def score_w(w): return w[0]+X@w[1:]
def fit(mask, lam):
    A = np.c_[np.ones(mask.sum()), X[mask]]; mu = A.std(0); mu[0]=1
    An = A/mu
    w = np.linalg.solve(An.T@An+lam*np.eye(A.shape[1])*len(An)*1e-3, An.T@y[mask])
    return w/mu
for name,w in (('old',w0),('refit',fit(tr,1.0))):
    sc = score_w(w)
    for nm,m in (('train',tr),('hold',ho)):
        tm = m&(trig==1); nm2 = m&(trig==0)
        print(name,nm,'corr trig',np.corrcoef(sc[tm],y[tm])[0,1],'corr near',np.corrcoef(sc[nm2],y[nm2])[0,1])
        for q in (5,20,50): print('  trig score pct',q,np.percentile(sc[tm],q))
        print('  near pct 95,99',np.percentile(sc[nm2],[95,99]))
    if name=='refit': print(list(np.round(w,5)))

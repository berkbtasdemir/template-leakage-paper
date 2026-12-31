from n_common import *
for n in('ssjf','ltr'):
    d=filt(BASE,n)
    for f in(0,1):
        te,A,g=arms(d,f); tr=A['template']; com=(d.pn>=100).to_numpy(); own=np.setdiff1d(np.flatnonzero(com&~np.isin(g,g[tr])),te); own=own[np.isin(g[own],np.unique(g[te]))]; r=np.random.default_rng(7); own=r.permutation(own); rank=pd.Series(g[own]).groupby(g[own]).cumcount().to_numpy()
        for k in(1,5):
            add=own[rank<k]; ix=np.r_[r.permutation(tr)[:NTR-len(add)],add]; ix=np.random.default_rng(1).permutation(ix); go('results_few',f'{n}_{f}_k{k}',n,d,ix,te,g,n=n,f=f,k=k,changed=len(add)/NTR,templates=int(len(set(g[add]))))

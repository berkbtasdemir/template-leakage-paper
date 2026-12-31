# Cheap follow-ups on saved predictions (added 2026-12-30 while drafting; exploratory). One thread, idle priority.
import os; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import ctypes,heapq,json,numpy as np,pandas as pd
from scipy.stats import kendalltau
k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()),0x40)
NTR,NTE=8000,2000; base=pd.read_parquet('p_data.parquet'); ts=base.merge(pd.read_parquet('p_ts.parquet'),on='conv'); lm=pd.read_parquet('lm_data.parquet')
def fn(path,a,env):
    s=open(path,encoding='utf8').read(); i=s.index(a); src=s[i:s.index('def batches(')]; ns=dict(os=os,np=np,pd=pd,NTR=NTR,NTE=NTE); os.environ.update(env); exec(src,ns); return ns['arms']
def pairs(y,p,g,h):      # Kendall concordance split into pairs inside one template and pairs across openings, templated test chats only
    y,p,g=y[h],p[h],g[h]; i,j=np.triu_indices(len(y),1); s=np.sign(y[i]-y[j])*np.sign(p[i]-p[j]); u=y[i]!=y[j]; w=g[i]==g[j]; return s[u&w].mean(),s[u&~w].mean(),(u&w).sum()/u.sum()
def wait(y,key,r,rho=.9):
    t=np.cumsum(r.exponential(y.mean()/rho,len(y))); q=[];now=0;i=0;w=0;n=len(y)
    while i<n or q:
        if not q: now=max(now,t[i])
        while i<n and t[i]<=now: heapq.heappush(q,(key[i],i)); i+=1
        _,j=heapq.heappop(q); w+=now-t[j]; now+=y[j]
    return w/n
rows=[]
for data in('wild0','wild1','wild2','wild3','wild4','lmsys'):
    for n in('ssjf','ltr','pars'):
        if data=='wild0': D,A,F=base,fn('p_run.py','def arms(',{}),'results/{n}_{f}_{a}.npy'
        elif data=='lmsys': D,A,F=lm,fn('p_lm.py','def arms(',{}),'results_lmsys/{n}_{f}_{a}.npy'
        else: D,A,F=ts,fn('p_rep.py','SEED=int',dict(SPLIT=data[-1],MODE='template')),'results_rep/{n}_template'+data[-1]+'_{f}_{a}.npy'
        d=(D[(D.rtok>1)&(D.rtok<512)] if n=='ssjf' else D).reset_index(drop=True)
        for f in(0,1):
            te,X,g=A(d,f); Y=(d.rchars if n=='pars' else d.rtok).to_numpy(float); tok=d.rtok.to_numpy(float)
            for a in('random','template'):
                z=np.load(F.format(n=n,f=f,a=a)); assert np.array_equal(z[:,0],Y[te]),('order',data,n,f,a); h=z[:,2]==0; ix=X[a]; m=pd.Series(Y[ix]).groupby(g[ix]).mean(); lk=pd.Series(g[te]).map(m).fillna(Y[ix].mean()).to_numpy(); r=dict(data=data,n=n,f=f,a=a,tau=kendalltau(z[:,0],z[:,1])[0],seen=np.isin(g[te],g[ix]).mean(),share=h.mean(),ntpl=len(set(g[te][h])))
                r['inside'],r['across'],r['inshare']=pairs(z[:,0],z[:,1],g[te],h); r['t_tau']=kendalltau(z[h,0],z[h,1])[0]; r['look']=kendalltau(z[h,0],lk[h])[0] if lk[h].std()>0 else 0; r['look_all']=kendalltau(z[:,0],lk)[0] if lk.std()>0 else 0
                yy=tok[te]; S=[];PF=[]
                for q in range(8):
                    c=np.random.default_rng(q).integers(0,NTE,4000); W=lambda key:wait(yy[c],key,np.random.default_rng(q)); F0=W(np.arange(4000)); S.append(1-W(z[c,1])/F0); PF.append(1-W(yy[c])/F0)
                r['queue'],r['perfect']=np.mean(S),np.mean(PF); rows.append(r)
R=pd.DataFrame(rows); R.to_csv('extra.csv',index=False); R['set']=np.where(R.data=='lmsys','lmsys','wild'); pd.set_option('display.width',250); print(R.groupby(['set','n','a'])[['tau','t_tau','look','look_all','inside','across','inshare','queue','perfect','seen','share','ntpl']].mean().round(3).to_string())

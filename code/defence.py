import os; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import sys,re,heapq,numpy as np,pandas as pd,ctypes
from scipy.stats import kendalltau
k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()),0x40)
src=open('p_run.py',encoding='utf8').read(); a=src.index('def arms('); NTR,NTE=8000,2000; exec(src[a:src.index('def batches(')])
D0=pd.read_parquet('p_data.parquet'); T=lambda y,p:kendalltau(y,p)[0]; res={}
print('3. LOOKUP BASELINE (average training length for the same opening, else overall average)')
for n in('ssjf','ltr'):
    d=(D0[(D0.rtok>1)&(D0.rtok<512)] if n=='ssjf' else D0).reset_index(drop=True); S=[]
    for f in(0,1):
        te,A,g=arms(d,f); y=d.rtok.to_numpy(float)
        for arm in('random','template'):
            z=np.load(f'results/{n}_{f}_{arm}.npy'); assert np.array_equal(z[:,0],y[te]),'order mismatch'; ix=A[arm]; m=pd.Series(y[ix]).groupby(g[ix]).mean(); lk=pd.Series(g[te]).map(m).fillna(y[ix].mean()).to_numpy(); h=z[:,2]==1; S.append((arm,T(y[te],lk),T(y[te],z[:,1]),T(y[te][~h],lk[~h]) if lk[~h].std()>0 else 0,T(y[te][~h],z[~h,1])))
            res[n,arm,f]=(z[:,0],z[:,1])
    s=pd.DataFrame(S,columns=['arm','lookup_all','model_all','lookup_templated','model_templated']).groupby('arm').mean().round(3); print(n); print(s.to_string()); print('  lookup reaches',round(100*s.loc['random','lookup_templated']/s.loc['random','model_templated']),'% of the model on templated chats, random split')
print('\n5. QUEUE SIMULATION: average waiting time saved vs first-come-first-served (one server, busy 90% of the time)')
def wait(y,key,r,rho=.9):
    t=np.cumsum(r.exponential(y.mean()/rho,len(y))); q=[];now=0;i=0;w=0;n=len(y)
    while i<n or q:
        if not q: now=max(now,t[i])
        while i<n and t[i]<=now: heapq.heappush(q,(key[i],i)); i+=1
        _,j=heapq.heappop(q); w+=now-t[j]; now+=y[j]
    return w/n
for n in('ssjf','ltr'):
    o={}
    for (nn,arm,f),(y,p) in res.items():
        if nn!=n: continue
        for s in range(20):
            r=np.random.default_rng(s); i=r.integers(0,len(y),4000); Y,Pp=y[i],p[i]; F=wait(Y,np.arange(4000),np.random.default_rng(s)); o.setdefault(arm,[]).append(1-wait(Y,Pp,np.random.default_rng(s))/F); o.setdefault('perfect',[]).append(1-wait(Y,Y,np.random.default_rng(s))/F)
    print(' ',n,{k:f'{100*np.mean(v):.0f}%' for k,v in o.items()})
print('\n6. HOW MANY CHATS SHARE AN OPENING, by length of opening (this 60K sample)')
t=D0.text.str.lower().str.replace(r'[^a-z0-9]','',regex=True)
for L in(30,60,100,200):
    x=t[t.str.len()>=L].str[:L]; c=x.map(x.value_counts()); print(f'  first {L}: shared by >=3 chats {100*(c>=3).sum()/len(t):.0f}%, by >=10 {100*(c>=10).sum()/len(t):.0f}% of all chats')

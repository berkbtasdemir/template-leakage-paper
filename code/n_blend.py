# Test D: running mean per opening, blended with the frozen past-trained model, in time order. One thread, idle priority.
import os; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,numpy as np,pandas as pd,ctypes
from scipy.stats import kendalltau
k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()),0x40)
NTR,NTE=8000,2000; ts=pd.read_parquet('p_data.parquet').merge(pd.read_parquet('p_ts.parquet'),on='conv')
s=open('p_rep.py',encoding='utf8').read(); i=s.index('SEED=int'); ns=dict(os=os,np=np,pd=pd,NTR=NTR,NTE=NTE); os.environ.update(SPLIT='1',MODE='time'); exec(s[i:s.index('def batches(')],ns)
R=[]
for n in('ssjf','ltr'):
    d=(ts[(ts.rtok>1)&(ts.rtok<512)] if n=='ssjf' else ts).reset_index(drop=True); te,X,g=ns['arms'](d,0); y=d.rtok.to_numpy(float); ly=np.log(y); t=d.ts.to_numpy('datetime64[s]').astype('int64'); com=(d.pn.to_numpy()>=100)[te]
    G=pd.DataFrame(dict(g=g,t=t,ly=ly)).sort_values('t',kind='stable'); H={a:(b.t.to_numpy(),np.r_[0,b.ly.cumsum().to_numpy()]) for a,b in G.groupby('g')}
    for arm in('past','mixed'):
        z=np.load(f'results_rep/{n}_time1_0_{arm}.npy'); assert np.array_equal(z[:,0],y[te]); p=z[:,1]; tr=np.sort(y[X[arm]])
        lp=np.log(np.clip(p,1,None)) if n=='ssjf' else np.log(np.quantile(tr,(pd.Series(p).rank().to_numpy()-.5)/len(p)))
        tau=lambda v,m=slice(None):kendalltau(y[te][m],v[m])[0]; R.append(dict(n=n,arm=arm,kind='frozen model',m='',delay=0,tau=tau(p),common=tau(p,com),other=tau(p,~com)))
        if arm=='mixed': continue
        for delay in(0,3600,86400):
            c=np.zeros(NTE); S=np.zeros(NTE)
            for q,(x,gg) in enumerate(zip(te,g[te])):
                tt,cs=H[gg]; c[q]=np.searchsorted(tt,t[x]-delay,'left'); S[q]=cs[int(c[q])]      # only chats strictly earlier than this one
            if delay==0: print(n,'share with history',(c>0).mean().round(3),'median count',np.median(c[c>0]))
            R.append(dict(n=n,arm=arm,kind='mean only',m='',delay=delay,**dict(zip(('tau','common','other'),(lambda v:(tau(v),tau(v,com),tau(v,~com)))(np.where(c>0,S/np.maximum(c,1),np.log(tr).mean()))))))
            for m in((.3,1,3,10) if delay==0 else(1,)): v=(S+m*lp)/(c+m); R.append(dict(n=n,arm=arm,kind='blend',m=m,delay=delay,tau=tau(v),common=tau(v,com),other=tau(v,~com)))
R=pd.DataFrame(R); R.to_csv('blend.csv',index=False); print(R.round(3).to_string())

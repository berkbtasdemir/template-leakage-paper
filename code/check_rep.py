import os,re,numpy as np,pandas as pd
s=open('p_rep.py',encoding='utf8').read(); src=s[s.index('SEED=int'):s.index('def batches(')]; NTR,NTE=8000,2000; D=pd.read_parquet('p_data.parquet').merge(pd.read_parquet('p_ts.parquet'),on='conv')
for n in('ssjf','ltr'):
    d=(D[(D.rtok>1)&(D.rtok<512)] if n=='ssjf' else D).reset_index(drop=True)
    for mode,sd in(('template',1),('template',2),('time',1)):
        os.environ.update(SPLIT=str(sd),MODE=mode); ns=dict(os=os,np=np,pd=pd,NTR=NTR,NTE=NTE); exec(src,ns)
        for f in((0,) if mode=='time' else(0,1)):
            te,A,g=ns['arms'](d,f); print(n,mode,sd,f,'templated test share',round((d.pn.iloc[te]>=100).mean(),2),{k:(len(x),'overlap',round(float(np.isin(g[te],g[x]).mean()),2)) for k,x in A.items()})

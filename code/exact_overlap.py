# How many WildChat test chats would still have a template in training after exact (normalized) duplicate prompts are removed. Totals only.
import os,re,numpy as np,pandas as pd
D=pd.read_parquet('p_data.parquet'); s=open('p_run.py',encoding='utf8').read(); i=s.index('def arms('); ns=dict(os=os,np=np,pd=pd,NTR=8000,NTE=2000); exec(s[i:s.index('def batches(')],ns)
nz=lambda t:' '.join(re.sub(r'[^\w\s]|_',' ',t.lower()).split())
for n in('ltr/pars','ssjf'):
    d=(D[(D.rtok>1)&(D.rtok<512)] if n=='ssjf' else D).reset_index(drop=True); d['full']=d.text.map(nz); o=[]
    for f in(0,1):
        te,A,g=ns['arms'](d,f); tr=A['random']; T,R=d.iloc[te],d.iloc[tr]; ex=T.full.isin(set(R.full)).to_numpy(); op=np.isin(g[te],g[tr]); keep=~R.full.isin(set(T.full)).to_numpy(); op2=np.isin(g[te],g[tr][keep]); o.append((op.mean(),ex.mean(),op2.mean(),(~keep).mean()))
    print(n,'opening in train, exact prompt in train, opening still in train after removing exact, share of train removed',np.round(np.mean(o,0),3))

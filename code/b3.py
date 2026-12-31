import re,pandas as pd,numpy as np
NZ=re.compile(r'[^a-z0-9]+'); q=pd.read_parquet('ext/bench/all.parquet'); q['ok']=[len(NZ.sub(' ',x.lower()).split())>=13 for x in q.q]; h=pd.read_parquet('hits.parquet')
x=h.groupby(['b','i']).agg(e=('end','nunique'),n=('conv','nunique'),ips=('ip','nunique')).reset_index(); T=q.groupby('b').ok.agg(['size','sum']); 
o=pd.DataFrame(dict(items=T['size'],testable=T['sum'],any=x.groupby('b').size(),both=x[x.e==2].groupby('b').size(),convs=h.groupby('b').conv.nunique(),ips=h.groupby('b').ip.nunique(),first=h.groupby('b').ts.min().dt.date)).fillna(0); o['pct_both']=(100*o.both/o.testable).round(1); print(o.sort_values('pct_both',ascending=False).to_string())
f=pd.read_parquet('first.parquet'); print('rows',len(f)); print(f.ua.str.extract(r'^([A-Za-z\-_]+)')[0].value_counts().head(15).to_string())
g=f[f.pre!=''].groupby('pre').agg(n=('conv','size'),ips=('ip','nunique')); f['pn']=f.pre.map(g.n).fillna(1); f['mo']=f.ts.dt.to_period('Q').astype(str)
for k in (10,100,1000): print(f'share of chats whose first 60 chars are shared by >={k} chats: {(f.pn>=k).mean():.3f}')
print(f.groupby('mo').agg(n=('conv','size'),t100=('pn',lambda s:(s>=100).mean()),ips=('ip','nunique')).round(3).to_string())

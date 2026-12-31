import pandas as pd,numpy as np
d=pd.read_parquet('w.parquet'); t=pd.read_parquet('text.parquet').set_index('conv').text
f=pd.read_parquet('first.parquet',columns=['conv','pre']); print('rows sharing a conversation id with an earlier row:',len(f)-f.conv.nunique())
g=d[d.pre!=''].groupby('pre').agg(n=('conv','size'),ips=('ip','nunique'),a=('ts','min'),b=('ts','max'),c=('conv',list)); g=g.nlargest(16,'n')
have=set(t.index)
for p,r in g.iterrows():
    e=next((c for c in r.c if c in have),None); print(r.n,'ips',r.ips,str(r.a)[:10],str(r.b)[:10],'|',' '.join(t[e].split())[:95] if e else '?')
for k in (20,100,1000,10000): print(f'>={k}: {(d.pn>=k).mean():.3f}',end='  ')
e=d[d.ts<'2024-08-01']; print('\nchats before Aug 2024 (period of the older, widely used release): template share',round(e.tpl.mean(),3),'n',len(e))
s=d.merge(t.rename('text'),left_on='conv',right_index=True).sample(frac=1,random_state=0); s=s[s.pre!='']
import re; N=re.compile(r'[^a-z0-9]+'); q=s.text.map(lambda x:N.sub(' ',x.lower()).strip())
for L in (60,120,200):
    z=q[q.str.len()>=L].str[:L]; print(f'150k sample, first {L} chars shared by >=10 in sample: {(z.map(z.value_counts())>=10).sum()/150025:.3f}')

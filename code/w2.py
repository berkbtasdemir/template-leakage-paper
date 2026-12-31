import glob,re,pandas as pd,hashlib
a=pd.read_parquet(glob.glob('C:/Users/Berk/research/semantic-cache-clock/data/raw/arena/data/*.parquet')[0],columns=['conversation_a']); N=re.compile(r'[^a-z0-9]+'); p=pd.Series([N.sub(' ',(c[0]['content'] or '').lower()).strip() for c in a.conversation_a]); q=p[p.str.len()>=60].str[:60]; k=q.map(q.value_counts())
print('Arena control:',len(p),'>=10 share',round((k>=10).sum()/len(p),4),'distinct such openings',q[k>=10].nunique())

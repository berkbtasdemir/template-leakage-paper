import sys,glob,pandas as pd,numpy as np,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
from concurrent.futures import ProcessPoolExecutor
def init():
    global KEEP; KEEP=pa.array(pd.read_parquet('keep.parquet').conv)
def f(p):
    O=[]
    for b in pq.ParquetFile(p).iter_batches(batch_size=8000,columns=['conversation_hash','conversation.list.element.content']):
        b=b.filter(pc.is_in(b['conversation_hash'],value_set=KEEP))
        if len(b): O.append(pd.DataFrame(dict(conv=b['conversation_hash'].to_pylist(),text=[(x[0]['content'] or '')[:1500] for x in b['conversation'].to_pylist()])))
    return pd.concat(O)
if __name__=='__main__':
    f1=pd.read_parquet('first.parquet').drop_duplicates('conv'); g=f1[f1.pre!=''].groupby('pre').conv.agg(['size','first']); f1['pn']=f1.pre.map(g['size']).fillna(1)
    c=pd.read_parquet('convs.parquet',columns=['conv','lang','rtok','rchars','turns','refuse']).drop_duplicates('conv'); d=f1.merge(c,on='conv'); d['tpl']=d.pn>=100; d['api']=~d.ua.str.startswith('Mozilla'); d['hr']=d.ts.dt.hour; d.to_parquet('w.parquet')
    s=d.groupby('tpl').agg(chats=('conv','size'),one_turn=('turns',lambda x:(x<=1).mean()),api=('api','mean'),ips=('ip','nunique'),mean_turns=('turns','mean'),med_reply_chars=('rchars','median'),english=('lang',lambda x:(x=='English').mean()),refuse=('refuse','mean'),prompt_med=('n','median')).T; s['ALL']=[len(d),(d.turns<=1).mean(),d.api.mean(),d.ip.nunique(),d.turns.mean(),d.rchars.median(),(d.lang=='English').mean(),d.refuse.mean(),d.n.median()]; print(s.round(3).to_string())
    print('distinct templates >=100:',(g['size']>=100).sum(),' share held by top 10/50:',[round(g['size'].nlargest(k).sum()/len(d),3) for k in(10,50)])
    print('language mix all vs non-template:'); print(pd.concat([d.lang.value_counts(normalize=True).head(8),d[~d.tpl].lang.value_counts(normalize=True)],axis=1).dropna(how='any').head(8).round(3).to_string())
    m=d.ts.dt.to_period('Q').astype(str); print('chats per quarter all / non-template'); print(pd.concat([m.value_counts().sort_index(),m[~d.tpl].value_counts().sort_index()],axis=1).T.to_string())
    x=np.random.default_rng(0); print('size-matched sharing (33k random chats, >=10 share):',[round((lambda q:(q[q!=''].map(q[q!=''].value_counts())>=10).sum()/len(q))(d.pre.sample(33000,random_state=i)),3) for i in range(3)])
    top=g.nlargest(25,'size'); pd.DataFrame(dict(conv=list(dict.fromkeys(list(top['first'])+list(d.conv.sample(150000,random_state=0)))))).to_parquet('keep.parquet')
    with ProcessPoolExecutor(10,initializer=init) as ex: T=pd.concat(ex.map(f,sorted(glob.glob(sys.argv[1]+'/*.parquet')))).drop_duplicates('conv'); 
    T.to_parquet('text.parquet'); t=T.set_index('conv').text; A=d[d.pre.isin(top.index)].groupby('pre').agg(ips=('ip','nunique'),days=('ts',lambda s:(s.max()-s.min()).days))
    for p,r in top.iterrows(): print(int(r['size']),A.ips[p],A.days[p],'|',' '.join(t.get(r['first'],'?').split())[:120])

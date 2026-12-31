import sys,glob,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
from concurrent.futures import ProcessPoolExecutor
def init(k):
    global K; K=pa.array(pd.read_parquet(k).conv)
def f(p):
    O=[]
    for b in pq.ParquetFile(p).iter_batches(batch_size=8000,columns=['conversation_hash','conversation.list.element.content']):
        b=b.filter(pc.is_in(b['conversation_hash'],value_set=K))
        if len(b): O.append(pd.DataFrame(dict(conv=b['conversation_hash'].to_pylist(),text=[(x[0]['content'] or '')[:8000] for x in b['conversation'].to_pylist()])))
    return pd.concat(O) if O else None
if __name__=='__main__':
    S,W,out=sys.argv[1:]; d=pd.read_parquet(S+'/w.parquet'); d=d[(d.model=='gpt-4o-2024-08-06')&(d.rtok>0)&(d.n>0)].sample(60000,random_state=0); d.to_parquet(S+'/pk.parquet')
    with ProcessPoolExecutor(10,initializer=init,initargs=(S+'/pk.parquet',)) as ex: T=pd.concat([x for x in ex.map(f,sorted(glob.glob(W+'/*.parquet'))) if x is not None]).drop_duplicates('conv')
    d=d.merge(T,on='conv'); d[['conv','ip','pre','pn','rtok','rchars','text']].to_parquet(out); print(len(d),'template share',(d.pn>=100).mean().round(3),'tokens in 1-512',((d.rtok>1)&(d.rtok<512)).mean().round(3))

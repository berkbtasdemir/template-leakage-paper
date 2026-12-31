import sys,glob,re,collections,hashlib,pandas as pd,pyarrow.parquet as pq,pyarrow.compute as pc,ahocorasick
from concurrent.futures import ProcessPoolExecutor
NZ=re.compile(r'[^a-z0-9]+'); norm=lambda s:NZ.sub(' ',s.lower()).strip()
def init():
    global A; A=ahocorasick.Automaton(); d=pd.read_parquet('ext/bench/all.parquet'); P=collections.defaultdict(list)
    for b,i,q in zip(d.b,d.i,d.q):
        w=norm(q).split()
        if len(w)>=13: P[' '+' '.join(w[:13])+' '].append((b,i,0)); P[' '+' '.join(w[-13:])+' '].append((b,i,1))
    for p,v in P.items(): A.add_word(p,v)
    A.make_automaton()
def f(p):
    H=[];M=[]
    for b in pq.ParquetFile(p).iter_batches(batch_size=4000,columns=['conversation_hash','model','hashed_ip','timestamp','header.user-agent','conversation.list.element.content','conversation.list.element.role']):
        c=b['conversation']; v=c.flatten(); par=pc.list_parent_indices(c).to_numpy(); usr=v.field('role').to_pylist(); 
        h,mo,ip,ts=[b[k].to_pylist() for k in('conversation_hash','model','hashed_ip','timestamp')]; ua=b['header'].field('user-agent').to_pylist(); seen=set()
        for j,(r,t) in enumerate(zip(usr,v.field('content').to_pylist())):
            if r!='user': continue
            k=int(par[j]); n=norm((t or '')[:60000])
            if k not in seen: seen.add(k); M.append((h[k],mo[k],ip[k],ts[k],(ua[k] or '')[:60],hashlib.md5(n[:60].encode()).hexdigest()[:12] if len(n)>=60 else '',len(n)))
            got=set()
            for _,vs in A.iter(' '+n+' '): got.update(vs)
            for (bb,i,e) in got: H.append((bb,i,e,h[k],mo[k],ip[k],ts[k]))
    return H,M
if __name__=='__main__':
    F=sorted(glob.glob(sys.argv[1]+'/*.parquet'))
    with ProcessPoolExecutor(10,initializer=init) as ex: R=list(ex.map(f,F))
    pd.DataFrame([x for r in R for x in r[0]],columns=['b','i','end','conv','model','ip','ts']).to_parquet('hits.parquet'); pd.DataFrame([x for r in R for x in r[1]],columns=['conv','model','ip','ts','ua','pre','n']).to_parquet('first.parquet')

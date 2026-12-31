import os; os.environ.update(OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import sys,re,glob,hashlib,ctypes,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=ctypes.c_void_p; h=ctypes.c_void_p(k.GetCurrentProcess()); k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]; k.SetPriorityClass(h,0x40); k.SetProcessAffinityMask(h,0x3000); pa.set_cpu_count(1)
NZ=re.compile(r'[^a-z0-9]+'); O=[]; rows=0; r=np.random.default_rng(0)
for p in sorted(glob.glob(sys.argv[1]+'/data/*.parquet')):
    for b in pq.ParquetFile(p).iter_batches(batch_size=4000,columns=['conversation_id','model','conversation']):
        for i,m,c in zip(b['conversation_id'].to_pylist(),b['model'].to_pylist(),b['conversation'].to_pylist()):
            rows+=1
            if len(c)<2: continue
            t=c[0]['content'] or ''; n=NZ.sub(' ',t[:4000].lower()).strip(); keep=m=='vicuna-13b' and c[0]['role']=='user' and c[1]['role']=='assistant' and c[1]['content'] and n; O.append((i,m,hashlib.md5(n[:60].encode()).hexdigest()[:12] if len(n)>=60 else '',t[:8000] if keep and r.random()<.2 else None,c[1]['content'] if keep else None) if keep else (i,m,hashlib.md5(n[:60].encode()).hexdigest()[:12] if len(n)>=60 else '',None,None))
            if O[-1][3] is None: O[-1]=O[-1][:3]+(None,None)
d=pd.DataFrame(O,columns=['conv','model','pre','text','rep']); del O; print('rows',rows,'usable',len(d),'repeated ids',d.conv.duplicated().sum()); d=d.drop_duplicates('conv')
v=d.pre[d.pre!=''].value_counts(); d['pn']=d.pre.map(v).fillna(1).astype(int); print('all models: chats sharing an opening with >=100 chats',round((d.pn>=100).mean(),3),'>=10',round((d.pn>=10).mean(),3)); q=d[d.model=='vicuna-13b']; print('vicuna-13b chats',len(q),'>=100',round((q.pn>=100).mean(),3),'>=10',round((q.pn>=10).mean(),3),'largest',v.head(5).tolist())
d=d[d.text.notna()]; print('candidates',len(d)); d=d.sample(min(60000,len(d)),random_state=0)
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('lmsys/vicuna-13b-v1.3'); L=[]
R=d.rep.tolist()
for i in range(0,len(R),1000): L+=[len(x) for x in T(R[i:i+1000],add_special_tokens=False)['input_ids']]
d['rtok']=L; d['rchars']=d.rep.str.len(); d['ip']=''; d=d[d.rtok>0]; d[['conv','ip','pre','pn','rtok','rchars','text']].to_parquet('lm_data.parquet'); print('saved',len(d),'template share',round((d.pn>=100).mean(),3),'1-512 tokens',round(((d.rtok>1)&(d.rtok<512)).mean(),3))

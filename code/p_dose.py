import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import ctypes; _k=ctypes.WinDLL('kernel32'); _k.GetCurrentProcess.restype=ctypes.c_void_p; _h=ctypes.c_void_p(_k.GetCurrentProcess()); _k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert _k.SetPriorityClass(_h,0x40) and _k.SetProcessAffinityMask(_h,0xC000)   # idle priority, last 2 of 16 threads
import sys,json,random,time,pathlib,numpy as np,pandas as pd,torch
from scipy.stats import kendalltau
D=pathlib.Path(__file__).parent; TP=D/'third_party'; sys.path[:0]=[str(TP/'LLM-serving-with-proxy-models/output-token-len-prediction'),str(TP/'PARS/predictor_train/scripts'),str(TP/'vllm-ltr/train')]
from transformers import AutoTokenizer,AutoConfig,AutoModelForSequenceClassification,get_scheduler,get_linear_schedule_with_warmup
name,smoke=sys.argv[1],len(sys.argv)>2; dev='cuda'; assert torch.cuda.is_available(); torch.set_num_threads(1); torch.cuda.set_per_process_memory_fraction(.8); NTR,NTE=(96,48) if smoke else (8000,2000)
def seed(s=42): random.seed(s);np.random.seed(s);torch.manual_seed(s)
SEED=int(os.environ['SPLIT']); MODE='dose'+os.environ['SHARE']+'_'; SHARE=int(os.environ['SHARE'])/100
def arms(d,f):
    g=np.where(d.pre!='',d.pre,d.conv); r=np.random.default_rng(1000+SEED); I=np.arange(len(d))
    if MODE=='time':
        o=np.argsort(d.ts.to_numpy(),kind='stable'); c=int(.8*len(o)); past,fut=o[:c],o[c:]; te=r.permutation(fut)[:NTE]; A={'past':past,'pastnew':past[~np.isin(g[past],g[te])],'mixed':np.setdiff1d(I,te)}
    else:
        v=pd.Series(g).value_counts(); big=sorted(v[v>1].index,key=lambda k:(-v[k],k)); h={}
        for q in range(0,len(big),2):
            z=r.integers(0,2)
            for w,k in enumerate(big[q:q+2]): h[k]=(z+w)%2
        half=np.array([h.get(x,-1) for x in g]); half[half<0]=r.integers(0,2,(half<0).sum()); com=(d.pn>=100).to_numpy(); rr=np.random.default_rng(3000+SEED)
        def pick(pool,n):
            k=round(n*SHARE); a,b=pool[com[pool]],pool[~com[pool]]; assert len(a)>=k and len(b)>=n-k,(len(a),len(b)); return np.r_[rr.permutation(a)[:k],rr.permutation(b)[:n-k]]
        te=pick(I[half==f],NTE); A={'random':pick(np.setdiff1d(I,te),NTR),'template':pick(I[half!=f],NTR)}
    return te,{k:np.random.default_rng(2000+SEED).permutation(x)[:NTR] for k,x in A.items()},g
def batches(n,b,sh): 
    o=np.random.permutation(n) if sh else np.arange(n); return [o[i:i+b] for i in range(0,n,b)]
class Tok:
    def __init__(s,m,L,side='right'): s.t=AutoTokenizer.from_pretrained(m); s.t.truncation_side=side; s.L=L
    def enc(s,x): return s.t(list(x),truncation=True,max_length=s.L)['input_ids']
    def pad(s,X): 
        m=max(map(len,X)); p=s.t.pad_token_id; return torch.tensor([x+[p]*(m-len(x)) for x in X],device=dev),torch.tensor([[1]*len(x)+[0]*(m-len(x)) for x in X],device=dev)
amp=lambda: torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda')
def predict(fn,T,X):
    o=sorted(range(len(X)),key=lambda i:len(X[i])); P=np.empty(len(X))
    with torch.no_grad():      # full precision, so scores are not rounded into ties
     if True:
        for i in range(0,len(o),64): j=o[i:i+64]; P[j]=fn(*T.pad([X[q] for q in j])).float().view(-1).cpu().numpy()
    return P
def ssjf(tr,te):
    import latency_prediction as L; L.FLAG_BERT_TUNING=True; L.FLAG_VICUNA_DATA_ONLY=True; m='bert-base-uncased'; T=Tok(m,512,'left'); M=L.BertRegressionModel(AutoConfig.from_pretrained(m),m,hidden_dim=128).to(dev)
    X=T.enc(tr.text); mu,sd=tr.rtok.mean(),tr.rtok.std(); y=torch.tensor(((tr.rtok-mu)/sd).to_numpy(),dtype=torch.float32,device=dev); op=torch.optim.AdamW(M.parameters(),lr=1e-5); B=16; E=6; sc=get_scheduler('linear',op,0,E*int(np.ceil(len(X)/B)))
    for e in range(E):
        M.train()
        if e==3:
            for p in M.bert.parameters(): p.requires_grad=False
            for g in op.param_groups: g['lr']=1e-4
        for b in batches(len(X),B,True):
            with amp(): out=M(*T.pad([X[i] for i in b]))
            l=torch.nn.functional.mse_loss(out.float(),y[b]); op.zero_grad(); l.backward(); op.step(); sc.step()
    M.eval(); return predict(M,T,T.enc(te.text))*sd+mu
def ltr(tr,te):
    from allrank.models.losses.listMLE import listMLE; m='facebook/opt-125m'; T=Tok(m,512); M=AutoModelForSequenceClassification.from_pretrained(m,num_labels=1,dtype=torch.float32).to(dev); M.config.use_cache=False; M.gradient_checkpointing_enable()
    X=T.enc(tr.text); y=8192-np.minimum(8192,tr.rtok.to_numpy()); op=torch.optim.Adam(M.parameters(),lr=2e-5,weight_decay=.01)
    for e in range(5):
        M.train()
        for b in batches(len(X),64,True):
            with amp(): out=M(*T.pad([X[i] for i in b])).logits
            l=listMLE(out.float().view(1,-1),torch.tensor(y[b],device=dev,dtype=torch.float32).view(1,-1)); op.zero_grad(); l.backward(); op.step()
    M.eval(); return -predict(lambda a,b:M(a,b).logits,T,T.enc(te.text))
def pars(tr,te):
    import train_pairwise_bert as R; m='bert-base-uncased'; T=Tok(m,128); M=R.PairwiseRanker(m).to(dev); X=T.enc(tr.text); n=len(X); y=tr.rchars.to_numpy(); r=random.Random(42); P=[]
    for i in range(n):
        c=a=0
        while c<10 and a<100:
            a+=1; j=r.randint(0,n-1)
            if i==j or abs(y[i]-y[j])/max(y[i],y[j],1)<.2: continue
            P.append((i,j,1. if y[i]>y[j] else -1.)); c+=1
    P=np.array(P); op=torch.optim.AdamW(M.parameters(),lr=2e-5,weight_decay=.01); B=128; N=3*int(np.ceil(len(P)/B)); sc=get_linear_schedule_with_warmup(op,int(.1*N),N); cr=torch.nn.MarginRankingLoss(margin=1.)
    for e in range(3):
        M.train()
        for b in batches(len(P),B,True):
            op.zero_grad()
            for c in range(0,len(b),32):      # same batch of 128 pairs, gradients accumulated in chunks to fit memory
                q=P[b[c:c+32]]; k=len(q)
                with amp(): s=M.score(*T.pad([X[int(i)] for i in np.r_[q[:,0],q[:,1]]]))
                (cr(s[:k].float(),s[k:].float(),torch.tensor(q[:,2],device=dev,dtype=torch.float32))*k/len(b)).backward()
            torch.nn.utils.clip_grad_norm_(M.parameters(),1.); op.step(); sc.step()
    M.eval(); return predict(M.score,T,T.enc(te.text))
def native(name,te,p):
    y=(te.rchars if name=='pars' else te.rtok).to_numpy()
    if name=='ssjf': return dict(MAE=float(np.abs(y-p).mean()),R2=float(1-((y-p)**2).sum()/((y-y.mean())**2).sum()))
    if name=='pars': r=np.random.default_rng(0); i,j=r.integers(0,len(y),(2,20000)); k=np.abs(y[i]-y[j])/np.maximum(np.maximum(y[i],y[j]),1)>=.2; return dict(pair_acc=float(((p[i]>p[j])==(y[i]>y[j]))[k].mean()))
    return {}
d=pd.read_parquet(D/'p_data.parquet').merge(pd.read_parquet(D/'p_ts.parquet'),on='conv'); d=d[(d.rtok>1)&(d.rtok<512)] if name=='ssjf' else d; d=d.reset_index(drop=True); out=D/('smoke' if smoke else 'results_dose'); out.mkdir(exist_ok=True)
for f in ((0,) if MODE=='time' else (0,1)):
    te,A,g=arms(d,f); T=d.iloc[te]; hum=(T.pn<100).to_numpy()
    for a in A:      # order only; every run is seeded separately
        ix=A[a]
        F=out/f'{name}_{MODE}{SEED}_{f}_{a}.json'
        if F.exists() and not smoke: continue
        assert not set(ix)&set(te) and len(ix)==NTR and len(te)==NTE; ov=float(np.isin(g[te],g[ix]).mean()); assert a not in('template','pastnew') or ov==0; assert a!='user' or not set(d.ip.iloc[ix])&set(T.ip)
        seed(); t=time.time(); p=dict(ssjf=ssjf,ltr=ltr,pars=pars)[name](d.iloc[ix],T); y=(T.rchars if name=='pars' else T.rtok).to_numpy(); tau=lambda m:float(kendalltau(y[m],p[m])[0])
        r=dict(name=name,fold=f,arm=a,mode=MODE,split=SEED,tau=tau(np.ones(len(y),bool)),tau_human=tau(hum),tau_template=tau(~hum) if (~hum).any() else None,share=SHARE,train_share=float((d.pn.iloc[ix]>=100).mean()),overlap=ov,distinct=len(np.unique(p)),template_share=float((~hum).mean()),sec=round(time.time()-t),**native(name,T,p)); json.dump(r,open(F,'w')); np.save(str(F)[:-5]+'.npy',np.c_[y,p,hum]); print(r if not smoke else {k:r[k] for k in('name','fold','arm','overlap','template_share','train_share','sec')},flush=True)
    if smoke: break

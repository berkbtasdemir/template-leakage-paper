# Times old vs new training steps on identical batches. Keeps no scores. Usage: speed_bench.py ltr_old|ltr_new|pars_old|pars_new
import os,sys
W=sys.argv[1]; n=W.split('_')[0]; os.environ.update(SPLIT='1',SHARE='60'); sys.argv=['p_dose.py',n]
s=open('p_dose.py',encoding='utf8').read(); G={'__file__':os.path.abspath('p_dose.py'),'__name__':'bench'}
exec(s[:s.index("d=pd.read_parquet")],G)
import time,random,numpy as np,pandas as pd,torch
d=pd.read_parquet('p_data.parquet').sample(8000,random_state=1); amp,Tok,dev=G['amp'],G['Tok'],'cuda'; G['seed']()
if n=='ltr':
    from allrank.models.losses.listMLE import listMLE
    m='facebook/opt-125m'; T=Tok(m,512); M=G['AutoModelForSequenceClassification'].from_pretrained(m,num_labels=1,dtype=torch.float32).to(dev); M.config.use_cache=False
    if W=='ltr_old': M.gradient_checkpointing_enable()
    X=T.enc(d.text); y=d.rtok.to_numpy(); op=torch.optim.Adam(M.parameters(),lr=2e-5,weight_decay=.01); M.train(); BT=G['batches'](8000,64,True)[:35]
    # worst case for memory: every prompt at full length
    BT[0]=np.array(sorted(range(8000),key=lambda i:-len(X[i]))[:64])
    for k,b in enumerate(BT):
        if k==5: torch.cuda.synchronize(); t=time.time()
        with amp(): out=M(*T.pad([X[i] for i in b])).logits
        l=listMLE(out.float().view(1,-1),torch.tensor(y[b],device=dev,dtype=torch.float32).view(1,-1)); op.zero_grad(); l.backward(); op.step()
else:
    import train_pairwise_bert as R
    m='bert-base-uncased'; T=Tok(m,128); M=R.PairwiseRanker(m).to(dev); X=T.enc(d.text); L=np.array([len(x) for x in X]); g=np.random.default_rng(0); P=g.integers(0,8000,(35*128,2)); op=torch.optim.AdamW(M.parameters(),lr=2e-5,weight_decay=.01); cr=torch.nn.MarginRankingLoss(margin=1.); M.train()
    for k in range(35):
        if k==5: torch.cuda.synchronize(); t=time.time()
        b=P[k*128:k*128+128]; op.zero_grad()
        if W=='pars_old': C=[np.r_[b[c:c+32,0],b[c:c+32,1]] for c in range(0,128,32)]; S=[]
        if W=='pars_old':
            for q in C:
                with amp(): z=M.score(*T.pad([X[i] for i in q]))
                (cr(z[:32].float(),z[32:].float(),torch.ones(32,device=dev))*32/128).backward()
        else:
            # same 128 pairs and same summed loss; only which pairs share a chunk changes, so there is less padding
            b=b[np.argsort(L[b].max(1),kind='stable')]
            for c in range(0,128,32):
                q=b[c:c+32]
                if W=='pars_sort':
                    with amp(): z=M.score(*T.pad([X[i] for i in np.r_[q[:,0],q[:,1]]]))
                    z=z.float().view(-1)
                else:
                    hi=L[q].argmax(1); r=np.arange(32); seq=np.r_[q[r,hi],q[r,1-hi]]
                    with amp(): u=M.score(*T.pad([X[i] for i in seq[:32]])); v=M.score(*T.pad([X[i] for i in seq[32:]]))
                    u,v=u.float().view(-1),v.float().view(-1); h=torch.tensor(hi==0,device=dev); z=torch.cat([torch.where(h,u,v),torch.where(h,v,u)])
                (cr(z[:32],z[32:],torch.ones(32,device=dev))*32/128).backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(),1.); op.step()
torch.cuda.synchronize(); print(W,'ms/step',round((time.time()-t)/30*1000),'peak GB',round(torch.cuda.max_memory_reserved()/2**30,1),flush=True)

from n_common import *; from transformers import AutoModelForCausalLM
m='Qwen/Qwen2.5-1.5B-Instruct'; T=AutoTokenizer.from_pretrained(m,padding_side='left',local_files_only=True); M=AutoModelForCausalLM.from_pretrained(m,dtype=torch.bfloat16,local_files_only=True).to(dev).eval(); LIM=int(sys.argv[1]) if len(sys.argv)>1 else 12000
d=BASE.sample(20000,random_state=5); P=[T.apply_chat_template([dict(role='user',content=t)],tokenize=False,add_generation_prompt=True) for t in d.text]; n=np.array([len(x) for x in T(P,add_special_tokens=False)['input_ids']]); k=np.flatnonzero(n<=1024)[:LIM]; d=d.iloc[k].reset_index(drop=True); P=[P[i] for i in k]; n=n[k]; o=np.argsort(-n,kind='stable'); L=np.zeros(len(d),int); C=np.zeros(len(d),int); H=None; t=time.time(); i=0; layers=[7,14,21,28]; CK=D/'gen_part.npz'
if LIM==12000 and CK.exists(): Z=np.load(CK); L,C,H,i=Z['L'],Z['C'],Z['H'],int(Z['i']); assert np.array_equal(Z['o'],o); print('resumed at',i)
torch.manual_seed(i)
eos=set(M.generation_config.eos_token_id)
with torch.no_grad():
    while i<len(o):
        w=int(n[o[i]]); b=min(256,60000//w); nb=globals().get('nb',0)+1; j=o[i:i+b]; q=T([P[x] for x in j],return_tensors='pt',padding=True,add_special_tokens=False).to(dev); h=[]
        for c in range(0,len(j),32):
            S=M.model(input_ids=q['input_ids'][c:c+32],attention_mask=q['attention_mask'][c:c+32],output_hidden_states=True,use_cache=False).hidden_states; h.append(torch.stack([S[l][:,-1] for l in layers],1).float().cpu().numpy()); del S
        h=np.concatenate(h)
        H=np.zeros((len(d),)+h.shape[1:],np.float32) if H is None else H; H[j]=h
        y=M.generate(**q,max_new_tokens=512,do_sample=True,temperature=1.,top_p=1.,top_k=0,repetition_penalty=1.)[:,q['input_ids'].shape[1]:].cpu().numpy(); e=np.isin(y,list(eos)); L[j]=np.where(e.any(1),e.argmax(1)+1,y.shape[1])
        for x,yy,l in zip(j,y,L[j]): C[x]=len(T.decode(yy[:l],skip_special_tokens=True))
        i+=len(j); 
        torch.cuda.empty_cache(); print('peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),end=' ') ; (LIM==12000 and not os.environ.get('FIRST') and (nb%5==0 or i==len(o))) and np.savez(CK,L=L,C=C,H=H,i=i,o=o); print(i,round(time.time()-t),'s mean',L[o[:i]].mean().round(1),flush=True)
        if os.environ.get('FIRST'): sys.exit(0)
if LIM==12000: d['rtok']=L.astype(float); d['rchars']=C; d.to_parquet('q_data.parquet'); np.save('q_hidden.npy',H)
print('at limit',(L>=512).mean(),'templated',(d.pn>=100).mean())

import time,sys; t0=time.time()
from n_common import *; from transformers import AutoModelForCausalLM; print('import',round(time.time()-t0,1),flush=True)
if len(sys.argv)>1: _k.SetPriorityClass(_h,0x4000); _k.SetProcessAffinityMask(_h,0xF000)
m='Qwen/Qwen2.5-1.5B-Instruct'; T=AutoTokenizer.from_pretrained(m,padding_side='left'); M=AutoModelForCausalLM.from_pretrained(m,dtype=torch.bfloat16).to(dev).eval(); print('load',round(time.time()-t0,1),M.config._attn_implementation,flush=True)
q=T(['Write a long story about a fox.']*128,return_tensors='pt').to(dev)
for b in(16,128):
    z={k:v[:b] for k,v in q.items()}; t=time.time()
    with torch.no_grad(): y=M.generate(**z,max_new_tokens=60,min_new_tokens=60,do_sample=True,top_k=0,temperature=1.,top_p=1.,repetition_penalty=1.)
    torch.cuda.synchronize(); print(b,'ms/step',round((time.time()-t)/60*1000),'peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)

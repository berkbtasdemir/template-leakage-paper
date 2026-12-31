import sys,shutil,pathlib,numpy as np,pandas as pd,torch
import n_common as c
def stub(tr,te): return np.random.rand(len(te))
for k in('ssjf','ltr','pars'): c.FN[k]=stub
src=open('n_few.py').read().replace("'results_few'","'reh_few'").replace('from n_common import *','from n_common import *'); exec(src)
q=c.BASE.sample(12000,random_state=5).reset_index(drop=True); s=open('n_qwen.py').read().replace("Q=pd.read_parquet('q_data.parquet')","Q=q").replace("H=np.load('q_hidden.npy')","H=np.random.default_rng(0).normal(size=(12000,2,64)).astype('f4')").replace("'results_qwen'","'reh_qwen'"); exec(s)
for p in('reh_few','reh_qwen'): shutil.rmtree(p)
print('REHEARSAL OK')

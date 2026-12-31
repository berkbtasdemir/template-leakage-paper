# Separate recheck: own tau-b from saved predictions, no shared chats, blend recomputed with plain loops.
import os; os.environ.update(OMP_NUM_THREADS='1')
import json,glob,math,numpy as np,pandas as pd
def tau(x,y):
    a=b=c=0.
    for i in range(0,len(x),250): p=np.sign(x[i:i+250,None]-x[None]); q=np.sign(y[i:i+250,None]-y[None]); a+=(p*q).sum(); b+=(p!=0).sum(); c+=(q!=0).sum()
    return a/math.sqrt(b*c)
bad=n=0
for F in sorted(glob.glob('results_few/*.json')+glob.glob('results_defs/*.json')+glob.glob('results_qwen/*.json')):
    r=json.load(open(F)); z=np.load(F[:-5]+'.npy'); h=z[:,2]>0; v=[tau(z[:,0],z[:,1]),tau(z[h,0],z[h,1]),tau(z[~h,0],z[~h,1])]; e=max(abs(p-r[k]) for p,k in zip(v,('tau','tau_human','tau_template'))); n+=1; bad+=e>1e-6; e>1e-6 and print('BAD',F,e)
print('score files',n,'bad',bad)
for m in('ssjf','ltr'):
    for f in(0,1):
        q={a:np.load(f'results_qwen/{m}_{f}_{a}.npy')[:,0] for a in('random','template')}; assert np.array_equal(q['random'],q['template'])
        k=[np.load(f'results_few/{m}_{f}_k{j}.npy')[:,0] for j in(1,5)]+[np.load(f'results/{m}_{f}_random.npy')[:,0]]; assert np.array_equal(k[0],k[1]) and np.array_equal(k[1],k[2])
print('same test chats in every arm')
s=open('n_blend.py',encoding='utf8').read(); exec(s[:s.index('R=[]')]); T=pd.read_csv('blend.csv')
for m in('ssjf','ltr'):
    d=(ts[(ts.rtok>1)&(ts.rtok<512)] if m=='ssjf' else ts).reset_index(drop=True); te,X,g=ns['arms'](d,0); z=np.load(f'results_rep/{m}_time1_0_past.npy'); y=d.rtok.to_numpy(float); tt=d.ts.to_numpy('datetime64[s]').astype('int64'); tr=np.sort(y[X['past']]); assert tt[X['past']].max()<=tt[te].min(),'past after test'
    base=np.log(np.maximum(z[:,1],1)) if m=='ssjf' else np.log(np.quantile(tr,(pd.Series(z[:,1]).rank().to_numpy()-.5)/len(z)))
    P={}
    for i,a in enumerate(g): P.setdefault(a,[]).append(i)
    for de in(0,3600,86400):
        v=[]
        for x,b in zip(te,base): w=[math.log(y[i]) for i in P[g[x]] if tt[i]<tt[x]-de]; v.append((sum(w)+b)/(len(w)+1))
        u=tau(y[te],np.array(v)); w=float(T[(T.n==m)&(T.arm=='past')&(T.kind=='blend')&(T.m==1)&(T.delay==de)].tau.iloc[0]); print(m,de,'%.4f saved %.4f'%(u,w),'OK' if abs(u-w)<1e-3 else 'BAD')

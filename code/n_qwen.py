from n_common import *; NTR,NTE=4000,1000; Q=pd.read_parquet('q_data.parquet'); Q['i']=np.arange(len(Q)); H=np.load('q_hidden.npy')
def ridge(tr,te):      # hidden state at the last prompt token -> log reply length; layer and penalty chosen on a random tenth of training
    y=np.log(tr.rtok.to_numpy()); r=np.random.default_rng(0).permutation(len(tr)); v,u=r[:len(r)//10],r[len(r)//10:]; best=None
    def fit(l,X,yy,a):
        A=torch.tensor(H[X.i.to_numpy(),l],device=dev,dtype=torch.float64); mu,sd=A.mean(0),A.std(0)+1e-6; A=(A-mu)/sd; m=yy.mean(); w=torch.linalg.solve(A.T@A+a*len(A)*torch.eye(A.shape[1],device=dev,dtype=torch.float64),A.T@torch.tensor(yy-m,device=dev)); return lambda Z:(((torch.tensor(H[Z.i.to_numpy(),l],device=dev,dtype=torch.float64)-mu)/sd)@w).cpu().numpy()+m
    for l in range(H.shape[1]):
        for a in(.003,.01,.03,.1,.3,1,3): t=kendalltau(y[v],fit(l,tr.iloc[u],y[u],a)(tr.iloc[v]))[0]; best=max(best or (t,l,a),(t,l,a))
    print('picked',best); return fit(best[1],tr,y,best[2])(te)
FN['ridge']=ridge
for n in('ridge','ssjf','ltr'):
    d=filt(Q,n)
    for f in(0,1):
        te,A,g=arms(d,f)
        for a in('random','template'): r=go('results_qwen',f'{n}_{f}_{a}',n,d,A[a],te,g,n=n,f=f,arm=a,capped=float((d.rtok.iloc[te]>=512).mean())); assert a=='random' or r['overlap']==0

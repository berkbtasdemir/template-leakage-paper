# Exploratory: blend the new-template models with a running mean of earlier chats of the same opening, five splits, three predictors; plus the time test's queue saving and resampling range.
src=open('n_blend.py',encoding='utf8').read(); exec(src[:src.index("s=open('p_rep.py'")])
e=open('extra.py',encoding='utf8').read(); import heapq; exec(e[e.index('def fn('):e.index('def pairs(')]); exec(e[e.index('def wait('):e.index('rows=[]')])
def hist(d,g,te,col,delay=0):
    ly=np.log(d[col].to_numpy(float)); t=d.ts.to_numpy('datetime64[s]').astype('int64'); G=pd.DataFrame(dict(g=g,t=t,ly=ly)).sort_values('t',kind='stable'); need=set(g[te]); H={a:(b.t.to_numpy(),np.r_[0,b.ly.cumsum().to_numpy()]) for a,b in G[G.g.isin(need)].groupby('g')}; c=np.array([np.searchsorted(H[a][0],x-delay,'left') for a,x in zip(g[te],t[te])]); return c,np.array([H[a][1][n] for a,n in zip(g[te],c)])
def tolog(n,p,tr): return np.log(np.clip(p,1,None)) if n=='ssjf' else np.log(np.quantile(tr,(pd.Series(p).rank().to_numpy()-.5)/len(p)))
def queue(yy,key):
    S=[]
    for q in range(8): c=np.random.default_rng(q).integers(0,NTE,4000); W=lambda k:wait(yy[c],k,np.random.default_rng(q)); S.append(1-W(key[c])/W(np.arange(4000)))
    return np.mean(S)
R=[]
for sp in range(5):
    for n in('ssjf','ltr','pars'):
        A,F=(fn('p_run.py','def arms(',{}),'results/{n}_{f}_{a}.npy') if sp==0 else (fn('p_rep.py','SEED=int',dict(SPLIT=str(sp),MODE='template')),'results_rep/{n}_template'+str(sp)+'_{f}_{a}.npy')
        d=(ts[(ts.rtok>1)&(ts.rtok<512)] if n=='ssjf' else ts).reset_index(drop=True); col='rchars' if n=='pars' else 'rtok'
        for f in(0,1):
            te,X,g=A(d,f); y=d[col].to_numpy(float)
            if sp==0: assert np.array_equal(np.load(F.format(n=n,f=f,a='template'))[:,0],y[te])
            c,S=hist(d,g,te,col); z=np.load(F.format(n=n,f=f,a='template')); assert np.array_equal(z[:,0],y[te]); lp=tolog(n,z[:,1],np.sort(y[X['template']])); v=(S+lp)/(c+1); w=np.load(F.format(n=n,f=f,a='random'))[:,1]; tk=d.rtok.to_numpy(float)[te]
            R.append(dict(sp=sp,n=n,f=f,new=kendalltau(y[te],z[:,1])[0],blend=kendalltau(y[te],v)[0],random=kendalltau(y[te],w)[0],q_new=queue(tk,z[:,1]),q_blend=queue(tk,v),q_random=queue(tk,w)))
R=pd.DataFrame(R); R.to_csv('blend5.csv',index=False); print(R.groupby('n').mean(numeric_only=True).round(3).to_string()); print('blend better than new in',(R.blend>R.new).sum(),'of',len(R)); print(R.groupby(['n','sp'])[['new','blend','random']].mean().round(3).to_string())
A=fn('p_rep.py','SEED=int',dict(SPLIT='1',MODE='time'))
for n in('ssjf','ltr'):
    d=(ts[(ts.rtok>1)&(ts.rtok<512)] if n=='ssjf' else ts).reset_index(drop=True); te,X,g=A(d,0); y=d.rtok.to_numpy(float); p=np.load(f'results_rep/{n}_time1_0_past.npy')[:,1]; c,S=hist(d,g,te,'rtok'); v=(S+tolog(n,p,np.sort(y[X['past']])))/(c+1); Y=y[te]; r=np.random.default_rng(0); B=[]
    codes=pd.factorize(g[te])[0]; groups=[np.flatnonzero(codes==q) for q in range(codes.max()+1)]
    for _ in range(300): i=np.concatenate([groups[q] for q in r.integers(0,len(groups),len(groups))]); B.append(kendalltau(Y[i],v[i])[0]-kendalltau(Y[i],p[i])[0])
    print(n,'time test: gain',round(kendalltau(Y,v)[0]-kendalltau(Y,p)[0],3),'95% over templates',np.quantile(B,[.025,.975]).round(3),'queue saved frozen',round(queue(Y,p),3),'blend',round(queue(Y,v),3),'perfect',round(queue(Y,Y),3))

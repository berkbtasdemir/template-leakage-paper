# Builds p_rep.py from p_run.py: new template splits per seed, plus a past-to-future design. Training code is untouched.
s=open('p_run.py',encoding='utf8').read()
def r(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:60]); s=s.replace(a,b)
i,j=s.index('def arms('),s.index('def batches(')
s=s[:i]+'''SEED=int(os.environ['SPLIT']); MODE=os.environ.get('MODE','template')
def arms(d,f):
    g=np.where(d.pre!='',d.pre,d.conv); r=np.random.default_rng(1000+SEED); I=np.arange(len(d))
    if MODE=='time':
        o=np.argsort(d.ts.to_numpy(),kind='stable'); c=int(.8*len(o)); past,fut=o[:c],o[c:]; te=r.permutation(fut)[:NTE]; A={'past':past,'pastnew':past[~np.isin(g[past],g[te])],'mixed':np.setdiff1d(I,te)}
    else:
        v=pd.Series(g).value_counts(); big=sorted(v[v>1].index,key=lambda k:(-v[k],k)); h={}
        for q in range(0,len(big),2):
            z=r.integers(0,2)
            for w,k in enumerate(big[q:q+2]): h[k]=(z+w)%2
        half=np.array([h.get(x,-1) for x in g]); half[half<0]=r.integers(0,2,(half<0).sum()); te=r.permutation(I[half==f])[:NTE]; A={'random':np.setdiff1d(I,te),'template':I[half!=f]}
    return te,{k:np.random.default_rng(2000+SEED).permutation(x)[:NTR] for k,x in A.items()},g
'''+s[j:]
r("d=pd.read_parquet(D/'p_data.parquet');","d=pd.read_parquet(D/'p_data.parquet').merge(pd.read_parquet(D/'p_ts.parquet'),on='conv');")
r("out=D/('smoke' if smoke else 'results')","out=D/('smoke' if smoke else 'results_rep')")
r("F=out/f'{name}_{f}_{a}.json'","F=out/f'{name}_{MODE}{SEED}_{f}_{a}.json'")
r("assert a!='template' or ov==0; assert a!='user' or","assert a not in('template','pastnew') or ov==0; assert a!='user' or")
r("os.environ.get('ARMS','random,user,template').split(',')","A")
r("for f in (0,1):\n    te,A,g","for f in ((0,) if MODE=='time' else (0,1)):\n    te,A,g")
r("fold=f,arm=a,","fold=f,arm=a,mode=MODE,split=SEED,")
open('p_rep.py','w',encoding='utf8').write(s)

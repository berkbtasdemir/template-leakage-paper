import json,glob,sys,numpy as np
from scipy.stats import kendalltau
D=sys.argv[1]; R={}
for f in glob.glob(D+'/*.json'): r=json.load(open(f)); R[r['name'],r['arm'],r['fold']]=r
for n in('ltr','ssjf','pars'):
    for k,r in sorted(R.items()):
        if k[0]==n and n!='ltr': print(k,{q:round(r[q],3) for q in('tau','tau_human','tau_template','distinct','overlap','pair_acc','R2','MAE','sec') if q in r})
    for fs in((0,),(1,),(0,1)):
        if all((n,a,f) in R for a in('random','template') for f in fs):
            m=lambda a,q:sum(R[n,a,f][q] for f in fs)/len(fs); print('  ',n,'halves',fs,{q:f"{m('random',q):.3f}->{m('template',q):.3f} ({100*(m('template',q)/m('random',q)-1):+.1f}%)" for q in('tau','tau_human','tau_template')})
    if all((n,a,f) in R for a in('random','template') for f in(0,1)):
        A={(a,f):np.load(f'{D}/{n}_{f}_{a}.npy') for a in('random','template') for f in(0,1)}; assert all(np.array_equal(A['random',f][:,0],A['template',f][:,0]) for f in(0,1)); g=np.random.default_rng(0); B=[]
        for _ in range(400):
            t={'random':0,'template':0}
            for f in(0,1):
                i=g.integers(0,2000,2000)
                for a in t: t[a]+=kendalltau(A[a,f][i,0],A[a,f][i,1])[0]/2
            B.append(100*(1-t['template']/t['random']))
        print('   drop 95% range from resampling test chats',np.percentile(B,[2.5,97.5]).round(1))

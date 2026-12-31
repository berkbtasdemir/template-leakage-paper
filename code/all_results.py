import json,glob,os,re,numpy as np,collections
from scipy.stats import kendalltau
out={}
def load(d):
    R={}
    for f in glob.glob(d+'/*.json'):
        r=json.load(open(f)); b=os.path.basename(f)[:-5]; m=re.match(r'(ssjf|ltr|pars)(?:_(.+?))?_([01])_(\w+)$',b); a=np.load(f[:-5]+'.npy'); t=kendalltau(a[:,0],a[:,1])[0]
        R[m[1],m[2] or '',int(m[3]),m[4]]=dict(r,check=t); assert abs(t-r['tau'])<2e-3,(b,t,r['tau'])
    return R
for d in('results','results_lmsys','results_rep','results_dose','results_big'):
    R=load(d); print('##',d,len(R)); 
    for n in('ssjf','ltr','pars'):
        for v in sorted({k[1] for k in R if k[0]==n}):
            arms=sorted({k[3] for k in R if k[0]==n and k[1]==v}); f=sorted({k[2] for k in R if k[0]==n and k[1]==v}); g=lambda a,q:np.mean([R[n,v,i,a][q] for i in f if (n,v,i,a) in R and R[n,v,i,a].get(q) is not None])
            s={a:{q:round(float(g(a,q)),3) for q in('tau','tau_human','tau_template','R2','MAE','pair_acc') if any(R.get((n,v,i,a),{}).get(q) is not None for i in f)} for a in arms}; line=f'{n:5}{v:12} halves {f} '
            if 'random' in s: line+=' '.join(f"{a} drop {100*(1-s[a]['tau']/s['random']['tau']):.1f}% (per half {[round(100*(1-R[n,v,i,a]['tau']/R[n,v,i,'random']['tau']),1) for i in f if (n,v,i,a) in R]})" for a in arms if a!='random')
            print(line); print('      ',s); out[f'{d}/{n}/{v}']=s
json.dump(out,open('all_results.json','w'),indent=1)

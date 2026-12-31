# Recomputes the numbers quoted in the prose of paper.tex from the result files.
import json,csv,numpy as np
W='../wildchat-automation-trial/'; A=json.load(open(W+'all_results.json')); X=list(csv.DictReader(open(W+'extra.csv'))); s=open('paper.tex',encoding='utf8').read(); d=lambda q:100*(1-q['template']['tau']/q['random']['tau'])
def need(t,v): print('ok ' if t in s else 'MISSING',t,'|',v)
N=('ssjf','ltr','pars'); D={n:[d(A[f'results/{n}/'])]+[d(A[f'results_rep/{n}/template{i}']) for i in(1,2,3,4)] for n in N}
need('48\\%, 37\\% and 43\\%',[round(np.mean(D[n]),1) for n in N]); need('42\\% for SSJF, 31\\% for LTR and 39\\% for PARS',[round(D[n][0],1) for n in N]); need('between 34\\% and 53\\%',(round(min(min(D[n][1:]) for n in N),1),round(max(max(D[n][1:]) for n in N),1)))
need('16\\%, 15\\% and 13\\%',[round(d(A[f'results_lmsys/{n}/']),1) for n in N]); need('only 3\\% to 7\\%',[round(100*(1-A[f'results/{n}/']['user']['tau']/A[f'results/{n}/']['random']['tau']),1) for n in N])
b=A['results_big/ssjf/']; need('from 0.63 to 0.67',(A['results/ssjf/']['random']['tau'],b['random']['tau'])); need('was 0.35, against 0.36',(b['template']['tau'],A['results/ssjf/']['template']['tau']))
for n,t in(('ssjf','0.39, against 0.59'),('ltr','0.54 against 0.64')): q=A[f'results_rep/{n}/time1']; need(t,[q[k]['tau'] for k in('past','mixed','pastnew')])
g=lambda n,a,k:np.mean([float(r[k]) for r in X if r['n']==n and r['a']==a and r['data']!='lmsys']); need('between 98\\% and 103\\%',[round(100*g(n,'random','look')/g(n,'random','t_tau'),1) for n in N])
for t,a,k in(('0.72 to 0.79','random','across'),('0.12 to 0.22','random','inside'),('0.28--0.45','template','across')): need(t,[round(g(n,a,k),3) for n in N])
need('41\\% to 25\\% for SSJF, 52\\% to 42\\% for LTR and 49\\% to 39\\% for PARS',[(round(100*g(n,'random','queue'),1),round(100*g(n,'template','queue'),1)) for n in N])

# Added tests (A few examples, B second LLM, C other rules, D blend)
T=lambda p:json.load(open(W+p+'.json')); mt=lambda p,k='tau':np.mean([T(p.format(f))[k] for f in(0,1)])
for n,t in(('ssjf','from 0.36 to 0.44 for SSJF'),('ltr','from 0.47 to 0.51 for LTR')): need(t,(round(A[f'results/{n}/']['template']['tau'],3),round(mt(f'results_few/{n}_{{}}_k1'),3)))
bk=[]
for n in('ssjf','ltr'): a_,b_=A[f'results/{n}/']['template']['tau'],A[f'results/{n}/']['random']['tau']; bk.append(round(100*(mt(f'results_few/{n}_{{}}_k5')-a_)/(b_-a_),1))
need('win back 66\\% of the loss for SSJF and 78\\% for LTR',bk); need('reaches 0.54 and 0.63, against 0.63 and 0.67',[round(mt(f'results_few/{n}_{{}}_k5'),3) for n in('ssjf','ltr')]+[round(A[f'results/{n}/']['random']['tau'],3) for n in('ssjf','ltr')]); need('about 5\\% of the rows',[T(f'results_few/{n}_{f}_k5')['changed'] for n in('ssjf','ltr') for f in(0,1)]); need('about 1\\% of the training rows',[T(f'results_few/{n}_{f}_k1')['changed'] for n in('ssjf','ltr') for f in(0,1)])
ls=lambda p,k='tau':round(100*(1-mt(p+'_template',k)/mt(p+'_random',k)),1)
need('SSJF loses 50\\%',ls('results_defs/ssjf_30_{}')); need('it loses 23\\%, just under the bar',100*(1-mt('results_defs/ssjf_200_{}_template')/mt('results_defs/ssjf_200_{}_random')))
need('SSJF loses 42\\% and LTR 39\\%',(ls('results_qwen/ssjf_{}'),ls('results_qwen/ltr_{}'))); need('(0.60) and loses only 13\\%',(mt('results_qwen/ridge_{}_random'),ls('results_qwen/ridge_{}'))); need('it loses 20\\%, and on other chats 2\\%',(ls('results_qwen/ridge_{}','tau_template'),ls('results_qwen/ridge_{}','tau_human')))
bt=list(csv.DictReader(open(W+'blend.csv'))); q=lambda n,k,m='',de='0':float(next(r['tau'] for r in bt if r['n']==n and r['arm']=='past' and r['kind']==k and (not m or r['m'] and float(r['m'])==m) and r['delay']==de))
need('from 0.39 to 0.50 for SSJF and from 0.54 to 0.64 for LTR',[round(q(n,k,m),3) for n in('ssjf','ltr') for k,m in(('frozen model',''),('blend',1))]); need('give 0.49 to 0.50 and 0.63 to 0.64',[round(q(n,'blend',m),3) for n in('ssjf','ltr') for m in(.3,1,3,10)]); need('alone gives 0.48 and 0.60',[round(q(n,'mean only'),3) for n in('ssjf','ltr')])
need('scores are 0.49 and 0.63. After a day they are 0.42 and 0.60',[round(q(n,'blend',1,de),3) for de in('3600','86400') for n in('ssjf','ltr')]); bl=open(W+'blend5.txt').read(); need('0.01 to 0.26 for SSJF and $-0.02$ to 0.20',[x for x in bl.splitlines() if 'time test' in x]); need('all 30 cases','better than new in 30 of 30' in bl); need('about 5\\% of the training data',''); need('17\\% of replies','0.17425')

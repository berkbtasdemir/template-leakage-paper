# Tables for the added tests: other settings (tab_more) and the blend (tab_blend).
import json,csv,numpy as np
W='../wildchat-automation-trial/'; J=lambda p:json.load(open(W+p))['tau']; f=lambda v:f'{v:.2f}'
def row(name,R,N):
    r,t=np.mean(R),np.mean(N); h=[100*(1-b/a) for a,b in zip(R,N)]; return f"{name} & {f(r)} & {f(t)} & {100*(1-t/r):.0f} & {min(h):.0f}--{max(h):.0f} \\\\\n"
o=open('tab_more.tex','w')
for L in(30,200): o.write(row(f'SSJF, first {L} characters',*[[J(f'results_defs/ssjf_{L}_{h}_{a}.json') for h in(0,1)] for a in('random','template')]))
o.write('\\midrule\n')
for n,s in(('ssjf','SSJF, Qwen2.5 replies'),('ltr','LTR, Qwen2.5 replies'),('ridge','Hidden state, Qwen2.5 replies')): o.write(row(s,*[[J(f'results_qwen/{n}_{h}_{a}.json') for h in(0,1)] for a in('random','template')]))
o.close(); B=list(csv.DictReader(open(W+'blend5.csv'))); m=lambda n,k:np.mean([float(r[k]) for r in B if r['n']==n]); o=open('tab_blend.tex','w')
for n,s in(('ssjf','SSJF'),('ltr','LTR'),('pars','PARS')): o.write(f"{s} & "+' & '.join(f(m(n,k)) for k in('new','blend','random'))+' & '+' & '.join(f"{100*m(n,k):.0f}" for k in('q_new','q_blend','q_random'))+' \\\\\n')
o.close(); print(open('tab_more.tex').read(),open('tab_blend.tex').read())

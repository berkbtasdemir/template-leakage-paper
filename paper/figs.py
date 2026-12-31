import json,csv,collections,numpy as np,matplotlib; matplotlib.use('pdf'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.edgecolor':'#c2c2c2','xtick.color':'#666666','ytick.color':'#191919'})
W='../wildchat-automation-trial/'; A=json.load(open(W+'all_results.json')); X=list(csv.DictReader(open(W+'extra.csv'))); N=dict(ssjf='SSJF',ltr='LTR',pars='PARS'); BL,GR='#257de0','#b9b8b2'
sp=lambda n:[A[f'results/{n}/']]+[A[f'results_rep/{n}/template{i}'] for i in(1,2,3,4)]
drop=lambda s:100*(1-s['template']['tau']/s['random']['tau']); m=lambda v:float(np.mean(v)); x=lambda n,a,k,l=False:m([float(r[k]) for r in X if r['n']==n and r['a']==a and (r['data']=='lmsys')==l])
f3=lambda v:f'{v:.2f}'.replace('-','$-$')
t=open('tab_main.tex','w')
for n in N:
    S=sp(n); d=[drop(s) for s in S]; t.write(f"{N[n]} & {f3(m([s['random']['tau'] for s in S]))} & {f3(m([s['template']['tau'] for s in S]))} & {m(d):.0f} & {min(d):.0f}--{max(d):.0f} & {f3(m([s['random']['tau_template'] for s in S]))} & {f3(m([s['template']['tau_template'] for s in S]))} & {f3(m([s['random']['tau_human'] for s in S]))} & {f3(m([s['template']['tau_human'] for s in S]))} \\\\\n")
t.write('\\midrule\n')
for n in N:
    s=A[f'results_lmsys/{n}/']; h=[r for r in X if r['data']=='lmsys' and r['n']==n]; q=[100*(1-float(next(r['tau'] for r in h if r['f']==f and r['a']=='template'))/float(next(r['tau'] for r in h if r['f']==f and r['a']=='random'))) for f in '01']
    t.write(f"{N[n]} & {f3(s['random']['tau'])} & {f3(s['template']['tau'])} & {drop(s):.0f} & {min(q):.0f}--{max(q):.0f}$^\\dagger$ & {f3(s['random']['tau_template'])} & {f3(s['template']['tau_template'])} & {f3(s['random']['tau_human'])} & {f3(s['template']['tau_human'])} \\\\\n")
t=open('tab_look.tex','w')
for n in N: t.write(f"{N[n]} & {f3(x(n,'random','t_tau'))} & {f3(x(n,'random','look'))} & {f3(x(n,'random','across'))} & {f3(x(n,'random','inside'))} & {f3(x(n,'template','across'))} & {f3(x(n,'template','inside'))} \\\\\n")
t=open('tab_queue.tex','w')
for n in N: t.write(f"{N[n]} & "+' & '.join(f"{100*x(n,a,k,l):.0f}" for l in(False,True) for a,k in(('random','perfect'),('random','queue'),('template','queue')))+' \\\\\n')
t.close()
F,(a,b)=plt.subplots(1,2,figsize=(6.3,2.35),gridspec_kw=dict(width_ratios=[1,1.12]))
for n,c,mk in(('ssjf',BL,'o'),('ltr','#666666','s')):
    y=[]
    for s in(0,20,40,60): q=A[f'results_dose/{n}/dose{s}']; y.append(100*(1-(q['0_template']['tau']+q['1_template']['tau'])/(q['0_random']['tau']+q['1_random']['tau'])))
    a.plot((0,20,40,60),y,'-'+mk,color=c,lw=1.6,ms=5,mec='white',mew=.7,clip_on=False); print(n,np.round(y,1))
    a.annotate(N[n],(40,y[2]),(-7,5) if n=='ltr' else (7,-9),textcoords='offset points',ha='right' if n=='ltr' else 'left',fontsize=8,color='#191919')
a.set_xticks((0,20,40,60)); a.set_ylim(0,45); a.set_xlabel('Chats from common templates (%)'); a.set_ylabel('Score lost on\nnew templates (%)'); a.grid(axis='y',color='#e7e7e7',lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
for i,n in enumerate(N):
    for o,k,c in((-.17,'across',BL),(.17,'inside',GR)): v=x(n,'random',k); b.bar(i+o,v,.31,color=c,label=dict(across='Different templates',inside='Same template')[k] if i==0 else None); b.text(i+o,v+.015,f'{v:.2f}',ha='center',fontsize=7.5,color='#191919')
b.set_xticks(range(3),list(N.values())); b.set_ylim(0,1.02); b.set_ylabel('Pairs ordered correctly\nminus incorrectly'); b.legend(frameon=False,fontsize=7.5,loc='upper center',ncol=2,handlelength=1,columnspacing=1.2,borderaxespad=0); b.grid(axis='y',color='#e7e7e7',lw=.6); b.set_axisbelow(True); b.tick_params(length=0)
F.tight_layout(pad=.5,w_pad=2); F.savefig('fig_main.pdf'); F.savefig('fig_main.png',dpi=170)
for z in('tab_main','tab_look','tab_queue'): print(z); print(open(z+'.tex').read())

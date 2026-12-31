import json,os
for n in('ssjf','ltr'):
    for s in(0,20,40,60):
        F={(a,f):f'results_dose/{n}_dose{s}_1_{f}_{a}.json' for a in('random','template') for f in(0,1)}
        if not all(map(os.path.exists,F.values())): print(n,s,'incomplete'); continue
        R={k:json.load(open(v)) for k,v in F.items()}; m=lambda a:(R[a,0]['tau']+R[a,1]['tau'])/2
        print(n,f'share {s}%: {m("random"):.3f}->{m("template"):.3f} drop {100*(1-m("template")/m("random")):.1f}%  halves',[round(100*(1-R["template",f]["tau"]/R["random",f]["tau"]),1) for f in(0,1)])

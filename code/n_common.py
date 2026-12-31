import sys; _s=open('p_run.py',encoding='utf8').read(); _a=sys.argv; sys.argv=['p_run.py','ssjf']; __file__='p_run.py'; exec(_s[:_s.index("d=pd.read_parquet(D/'p_data.parquet')")]); sys.argv=_a
D=pathlib.Path('.').resolve(); BASE=pd.read_parquet('p_data.parquet'); FN=dict(ssjf=ssjf,ltr=ltr,pars=pars)
def filt(d,n): return (d[(d.rtok>1)&(d.rtok<512)] if n=='ssjf' else d).reset_index(drop=True)
def go(out,tag,n,d,ix,te,g,/,**kw):
    out=pathlib.Path(out); out.mkdir(exist_ok=True); F=out/f'{tag}.json'
    if F.exists(): return json.load(open(F))
    assert not set(ix)&set(te); T=d.iloc[te]; hum=(T.pn<100).to_numpy(); seed(); t=time.time(); p=FN[n](d.iloc[ix],T); y=T.rtok.to_numpy(); tau=lambda m:float(kendalltau(y[m],p[m])[0])
    r=dict(tag=tag,tau=tau(hum|True),tau_human=tau(hum),tau_template=tau(~hum),overlap=float(np.isin(g[te],g[ix]).mean()),share=float((~hum).mean()),sec=round(time.time()-t),**kw); np.save(str(F)[:-5]+'.npy',np.c_[y,p,hum]); json.dump(r,open(F,'w')); print(r,flush=True); torch.cuda.empty_cache(); return r

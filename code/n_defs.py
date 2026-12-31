from n_common import *; import re
NZ=re.compile(r'[^a-z0-9]+'); full=BASE.text.map(lambda t:NZ.sub(' ',t[:4000].lower()).strip())
for L in(30,200):
    B=BASE.copy(); B['pre']=[s[:L] if len(s)>=L else '' for s in full]
    d=filt(B,'ssjf')
    for f in(0,1):
        te,A,g=arms(d,f)
        for a in('random','template'): r=go('results_defs',f'ssjf_{L}_{f}_{a}','ssjf',d,A[a],te,g,L=L,f=f,arm=a); assert a=='random' or r['overlap']==0

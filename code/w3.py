# Do templates inflate results? Predict reply length from the prompt under random vs template-separated splits.
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer; from sklearn.linear_model import Ridge; from sklearn.model_selection import ShuffleSplit,GroupShuffleSplit; from sklearn.metrics import r2_score
d=pd.read_parquet('w.parquet').merge(pd.read_parquet('text.parquet'),on='conv'); d=d[(d.rchars>0)&~d.model.str.startswith('o1')]; X=HashingVectorizer(n_features=2**18,ngram_range=(1,2)).transform(d.text); y=np.log(d.rchars.to_numpy()); grp=np.where(d.pre!='',d.pre,d.conv); t=d.tpl.to_numpy(); print(len(d),'template share',t.mean().round(3))
for n,sp in(('random split',ShuffleSplit(3,test_size=.2,random_state=0)),('template-separated',GroupShuffleSplit(3,test_size=.2,random_state=0))):
    R=[]
    for a,b in sp.split(X,y,grp):
        p=Ridge(1.).fit(X[a],y[a]).predict(X[b]); R.append((r2_score(y[b],p),r2_score(y[b][~t[b]],p[~t[b]]),r2_score(y[b][t[b]],p[t[b]])))
    print(n,'R2 all / non-template / template',np.round(np.mean(R,0),3),'runs',np.round([r[0] for r in R],3))

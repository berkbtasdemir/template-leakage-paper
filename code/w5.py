import sys,numpy as np,pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer; from sklearn.linear_model import Ridge; from sklearn.model_selection import ShuffleSplit,GroupShuffleSplit; from sklearn.metrics import r2_score
s=int(sys.argv[1]); d=pd.read_parquet('w.parquet').merge(pd.read_parquet('text.parquet'),on='conv'); d=d[(d.rchars>0)&~d.model.str.startswith('o1')]; X=HashingVectorizer(n_features=2**18,ngram_range=(1,2)).transform(d.text); y=np.log(d.rchars.to_numpy()); g=np.where(d.pre!='',d.pre,d.conv)
for n,S in (('random',ShuffleSplit),('separated',GroupShuffleSplit)):
    for a,b in S(4,test_size=.2,random_state=s).split(X,y,g): print(n,round(r2_score(y[b],Ridge(1.).fit(X[a],y[a]).predict(X[b])),4))

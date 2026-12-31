import sys,numpy as np,pandas as pd,scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer; from sklearn.linear_model import Ridge,SGDClassifier; from sklearn.ensemble import HistGradientBoostingRegressor as HR,HistGradientBoostingClassifier as HC
from sklearn.model_selection import KFold,GroupKFold; from sklearn.metrics import r2_score,roc_auc_score
task=sys.argv[1]; d=pd.read_parquet('w.parquet').merge(pd.read_parquet('text.parquet'),on='conv'); d=d[(d.rchars>0)&~d.model.str.startswith('o1')].sample(60000,random_state=0).reset_index(drop=True)
y={'length':np.log(d.rchars),'refusal':d.refuse.astype(int),'continues':(d.turns>1).astype(int)}[task].to_numpy(); reg=task=='length'
X=HashingVectorizer(n_features=2**18,ngram_range=(1,2)).transform(d.text).tocsr(); tx=d.text; S=np.c_[d.n,tx.str.count(r'\n'),tx.str.count(r'\?'),tx.str.count(r'\d'),tx.str.count(r'[A-Z]'),d.hr,tx.str.count(r'[^\x00-\x7f]')].astype(float)
grp=np.where(d.pre!='',d.pre,d.conv); t=d.tpl.to_numpy(); sc=r2_score if reg else roc_auc_score
def knn(a,b,k=5):
    T=X[a].T.tocsr(); o=np.empty(len(b))
    for i in range(0,len(b),1000):
        s=(X[b[i:i+1000]]@T).toarray(); j=np.argpartition(-s,k,axis=1)[:,:k]; w=np.take_along_axis(s,j,1)**4+1e-9; o[i:i+1000]=(w*y[a][j]).sum(1)/w.sum(1)
    return o
print(f'## {task} n={len(d)} template share {t.mean():.2f} base {y.mean():.3f}; score = {"R2" if reg else "AUC"}, all | human-like test chats only')
for n,G in (('random',None),('user-separated',d.ip.to_numpy()),('template-separated',grp)):
    P={m:np.empty(len(y)) for m in('nearest-neighbour','linear text','simple features')}
    for a,b in (KFold(5,shuffle=True,random_state=0).split(X) if G is None else GroupKFold(5).split(X,y,G)):
        P['nearest-neighbour'][b]=knn(a,b); 
        if reg: P['linear text'][b]=Ridge(1.).fit(X[a],y[a]).predict(X[b]); P['simple features'][b]=HR(random_state=0).fit(S[a],y[a]).predict(S[b])
        else: P['linear text'][b]=SGDClassifier(loss='log_loss',alpha=1e-6,random_state=0).fit(X[a],y[a]).decision_function(X[b]); P['simple features'][b]=HC(random_state=0).fit(S[a],y[a]).predict_proba(S[b])[:,1]
    print(f'{n:20s}'+'  '.join(f'{m} {sc(y,p):.3f} | {sc(y[~t],p[~t]):.3f}' for m,p in P.items()),flush=True)

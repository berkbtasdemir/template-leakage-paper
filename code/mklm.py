# p_lm.py = p_run.py on the LMSYS file. Only the data, output folder and (absent) user arm change.
s=open('p_run.py',encoding='utf8').read()
def r(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:60]); s=s.replace(a,b)
r("d=pd.read_parquet(D/'p_data.parquet');","d=pd.read_parquet(D/'lm_data.parquet');"); r("out=D/('smoke' if smoke else 'results')","out=D/('smoke' if smoke else 'results_lmsys')"); r("os.environ.get('ARMS','random,user,template')","'random,template'")
open('p_lm.py','w',encoding='utf8').write(s)

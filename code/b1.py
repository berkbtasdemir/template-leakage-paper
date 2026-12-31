import requests,sys,io,json,pandas as pd
from concurrent.futures import ThreadPoolExecutor
D=[('openai/gsm8k','main','test','question'),('openai/gsm8k','main','train','question'),('cais/mmlu','all','test','question'),('TIGER-Lab/MMLU-Pro','default','test','question'),('openai/openai_humaneval','openai_humaneval','test','prompt'),('google-research-datasets/mbpp','full','test','text'),('allenai/ai2_arc','ARC-Challenge','test','question'),('allenai/ai2_arc','ARC-Easy','test','question'),('truthfulqa/truthful_qa','generation','validation','question'),('Rowan/hellaswag','default','validation','ctx'),('HuggingFaceH4/MATH-500','default','test','problem'),('google/IFEval','default','train','prompt'),('princeton-nlp/SWE-bench_Verified','default','test','problem_statement'),('google/boolq','default','validation','question'),('allenai/winogrande','winogrande_xl','validation','sentence'),('tau/commonsense_qa','default','validation','question'),('openlifescienceai/medmcqa','default','validation','question'),('GBaker/MedQA-USMLE-4-options','default','test','question'),('Maxwell-Jia/AIME_2024','default','train','Problem'),('HuggingFaceH4/mt_bench_prompts','default','train','prompt'),('ucinlp/drop','default','validation','question'),('deepmind/code_contests','default','test','description'),('nyu-mll/glue','sst2','validation','sentence'),('stanfordnlp/imdb','plain_text','test','text'),('abisee/cnn_dailymail','3.0.0','test','article')]
def g(x):
    d,c,s,q=x
    try:
        u=requests.get(f'https://huggingface.co/api/datasets/{d}/parquet/{c}/{s}',timeout=30).json()
        if not isinstance(u,list): return x,str(u)[:80],None
        f=pd.concat([pd.read_parquet(io.BytesIO(requests.get(y,timeout=90).content),columns=[q]) for y in u[:2]])
        return x,len(f),pd.DataFrame(dict(b=d.split('/')[1]+('' if c in('default','main','all') else ':'+c)+'/'+s,i=range(len(f)),q=[(' '.join(v) if not isinstance(v,str) else v) for v in f[q]]))
    except Exception as e: return x,repr(e)[:120],None
with ThreadPoolExecutor(8) as ex: R=list(ex.map(g,D))
for x,n,_ in R: print(x[0],x[2],n)
pd.concat([r[2] for r in R if r[2] is not None]).to_parquet('ext/bench/all.parquet')

import sys,re,json,time,urllib.parse,urllib.request,xml.etree.ElementTree as ET
N={'a':'http://www.w3.org/2005/Atom'}
def get(q):
    for i in range(4):
        try: return ET.fromstring(urllib.request.urlopen(urllib.request.Request('https://export.arxiv.org/api/query?'+urllib.parse.urlencode(q),headers={'User-Agent':'reference-check/1.0'}),timeout=40).read())
        except Exception as e: err=e; time.sleep(5*(i+1))
    raise err
def row(e): t=lambda k:' '.join((e.find('a:'+k,N).text or '').split()); return dict(id=t('id').split('/abs/')[-1],title=t('title'),year=t('published')[:4],date=t('published')[:10],authors=[' '.join(x.find('a:name',N).text.split()) for x in e.findall('a:author',N)],abs=t('summary'))
ids='2404.08509 2408.15792 2510.03243 2305.13144 2306.06000 2405.01470 2309.11998 2505.09142 2410.01035 1810.04805 2205.01068 2107.06499 2012.07421 2207.07048 2008.02637 2605.29018 2510.06552 2309.06180'.split()
R=[row(e) for e in get(dict(id_list=','.join(ids),max_results=50)).findall('a:entry',N)]; json.dump(R,open('meta.json','w',encoding='utf8'),indent=1,ensure_ascii=False)
for r in R: print(r['id'],r['year'],r['title'],'|',r['authors'][0],len(r['authors']))
S={}
for q in('abs:"length prediction" AND abs:LLM AND abs:scheduling','abs:"response length" AND abs:LLM AND abs:predict AND abs:serving','abs:"output length" AND abs:LLM AND abs:predict AND abs:generalization','abs:"output length" AND abs:"distribution shift" AND abs:LLM'):
    time.sleep(3)
    for e in get(dict(search_query=q,max_results=25,sortBy='submittedDate',sortOrder='descending')).findall('a:entry',N): r=row(e); S.setdefault(r['id'],r)
json.dump(list(S.values()),open('search.json','w',encoding='utf8'),indent=1,ensure_ascii=False)
print('\nSEARCH',len(S))
for r in sorted(S.values(),key=lambda r:r['date'],reverse=True): print(r['id'],r['date'],r['title'][:120])

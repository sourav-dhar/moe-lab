import re,glob,json,time,urllib.request,xml.etree.ElementTree as ET,os
import pathlib
root=str(pathlib.Path(__file__).resolve().parents[1]/'papers')
files=glob.glob(root+'/moe/**/*.pdf',recursive=True)
ids={}
for f in files:
    m=re.search(r'_(\d{4}\.\d{4,5})_',f); ids[m.group(1)]=f
print(len(ids))
meta={}
L=list(ids)
ns={'a':'http://www.w3.org/2005/Atom'}
for i in range(0,len(L),50):
    q=','.join(L[i:i+50])
    url=f'https://export.arxiv.org/api/query?id_list={q}&max_results=50'
    for t in range(4):
        try:
            x=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read(); break
        except Exception as e: print('retry',e); time.sleep(6)
    for e in ET.fromstring(x).findall('a:entry',ns):
        aid=re.sub(r'v\d+$','',e.find('a:id',ns).text.split('/abs/')[-1])
        meta[aid]=dict(title=' '.join(e.find('a:title',ns).text.split()),published=e.find('a:published',ns).text[:10],summary=' '.join(e.find('a:summary',ns).text.split()),file=ids.get(aid))
    time.sleep(3)
json.dump(meta,open(root+'/.meta.json','w'),indent=1)
print(len(meta),[i for i in ids if i not in meta])

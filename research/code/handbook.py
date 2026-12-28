"""Render all Markdown chapters as one local, offline MathML handbook.
Python >=3.10 and Pandoc 3.10. No LaTeX engine, CDN, plug-in or font service is used.
python code/handbook.py [--root /path/to/CrackPath]
"""
import argparse,html,json,re,subprocess
from pathlib import Path
from urllib.parse import quote,unquote
HEADER=((1,'方法与数据'),(5,'审查与复现'),(8,'诊断与实现'),(11,'追加实验'),(14,'测量与约束'),(17,'漏检与泛化'))
def build(root):
    toc=[];bodies=[];numbers=set();formulas=0;tools={}
    docs=sorted((root/'docs').glob('[0-9][0-9]_*.md'))
    assert len(docs)>=16
    for i,path in enumerate(docs,1):
        key=path.name[:2];short=path.stem[3:]
        assert int(key)==i and key not in numbers
        numbers.add(key)
        name='section-'+key
        cmd=['pandoc','-f','markdown+tex_math_dollars-smart-raw_html-raw_tex','-t','html5','--mathml',
             '--wrap=none','--syntax-highlighting=none','--id-prefix=ch'+key+'-']
        proc=subprocess.run(cmd,input=path.read_bytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if proc.returncode or proc.stderr:raise ValueError((path.name,proc.stderr.decode('utf-8','replace')))
        page=proc.stdout.decode('utf-8')
        starts=re.findall(r'<h1[^>]*>(.+?)</h1>',page)
        assert len(starts)==1 and '<script' not in page and 'class="math ' not in page,path.name
        title=starts[0]
        page=re.sub(r'<h1[^>]*>.+?</h1>\s*','',page,count=1)
        for rel in re.findall(r'href="(?!https?://|#)([^"]+)"',page):
            assert unquote(rel)=='../journal/追加实验与复算.md',(path.name,rel)
            assert (root/'journal'/'追加实验与复算.md').is_file()
        page=re.sub(r'<a href="(https?://[^"]+)"',r'<a target="_blank" rel="noopener noreferrer" href="\1"',page)
        page=re.sub(r'<table(\s+[^>]+)?>',r'<div class="grid" tabindex="0"><table\1>',page).replace('</table>','</table></div>')
        page=re.sub(r'<colgroup>.*?</colgroup>','',page,flags=re.DOTALL)
        for num,label in HEADER:
            if num==i:toc.append('<div class="part">'+label+'</div>')
        toc.append(f'<a class="item" href="#{name}"><span>{key}</span><span>{html.escape(short)}</span></a>')
        url='../docs/'+quote(path.name)
        bodies.append(f'<article id="{name}" aria-labelledby="chapter-{key}"><div class="kicker"><span>第 {key} 章</span><a href="{url}">Markdown 原文</a></div><h2 id="chapter-{key}">{title}</h2>'+re.sub(r'<(/?)h([2-5])',lambda m:'<'+m[1]+'h'+str(int(m[2])+1),page)+'</article>')
        formulas+=page.count('<math ')
        tools[key]=dict(title=title,formulas=page.count('<math '),tables=page.count('<table'),links=page.count('<a '))
    doc=(root/'code'/'handbook.html').read_text(encoding='utf-8')
    for old,new in [('@@COUNT@@',str(len(docs))),('@@CHAPTERS@@','\n'.join(bodies)),('@@TOC@@','\n'.join(toc)),('@@N@@',str(formulas))]:
        assert doc.count(old)==1
        doc=doc.replace(old,new)
    assert len(re.findall(' id="[^"]+"',doc))==len(set(re.findall(' id="[^"]+"',doc)))
    assert doc.count('<annotation encoding="application/x-tex">')==formulas
    target=root/'reports'/'Handbook.html'
    target.parent.mkdir(exist_ok=True)
    target.write_text(doc,encoding='utf-8',newline='\n')
    print(json.dumps(tools,indent=2,ensure_ascii=False))
    print('Chapters',len(docs),'formulas',formulas,'bytes',target.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    build(p.parse_args().root.resolve())

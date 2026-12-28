"""Typeset Framework.md and its live references on A4. Figure excerpts stay vector."""
from book import *
RELINK=re.compile(r'\[([^\[\]]+)\]\((https?://[^)]+)\)')
REART=re.compile(r'^!\[(.*?)\]\((.*?\.pdf)(?:#(\d+),(\d+))?\)$')
PARTS=['选题与主张','期刊选图','相邻研究','正文结构','正文结构','反例与验证','补充证据','审稿复核','视觉规范','投稿核验']
INK2='#213543'
X=16.5;W=177
def parse():
 s=(ROOT/'Framework.md').read_text(encoding='utf8')
 pages=[]
 for item in s.split('\n## ')[1:]:
  title,txt=item.split('\n',1);blocks=[]
  for ln in txt.splitlines():
   ln=ln.strip()
   if not ln:continue
   if ln.startswith('> '):blocks.append(('lead',ln[2:]))
   elif ln.startswith('### '):blocks.append(('head',ln[4:]))
   elif ln.startswith('!['):
    m=REART.fullmatch(ln);assert m,ln
    cap,name,y0,y1=m.groups()
    with pdf.open(ROOT/name) as f:h=f[0].rect.height/MM
    blocks.append(('art',(cap,name,int(y0 or 0),float(y1 or h))))
   elif ln.startswith('['):
    a=RELINK.findall(ln);assert a,ln
    blocks.append(('cite',a))
   else:blocks.append(('body',ln))
  pages.append((title,blocks))
 assert len(pages)==len(PARTS)
 return pages
def chunks(o,sz,w):
 lines=[];a=[];end=0
 for label,url in o:
  spanx=span(label,sz)+2
  if end+spanx>w and a:
   lines.append(a);a=[];end=0
  a.append((end,label,url,spanx))
  end+=spanx+5
 if a:lines.append(a)
 return lines
def balance(s,fs,w):
 a=linebreak(s,fs,w,True)
 for f in (.985,.97,.955,.94,.91,.89):
  if len(a)==1 or span(a[-1],fs)>w*.43:break
  q=linebreak(s,fs,w*f,True)
  if len(a)==len(q) and span(q[-1],fs)>span(a[-1],fs):a=q
 return a
def layout(blocks,k,space=1.):
 y=37.9
 boxes=[];first=True
 for kind,arg in blocks:
  if kind=='head':
   y+=5.3*space
   boxes.append(('head',arg,y+3.,k+1.16))
   y+=8.35
  elif kind in ('body','lead'):
   lead=kind=='lead'
   if boxes and boxes[-1][0] not in ('head','art'):y+=3.3*space
   fs=k+(.75 if lead else 0)
   if lead and arg.startswith('Separating'):fs=k+1.55
   a=balance(arg,fs,W-(6 if lead else 0))
   gap=fs*PT*(1.455 if lead else 1.492)*(.8+.2*space)
   boxes.append((kind,a,y,gap,fs))
   y+=len(a)*gap
  elif kind=='cite':
   y+=1.1*space;fs=9.45
   lines=chunks(arg,fs,W-4)
   for line in lines:
    boxes.append(('cite',line,y+2.5,fs));y+=5.66
  elif kind=='art':
   caption,name,start,end=arg
   h=(end-start)*W/180
   y+=4*space
   boxes.append(('art',name,(start,end),y,h))
   y+=h+2.35
   lines=balance(caption,9.45,W-.4)
   boxes.append(('cap',lines,y,4.9,9.45))
   y+=len(lines)*4.9
   if blocks[blocks.index((kind,arg))+1][0]=='body':y+=1
 return y,boxes
def pick(blocks):
 for i in range(49):
  k=12.55-i*.07
  y,b=layout(blocks,k,.92)
  if y>274.9:continue
  space=1.60
  for j in range(70):
   y,b=layout(blocks,k,space)
   if y<274.9:return b,k,y,space
   space-=.01
 raise ValueError(blocks[:2])
def paint(p,index,title,boxes):
 links=[];diagrams=[]
 p.text(X,12.3,'CrackPath',12.1,NAVY,b=True)
 p.line(39.3,10.55,39.3,14.05,'#91A7B2',.6)
 p.text(42.7,12.4,'论文框架与选图依据',10.1,GRAY)
 p.right(X+W,12.55,PARTS[index],10.2,TEAL,b=True)
 p.line(X,17.1,X+W,17.1,GRID,.49)
 p.text(X,27.5,f'{index+1:02d}',19.2,TEAL,b=True)
 p.line(27.7,24.35,27.7,30.86,LINE,.59)
 p.text(31.6,27.45,title,18.45,NAVY,b=True,maxw=161.1)
 p.line(X,279.3,X+W,279.3,GRID,.57)
 p.text(X,284.5,'CrackPath',9.35,NAVY,b=True)
 p.text(X+19.1,284.5,'作者复核稿     /     2026 年 12 月',8.9,GRAY)
 p.right(X+W,284.5,f'{index+1:02d}   /   {len(PARTS):02d}',9.45,NAVY,b=True)
 for a in boxes:
  kind=a[0]
  if kind=='head':
   _,word,y,fs=a
   p.box(X,y-1.94,.64,3.88,TEAL,None)
   p.text(X+3.6,y,word,fs,NAVY,b=True,maxw=W-3.6)
  elif kind in ('lead','body','cap'):
   _,lines,y,gap,fs=a
   dx=5.3 if kind=='lead' else 0
   if kind=='lead':p.box(X,y+1.16,.48,len(lines)*gap-2.07,GOLD,None)
   col={'lead':TEAL,'cap':GRAY,'body':INK}[kind]
   for j,l in enumerate(lines):
    p.text(X+dx,y+(j+.49)*gap,l,fs,col,maxw=W-dx,it=l.startswith('Separating'))
  elif kind=='cite':
   _,words,y,fs=a
   for x,label,url,w in words:
    p.mark(X+x+.85,y+.08,TEAL,'s',2.83,False)
    p.text(X+x+3.2,y,label,fs,STEEL,maxw=w+.2)
    p.line(X+x+3.2,y+2.03,X+x+1.18+w,y+2.03,tint(STEEL,.42),.44)
    links.append(((X+x,y-2.05,X+x+2.1+w,y+2.24),url))
  elif kind=='art':
   _,name,clip,top,height=a
   diagrams.append((name,clip,(X,top,X+W,top+height)))
 p.fit()
 if p.audit:print('fit',index,p.audit)
 return links,diagrams
def topt(v):return pdf.Rect([k*MM for k in v])
def make():
 art.style(True)
 pages=parse();scr=BytesIO();actions=[];toc=[]
 with PdfPages(scr,metadata={'Creator':'Matplotlib','CreationDate':TIME,'ModDate':TIME}) as book:
  for i,(title,blocks) in enumerate(pages):
   boxes,k,y,gap=pick(blocks)
   print(i+1,'body',round(k,2),'pt','last',round(y,2),'mm','spacing',round(gap,2))
   p=Plate(ROOT,297,210)
   actions.append(paint(p,i,title,boxes));toc.append([1,f'{i+1:02d}   '+title,i+1])
   book.savefig(p.f,facecolor='white');plt.close(p.f)
 with pdf.open(stream=scr.getvalue(),filetype='pdf') as out:
  ns=0
  for i,(links,diagrams) in enumerate(actions):
   page=out[i]
   for coords,url in links:
    page.insert_link({'kind':pdf.LINK_URI,'from':topt(coords),'uri':url});ns+=1
   for name,(start,end),r in diagrams:
    with pdf.open(ROOT/name) as src:
     window=topt((0,start,180,end)) & src[0].rect
     if start>0 or end*MM<src[0].rect.height-1:src[0].clip_to_rect(window)
     page.show_pdf_page(topt(r),src,0,clip=window,keep_proportion=True,overlay=True)
  out.set_toc(toc)
  out.set_metadata(dict(title='CrackPath 论文框架与选图依据',creator='Matplotlib + PyMuPDF',producer='CrackPath',creationDate='D:20261220000000Z',modDate='D:20261220000000Z'))
  output=ROOT/'Framework.pdf'
  out.save(output,deflate=True,deflate_fonts=True,garbage=4,no_new_id=True)
 with pdf.open(output) as out:
  n=sum(len(p.get_links()) for p in out)
  assert n==ns
  print('live references',n)
  for i,page in enumerate(out):
   assert '\ufffd' not in page.get_text()
   flags=[]
   for e in overlap(page):
    # End punctuation's empty full-width sidebearing can share an advance with Roman text.
    if e[0]=='overlap' and e[2]<2.1 and re.search(r'[。，“”？、] // | // [，。！？、]',e[1]):continue
    flags.append(e)
   if flags:print('CHECK',i+1,len(flags),flags[:5])
if __name__=='__main__':make()

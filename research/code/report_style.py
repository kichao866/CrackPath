"""PDF layout and cross-platform rendering helpers. ReportLab for text, pypdf for original vector data panels."""
from pathlib import Path
from io import BytesIO
import re,os,sys,math,json
import numpy as np,pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.pagesizes import A4
from pypdf import PdfWriter,PdfReader,Transformation
from pypdf.annotations import Link
W,H=A4
L=41;R=W-L;AREA=R-L
NAVY='#153447';INK='#19384A';GRAY='#4E6977';TEAL='#00796F';DEEP='#075B58'
WASH='#E8F4F1';FAINT='#F2F6F7';BLUE='#335F96';RED='#AB4433';LINE='#D2DFE2';WHITE='#FFFFFF';GOLD='#905515'
def fonts():
    paths=[os.getenv('CP_PDF_REGULAR',r'C:\Windows\Fonts\msyh.ttc'),os.getenv('CP_PDF_BOLD',r'C:\Windows\Fonts\msyhbd.ttc')]
    for k,f in zip(('Reg','Bold'),paths):
        if not Path(f).is_file():raise FileNotFoundError('Set CP_PDF_REGULAR and CP_PDF_BOLD to TrueType fonts supporting simplified Chinese.')
        pdfmetrics.registerFont(TTFont(k,f,subfontIndex=0))
def width(t,size,font):
    return pdfmetrics.stringWidth(str(t),font,size)
def lines(value,size,font,limit):
    text=str(value)
    tokens=re.findall(r'[a-zA-Z0-9]+(?:[.+_/%-][a-zA-Z0-9]+)*|[^\n]',text)
    out=[];line=''
    for word in tokens:
        if width(line+word,size,font)>limit and line:
            if word in '，。！？”、；）%】》,.)' and len(line)>2:
                # Move the complete preceding number with its punctuation.
                # Splitting off only the last digit can misstate a dimension.
                m=re.search(r'(?<![a-zA-Z0-9])(?:[×x] *)?[+−-]?[0-9]+(?:[,.][0-9]+)*(?: *× *[0-9]+)?%?$',line)
                cut=m.start() if m and m.start()>0 else len(line)-1
                out.append(line[:cut].rstrip());line=line[cut:]
            elif line[-1] in '“（《【(':
                out.append(line[:-1].rstrip());line=line[-1:]
            else:out.append(line.rstrip());line=''
        line+=(word if line else word.lstrip())
    if line:out.append(line.rstrip())
    return out
class Book:
    def __init__(self,root):
        fonts()
        self.root=root
        self.mem=BytesIO()
        self.c=canvas.Canvas(self.mem,pagesize=A4,pageCompression=1,invariant=True)
        self.c.setTitle('CrackPath | 裂缝路径修复实验报告')
        self.md=[];self.jump=[];self.toc_page=None
        self.pos=[];self.queue={};self.extents=[];self.chars={'Reg':set(),'Bold':set()}
    def box(self,x,y,w,h,fill,rad=0):
        self.c.setFillColor(HexColor(fill))
        self.c.roundRect(x,H-y-h,w,h,rad,stroke=0,fill=1)
    def line(self,x0,y0,x1,y1,color=LINE,width=.58):
        self.c.setStrokeColor(HexColor(color));self.c.setLineWidth(width);self.c.line(x0,H-y0,x1,H-y1)
    def text(self,x,y,t,size=9,colour=INK,b=False,anchor='l',limit=None,floor=6.7):
        t=str(t);font='Bold' if b else 'Reg'
        if limit is not None:
            a=width(t,size,font)
            if a>limit:size=size*limit/a
            assert size>=floor-1.e-7,(len(self.pos),t,round(size,3),limit)
        wt=width(t,size,font)
        left=x-wt*(1 if anchor=='r' else .5 if anchor=='c' else 0)
        assert min(left,W-left-wt,y-size,H-y)>=-.2,(len(self.pos),t,left,wt)
        self.c.setFont(font,size)
        self.c.setFillColor(HexColor(colour))
        self.c.drawString(left,H-y,t)
        self.chars[font].update(t)
        self.extents.append((len(self.pos),left,y,wt,size))
    def para(self,y,value,size=9.6,gap=16.5,colour=INK,x=L,maxw=AREA,b=False):
        self.md.append(str(value))
        ls=lines(value,size,'Bold' if b else 'Reg',maxw)
        for row in ls:
            self.text(x,y,row,size,colour,b,limit=maxw,floor=size*.97)
            y+=gap
        return y
    def top(self,title,section,blurb=''):
        self.pos.append((section,title))
        self.md.append(f'## {len(self.pos):02d}　{title}')
        self.box(L,30,5,12,TEAL)
        self.text(L+11,40,'CrackPath',10,NAVY,True)
        self.text(L+79,40,'/   裂缝路径研究',8.1,GRAY)
        self.text(R,40,section,8.3,GRAY,True,'r')
        self.line(L,52,R,52)
        self.text(L,84,title,19.5,NAVY,True,limit=AREA,floor=16)
        return self.para(106,blurb,9.35,15,GRAY) if blurb else 106
    def heading(self,y,t,aside=''):
        self.md.append('### '+t+('　'+aside if aside else ''))
        self.box(L,y-9,3,11,TEAL)
        self.text(L+10,y,t,11.1,NAVY,True)
        if aside:self.text(R,y,aside,8.2,GRAY,False,'r')
        return y+14
    def link_row(self,y,h,target):
        self.jump.append((len(self.pos)-1,(L,H-y-h,R,H-y),int(target)-1))
    def footer(self,source,custom=False):
        if not custom:
            self.line(L,791,R,791)
            if self.toc_page and len(self.pos)>self.toc_page:
                self.text(L,809,'目录',7.5,TEAL,True)
                self.line(L+24,802,L+24,811)
                self.jump.append((len(self.pos)-1,(L-3,H-817,L+23,H-795),self.toc_page-1))
                self.text(L+32,809,source,7.35,GRAY,limit=AREA-80,floor=6.4)
            else:self.text(L,809,source,7.35,GRAY,limit=AREA-52,floor=6.65)
            self.text(R,810,str(len(self.pos)).zfill(2),10.4,NAVY,True,'r')
        self.c.showPage()
    def panel(self,y,tag,text,fill=WASH,color=DEEP):
        self.md.append('**'+tag+'**')
        ar=lines(text,9.25,'Reg',AREA-28)
        h=36+len(ar)*15
        self.box(L,y,AREA,h,fill,5)
        self.text(L+14,y+18,tag,9.5,color,True)
        self.para(y+35,text,9.25,15,color,L+14,AREA-28)
        return y+h
    def table(self,y,heads,rows,weights,*,height=22,focus=(),align=None,breaks=(),sz=8.6,header=8.3,colours=None):
        assert len(heads)==len(weights)
        self.md.append('\n'.join('| '+' | '.join(str(s).replace('|','&#124;') for s in row)+' |' for row in [heads,['---']*len(heads),*rows]))
        ws=np.asarray(weights,float)*AREA/sum(weights)
        xx=np.r_[L,L+ws.cumsum()]
        if align is None:align='l'+'r'*(len(heads)-1)
        assert len(heads)==len(align)
        for i,row in enumerate([heads,*rows]):
            assert len(row)==len(heads)
            key=i-1
            fill=NAVY if not i else WASH if key in focus else FAINT if i%2==0 else WHITE
            self.box(L,y,AREA,height,fill)
            if key in breaks:self.line(L,y,R,y,'#91AAB3',.72)
            for j,v in enumerate(row):
                bold=not i or (key in focus and j==0)
                textc=WHITE if not i else DEEP if key in focus else INK
                if i and colours and (key,j) in colours:textc=colours[key,j]
                x=xx[j]+6 if align[j]=='l' else xx[j+1]-6 if align[j]=='r' else .5*(xx[j]+xx[j+1])
                fs=header if not i else sz
                self.text(x,y+(height*.5+fs*.35),v,fs,textc,bold,anchor=align[j],limit=ws[j]-10,floor=min(fs,6.45))
            y+=height
        self.line(L,y,R,y)
        assert y<=779,(len(self.pos),y)
        return y
    def figure(self,slug,title,caption,note):
        name=self.root/'results/plots'/(slug+'.pdf')
        p=PdfReader(name).pages[0]
        w,h=float(p.mediabox.width),float(p.mediabox.height)
        y=self.top(title,'图册   /   '+slug[:2])
        self.md.append(f'![{title}](../results/plots/{slug}.png)')
        self.md.append(f'[矢量图](../results/plots/{slug}.pdf)　[绘图数据](../results/plots/{slug}_source.csv)')
        size=min(AREA/w,548/h)
        x=(W-w*size)/2
        top=y+1
        self.queue[len(self.pos)-1]=(name,x,H-top-h*size,size)
        end=top+h*size
        self.line(L,end+9,R,end+9)
        y=self.para(end+30,caption,9.4,15.5,NAVY)
        y=self.para(y+6,note,8.7,14.8,GRAY)
        assert y<792,(slug,y)
        self.footer('绘图数据   /   results/plots/'+slug+'_source.csv')
    def finish(self,file,markdown=False):
        for font,letters in self.chars.items():
            missing=[t for t in letters if ord(t) not in pdfmetrics.getFont(font).face.charWidths]
            assert not missing,(font,missing)
        self.c.save()
        self.mem.seek(0)
        source=PdfReader(self.mem)
        assert len(source.pages)==len(self.pos)
        writer=PdfWriter()
        for i,p in enumerate(source.pages):
            if i in self.queue:
                name,x,y,size=self.queue[i]
                obj=PdfReader(name).pages[0]
                p.merge_transformed_page(obj,Transformation().scale(size,size).translate(x,y))
            writer.add_page(p)
        writer.add_metadata({'/Title':'CrackPath | 裂缝路径修复与恢复决策','/Subject':'统一训练、跨域测试与工程测量','/Author':'CrackPath'})
        for i,(section,title) in enumerate(self.pos):
            writer.add_outline_item(str(i+1).zfill(2)+'   '+title,i)
        for page,rect,target in self.jump:
            assert 0<=target<len(self.pos) and target!=page,(page,rect,target)
            writer.add_annotation(page,Link(rect=rect,target_page_index=target))
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('wb') as f:writer.write(f)
        if markdown:file.with_suffix('.md').write_text('# CrackPath 裂缝路径修复与恢复决策\n\n'+'\n\n'.join(self.md)+'\n',encoding='utf-8')
        check=PdfReader(file)
        assert sum(len(v.get('/Annots',[])) for v in check.pages)==len(self.jump)
        for i,page in enumerate(check.pages):
            text=page.extract_text()
            assert len(text)>70 and 'CrackPath' in text,(i,len(text))
        print('pages',len(self.pos),'bytes',file.stat().st_size,'plotted',len(self.queue),flush=True)
        return file

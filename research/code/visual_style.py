"""Matplotlib, constant physical dimensions, editable text, actual seed values."""
from common import *
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import t
from xml.etree import ElementTree as ET
import sys,re
if Path('tmp/pdfdeps').is_dir():sys.path.insert(0,str(ROOT/'tmp/pdfdeps'))
from pypdf import PdfReader
TABLE=Path('results/stats')
PLOTS=Path('results/plots')
MM=1/25.4
INK='#1B3041';GRAY='#536878';LIGHT='#E5EAED';TEAL='#007A75';BLUE='#365F9D';RED='#A54235';GOLD='#B67124';PURPLE='#775B99'
DIVERGE=LinearSegmentedColormap.from_list('path_effect',['#A64335','#F5F6F7','#007A75'])
PALETTE={'bicubic':BLUE,'real':GOLD,'swinir':PURPLE,'crackpath':TEAL,'learned_fusion':GRAY,'budget':TEAL,'direct_gain':GOLD,
         'random':'#72808A','global_entropy':BLUE,'local_entropy':PURPLE,'low_confidence':'#996856','crackpath100':TEAL,'crackpath50':GOLD}
SHORT={'DeepCrack':'DeepCrack','CRACK500':'CRACK500','S2DS':'S2DS','PaveCrack1300':'PaveCrack1300','SegCODEBRIM':'SegCODEBRIM',
       'SZCrack':'SZCrack','UAV-CrackX':'UAV-CrackX','ALL':'Six test sets','ID':'In-domain','OOD':'External','CFD':'CFD (dev.)'}
DISPLAY={'direct_lr':'Direct LR','bicubic':'Bicubic','segformer':'SegFormer-B0','real':'Real-ESRGAN','swinir':'SwinIR-S','upper_hr':'HR input',
         'learned_fusion':'Learned fusion','crackpath':'CrackPath','unet':'U-Net','unetpp':'U-Net++','fpn':'FPN','deeplab':'DeepLabV3+',
         'cldice':'SegFormer + clDice','scnp':'SegFormer + SCNP','facs':'FACS-Net','geo':'CrackGeoFM','finetune':'SR fine-tuning',
         'geometry':'Geometric links','closing':'Closing','union':'Union','independent':'Independent','pair':'Pair interactions',
         'no_state':'No state head','no_I':'No interaction loss','matched':'Self-messages','no_graph':'No graph','plain':'No graph or state',
         'separate':'Before joint stage','direct_gain':'Direct gain','budget':'CrackPath','random':'Random','low_confidence':'Low confidence',
         'global_entropy':'Global entropy','local_entropy':'Local entropy','crackpath100':'CrackPath 100%','crackpath50':'CrackPath 50%'}
def style():
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,
        'font.size':7,'axes.labelsize':7,'axes.titleweight':'bold','axes.titlesize':7.8,'axes.titlepad':8,'axes.titlelocation':'left',
        'axes.linewidth':.65,'axes.edgecolor':GRAY,'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':INK,
        'axes.axisbelow':True,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':6.35,'ytick.labelsize':6.35,
        'ytick.major.size':2.3,'xtick.major.size':2.3,'grid.linewidth':.45,'grid.color':LIGHT,
        'legend.frameon':False,'legend.fontsize':6.5,'lines.linewidth':1.25,'lines.markersize':3.7,'legend.handlelength':1.6,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','hatch.linewidth':.55})
style()
def figure(height,width=183):
    assert height<=210
    return plt.figure(figsize=(width*MM,height*MM))
def title(a,letter,topic):
    a.set_title(f'{letter}    {topic}',loc='left',pad=8)
def row_legend(fig,handles,y,ncol=None):
    return fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,y),borderaxespad=0,columnspacing=1.7,ncol=ncol or len(handles))
def intervals(vals):
    a=np.asarray(vals,float)
    a=a[np.isfinite(a)]
    return a.mean(),(t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.nan)
def save(fig,slug,data,claim,caption,kind='quantitative grid',source=None):
    root=PLOTS;root.mkdir(exist_ok=True,parents=True)
    (Path('tmp')/'previews').mkdir(exist_ok=True,parents=True)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    # Text extents in display coordinates. Report all out-of-canvas items before publishing.
    limits=fig.bbox;overs=[]
    # Tick locators intentionally allocate one or more extra labels beyond the view.
    # Only ticks inside the final visible limits are drawn by a Matplotlib axis.
    excluded=set()
    for ax in fig.axes:
        for axis,view in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            lo,hi=sorted(view)
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not lo-1.e-8 <= tick.get_loc() <= hi+1.e-8:
                    excluded.update([tick.label1,tick.label2])
    for txt in fig.findobj(mpl.text.Text):
        if txt in excluded or not txt.get_visible() or not txt.get_text().strip():continue
        area=txt.get_window_extent(renderer)
        if area.width<1 or area.height<1:continue
        if area.x0< -1 or area.y0< -1 or area.x1>limits.x1+1 or area.y1>limits.y1+1:overs.append(txt.get_text())
    for fmt,dpi,where in [('png',165,Path('tmp/previews')),('svg',300,root),('pdf',300,root),('png',420,root)]:
        fig.savefig(where/(slug+'.'+fmt),dpi=dpi)
    obj=ET.parse(root/(slug+'.svg')).getroot()
    actual=len(list(obj.iter('{http://www.w3.org/2000/svg}text')))
    assert actual>2
    text=PdfReader(root/(slug+'.pdf')).pages[0].extract_text()
    assert len(text)>12
    if data is not None:data.to_csv(root/(slug+'_source.csv'),index=False,float_format='%.10g')
    meta=dict(name=slug,claim=claim,legend=caption,kind=kind,source=source,units='mm',
              size=np.round(fig.get_size_inches()/MM,2).tolist(),backend='Matplotlib '+mpl.__version__,
              svg_text_items=actual,pdf_text_characters=len(text),overflow=overs)
    write_json(root/(slug+'.json'),meta)
    print(slug,meta['size'],'overflow',overs,flush=True)
    plt.close(fig)
    assert not overs,overs

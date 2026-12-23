from analyse import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
OUTFIG=OUT/'figures'
OUTFIG.mkdir(exist_ok=True)
mpl.rcParams.update({'font.size':9.8,'axes.titlesize':10.4,'axes.titleweight':'bold',
    'axes.labelsize':9.8,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#536674',
    'axes.grid':True,'grid.alpha':.21,'legend.frameon':False,'legend.fontsize':9.8,
    'legend.labelspacing':.25,'legend.handlelength':1.5,'legend.handletextpad':.45,
    'text.color':'#122637','axes.labelcolor':'#122637','xtick.color':'#344551',
    'ytick.color':'#344551','pdf.fonttype':42,'ps.fonttype':42,'axes.axisbelow':True})
blue,red,green,purple='#14558d','#bf4d1f','#007e70','#794e92'
def save(fig,k):
    for fmt in ['png','pdf']:
        fig.savefig(OUTFIG/f'fig{k}.{fmt}',bbox_inches='tight',pad_inches=.05,dpi=420,
                    metadata={'Author':'M. Sait Dündar'})
    plt.close(fig)
def dataframe(file):
    with open(OUT/file) as f:return list(csv.DictReader(f))
def col(R,k):return np.array([float(d[k]) for d in R])

def geometric_plot():
    R=[d for d in dataframe('envelopes.csv') if d['r']=='0.2']
    x=col(R,'relative_t')
    l,h=100*col(R,'minimum'),100*col(R,'maximum')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.88),layout='constrained')
    a.fill_between(x,l,h,color='#dfeeea')
    a.plot(x,h,color=blue,label='Upper bound')
    a.plot(x,l,'--',color=red,label='Lower bound')
    a.set(xlim=(0,2.25),ylim=(0,4.2),xlabel=r'Symmetric strength $t/r$',ylabel='Accuracy loss (pp)')
    for v,z in [(1,'1'),(np.sqrt(2),r'$\sqrt{2}$')]:
        a.axvline(v,color='#687987',ls=':',lw=.95)
        a.text(v+.04,3.8,z)
    a.legend(loc='upper left',handlelength=1.35,borderaxespad=.18)
    a.set_title('(a)  Attainable range, r = 0.2',loc='left')
    R=dataframe('curvature.csv')
    for s,k,m,lab in [('axial',blue,'o','Axial'),('planar',green,'s','Planar scalar = mixed'),
                       ('transverse',red,'^','Planar traceless')]:
        rows=[d for d in R if d['direction']==s]
        x=col(rows,'t')/.325
        y=col(rows,'loss_t2')*32*.325/np.pi
        b.semilogx(x,y,'-',color=k,label=lab,lw=1.3,marker=m,
                   ms=4,mfc='white')
    b.set(xlabel=r'Symmetric strength $t/r$',ylabel=r'Scaled loss $32rL/(\pi t^2)$',ylim=(.15,1.08))
    b.set_title('(b)  Local limits, r = 0.325',loc='left')
    b.set_yticks([.25,.5,.75,1.])
    b.legend(loc='center left',ncol=1,bbox_to_anchor=(0,.70),borderaxespad=.12)
    save(fig,1)

rows=[r for r in dataframe('summary.csv') if r['stream']=='0']
def get(n,m,l='uniform',q='clean'):
    return [r for r in rows if r['pairs']==str(n) and r['shots']==str(m) and r['law']==l and r['noise']==q]
def geometry_data():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.88),layout='constrained')
    d=dataframe('oracle.csv')
    x=col(d,'h100')/100
    a.plot(x,col(d,'exact_gap')*100,color=blue,lw=2,label='Exact')
    a.plot(x[::3],col(d,'sample_gap')[::3]*100,ls='none',marker='o',ms=4,mfc='white',color=red,label='Simulation')
    a.plot(x,np.pi*(1+COS**2)*100*x*x/(32*.325),ls=':',color=green,label='Quadratic bound')
    a.set(ylabel='Structural loss (pp)',xlabel=r'Half-difference $h$',xlim=(0,.30),ylim=(0,5))
    a.legend(loc='upper left')
    a.set_title('(a)  Cost with a known axis',loc='left')
    for n,m,clr,sty in [(12,16,blue,'-'),(64,128,red,'--')]:
        dd=get(n,m)
        b.plot(x,100*col(dd,'gap'),color=clr,ls=sty,label=f'{n} pairs, {m} shots')
    b.plot(x,100*col(d,'sample_gap'),ls=':',color='#121820',label='Structural only')
    b.set(xlabel=r'Half-difference $h$',ylabel='Gap to oracle accuracy (pp)',xlim=(0,.3),ylim=(0,5))
    b.legend(loc='upper left')
    b.set_title('(b)  Cost after calibration',loc='left')
    for ax in (a,b):ax.xaxis.set_major_locator(MultipleLocator(.1))
    save(fig,2)

def calib():
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.15),layout='constrained',sharey=True)
    for i,(m,a) in enumerate(zip(SHOTS,ax)):
        a.axhline(0,color='#17242e',lw=.8)
        for n,clr,sty in zip(SIZES,[blue,red,green],['-','--',':']):
            d=get(n,m)
            x=col(d,'h100')/100
            y=col(d,'skew_ridge')*100
            e=col(d,'se_skew_ridge')*196
            a.fill_between(x,y-e,y+e,alpha=.14,color=clr)
            a.plot(x,y,ls=sty,color=clr,lw=1.65,label=f'{n} pairs')
        a.set(xlim=(0,.3),ylim=(-3.5,1.94),xlabel=r'Half-difference $h$')
        a.set_title(f'({"ab"[i]})  {m} shots per sign',loc='left')
        a.xaxis.set_major_locator(MultipleLocator(.1))
        a.legend(loc='lower left',handlelength=2.3)
    ax[0].set_ylabel('Skew minus ridge (pp)')
    save(fig,3)
def stresses():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
    d=get(12,16)
    a.axhline(0,color='#142539',lw=.8)
    for key,label,clr,sty in [('split_ridge','Split',red,'--'),('rotation_ridge','Rotation',blue,'-')]:
        x=col(d,'h100')/100
        y,e=100*col(d,key),196*col(d,'se_'+key)
        a.plot(x,y,color=clr,ls=sty,label=label)
        a.fill_between(x,y-e,y+e,color=clr,alpha=.15)
    a.set(xlim=(0,.3),ylim=(-1.1,1.95),ylabel='Difference from ridge (pp)',xlabel=r'Half-difference $h$')
    a.legend(loc='lower left')
    a.set_title('(a)  Small budget, uniform axes',loc='left')

    for i,law in enumerate(LAWS):
        y=[100*float(get(12,16,law,no)[-1]['cost']) for no in NOISE]
        e=[196*float(get(12,16,law,no)[-1]['se_cost']) for no in NOISE]
        b.bar(np.arange(3)+(i-.5)*.37,y,width=.35,color=(green,purple)[i],label=law.capitalize(),
              yerr=e,error_kw={'lw':.8,'capsize':2},hatch=['','//'][i],edgecolor='white')
    b.set_xticks(np.arange(3),['Clean','Readout','Dephasing'])
    b.set(ylim=(0,6.6),ylabel='Structural loss (pp)')
    b.set_title('(b)  Noise and direction, h = 0.30',loc='left')
    b.legend(ncol=2,loc='upper center',columnspacing=.7)
    a.xaxis.set_major_locator(MultipleLocator(.1))
    save(fig,4)

if __name__=='__main__':
    geometric_plot()
    geometry_data()
    calib()
    stresses()

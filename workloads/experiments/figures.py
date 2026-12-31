"""Build editable-vector PDF panels from report/ CSVs, not from historic data."""
from pathlib import Path
import math,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter,MaxNLocator
from plan import read,PAR,GPU
plt.rcParams.update({'font.size':7.3,'axes.titlesize':8,'axes.labelsize':7.5,'pdf.fonttype':42,
   'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.2,'lines.markersize':4})
root=Path(sys.argv[1])/'report';out=root/'figures';out.mkdir(exist_ok=True)
S=read(root/'SUMMARY.csv');R={(x['dataset'],x['role']):x for x in S}
def tag(d,n,w):return f'{w}{d:02}D{n:02}M'
def val(d,n,w,r='main',m='time_total'):
    z=R.get((tag(d,n,w),r),{})
    if z.get('status') not in ('OK','AUDITED') or not z.get(m):return math.nan
    return float(z[m])
def anyval(a):return any(math.isfinite(x) for x in a)
def frame():
    fig,ax=plt.subplots(1,4,figsize=(7.1,1.98))
    fig.subplots_adjust(left=.085,right=.988,top=.73,bottom=.245,wspace=.50)
    for a in ax:a.grid(axis='y',color='#d9dee4',lw=.45);a.set_axisbelow(True);a.tick_params(labelsize=6.7,pad=1.5)
    return fig,ax
def save(f,axs,name):
    hh={}
    valid=False
    for ax in axs:
        hs,ls=ax.get_legend_handles_labels()
        hh.update(dict(zip(ls,hs)))
        if not ax.has_data():ax.text(.5,.5,'No valid data',ha='center',va='center',transform=ax.transAxes)
        else:valid=True
    if valid:
        if hh:f.legend(hh.values(),hh.keys(),loc='upper center',ncol=min(4,len(hh)),frameon=False,columnspacing=.85,handletextpad=.45,fontsize=7.1)
        f.savefig(out/(name+'.pdf'),metadata={'Creator':'SkyRay measurements'})
        f.canvas.draw()
        from matplotlib.transforms import Bbox
        for legend in f.legends:legend.set_visible(False)
        for j,ax in enumerate(axs):
            for other in axs:other.set_visible(other==ax)
            box=ax.get_position()
            # Fixed crop with room for labels. Individual panels share the row legend.
            w,h=f.get_size_inches()
            bounds=Bbox.from_extents((box.x0-.085)*w,0,(box.x1+.022)*w,.887*h)
            f.savefig(out/(name+'_'+str(j+1)+'.pdf'),bbox_inches=bounds)
    else:
        for path in [out/(name+'.pdf')]+[out/(name+'_'+str(j+1)+'.pdf') for j in range(4)]:
            if path.exists():path.unlink()
    plt.close(f)
dist=['CO','UI','AC'];dims=[6,8,12,24];colors=['#b62628','#155788','#bf6816','#28775a','#69499b','#484d55']
markers='o^sDvP'
roles=['main',*PAR,*GPU]
styles=dict(zip(roles,zip(colors+['#008681'],markers+'X',['-','--','-.',':','--','-.',':'])))
def line(a,x,y,i,label):
    color,marker,style=styles[roles[i]]
    if anyval(y):a.plot(x,y,color=color,marker=marker,ls=style,label=label)
def axis(a,lab,xs,log=False):
    a.set_xlabel(lab,labelpad=2);a.set_xticks(range(len(xs)),xs)
    if log and a.has_data():
        a.set_yscale('log')
        lo,hi=a.get_ylim()
        width=math.log10(hi/lo)
        if width < .33:
            ticks=MaxNLocator(nbins=3).tick_values(lo,hi)
        else:
            bases=[1,1.5,2,3,4,5,7] if width<.65 else ([1,2,5] if width<1.6 else [1])
            ticks=[factor*10.**p for p in range(math.floor(math.log10(lo)),math.ceil(math.log10(hi))+1) for factor in bases]
        ticks=[v for v in ticks if lo<=v<=hi]
        if len(ticks)>5:ticks=ticks[::2]
        a.yaxis.set_major_locator(FixedLocator(ticks))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,p: str(int(v/1000))+'k' if v>=1000 and v%1000==0 else f'{v:.3g}'))
        a.yaxis.set_minor_formatter(NullFormatter())
        a.tick_params(axis='y',which='minor',length=1.5)
    a.set_xlim(-.3,len(xs)-.7)
def name(k):return 'SkyRay' if k=='main' else k
for w in dist:
    f,axs=frame();xs=[1,2,4,6,8]
    for a,d in zip(axs,[3,6,12,24]):
        for i,k in enumerate(roles):line(a,range(5),[val(d,n,w,k) for n in xs],i,name(k))
        axis(a,f'{w} {d}D  ·  N (millions)',xs,True)
    axs[0].set_ylabel('Total Time (ms)')
    save(f,axs,'card_'+w)
for n in [1,2]:
    f,axs=frame();xs=[3,4,6,8,12,16,24]
    for a,w in zip(axs,dist):
        for i,k in enumerate(roles):line(a,range(7),[val(d,n,w,k) for d in xs],i,name(k))
        axis(a,f'{w} {n}M  ·  d',xs,True)
    axs[0].set_ylabel('Total Time (ms)')
    for i,w in enumerate(dist):
        ys=[100*val(d,n,w,m='skyline_fraction') for d in xs]
        if anyval(ys):
            axs[3].plot(range(7),ys,c=colors[i],marker=markers[i],ls=['-','--','-.'][i])
    axis(axs[3],'Skyline (%)  ·  d',xs);axs[3].set_ylim(-4,108)
    # A local key distinguishes the distributions in the last panel.
    key=[Line2D([0],[0],color=colors[i],marker=markers[i],ls=['-','--','-.'][i]) for i in range(3)]
    axs[3].legend(key,dist,loc='center left',frameon=True,fontsize=5.8,handlelength=1,handletextpad=.25,borderpad=.24)
    save(f,axs,'dim_'+str(n)+'M')
f,axs=frame()
for a,w in zip(axs,dist):
    b=[val(d,2,w,m='time_build') for d in dims];q=[val(d,2,w,m='time_query_first') for d in dims]
    if anyval(b):
        a.bar(range(4),b,.63,color='#174869',label='Build')
        a.bar(range(4),q,.63,bottom=b,color='#e8a43c',label='Query')
    a.set_xticks(range(4),dims);a.set_xlabel(w+'  ·  d',labelpad=2)
axs[0].set_ylabel('Time (ms)')
for i,w in enumerate(dist):line(axs[3],range(4),[100*val(d,2,w,'audit','hit_fraction') for d in dims],i,w)
axis(axs[3],'Hits (%)  ·  d',dims);axs[3].set_ylim(bottom=0)
save(f,axs,'breakdown_2M')
for key in ('group','card','memory'):
    f,axs=frame()
    for a,d in zip(axs,[3,6,12,24] if key=='card' else dims):
        xs=[1,4,8,16,32,64] if key=='group' else [2] if key=='memory' else [1,2,4,6,8]
        for i,w in enumerate(dist):
            if key=='group':y=[val(d,2,w,'main' if x==16 else 'group_'+str(x)) for x in xs]
            elif key=='card':y=[val(d,x,w) for x in xs]
            else:y=[val(d,x,w,'audit','diagnostic_bytes_allocation_device_peak')/2**30 for x in xs]
            line(a,range(len(xs)),y,i,w)
        axis(a,str(d)+'D  ·  '+('Group size' if key=='group' else 'N (millions)'),xs,key=='card')
    axs[0].set_ylabel('Peak (GiB)' if key=='memory' else 'Total Time (ms)')
    save(f,axs,{'group':'groups_2M','card':'card_SkyRay','memory':'peak_SkyRay'}[key])
print('Rendered panels under',out)

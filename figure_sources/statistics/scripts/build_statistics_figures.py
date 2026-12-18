"""Rebuild audited result figures from stored observations and model outputs.
All paths are relative to this source folder. No model is fitted by this script.
"""
from pathlib import Path
import os, json, hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/glacier-matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import colors
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; OUT=Path(os.environ.get('GLACIER_FIGURE_OUTPUT', str(ROOT/'rendered'))).expanduser().resolve(); OUT.mkdir(parents=True, exist_ok=True)
BLUE='#2166A0'; ORANGE='#BD5724'; DARK='#25323B'; GRAY='#A7AEB5'; LIGHT='#E4E7EA'
COL={'B0':'#6F7479','B1':'#A27822','B2':BLUE,'FULL':ORANGE}
MARK={'B0':'o','B1':'s','B2':'D','FULL':'^'}
LS={'B0':':','B1':'-.','B2':'-','FULL':'--'}
MODELS=['B0','B1','B2','FULL']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,
'axes.labelsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
'axes.edgecolor':'#555D64','text.color':DARK,'axes.labelcolor':DARK,
'xtick.color':DARK,'ytick.color':DARK,'grid.color':'#E0E3E5','grid.linewidth':.5,
'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
def J(n): return json.loads((DATA/n).read_text())
def clean(a,axis='y'):
 a.set_axisbelow(True);a.grid(axis=axis);a.tick_params(length=3,width=.6)
def panel(a,c,title):
 a.set_title(title,loc='left',pad=13,fontweight='normal')
 a.text(-.13,1.07,c,transform=a.transAxes,fontweight='bold',fontsize=11,va='bottom')
def save(f,n):
 for ext in ['pdf','svg','png']:
  f.savefig(OUT/f'{n}.{ext}',dpi=600 if n=='Fig6' or ext!='png' else 1200,bbox_inches='tight',pad_inches=.07)
 plt.close(f)
U=pd.read_csv(DATA/'frozen_evaluation.csv.gz',dtype={'o2region':str})
T=pd.read_csv(DATA/'test_events_v2.csv',dtype={'o2region':str})
E=U[U.had_event_2016_2025.eq(1)].copy()
assert len(U)==132195 and len(E)==28 and set(E.rgi_id)==set(T.rgi_id)
M=J('main.json'); SU=J('supp_v24.json')
L={k:v['all'] for k,v in M['ladder'].items()}
cap10={k:int((E[f'pct_{k}']>=.9).sum()) for k in MODELS}
cap1={k:int((E[f'pct_{k}']>=.99).sum()) for k in MODELS}
assert cap10['B2']==18 and cap1['B2']==7
# Revised main result: cumulative gains as points, full ranks, capture thresholds, robustness.
f,axs=plt.subplots(2,2,figsize=(7.1,5.55))
f.subplots_adjust(left=.12,right=.965,bottom=.10,top=.92,hspace=.69,wspace=.60)
a=axs[0,0]; vals=[0,L['B1_vs_B0'],L['B2_vs_B0'],L['B2_vs_B0']+L['FULL_vs_B2']]
for i,(k,g) in enumerate(zip(MODELS,vals)):
 a.plot([0,g],[i,i],color=LIGHT,lw=2,zorder=1)
 a.scatter(g,i,s=45,marker=MARK[k],color=COL[k],zorder=3)
 a.text(g+.065,i,f'{g:.2f}',va='center',fontsize=9)
a.set(yticks=range(4),yticklabels=['B0: population','B1: + area','B2: + geometry','FULL: + state'],ylim=(3.5,-.5),xlim=(-.07,1.77),xticks=[0,.5,1,1.5],xlabel='G relative to B0 (nats per event)')
clean(a,'x');panel(a,'a','Information added by each model')
a=axs[0,1]
for k in MODELS:
 x=np.sort(E[f'pct_{k}'].to_numpy()*100)
 a.step(np.r_[0,x,100],np.r_[0,np.arange(1,29)/28*100,100],where='post',color=COL[k],ls=LS[k],lw=1.6,label=k)
a.plot([0,100],[0,100],color=GRAY,ls='--',lw=.8,zorder=0)
a.set(xlim=(0,100),ylim=(0,100),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100],xlabel='Within-region percentile',ylabel='Cumulative reported events (%)')
a.legend(loc='upper left',frameon=False,ncol=2,columnspacing=.8,handlelength=1.7)
clean(a);panel(a,'b','Ranks of the 28 evaluation events')
a=axs[1,0]
for i,k in enumerate(MODELS):
 a.plot([cap1[k],cap10[k]],[i,i],color=COL[k],lw=1)
 a.scatter(cap10[k],i,marker=MARK[k],s=45,color=COL[k],zorder=3)
 a.scatter(cap1[k],i,marker=MARK[k],s=45,facecolors='white',edgecolors=COL[k],lw=1.2,zorder=3)
 a.text(cap10[k]+.55,i,str(cap10[k]),va='center',fontsize=9)
 a.text(cap1[k],i+.27,str(cap1[k]),ha='center',va='center',fontsize=9)
a.axvline(2.8,color='#888888',ls=':',lw=1)
a.set(yticks=range(4),yticklabels=MODELS,ylim=(3.65,-.65),xlim=(-.7,23),xticks=[0,5,10,15,20],xlabel='Reported events captured (of 28)')
a.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor=DARK,markeredgecolor=DARK,label='Top 10%'),Line2D([],[],marker='o',color='none',markerfacecolor='white',markeredgecolor=DARK,label='Top 1%')],loc='upper center',bbox_to_anchor=(.50,-.29),ncol=2,frameon=False,columnspacing=1,handletextpad=.2)
clean(a,'x');panel(a,'c','Events captured by regional screens')
a=axs[1,1]; S=SU['S1_geometry_B2_vs_B0']
subs=[('all','All (28)'),('unseen','Not examined\nbefore (24)'),('y2020','2020-2025 (11)'),('avalanche','Avalanches (23)')]
for i,(k,label) in enumerate(subs):
 a.plot([S['Gperm_mean'][k],S['Gperm_q95'][k]],[i,i],color=GRAY,lw=4,solid_capstyle='butt')
 a.scatter(S['G'][k],i,s=35,color=BLUE,marker='D',zorder=3)
 a.text(S['G'][k]+.06,i,f"{S['G'][k]:.2f}",va='center',fontsize=9)
a.axvline(0,color=GRAY,ls=':',lw=.8)
a.set(yticks=range(4),yticklabels=[x[1] for x in subs],ylim=(3.7,-.65),xlim=(-.25,1.75),xticks=[0,.5,1,1.5],xlabel='G, B2 relative to B0 (nats per event)')
a.text(.03,-.32,'Grey: null mean to 95th percentile\n999 permutations; all p = 0.001',transform=a.transAxes,fontsize=9,va='top')
clean(a,'x');panel(a,'d','Geometry gain across event subsets')
save(f,'Fig2')
# State increments: separate tests, bootstrap ECDF and deletion diagnostics.
SP=J('spatial.json');NI=J('noib.json');GR=J('groups.json');BO=J('bootstrap.json');LO=J('loo.json')
one=lambda r:(r['G']['all'],r['Gperm_mean']['all'],r['Gperm_q95']['all'],r['p']['all'])
rows=[('All state: within-region rows',one(M),None),('All state: 50-km blocks',one(SP['block']),None),('All state: conditional',one(SP['cond']),None),('Without IceBoost variables',one(NI),None),('Bed: within-region rows',one(GR['B2_BED']),GR['holm']['B2_BED']),('Bed: conditional',one(SU['S3_bed_vs_B2_cond']),None),('Bed: quadratic baseline',one(SU['S2_bed_vs_B2Q_row']),None),('Climate: within-region rows',one(GR['B2_CLIM']),GR['holm']['B2_CLIM']),('Elevation change: within-region rows',one(GR['B2_DHDT']),GR['holm']['B2_DHDT'])]
f=plt.figure(figsize=(7.1,6.15));a=f.add_axes([.38,.47,.39,.46])
for y,(lab,(g,mu,q,p),holm) in enumerate(rows):
 a.plot([mu,q],[y,y],color=GRAY,lw=4,solid_capstyle='butt');a.scatter(g,y,s=32,color=BLUE,marker='D',zorder=3)
 a.text(1.04,y,f'{p:.3f}'+(f' / {holm:.3f}' if holm is not None else ''),transform=a.get_yaxis_transform(),va='center',fontsize=9)
for y in [3.5,6.5,7.5]:a.axhline(y,color=LIGHT,lw=.7)
a.axvline(0,ls='--',color=GRAY,lw=.8)
a.set(yticks=range(len(rows)),yticklabels=[r[0] for r in rows],ylim=(len(rows)-.4,-.65),xlim=(-.15,.25),xticks=[-.1,0,.1,.2],xlabel='Incremental G (nats per event)')
a.text(-.82,1.065,'a',transform=a.transAxes,fontweight='bold',fontsize=11)
a.text(-.72,1.065,'Gain above the geometry baseline',transform=a.transAxes,fontsize=9)
a.text(1.04,1.045,'p / Holm-adjusted p',transform=a.transAxes,fontsize=9,va='bottom')
clean(a,'x')
b=f.add_axes([.105,.095,.36,.24]);G=np.sort(np.array([g for g in BO['G'] if g is not None and np.isfinite(g)]))
b.axvspan(BO['q025'],BO['q975'],color='#E8EDF2',zorder=0)
b.step(G,np.arange(1,len(G)+1)/len(G)*100,where='post',color=BLUE,lw=1.6)
b.axvline(0,color=GRAY,ls='--',lw=.8);b.axvline(M['G']['all'],color=ORANGE,lw=1.3)
for q in [BO['q025'],BO['q975']]:b.axvline(q,color='#737B82',ls=':',lw=.9)
b.set(xlim=(-.45,.5),ylim=(0,103),xticks=[-.4,-.2,0,.2,.4],yticks=[0,25,50,75,100],xlabel='G, full model relative to B2',ylabel='Cumulative resamples (%)')
b.text(.02,1.03,f"95% interval: {BO['q025']:.2f} to {BO['q975']:.2f}",transform=b.transAxes,fontsize=9,va='bottom')
clean(b);panel(b,'b',f"Glacier bootstrap (n = {len(G)})");b.title.set_position((0,1.05))
c=f.add_axes([.64,.095,.33,.24]);reg=sorted(LO['leave_one_region'].items(),key=lambda kv:kv[1]['G']);tr=np.array(list(LO['leave_one_train_glacier'].values()));te=np.array(LO['leave_one_test_event']['values'])
c.scatter([v['G'] for _,v in reg],np.full(len(reg),2),marker='D',s=22,color=BLUE,zorder=3)
c.scatter(tr,np.full(len(tr),1)+np.linspace(-.15,.15,len(tr)),marker='o',s=14,color='#6A7E85',alpha=.8,zorder=3)
c.scatter(te,np.linspace(-.15,.15,len(te)),marker='s',s=13,color='#9E9E9E',alpha=.8,zorder=3)
c.axvline(M['G']['all'],color=ORANGE,lw=1.2);c.axvline(0,color=GRAY,ls='--',lw=.8)
c.set(yticks=[0,1,2],yticklabels=['Test event\n(28)','Training glacier\n(40)','Region\n(14)'],ylim=(-.5,2.5),xlim=(-.15,.15),xticks=[-.1,0,.1],xlabel='G after leaving one out')
c.text(.02,1.03,f"{sum(v['G']<0 for _,v in reg)} of 14 region omissions give G < 0",transform=c.transAxes,fontsize=9,va='bottom')
clean(c,'x');panel(c,'c','Deletion diagnostics');c.title.set_position((0,1.05))
save(f,'Fig3')
# New descriptive geometry figure. Each rank uses strictly lower values in same region.
Q=pd.read_csv(DATA/'geometry_evaluation.csv.gz',dtype={'o2region':str,'o1region':str})
cols=['area_km2','relief_m','slope_deg','zmax_m'];labels=['Area','Relief','Mean slope','Maximum elevation']
for k in cols:Q['rank_'+k]=(Q.groupby('o2region')[k].rank(method='min')-1)/Q.groupby('o2region')[k].transform('size')*100
QE=Q[Q.had_event_2016_2025.eq(1)].copy()
f=plt.figure(figsize=(7.1,6.1));gs=f.add_gridspec(2,2,left=.10,right=.94,bottom=.10,top=.92,hspace=.57,wspace=.40,height_ratios=[1,1])
hexes=[]
for i,(x,y) in enumerate([('area_km2','relief_m'),('slope_deg','zmax_m')]):
 a=f.add_subplot(gs[0,i]);h=a.hexbin(Q['rank_'+x],Q['rank_'+y],gridsize=24,extent=(0,100,0,100),mincnt=1,cmap='Greys',norm=colors.LogNorm(),linewidths=0,rasterized=True)
 hexes.append(h)
 a.scatter(QE['rank_'+x],QE['rank_'+y],facecolors='none',edgecolors='white',marker='D',s=32,lw=2.7,zorder=4)
 a.scatter(QE['rank_'+x],QE['rank_'+y],facecolors='none',edgecolors=ORANGE,marker='D',s=32,lw=1,zorder=5)
 a.set(xlim=(-2.5,102.5),ylim=(-2.5,102.5),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100],xlabel=f'{labels[cols.index(x)]} percentile',ylabel=f'{labels[cols.index(y)]} percentile')
 panel(a,'ab'[i],'Within-region geometric position')
max_count=max(float(hx.get_array().max()) for hx in hexes)
shared_norm=colors.LogNorm(vmin=1,vmax=max_count)
for hx in hexes:hx.set_norm(shared_norm)
cb=f.colorbar(h,ax=f.axes[:2],fraction=.035,pad=.03,shrink=.85);cb.set_label('Glaciers per hexagon',fontsize=9)
a=f.add_subplot(gs[1,:]);sorted_orders={}
for i,k in enumerate(cols):
 vals=np.sort(QE['rank_'+k].to_numpy());jitter=np.random.default_rng(31+i).uniform(-.17,.17,len(vals));a.scatter(vals,np.full(28,i)+jitter,marker='o',s=18,facecolors='white',edgecolors=ORANGE,lw=.8,zorder=3)
 q1,med,q3=np.percentile(vals,[25,50,75]);a.plot([q1,q3],[i,i],color=DARK,lw=3,zorder=4);a.scatter(med,i,marker='D',s=40,color=DARK,zorder=5)
 a.text(102.8,i,f'{med:.1f}',va='center',fontsize=9)
 sorted_orders[k]={'event_median_percentile':float(med),'q25':float(q1),'q75':float(q3),'events_above_regional_median':int((vals>=50).sum()),'n':len(vals)}
a.axvline(50,color=GRAY,ls=':',lw=1)
a.set(yticks=range(4),yticklabels=['Area','Relief','Mean slope','Maximum\nelevation'],ylim=(3.55,-.55),xlim=(-1.8,110),xticks=[0,25,50,75,100],xlabel='Percentile within the historical evaluation risk set and region')
a.text(102.8,-.85,'Median',fontsize=9,ha='left')
clean(a,'x');panel(a,'c','Geometric percentiles of the 28 reported-event glaciers')
f.text(.10,.015,'Open symbols: reported events. Black diamonds / lines: median / interquartile range.',fontsize=9)
save(f,'Fig6')
QE[['rgi_id','o2region']+[f'rank_{k}' for k in cols]].to_csv(OUT/'geometry_event_percentiles.csv',index=False)
# New coverage diagnostic: frozen predictions, event-weighted and region-specific capture.
budgets=np.linspace(0,100,1001)
counts={k:np.array([(E[f'pct_{k}']>=1-b/100).sum() for b in budgets]) for k in MODELS}
selected={k:np.array([(U[f'pct_{k}']>=1-b/100).sum() for b in [1,5,10,20,50]]) for k in MODELS}
f,axs=plt.subplots(1,2,figsize=(7.1,5.0),gridspec_kw={'width_ratios':[1,1.15]})
f.subplots_adjust(left=.10,right=.97,bottom=.14,top=.90,wspace=.46)
a=axs[0]
for k in MODELS:a.step(budgets,counts[k]/28*100,where='post',color=COL[k],ls=LS[k],lw=1.6,label=k)
a.plot([0,100],[0,100],color=GRAY,ls='--',lw=.8,zorder=0)
a.axvline(10,color=GRAY,lw=.7,ls=':')
a.scatter(10,18/28*100,color=BLUE,marker='D',s=35,zorder=4)
a.annotate('18 / 28 events\nat the top 10%',xy=(10,18/28*100),xytext=(54,31),arrowprops={'arrowstyle':'-','color':BLUE,'lw':.8},fontsize=9,color=BLUE)
a.set(xlim=(0,100),ylim=(0,103),xticks=[0,10,25,50,75,100],yticks=[0,25,50,75,100],xlabel='Nominal fraction screened per region (%)',ylabel='Reported events captured (%)')
a.legend(loc='lower right',frameon=False,ncol=1);clean(a);panel(a,'a','Monitoring budget and event capture')
b=axs[1];regions=sorted(E.o2region.unique());bs=[1,5,10,20];mat=[];raw=[]
for region in regions:
 e=E[E.o2region.eq(region)];row=[int((e.pct_B2>=1-v/100).sum()) for v in bs];mat.append(np.array(row)/len(e));raw.append(row)
b.imshow(mat,cmap='Greys',vmin=0,vmax=1,aspect='auto',interpolation='nearest')
for i,region in enumerate(regions):
 n=int(E.o2region.eq(region).sum())
 for j,v in enumerate(raw[i]):b.text(j,i,f'{v}/{n}',ha='center',va='center',color='white' if mat[i][j]>.55 else DARK,fontsize=9)
b.set(xticks=range(4),xticklabels=[f'{v}%' for v in bs],yticks=range(len(regions)),yticklabels=regions,xlabel='Top-ranked fraction per region',ylabel='RGI second-order region')
b.tick_params(length=0);b.spines[:].set_visible(False);panel(b,'b','B2 capture in each event-containing region')
f.text(.10,.025,'Cells: captured / reported events. All 28 events are included; no model refitting or new tests.',fontsize=9)
save(f,'ED_Fig4')
summary={'risk_set_n':len(U),'event_n':len(E),'event_regions_n':len(regions),'cap_top10':cap10,'cap_top1':cap1,'geometry':sorted_orders,'coverage_budgets':[1,5,10,20,50],'selected_glaciers':{k:v.tolist() for k,v in selected.items()},'capture_counts':{k:[int((E[f'pct_{k}']>=1-b/100).sum()) for b in [1,5,10,20,50]] for k in MODELS},'regional_capture':{r:{'n':int(E.o2region.eq(r).sum()),'budgets':bs,'captured':raw[i]} for i,r in enumerate(regions)}}
(OUT/'descriptive_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

#!/usr/bin/env python3
"""Publication figure: paired regional capture at an identical allocation budget."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
R=pd.read_csv(D/'regional_summary.csv',dtype={'region':str});R=R[R.n_events>0].reset_index(drop=True)
S=pd.read_csv(D/'capture_summary.csv');J=json.loads((D/'aggregate.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7.2,5.4),sharey=True,gridspec_kw={'wspace':.22})
blue='#17617A';gold='#D98928';grey='#8B9298';y=np.arange(len(R))
for ax,m0,m1,col0,col1,title in [(axes[0],'B2_frozen','B2_heldout',grey,blue,'Temporal model → held-out region'),(axes[1],'B1_heldout','B2_heldout',gold,blue,'B1 → B2 in held-out regions')]:
    a=R[m0+'_captured_0.1']/R.n_events*100;b=R[m1+'_captured_0.1']/R.n_events*100
    for k in y:ax.plot([a.iloc[k],b.iloc[k]],[k,k],color='#C0C7CB',lw=1.6,zorder=1)
    # Offset only marker height to display coincident results without changing x values.
    ax.scatter(a,y-.07,s=30,facecolor=col0,edgecolor='white',linewidth=.6,zorder=3)
    ax.scatter(b,y+.07,s=30,facecolor=col1,edgecolor='white',linewidth=.6,zorder=3)
    ax.set_xlim(-5,105);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Test events captured in top 10% (%)')
    ax.set_title(title,pad=29,loc='left');ax.grid(axis='x',color='#E7EAEC',lw=.6,zorder=0);ax.tick_params(axis='y',length=0)
    ax.set_ylim(len(R)-.45,-.7)
axes[0].set_yticks(y,labels=[f'{r.region}  (n = {r.n_events})' for r in R.itertuples()]);axes[0].set_ylabel('RGI second-order region')
axes[0].legend(handles=[Line2D([],[],marker='o',ls='',color=grey,label='Temporal B2'),Line2D([],[],marker='o',ls='',color=blue,label='Held-out B2')],loc='upper left',bbox_to_anchor=(-.03,1.09),frameon=False,ncol=2,fontsize=7,handletextpad=.2,columnspacing=.7)
axes[1].legend(handles=[Line2D([],[],marker='o',ls='',color=gold,label='Held-out B1'),Line2D([],[],marker='o',ls='',color=blue,label='Held-out B2')],loc='upper left',bbox_to_anchor=(-.03,1.09),frameon=False,ncol=2,fontsize=7,handletextpad=.2,columnspacing=.7)
for label,ax in zip(['a','b'],axes):ax.text(-.02,1.18,label,transform=ax.transAxes,fontweight='bold',fontsize=11)
cap={r.model:int(r.captured) for r in S[S.budget==.1].itertuples()}
fig.text(.18,.045,f'All 28 events: temporal B2 {cap["B2_frozen"]}/28; held-out B2 {cap["B2_heldout"]}/28; held-out B1 {cap["B1_heldout"]}/28.',fontsize=8)
fig.text(.18,.015,'All 39 regions predicted; 14 event-containing regions displayed. Each regional quota = ceil(0.10 × N).',fontsize=7,color='#4A555C')
fig.subplots_adjust(left=.18,right=.985,bottom=.145,top=.84)
fig.savefig(D/'regional_capture_preview.png',dpi=180,facecolor='white')
for ext in ['pdf','svg','png']:fig.savefig(D/('regional_capture.'+ext),dpi=1200,facecolor='white')
plt.close(fig)

"""Shared, reproducible figure style and source data for the WP6 analysis."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'glacier-figure-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
FIGURES = Path(os.environ.get('GLACIER_FIGURE_OUTPUT', str(ROOT / 'rendered'))).expanduser().resolve()
DATA = ROOT / 'data'
BLUE = '#286C9C'
ORANGE = '#CE663B'
TEAL = '#21857D'
DARK = '#243746'
GRAY = '#A7B0B9'
LIGHT = '#E8EDF1'
CATEGORY_COLORS = ['#C8D0D7', '#D9B768', '#D27A42', '#973F51']
CATEGORY_LABELS = ['Below 75th', '75th–<90th', '90th–<99th', '≥99th']

def style():
    plt.rcParams.update({
      'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
      'axes.titleweight':'bold','axes.labelsize':9,'xtick.labelsize':8,
      'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,
      'axes.spines.right':False,'axes.edgecolor':'#667786','axes.linewidth':0.65,
      'text.color':DARK,'axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,
      'grid.color':'#DFE5E9','grid.linewidth':0.5,'grid.alpha':0.8,
      'savefig.facecolor':'white','figure.facecolor':'white',
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    })

def load_data():
    df=pd.read_csv(DATA/'plotting_inputs.csv.gz',dtype={'o1region':str,'o2region':str},low_memory=False)
    df['seen']=df['seen'].astype(str).str.lower().eq('true')
    return df,json.loads((DATA/'results_wp6_v1.json').read_text())

def panel(ax, letter, title):
    ax.set_title(title,loc='left',pad=11)
    ax.text(-0.12,1.065,letter,transform=ax.transAxes,fontweight='bold',fontsize=12,va='bottom')

def clean(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)
    ax.tick_params(length=3,width=0.6)

def save(fig,name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    name = {'ed1_nulls': 'ED_Fig3', 'ed2_events': 'ED_Fig1', 'ed3_robustness': 'ED_Fig2'}.get(name, name)
    for ext in ['pdf','svg','png']:
        fig.savefig(FIGURES/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)

style()

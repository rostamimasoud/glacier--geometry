"""Reproducible, restrained journal figures. All input data are unchanged copies."""
from pathlib import Path
import os, json, shutil, hashlib
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'glacier-figure-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
DATA = ROOT / 'data'
OUTPUT = Path(os.environ.get('GLACIER_FIGURE_OUTPUT', str(ROOT / 'rendered'))).expanduser().resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)
INK = '#202020'
BLUE = '#326584'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
 'axes.titlesize':9,'axes.titleweight':'bold','axes.linewidth':.6,
 'xtick.labelsize':7,'ytick.labelsize':7,'text.color':INK,'axes.labelcolor':INK,
 'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'svg.fonttype':'none',
 'savefig.facecolor':'white','figure.facecolor':'white'})
def J(name): return json.loads((DATA/name).read_text())
def save(fig, name):
    for ext in ('pdf','png','svg'):
        fig.savefig(OUTPUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
def title(ax, letter, text):
    ax.set_title(f'{letter}  {text}',loc='left',pad=5)

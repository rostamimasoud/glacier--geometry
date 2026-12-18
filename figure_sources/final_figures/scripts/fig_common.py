"""Shared style, inputs and helpers for the manuscript figures (redrawn 18 November 2026).
Rules applied to every figure: final size 180 mm wide (double column), Arial, 5.5-7 pt text and 8 pt bold lowercase panel
letters, no titles inside the figure files (titles and panel descriptions are in the legends), no overlapping text,
colour scales that stay readable in greyscale (Crameri scientific colour maps; Okabe-Ito categorical colours), vector
PDF/SVG with editable text plus PNG at 1,200 dpi (600 dpi for the figure dominated by satellite imagery).
All numbers are read from stored result files in ../data; no figure script fits a statistical model."""
from pathlib import Path
import os, json, hashlib
os.environ.setdefault('MPLCONFIGDIR', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'glacier-final-figures-matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import colors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
EXT = DATA / 'external'
CORE = ROOT.parent / 'core' / 'data'
OUT = Path(os.environ.get('GLACIER_FIGURE_OUTPUT', str(ROOT / 'rendered'))).expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
W2 = 180 * MM                                   # double-column width
# Rich two-period palette (blue = 2000-2015, red = 2016-2025), warm classes for top ranks, cool for the rest; all pairs
# avoid red-green contrasts and keep a monotonic lightness order within each sequential scale
BLUE = '#1C5BA8'; SKY = '#4FA3E0'; ORANGE = '#E8590C'; GOLD = '#E8A33D'; GREEN = '#1B9E77'; PURPLE = '#9B72C2'
TEAL = '#2A9D8F'; RED = '#D7301F'; DARKRED = '#A50F15'
DARK = '#1F2A33'; GRAY = '#9AA1A8'; LIGHT = '#E6E9EC'; MID = '#66707A'; PALE = '#F3F5F7'
COL = {'B0': '#8E9AA6', 'B1': GOLD, 'B2': BLUE, 'FULL': PURPLE}
HOT1, HOT10, COOLN = '#A50F15', '#F46D43', '#D9E3EC'           # rank classes: top 1%, top 1-10%, below
CLASS4 = ['#9ECAE1', '#FEE08B', '#F46D43', '#A50026']          # within-region percentile < 75, 75-90, 90-99, >= 99
MARK = {'B0': 'o', 'B1': 's', 'B2': 'D', 'FULL': '^'}
LS = {'B0': (0, (1.2, 1.4)), 'B1': (0, (4, 1.6)), 'B2': '-', 'FULL': (0, (2.5, 1.2, .8, 1.2))}
NAME = {'B0': 'B0  population + region', 'B1': 'B1  + area', 'B2': 'B2  + relief, slope, elevation', 'FULL': 'FULL  + glacier state'}
MODELS = ['B0', 'B1', 'B2', 'FULL']
TRAIN = '#3A7BD5'          # first reported 2000-2015
EVAL = RED                 # first reported 2016-2025
CASE = '#111111'           # 2026 cases
ICE = '#CFE6F7'; ICE_EDGE = '#2C6E9E'

FS = 6.4
plt.rcParams.update({'font.family': 'Arial', 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': 6.8,
                     'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2, 'legend.fontsize': 6.2, 'legend.title_fontsize': 6.2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .55,
                     'axes.edgecolor': '#4A545D', 'text.color': DARK, 'axes.labelcolor': DARK, 'axes.labelpad': 2.5,
                     'xtick.color': '#4A545D', 'ytick.color': '#4A545D', 'xtick.labelcolor': DARK, 'ytick.labelcolor': DARK,
                     'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.width': .55, 'ytick.major.width': .55,
                     'xtick.minor.size': 1.3, 'ytick.minor.size': 1.3, 'xtick.minor.width': .4, 'ytick.minor.width': .4,
                     'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
                     'grid.color': '#E3E6E9', 'grid.linewidth': .45, 'lines.linewidth': 1.0, 'lines.solid_capstyle': 'round',
                     'legend.frameon': False, 'legend.handletextpad': .4, 'legend.borderaxespad': .2, 'legend.columnspacing': 1.0,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'glacier-figures',
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'path.simplify': True})


def J(name, base=DATA):
    return json.loads((base / name).read_text())


def clean(a, axis='y'):
    a.set_axisbelow(True)
    if axis:
        a.grid(axis=axis)


def letter(ax, s, dx=0.0, dy=0.0, fig_xy=None):
    """bold lowercase panel letter (8 pt). fig_xy: figure-fraction position; otherwise at the axes' top-left corner,
    shifted by (dx, dy) figure fractions"""
    fig = ax.figure
    if fig_xy is None:
        bb = ax.get_position(); fig_xy = (bb.x0 + dx, bb.y1 + dy)
    fig.text(fig_xy[0], fig_xy[1], s, fontweight='bold', fontsize=8, va='bottom', ha='left')


def save(fig, name, dpi=1200):
    """exact figure size (no tight bounding box), editable text in PDF/SVG, deterministic metadata"""
    fig.savefig(OUT / f'{name}.pdf', metadata={'Creator': 'matplotlib', 'Producer': 'matplotlib', 'CreationDate': None, 'ModDate': None})
    fig.savefig(OUT / f'{name}.svg', metadata={'Date': None, 'Creator': 'matplotlib'})
    fig.savefig(OUT / f'{name}.png', dpi=dpi, metadata={'Software': 'matplotlib'})
    plt.close(fig)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dot_stack(ax, years, colours, x_offset=.5, dy=1.0, size=11, edge='white', marker='o'):
    """Wilkinson-style dot plot: one dot per event, stacked within each year"""
    order = np.argsort(years, kind='stable')
    seen = {}
    for i in order:
        y = years[i]; k = seen.get(y, 0); seen[y] = k + 1
        ax.scatter(y + x_offset, (k + .5) * dy, s=size, color=colours[i], edgecolor=edge, lw=.35, zorder=3, marker=marker)
    return max(seen.values()) if seen else 0


def rank_from_top(pct):
    """percentage of the region's glaciers ranked at or above a glacier: 100 x (1 - strict-lower percentile)"""
    return 100 * (1 - np.asarray(pct, float))


def rich_text(ax, x, y, parts, transform=None, fontsize=None, va='baseline', zorder=10, dy=0.0, effects=None):
    """sequence of differently styled text parts, left-aligned at (x, y) in `transform` coordinates (dy in points)"""
    from matplotlib.transforms import offset_copy
    fig = ax.figure; trans = transform or ax.transData
    dpi0 = fig.dpi; fig.set_dpi(1200)                  # measure at the output resolution (hinting at low dpi underestimates widths)
    r = fig.canvas.get_renderer(); dx = 0.0; out = []
    for s_, kw in parts:
        if s_ is None:                                   # explicit gap in points
            dx += kw.get('gap', 3.0); continue
        t = ax.text(x, y, s_, transform=offset_copy(trans, fig=fig, x=dx, y=dy, units='points'), fontsize=fontsize or FS, va=va,
                    ha='left', zorder=zorder, path_effects=effects, **kw)
        dx += t.get_window_extent(renderer=r).width / fig.dpi * 72 + .25
        out.append(t)
    fig.set_dpi(dpi0)
    return out


def halo(color='white', w=1.6, alpha=.85):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=w, foreground=color, alpha=alpha)]


# ----------------------------------------------------------------------------------------------- maps
def world_axes(fig, rect, central_longitude=10, extent=(-168, 178, -57, 73)):
    """Equal Earth map on the Natural Earth 1:50m grey shaded relief (stored crop 75N-60S), 1:50m coast and lakes"""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.io import shapereader
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    pc = ccrs.PlateCarree()
    ax = fig.add_axes(rect, projection=ccrs.EqualEarth(central_longitude=central_longitude))
    ax.set_extent(extent, crs=pc)
    raw = np.asarray(Image.open(EXT / 'ne_gray_50m_sr_w_75N_60S.png'))[::2, ::2]
    water = raw == 106                                            # flat water value of GRAY_50M_SR_W
    img = raw.astype(float)
    lo, hi = np.percentile(img[~water], [1, 99.5])
    s = np.clip((img - lo) / (hi - lo), 0, 1)
    rgb = np.dstack([.80 + .19 * s, .80 + .19 * s, .80 + .185 * s])
    rgb[water] = (.955, .965, .975)
    ax.imshow(rgb, origin='upper', extent=(-180, 180, -60, 75), transform=pc, interpolation='antialiased', zorder=0,
              regrid_shape=(1200, 2600))
    land = cfeature.ShapelyFeature(shapereader.Reader(str(EXT / 'ne_50m_land' / 'ne_50m_land.shp')).geometries(), pc)
    lakes = cfeature.ShapelyFeature(shapereader.Reader(str(EXT / 'ne_50m_lakes' / 'ne_50m_lakes.shp')).geometries(), pc)
    ax.add_feature(land, facecolor='none', edgecolor='#98A1A9', lw=.22, zorder=1)
    ax.add_feature(lakes, facecolor='#EEF2F5', edgecolor='#A8B0B7', lw=.15, zorder=1)
    ax.spines['geo'].set_linewidth(.5); ax.spines['geo'].set_edgecolor('#7A838B')
    return ax, pc


def world_axes_rect(fig, rect, extent=(-170, 180, -56, 75), land_lo=.30, land_hi=.80):
    """rectangular (Plate Carree) world map in a black frame: dark grey shaded-relief land (Natural Earth 1:50m) on white
    water, as in many single-figure overview maps"""
    import cartopy.crs as ccrs
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    pc = ccrs.PlateCarree()
    ax = fig.add_axes(rect, projection=pc)
    ax.set_extent(extent, crs=pc)
    raw = np.asarray(Image.open(EXT / 'ne_gray_50m_sr_w_75N_60S.png'))
    water = raw == 106
    img = raw.astype(float)
    lo, hi = np.percentile(img[~water], [1, 99.5])
    s_ = np.clip((img - lo) / (hi - lo), 0, 1)
    g = land_lo + (land_hi - land_lo) * s_
    rgb = np.dstack([g, g * 1.0, g * 1.02]).clip(0, 1)
    rgb[water] = (1, 1, 1)
    ax.imshow(rgb, origin='upper', extent=(-180, 180, -60, 75), transform=pc, interpolation='antialiased', zorder=0)
    ax.spines['geo'].set_linewidth(.9); ax.spines['geo'].set_edgecolor('#111111')
    return ax, pc


def gridlines(ax, xs=(-120, -60, 0, 60, 120), ys=(-30, 0, 30, 60), labels=True):
    import cartopy.crs as ccrs
    gl = ax.gridlines(crs=ccrs.PlateCarree(), xlocs=list(xs), ylocs=list(ys), lw=.3, color='#B8BFC6', alpha=.7, zorder=1.5,
                      draw_labels=labels, x_inline=False, y_inline=False)
    if labels:
        gl.top_labels = False; gl.right_labels = False
        gl.xlabel_style = {'size': 5.6, 'color': MID}; gl.ylabel_style = {'size': 5.6, 'color': MID}
        gl.xpadding = 2; gl.ypadding = 2
    return gl


# ----------------------------------------------------------------------------------------------- terrain
def multi_hillshade(z, dx, dy, vert=1.0):
    """weighted multidirectional hillshade (azimuths 225-360 deg), softer than a single light source"""
    from matplotlib.colors import LightSource
    w = {225: .15, 270: .25, 315: .4, 360: .2}
    return sum(wt * LightSource(azdeg=a, altdeg=42).hillshade(z, vert_exag=vert, dx=dx, dy=dy) for a, wt in w.items())


def dem_on_grid(site, crs, transform, shape):
    """stored Copernicus GLO-30 window resampled bilinearly onto a target grid"""
    import rasterio
    from rasterio.warp import reproject, Resampling
    dst = np.full(shape, np.nan, 'float32')
    with rasterio.open(EXT / f'dem_{site}.tif') as src:
        reproject(source=rasterio.band(src, 1), destination=dst, dst_transform=transform, dst_crs=crs,
                  resampling=Resampling.bilinear, dst_nodata=np.nan)
    return dst


def rgi_outlines(site, crs=None):
    import geopandas as gpd
    g = gpd.read_file(EXT / f'rgi7_{site}.geojson')
    return g.to_crs(crs) if crs is not None else g


def poly_patch(geoms, **kw):
    """shapely (Multi)Polygons -> one matplotlib PathPatch (holes respected)"""
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    verts, codes = [], []
    for g in geoms:
        for p in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
            for ring in [p.exterior, *p.interiors]:
                xy = np.asarray(ring.coords)[:, :2]
                verts += xy.tolist(); codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return PathPatch(MPath(verts, codes), **kw)


def scale_bar(ax, length, x0, y0, label, color='white', lw=1.5, fs=5.6, outline=DARK):
    import matplotlib.patheffects as pe
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=lw, solid_capstyle='butt', zorder=30,
            path_effects=[pe.Stroke(linewidth=lw + 1.0, foreground=outline, alpha=.6), pe.Normal()])
    ax.text(x0 + length / 2, y0, label, ha='center', va='bottom', fontsize=fs, color=color, zorder=30,
            path_effects=[pe.withStroke(linewidth=1.3, foreground=outline, alpha=.6)])

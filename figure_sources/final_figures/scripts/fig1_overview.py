"""Fig. 1: the predictors on a real glacier (a), predictors of the nested models (b), within-region ranking in an example
region (c), study glaciers and events (d) and temporal design (e).
a renders Langtang Lirung Glacier (RGI2000-v7.0-G-15-05732, source of the 26 August 2026 rock-ice avalanche) from the
Copernicus GLO-30 DEM with its RGI 7.0 outline; the inset is the surface and bed along a central flow path (bed = DEM minus
IceBoost v2 thickness). b-e use the stored frozen predictions, event records and counts. No model is fitted."""
from fig_common import *
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d
import rasterio
from rasterio import features
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy.ndimage import gaussian_filter, distance_transform_edt, uniform_filter1d
from skimage.graph import route_through_array

S = J('descriptive_analyses.json'); SV = J('summary_v2.json')
EV = pd.read_csv(DATA / 'event_inventory.csv', dtype={'o1region': str, 'o2region': str})
GL = pd.read_csv(DATA / 'figure_glaciers.csv.gz', usecols=['rgi_id', 'cenlon', 'cenlat'])
TRN, TST = EV[EV.period == 'training'], EV[EV.period == 'evaluation']
assert len(TRN) == 40 and len(TST) == 28 and len(GL) == S['n_study_glaciers'] == 132364
assert [SV[f'{w}_pos'] for w in ('W1', 'W2', 'W3', 'TE')] == [S['events'][w] for w in ('W1', 'W2', 'W3', 'TE')] == [19, 7, 14, 28]
C26 = S['cases_2026']
GEO, STATE, POP = BLUE, ORANGE, '#5F676E'
SITE, GID, EPSG = 'A1_LangtangLirung', 'RGI2000-v7.0-G-15-05732', 32645
SOURCE_LONLAT = (85.528159, 28.288708)          # source-area point of the 2026 avalanche (HiRISK rapid hazard assessment)

fig = plt.figure(figsize=(W2, 214 * MM))

# ------------------------------------------------------------------ a: terrain, glacier and predictors
OL = rgi_outlines(SITE, EPSG)
tg = OL[OL.rgi_id.eq(GID)]
x0, y0, x1, y1 = tg.total_bounds
RES = 40.0
X0, X1, Y0, Y1 = x0 - 1300, x1 + 1300, y0 - 1100, y1 + 1700
nx, ny = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
tr = from_origin(X0, Y1, RES, RES)
Z = dem_on_grid(SITE, f'EPSG:{EPSG}', tr, (ny, nx)).astype(float)
assert np.isfinite(Z).all()
ice_t = features.rasterize([(g, 1) for g in tg.geometry], out_shape=(ny, nx), transform=tr).astype(bool)
ice_o = features.rasterize([(g, 1) for g in OL[~OL.rgi_id.eq(GID)].geometry], out_shape=(ny, nx), transform=tr).astype(bool)
xs = X0 + (np.arange(nx) + .5) * RES; ys = Y1 - (np.arange(ny) + .5) * RES
XX, YY = np.meshgrid((xs - X0) / 1000, (ys - Y0) / 1000)
Zk = Z / 1000
# central flow path from the highest to the lowest glacier cell, kept away from the margins
dist = distance_transform_edt(ice_t)
cost = np.where(ice_t, 1 / (1 + dist) ** 1.5, 1e6)
zz = np.where(ice_t, Z, -1e9); top = np.unravel_index(np.argmax(zz), Z.shape)
zz = np.where(ice_t, Z, 1e9); low = np.unravel_index(np.argmin(zz), Z.shape)
path, _ = route_through_array(cost, top, low, fully_connected=True, geometric=True)
path = np.array(path, float)
path = np.c_[uniform_filter1d(path[:, 0], 9, mode='nearest'), uniform_filter1d(path[:, 1], 9, mode='nearest')]
pr, pc_ = path[:, 0], path[:, 1]
s_km = np.r_[0, np.cumsum(np.hypot(np.diff(pr), np.diff(pc_)))] * RES / 1000
from scipy.ndimage import map_coordinates
z_path = map_coordinates(Z, [pr, pc_], order=1)
with rasterio.open(CORE / 'iceboost_grids' / f'{GID}.tif') as src:
    H = np.full((ny, nx), np.nan, 'float32')
    reproject(source=rasterio.band(src, 1), destination=H, dst_transform=tr, dst_crs=f'EPSG:{EPSG}', resampling=Resampling.bilinear,
              dst_nodata=np.nan)
h_path = np.nan_to_num(map_coordinates(np.nan_to_num(H), [pr, pc_], order=1))
bed_path = z_path - h_path

# colours: terrain warm grey, target glacier ice blue, other glaciers pale ice; multidirectional hillshade
VE = 1.2
hs = multi_hillshade(Z, RES, RES, vert=1.0)
hs = np.clip((hs - np.percentile(hs, 1)) / (np.percentile(hs, 99.5) - np.percentile(hs, 1)), 0, 1)
from matplotlib.colors import LinearSegmentedColormap
HYPSO = LinearSegmentedColormap.from_list('hypso', [(0, '#7E8B4E'), (.16, '#A79A63'), (.33, '#B98F66'), (.52, '#9C8A80'),
                                                    (.72, '#B9B6B3'), (.86, '#E9E9EA'), (1, '#FFFFFF')])
rock = HYPSO(np.clip((Z - 3300) / (7250 - 3300), 0, 1))[..., :3]
pale = np.array([.90, .95, .99]); icec = np.array([.36, .70, .93])
rgb = rock * (.30 + .80 * hs)[..., None]
rgb = np.where(ice_o[..., None], pale * (.50 + .55 * hs)[..., None], rgb)
rgb = np.where(ice_t[..., None], icec * (.52 + .56 * hs)[..., None], rgb)
fc = np.concatenate([np.clip(rgb, 0, 1), np.ones((ny, nx, 1))], axis=2)
ax = fig.add_axes([-.03, .575, .67, .44], projection='3d')
ax.computed_zorder = False
ZB = (Z.min() - 450) / 1000 * VE                                                      # base of the block diagram
for side in ('S', 'E', 'N', 'W'):                                                     # side walls
    if side in 'SN':
        r_ = -1 if side == 'S' else 0
        xw = np.vstack([XX[r_], XX[r_]]); yw = np.vstack([YY[r_], YY[r_]]); zw = np.vstack([np.full(nx, ZB), Zk[r_] * VE])
    else:
        c_ = -1 if side == 'E' else 0
        xw = np.vstack([XX[:, c_], XX[:, c_]]); yw = np.vstack([YY[:, c_], YY[:, c_]]); zw = np.vstack([np.full(ny, ZB), Zk[:, c_] * VE])
    tone = {'S': .70, 'E': .80, 'N': .86, 'W': .74}[side]
    w = ax.plot_surface(xw, yw, zw, color=(tone * .98, tone * .93, tone * .84), linewidth=0, antialiased=False, shade=False, zorder=.5)
    w.set_rasterized(True)
surf = ax.plot_surface(XX, YY, Zk * VE, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
surf.set_rasterized(True)
from scipy.interpolate import RegularGridInterpolator
zi = RegularGridInterpolator((ys[::-1], xs), Z[::-1], bounds_error=False, fill_value=np.nan)
def zat(x, y):
    return zi(np.c_[y, x]) / 1000 * VE
for geom in tg.geometry:
    for p in (geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]):
        q = np.asarray(p.exterior.coords)
        ax.plot((q[:, 0] - X0) / 1000, (q[:, 1] - Y0) / 1000, zat(q[:, 0], q[:, 1]) + .025, color=ICE_EDGE, lw=.8, zorder=4)
fxk = ((pc_ + .5) * RES) / 1000; fyk = (Y1 - (pr + .5) * RES - Y0) / 1000; fzk = z_path / 1000 * VE + .035
ax.plot(fxk, fyk, fzk, color=GEO, lw=.9, ls=(0, (3, 1.6)), zorder=5)
ax.view_init(elev=33, azim=72)
ax.set_box_aspect(((X1 - X0) / 1000, (Y1 - Y0) / 1000, (Z.max() / 1000 * VE - ZB)))
ax.set(xlim=(0, (X1 - X0) / 1000), ylim=(0, (Y1 - Y0) / 1000), zlim=(ZB, Z.max() / 1000 * VE))
ax.set_axis_off()
fig.canvas.draw()
M = ax.get_proj()
def p2(x, y, z):
    a_, b_, _ = proj3d.proj_transform(x, y, z, M); return a_, b_
from pyproj import Transformer
_sx, _sy = Transformer.from_crs(4326, EPSG, always_xy=True).transform(*SOURCE_LONLAT)
src3 = ((_sx - X0) / 1000, (_sy - Y0) / 1000, float(zat([_sx], [_sy])[0]) + .04)
top3 = (fxk[0], fyk[0], fzk[0]); low3 = (fxk[-1], fyk[-1], fzk[-1])
k_mid = int(len(fxk) * .45); mid3 = (fxk[k_mid], fyk[k_mid], fzk[k_mid])
k_tng = int(len(fxk) * .80); tng3 = (fxk[k_tng], fyk[k_tng], fzk[k_tng])
rep = tg.geometry.iloc[0].representative_point(); rep3 = ((rep.x - X0) / 1000, (rep.y - Y0) / 1000, float(zat([rep.x], [rep.y])[0]))
ax.scatter(*top3, s=13, color=GEO, edgecolor='white', lw=.4, depthshade=False, zorder=10)
ax.scatter(*low3, s=13, color=GEO, edgecolor='white', lw=.4, depthshade=False, zorder=10)
ax.scatter(*src3, s=48, marker='*', color='white', edgecolor=CASE, lw=.6, depthshade=False, zorder=11)
xb = -.45
ax.plot([xb, xb], [low3[1]] * 2, [low3[2], top3[2]], color=GEO, lw=.9, zorder=9)
for zz in (low3[2], top3[2]):
    ax.plot([xb - .18, xb + .18], [low3[1]] * 2, [zz] * 2, color=GEO, lw=.9, zorder=9)
ax.plot([low3[0], xb], [low3[1]] * 2, [low3[2]] * 2, color=GEO, lw=.45, ls=':', zorder=9)
ax.plot([top3[0], xb], [top3[1], low3[1]], [top3[2]] * 2, color=GEO, lw=.45, ls=':', zorder=9)
G = C26[SITE]
def callout(txt, xyz, xyt, colr, ha='left', va='center'):
    ax.annotate(txt, xy=p2(*xyz), xycoords='data', xytext=xyt, textcoords='axes fraction', fontsize=6.0, color=colr, ha=ha, va=va,
                linespacing=1.1, arrowprops=dict(arrowstyle='-', lw=.45, color=colr, shrinkA=1.5, shrinkB=1.5), zorder=20)
callout(f'maximum elevation $z_{{\\mathrm{{max}}}}$\n{G["zmax_m"]:,.0f} m', top3, (.62, .905), GEO)
callout(f'area {G["area_km2"]:.1f} km$^2$', rep3, (.0, .665), GEO)
callout(f'mean surface slope {G["slope_deg"]:.0f}°', mid3, (.0, .58), GEO)
callout('2026 avalanche\nsource area', src3, (.0, .475), CASE)
callout(f'minimum elevation $z_{{\\mathrm{{min}}}}$\n{G["zmax_m"] - G["relief_m"]:,.0f} m', low3, (.66, .055), GEO)
CV = J('fig1a_case.json')
def driver(txt, xyz, xyt):
    ax.annotate(txt, xy=p2(*xyz), xycoords='data', xytext=xyt, textcoords='axes fraction', fontsize=6.0, color='#B8420A', ha='left',
                va='center', linespacing=1.15, zorder=21, fontweight='bold',
                arrowprops=dict(arrowstyle='simple,head_width=0.75,head_length=0.75,tail_width=0.32', fc=STATE, ec='#9A3A06', lw=.35,
                                shrinkA=2, shrinkB=3, alpha=.95))
driver(f"terminus temperature {CV['terminus_temperature_C']:.1f} °C\nwarming {CV['warming_trend_K_per_decade']:.2f} K per decade", low3, (.30, .045))
driver(f"elevation change\n{CV['elevation_change_rate_m_per_yr']:.2f} m yr$^{{-1}}$".replace('-0', '−0'), tng3, (.835, .145))
vill = (fxk[-1] - .9, (Y1 - Y0) / 1000 - .35, float(zat([X0 + (fxk[-1] - .9) * 1000], [Y1 - 350])[0]) + .02)
for dx_, dy_ in ((0, 0), (.22, .08), (-.18, .12), (.08, -.16)):
    ax.scatter(vill[0] + dx_, vill[1] + dy_, vill[2], marker='s', s=7, color=POP, edgecolor='white', lw=.3, depthshade=False, zorder=11)
callout(f"population within 50 km\n{CV['population_within_50km'] / 1e3:,.0f} thousand", vill, (.02, .16), POP)
xy_b = p2(xb, low3[1], (low3[2] + top3[2]) / 2)
ax.annotate(f'relief\n$z_{{\\mathrm{{max}}}}-z_{{\\mathrm{{min}}}}$\n{G["relief_m"]:,.0f} m', xy=xy_b, xycoords='data', xytext=(4, 0), textcoords='offset points',
            fontsize=6.0, color=GEO, ha='left', va='center', linespacing=1.15, zorder=20)
letter(ax, 'a', fig_xy=(.006, .985))
# lowest third of the central flow path: surface (Copernicus DEM) and bed (surface minus IceBoost thickness)
k3 = int(np.searchsorted(s_km, s_km[-1] * 2 / 3))
ss = s_km[k3:] - s_km[k3]
bx = fig.add_axes([.062, .912, .15, .062])
bx.fill_between(ss, bed_path[k3:], z_path[k3:], color=ICE, lw=0)
lo_ = np.floor(np.nanmin(bed_path[k3:]) / 100) * 100 - 60
bx.fill_between(ss, lo_, bed_path[k3:], color='#DAD6CF', lw=0)
bx.plot(ss, z_path[k3:], color=DARK, lw=.6); bx.plot(ss, bed_path[k3:], color=STATE, lw=.9)
bx.set(xlim=(0, ss[-1]), ylim=(lo_, np.nanmax(z_path[k3:]) + 60))
bx.tick_params(labelsize=5.0, length=1.5, pad=1)
bx.set_ylabel('elevation (m)', fontsize=5.2, labelpad=1)
bx.text(1.0, -.13, 'km', transform=bx.transAxes, fontsize=5.0, ha='left', va='top')
bx.text(.97, .92, 'lowest third of\nthe flow path', transform=bx.transAxes, fontsize=5.0, ha='right', va='top', color=MID, linespacing=1.05)
kk = k3 + int(np.argmax(h_path[k3:]))
bx.annotate('', xy=(s_km[kk] - s_km[k3], bed_path[kk]), xytext=(s_km[kk] - s_km[k3], z_path[kk]),
            arrowprops=dict(arrowstyle='<->', lw=.5, color=STATE, shrinkA=0, shrinkB=0, mutation_scale=4))
bx.text(s_km[kk] - s_km[k3] - .06, bed_path[kk] - 40, f'ice {h_path[kk]:.0f} m', fontsize=5.0, color=STATE, va='top', ha='right')
bx.text(.03, .08, f"bed slope {CV['bed_slope_lower_third_deg']:.0f}°", transform=bx.transAxes, fontsize=5.0, color=STATE)
for sp in ('top', 'right'):
    bx.spines[sp].set_visible(True); bx.spines[sp].set_linewidth(.4)
lg = fig.add_axes([.03, .563, .56, .016]); lg.axis('off'); lg.set(xlim=(0, 1), ylim=(0, 1))
for xx, colr, txt in ((.0, POP, 'B0: population, region'), (.30, GEO, 'B1, B2: static geometry'), (.61, STATE, 'FULL: + glacier state')):
    lg.add_patch(Rectangle((xx, .2), .028, .6, fc=colr, ec='none')); lg.text(xx + .038, .5, txt, va='center', fontsize=6.0)
# ------------------------------------------------------------------ b: predictors of the nested models
PRED = [('population within 50 km', POP), ('second-order region', POP),
        ('log area', GEO), ('relief', GEO), ('mean surface slope', GEO), ('maximum elevation', GEO),
        ('mean bed slope', STATE), ('lower-third bed slope', STATE), ('maximum ice thickness', STATE),
        ('terminus temperature', STATE), ('20-year warming trend', STATE), ('elevation-change rate', STATE),
        ('change in that rate', STATE)]
INCL = {'B0': 2, 'B1': 3, 'B2': 6, 'FULL': 13}          # nested models: the first k predictors
FP = pd.read_csv(DATA / 'frozen_predictions.csv.gz', dtype={'o2region': str})
EVF = FP[FP.had_event_2016_2025.eq(1)]
cap10 = {k: int((EVF[f'pct_{k}'] >= .9).sum()) for k in MODELS}
assert len(EVF) == 28 and cap10 == {'B0': 5, 'B1': 14, 'B2': 18, 'FULL': 18}
bm = fig.add_axes([.655, .795, .29, .088]); bm.axis('off')
for i, k in enumerate(MODELS):
    nk = INCL[k]
    bm.plot([0, nk - 1], [i, i], color='#C9CFD4', lw=.6, zorder=1)
    for j, (lab, colr) in enumerate(PRED):
        on = j < nk
        bm.scatter(j, i, s=17 if on else 4, color=colr if on else '#D5DADF', edgecolor='white' if on else 'none', lw=.35, zorder=3)
    hi = k == 'B2'
    bm.text(-.9, i, k, ha='right', va='center', fontsize=6.2, fontweight='bold' if hi else 'normal', color=BLUE if hi else DARK)
    bm.text(13.6, i, f'{cap10[k]}', ha='center', va='center', fontsize=6.2, fontweight='bold' if cap10[k] == 18 else 'normal',
            color={5: '#8E9AA6', 14: HOT10}.get(cap10[k], HOT1))
bm.text(13.6, -1.05, 'top\n10%', ha='center', va='bottom', fontsize=5.5, color=MID, linespacing=1.0)
for j, (lab, colr) in enumerate(PRED):
    bm.text(j - .15, -.75, lab, rotation=55, rotation_mode='anchor', ha='left', va='bottom', fontsize=5.5, color=colr)
for j0, j1, lab, colr in ((0, 1, 'effort', POP), (2, 5, 'geometry', GEO), (6, 12, 'glacier state', STATE)):
    bm.plot([j0 - .3, j1 + .3], [3.75, 3.75], color=colr, lw=.8, solid_capstyle='butt')
    bm.text((j0 + j1) / 2, 4.05, lab, ha='center', va='top', fontsize=5.6, color=colr)
bm.set(xlim=(-.6, 14.2), ylim=(4.6, -.6))
letter(bm, 'b', fig_xy=(.612, .985))
# ------------------------------------------------------------------ c: within-region ranking, example region
A = FP[FP.o2region.eq('11-01')]; EA = A[A.had_event_2016_2025.eq(1)]
assert len(A) == 1747 and len(EA) == 9
cs = fig.add_axes([.68, .64, .25, .05])
cs.add_patch(Rectangle((.1, -.55), 10 - .1, 2.05, fc='#FDE6D8', ec='none', zorder=0))
cs.axvline(10, color='#AEB8C1', lw=.55, zorder=1)
jit = np.array([-.13, .13] * 5)[:9]
for i, (k, colr) in enumerate((('B0', COL['B0']), ('B2', BLUE))):
    cs.plot([.1, 100], [i, i], color='#D5DADF', lw=3.0, solid_capstyle='butt', zorder=1)
    r = np.sort(rank_from_top(EA[f'pct_{k}']).clip(.12, 100))
    cs.scatter(r, i + jit, marker='o', s=13, color=EVAL, edgecolor='white', lw=.35, zorder=4)
    hi = k == 'B2'; nin = int((EA[f'pct_{k}'] >= .9).sum())
    cs.text(.075, i, k, ha='right', va='center', fontsize=6.2, fontweight='bold' if hi else 'normal', color=BLUE if hi else DARK)
    cs.text(135, i, f'{nin} of 9', ha='left', va='center', fontsize=6.0, fontweight='bold' if hi else 'normal', color=HOT1 if hi else DARK)
cs.text(1.0, -.3, 'top 10%', ha='center', va='center', fontsize=5.6, color=HOT1)
cs.text(.1, -.75, 'European Alps (region 11-01): 1,747 glaciers,\n9 failures in 2016–2025', ha='left', va='bottom', fontsize=5.6, color=MID,
        linespacing=1.15)
cs.set_xscale('log')
cs.set(xlim=(.1, 100), ylim=(1.5, -.55), yticks=[], xticks=[.1, 1, 10, 100], xticklabels=['0.1', '1', '10', '100'])
cs.xaxis.set_minor_formatter(plt.NullFormatter())
cs.spines['left'].set_visible(False)
cs.set_xlabel('Rank from the top of the region (%)', labelpad=1.5)
letter(cs, 'c', fig_xy=(.612, .71))

# ------------------------------------------------------------------ d: map (dark relief, framed, labelled regions)
import cartopy.crs as ccrs
m, PC = world_axes_rect(fig, [.012, .292, .976, .255], extent=(-170, 180, -56, 75))
GLC = '#8FD8FF'
m.scatter(GL.cenlon, GL.cenlat, s=.16, color=GLC, lw=0, alpha=.6, transform=PC, rasterized=True, zorder=2)
m.scatter(TRN.cenlon, TRN.cenlat, s=17, marker='o', facecolor=TRAIN, edgecolor='white', lw=.45, transform=PC, zorder=5)
m.scatter(TST.cenlon, TST.cenlat, s=17, marker='o', facecolor=EVAL, edgecolor='white', lw=.45, transform=PC, zorder=6)
STAR = '#FFD23F'
for k, v in C26.items():
    if not k.startswith('A9'):
        m.scatter(v['cenlon'], v['cenlat'], s=62, marker='*', facecolor='white' if k.startswith('A11') else STAR, edgecolor=CASE, lw=.6,
                  transform=PC, zorder=7)
letter(m, 'd', fig_xy=(.006, .552))
cnt = EV.groupby(['o1region', 'period']).size().unstack(fill_value=0)


def lab(regs, name, anchor, xy):
    tr_, ev_ = int(cnt.loc[regs, 'training'].sum()), int(cnt.loc[regs, 'evaluation'].sum())
    T = PC._as_mpl_transform(m)
    m.annotate('', xy=anchor, xytext=xy, xycoords=T, textcoords=T, arrowprops=dict(arrowstyle='-', lw=.5, color='#222222', shrinkA=0,
                                                                                    shrinkB=2), zorder=9)
    m.text(*xy, name, transform=T, fontsize=5.8, color='#111111', ha='left', va='bottom', zorder=10, path_effects=halo(w=1.8, alpha=.9),
           linespacing=1.05)
    rich_text(m, xy[0], xy[1], [(f'{tr_}', dict(color=TRAIN, fontweight='bold')), ('/', dict(color='#111111')),
                                (f'{ev_}', dict(color=EVAL, fontweight='bold'))], transform=T, fontsize=5.8, va='top', dy=-.6,
              effects=halo(w=1.8, alpha=.9))


lab(['01'], 'Alaska', (-148, 61), (-168, 47))
lab(['02'], 'Western Canada and USA', (-120.5, 48.6), (-160, 30))
lab(['08'], 'Scandinavia', (14, 66.5), (-30, 70))
lab(['12'], 'Caucasus', (42.6, 43.3), (47, 55))
lab(['16'], 'Low latitudes', (-73, -13), (-120, 0))
lab(['17'], 'Southern Andes', (-70, -34.5), (-50, -47))
BOXES = {'European Alps': ((5.0, 14.0, 44.8, 48.0), ['11']), 'High Mountain Asia': ((68.5, 104.0, 26.5, 43.5), ['13', '14', '15'])}
INSET = {'European Alps': [.345, .395, .15, .09], 'High Mountain Asia': [.625, .300, .25, .1]}
from matplotlib.patches import Rectangle as Rect
inside = lambda d, bb: d[d.cenlon.between(bb[0], bb[1]) & d.cenlat.between(bb[2], bb[3])]
for name, (bb, regs) in BOXES.items():
    m.add_patch(Rect((bb[0], bb[2]), bb[1] - bb[0], bb[3] - bb[2], fill=False, ec='#FFFFFF', lw=.7, transform=PC, zorder=8))
    ia, _ = world_axes_rect(fig, INSET[name], extent=bb)
    gi = inside(GL, bb)
    ia.scatter(gi.cenlon, gi.cenlat, s=.6 if name.startswith('High') else 1.4, color=GLC, lw=0, alpha=.7, transform=PC, rasterized=True, zorder=2)
    tr_, te_ = inside(TRN, bb), inside(TST, bb)
    assert len(tr_) == int(cnt.loc[regs, 'training'].sum()) and len(te_) == int(cnt.loc[regs, 'evaluation'].sum()), name
    ia.scatter(tr_.cenlon, tr_.cenlat, s=17, marker='o', facecolor=TRAIN, edgecolor='white', lw=.45, transform=PC, zorder=5)
    ia.scatter(te_.cenlon, te_.cenlat, s=17, marker='o', facecolor=EVAL, edgecolor='white', lw=.45, transform=PC, zorder=6)
    for k, v in C26.items():
        if bb[0] <= v['cenlon'] <= bb[1] and bb[2] <= v['cenlat'] <= bb[3] and not k.startswith('A9'):
            ia.scatter(v['cenlon'], v['cenlat'], s=64, marker='*', facecolor='white' if k.startswith('A11') else STAR, edgecolor=CASE,
                       lw=.6, transform=PC, zorder=7)
    rich_text(ia, 0, 1.03, [(name, dict(color='#111111')), (None, dict(gap=3.5)), (f'{len(tr_)}', dict(color=TRAIN, fontweight='bold')),
                            ('/', dict(color='#111111')), (f'{len(te_)}', dict(color=EVAL, fontweight='bold'))],
              transform=ia.transAxes, fontsize=5.8, va='bottom')
for name, (bb, regs) in BOXES.items():
    ib = INSET[name]
    corner_map = (bb[0], bb[2]) if name.startswith('European') else ((bb[0] + bb[1]) / 2, bb[2])
    corner_fig = (ib[0] + ib[2], ib[1] + ib[3]) if name.startswith('European') else (ib[0] + ib[2] * .45, ib[1] + ib[3])
    xy_fig = fig.transFigure.inverted().transform(m.transData.transform(m.projection.transform_point(*corner_map, PC)))
    fig.add_artist(Line2D([xy_fig[0], corner_fig[0]], [xy_fig[1], corner_fig[1]], color='#222222', lw=.5, zorder=9))
lgm = m.legend(handles=[Line2D([], [], ls='', marker='o', ms=2.8, color=GLC, label=f'study glacier ({S["n_study_glaciers"]:,})'),
                        Line2D([], [], ls='', marker='o', ms=4.2, mfc=TRAIN, mec='white', label=f'first reported 2000–2015 ({len(TRN)})'),
                        Line2D([], [], ls='', marker='o', ms=4.2, mfc=EVAL, mec='white', label=f'first reported 2016–2025 ({len(TST)})'),
                        Line2D([], [], ls='', marker='*', ms=7.5, mfc=STAR, mec=CASE, label='2026, source-supported (2)'),
                        Line2D([], [], ls='', marker='*', ms=7.5, mfc='white', mec=CASE, label='2026, provisional (1)')],
               title='Region: training/evaluation events', title_fontsize=5.7, loc='lower left', bbox_to_anchor=(.004, .012),
               frameon=True, framealpha=1, edgecolor='#111111', fontsize=5.6, handletextpad=.3, borderpad=.45, labelspacing=.28)
lgm.get_frame().set_linewidth(.6); lgm._legend_box.align = 'left'

# ------------------------------------------------------------------ e: timeline
T0, T1 = 1977.5, 2027.6
h = fig.add_axes([.175, .198, .80, .075])
years = np.r_[TRN.year.values, TST.year.values].astype(int)
cols = [TRAIN] * len(TRN) + [EVAL] * len(TST)
top_n = dot_stack(h, years, cols, size=8.5)
h.scatter([2026.5, 2026.5], [.5, 1.5], s=8.5, color=CASE, edgecolor='white', lw=.35, zorder=3)
h.scatter([2026.5], [2.5], s=8.5, facecolor='white', edgecolor=CASE, lw=.6, zorder=3)
h.set(xlim=(T0, T1), ylim=(0, 6.8), yticks=[0, 3, 6], xticks=[])
h.spines['bottom'].set_visible(False)
h.set_ylabel('Events', labelpad=2); h.grid(axis='y'); h.set_axisbelow(True)
letter(h, 'e', fig_xy=(.006, .272))
g = fig.add_axes([.175, .035, .80, .155])
rows = [('W1 2000–04', (1980, 2000), [], (2000, 2005), S['events']['W1'], TRAIN),
        ('W2 2005–09', (1985, 2005), [(2000, 2005, 1.0)], (2005, 2010), S['events']['W2'], TRAIN),
        ('W3 2010–15', (1990, 2010), [(2000, 2005, .45), (2005, 2010, 1.0)], (2010, 2016), S['events']['W3'], TRAIN),
        ('Evaluation 2016–25', (1996, 2016), [(2005, 2010, .45), (2010, 2015, 1.0)], (2016, 2026), S['events']['TE'], EVAL),
        ('2026 check', (1996, 2016), [(2005, 2010, .45), (2010, 2015, 1.0)], (2026, 2026.79), '2 + 1', CASE)]
WARM, DH = '#F2B134', TEAL
for i, (lab, warm, dh, win, nn, col) in enumerate(rows):
    g.add_patch(Rectangle((warm[0], i - .32), warm[1] - warm[0], .2, fc=WARM, ec='none'))
    for d0, d1, al in dh:
        g.add_patch(Rectangle((d0, i - .08), d1 - d0, .2, fc=DH, ec='none', alpha=al))
    g.add_patch(Rectangle((win[0], i - .34), win[1] - win[0], .68, fc=col, ec='none'))
    g.text(win[1] + .35, i, str(nn), va='center', ha='left', fontsize=6.4, fontweight='bold', color=col)
st = 5.15; q = S['outline_year_quantiles']
g.plot([q['q05'], q['q95']], [st, st], color='#555D64', lw=.7)
g.add_patch(Rectangle((q['q25'], st - .2), q['q75'] - q['q25'], .4, fc='#C5CBD0', ec='#555D64', lw=.5))
g.plot([q['q50']] * 2, [st - .2, st + .2], color=DARK, lw=.9)
g.add_patch(Rectangle((2010, st + .8), 8, .4, fc='#C5CBD0', ec='#555D64', lw=.5))
g.add_patch(Rectangle((1981, st + 1.6), 29, .4, fc='#C5CBD0', ec='#555D64', lw=.5))
g.add_patch(Rectangle((2015, st + 2.4), 1, .4, fc='#C5CBD0', ec='#555D64', lw=.5))
g.set(xlim=(T0, T1), ylim=(st + 3.05, -.65), yticks=list(range(5)) + [st, st + 1.0, st + 1.8, st + 2.6],
      yticklabels=[r[0] for r in rows] + ['RGI 7.0 outline dates', 'IceBoost v2 inputs', 'CHELSA 1981–2010', 'Population 2015'],
      xticks=[1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025])
g.tick_params(axis='y', length=0)
for xx in (2000, 2005, 2010, 2016, 2026):
    g.axvline(xx, color='#D5D9DC', lw=.5, zorder=0); h.axvline(xx, color='#D5D9DC', lw=.5, zorder=0)
g.axhline(4.62, color='#B9BEC2', lw=.5); g.spines['left'].set_visible(False)
fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=WARM, ec='none', label='20-year summer warming'),
                    Rectangle((0, 0), 1, 1, fc=DH, ec='none', label='Elevation-change rate (lighter: earlier rate)'),
                    Rectangle((0, 0), 1, 1, fc=TRAIN, ec='none', label='Training window'),
                    Rectangle((0, 0), 1, 1, fc=EVAL, ec='none', label='Evaluation window'),
                    Rectangle((0, 0), 1, 1, fc='#C5CBD0', ec='#555D64', lw=.5, label='Static input epoch')],
           loc='lower center', bbox_to_anchor=(.5, -.004), ncol=5, fontsize=5.7, handlelength=1.3, columnspacing=1.1, handletextpad=.35)
save(fig, 'Fig1')
print('Fig1 written; max events per year', top_n, '; flow path', round(float(s_km[-1]), 2), 'km')

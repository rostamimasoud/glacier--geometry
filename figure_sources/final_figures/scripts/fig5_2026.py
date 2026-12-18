"""Fig. 5: the 2026 check. a, B2 within-region percentiles of the 132,167 glaciers in the 2026 risk set; b-e, the four cases on
Sentinel-2 Level-2A imagery (shown in grey and blended with a Copernicus GLO-30 hillshade) with the RGI 7.0 outline of the
assigned glacier in blue and neighbouring glaciers in pale blue; f, frozen B0 and B2 percentiles with glacier geometry.
Inputs: ../core/data (frozen 2026 predictions and case records, Sentinel-2 crops) and data/external (DEM windows, RGI 7.0
outlines, Natural Earth). No model is fitted; no imagery is synthesized (the crops are only converted to luminance)."""
from fig_common import *
import shapely
from shapely.geometry import box
from shapely import affinity
from rasterio.transform import from_origin
from pyproj import Transformer
from PIL import Image
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import blended_transform_factory as btf
import matplotlib.patheffects as pe

SAT = CORE / 'satellite'; SATMETA = J('satellite/metadata.json', base=CORE)
PRIOR = J('prior_spatial_provenance.json', base=CORE)['local_maps']
PR = J('prospective_2026.json', base=CORE)
U = pd.read_csv(CORE / 'units_v2.csv.gz'); U = U[U.had_event_2016_2025.eq(0)].copy()
assert len(U) == PR['n_risk_units'] == 132167
C = pd.read_csv(CORE / 'events_2026_candidates.csv').set_index('event_id')
MP = pd.read_csv(CORE / 'events_2026_mapped.csv').set_index('event_id')
E = pd.DataFrame(PR['events']).set_index('event_id')
CASES = J('descriptive_analyses.json')['cases_2026']
IDS = ['A1_LangtangLirung', 'A3_Suldenferner', 'A11_MuztaghAta2', 'A9_Humantay']
NAMES = {'A1_LangtangLirung': 'Langtang Lirung', 'A3_Suldenferner': 'Suldenferner', 'A11_MuztaghAta2': 'Muztagh Ata',
         'A9_Humantay': 'Humantay'}
AMB = {g: v for g, v in PR['ambiguous'][0]['candidates'].items() if isinstance(v, dict)}
SOURCE_A1 = (85.528159, 28.288708)      # source point of the HiRISK rapid hazard assessment (28 August 2026)
B2PCT = {e: f'{E.loc[e, "pct_B2"] * 100:.1f}' for e in IDS[:3]}
B2PCT['A9_Humantay'] = f'{min(v["B2"] for v in AMB.values()) * 100:.0f}–{max(v["B2"] for v in AMB.values()) * 100:.0f}'
CLS = CLASS4; CLS_LAB = ['< 75', '75–90', '90–99', '≥ 99']
clsc = lambda pct: CLS[int(np.digitize([pct], [75, 90, 99])[0])]
STAR = '#FFD23F'
TGT_FILL = (0.11, 0.45, 0.82, .40); NB_FILL = (0.78, 0.90, 0.98, .20)

fig = plt.figure(figsize=(W2, 192 * MM))
# ------------------------------------------------------------------------------------------- a: global ranks
m, PC = world_axes_rect(fig, [.01, .705, .76, .285], extent=(-170, 180, -56, 75))
k = np.digitize(U.pct_B2.values * 100, [75, 90, 99])
for j in range(4):
    q = k == j
    m.scatter(U.cenlon[q], U.cenlat[q], s=[.45, .6, 1.0, 1.9][j], color=CLS[j], lw=0, transform=PC, rasterized=True, zorder=2 + j)
proj = lambda lon, lat: m.projection.transform_point(lon, lat, PC)
for e, lab, xyt in zip(IDS, 'bcde', [(118, 4), (-14, 62), (58, 63), (-118, -2)]):
    r = C.loc[e]
    sup = e in ('A1_LangtangLirung', 'A3_Suldenferner')
    m.plot(*proj(r.lon, r.lat), marker='*' if sup else 'o', ms=8 if sup else 4.4, mfc=STAR if sup else 'white', mec='#111111', mew=.7, zorder=9)
    m.annotate(f'{lab}  {e.split("_")[0]}  {B2PCT[e]}', xy=proj(r.lon, r.lat), xytext=proj(*xyt), fontsize=6.2, fontweight='bold',
               color=HOT1 if sup else DARK, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=.55, color='#111111', shrinkA=2, shrinkB=2),
               zorder=10, path_effects=halo(w=2.2, alpha=.95))
letter(m, 'a', fig_xy=(.006, .978))
lg = fig.add_axes([.79, .73, .2, .23]); lg.set(xlim=(0, 1), ylim=(0, 1)); lg.set_xticks([]); lg.set_yticks([])
for sp in lg.spines.values():
    sp.set_visible(True); sp.set_linewidth(.6); sp.set_color('#111111')
lg.text(.06, .95, 'Within-region percentile\nunder B2 (2026 risk set)', fontsize=6.0, va='top', linespacing=1.15)
for j in range(4):
    yy = .63 - j * .125
    lg.scatter(.13, yy, s=[10, 16, 26, 40][j], color=CLS[j], edgecolor='#333333', lw=.3); lg.text(.24, yy, CLS_LAB[j], fontsize=6.0, va='center')
lg.scatter(.13, .16, marker='*', s=55, color=STAR, edgecolor='#111111', lw=.6); lg.text(.24, .16, 'source-supported case', fontsize=5.7, va='center')
lg.scatter(.13, .07, marker='o', s=16, color='white', edgecolor='#111111', lw=.6); lg.text(.24, .07, 'provisional or ambiguous', fontsize=5.7, va='center')


# ------------------------------------------------------------------------------------------- b-e: cases
def site(ax, event, lab):
    info = PRIOR[event]; epsg = int(info['projection'].split(':')[1]); ext = info['map_extent_km']
    r = C.loc[event]; px, py = Transformer.from_crs(4326, epsg, always_xy=True).transform(r.lon, r.lat)
    meta = SATMETA[event]; b = meta['bounds_relative_km']
    rgb = np.asarray(Image.open(SAT / f'{event}.tif').convert('RGB')).astype(float) / 255
    h, w = rgb.shape[:2]
    dx = (b[1] - b[0]) * 1000 / w; dy = (b[3] - b[2]) * 1000 / h
    Z = dem_on_grid(event, f'EPSG:{epsg}', from_origin(px + b[0] * 1000, py + b[3] * 1000, dx, dy), (h, w)).astype(float)
    hs = multi_hillshade(Z, dx, dy)
    lum = .2126 * rgb[..., 0] + .7152 * rgb[..., 1] + .0722 * rgb[..., 2]
    base = np.clip(.18 + .52 * lum + .36 * hs, 0, 1) ** 1.1
    grey = np.dstack([base * .975, base * .985, base])
    ax.imshow(grey, extent=b, origin='upper', interpolation='bilinear', zorder=0)
    xs = b[0] + (np.arange(w) + .5) * dx / 1000; ys = b[3] - (np.arange(h) + .5) * dy / 1000
    lv = np.arange(np.floor(np.nanmin(Z) / 250) * 250, np.nanmax(Z) + 250, 250)
    ax.contour(xs, ys, Z, levels=lv, colors='white', linewidths=.22, alpha=.5, zorder=1)
    view = box(ext[0], ext[2], ext[1], ext[3])
    OL = rgi_outlines(event, epsg)
    OL['g'] = [affinity.affine_transform(g, [1e-3, 0, 0, 1e-3, -px / 1e3, -py / 1e3]) for g in OL.geometry]
    OL = OL[[g.intersects(view) for g in OL.g]]
    tids = list(AMB) if event == 'A9_Humantay' else [MP.loc[event, 'rgi_id']]
    tg, nb = OL[OL.rgi_id.isin(tids)], OL[~OL.rgi_id.isin(tids)]
    assert len(tg) == len(tids), (event, len(tg))
    dashed = event in ('A11_MuztaghAta2', 'A9_Humantay')
    ax.add_patch(poly_patch(nb.g, fc=NB_FILL, ec=(1, 1, 1, .8), lw=.3, zorder=2))
    ax.add_patch(poly_patch(tg.g, fc=TGT_FILL, ec='none', zorder=3))
    ax.add_patch(poly_patch(tg.g, fc='none', ec=BLUE, lw=.95, ls=(0, (3, 1.5)) if dashed else '-', zorder=4,
                            path_effects=[pe.Stroke(linewidth=2.0, foreground='white', alpha=.9), pe.Normal()]))
    if event == 'A1_LangtangLirung':
        sx, sy = Transformer.from_crs(4326, epsg, always_xy=True).transform(*SOURCE_A1)
        ax.plot((sx - px) / 1000, (sy - py) / 1000, marker='*', ms=9, mfc=STAR, mec=CASE, mew=.7, zorder=9)
    else:
        ax.plot(0, 0, marker='+', ms=6.5, mec='white', mew=1.1, zorder=9, path_effects=halo(CASE, 2.0, .9))
    ax.set(xlim=ext[:2], ylim=ext[2:]); ax.set_aspect('equal', adjustable='box'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(.5); sp.set_color('#6F7881')
    W = ext[1] - ext[0]; H = ext[3] - ext[2]
    name = f'{event.split("_")[0]}  {NAMES[event]}' + ('  (provisional)' if event.startswith('A11') else '') + \
           ('  (5 candidates)' if event.startswith('A9') else '')
    ax.text(.022, .95, name, transform=ax.transAxes, ha='left', va='top', fontsize=6.4, fontweight='bold', color='white', zorder=16,
            path_effects=halo(CASE, 2.0, .85))
    hi = event in ('A1_LangtangLirung', 'A3_Suldenferner')
    bx_ = FancyBboxPatch((.80, .74), .18, .215, transform=ax.transAxes, boxstyle='round,pad=0,rounding_size=0.03',
                         fc=HOT1 if hi else 'white', ec=HOT1, lw=.8, alpha=.95, zorder=15)
    ax.add_patch(bx_)
    ax.text(.89, .885, B2PCT[event], transform=ax.transAxes, ha='center', va='center', fontsize=8 if len(B2PCT[event]) < 6 else 7,
            fontweight='bold', color='white' if hi else HOT1, zorder=16)
    ax.text(.89, .78, 'B2 percentile', transform=ax.transAxes, ha='center', va='center', fontsize=4.9, color='white' if hi else HOT1, zorder=16)
    sc = 1 if W < 9 else 2
    scale_bar(ax, sc, ext[0] + W * .035, ext[2] + H * .07, f'{sc} km')
    ax.text(.978, .045, f"Sentinel-2, {meta['date']}", transform=ax.transAxes, ha='right', va='bottom', fontsize=5.2, color='white',
            zorder=15, path_effects=halo(CASE, 1.4, .7))
    ax.annotate('N', xy=(.955, .64), xytext=(.955, .47), xycoords='axes fraction', ha='center', va='center', fontsize=5.8, color='white',
                path_effects=halo(CASE, 1.5, .8), arrowprops=dict(arrowstyle='-|>', lw=.7, color='white', mutation_scale=6,
                                                                  path_effects=halo(CASE, 1.6, .8)), zorder=15)
    letter(ax, lab, fig_xy=(ax.get_position().x0 - .022, ax.get_position().y1 - .006))
    return {'projection': f'EPSG:{epsg}', 'map_extent_km': ext, 'locator_lonlat': [float(r.lon), float(r.lat)], 'locator_basis': r.loc_basis,
            'assigned_or_candidate_glaciers': tids, 'neighbouring_outlines': sorted(nb.rgi_id), 'satellite_scene': meta['scene_id'],
            'satellite_date': meta['date'], 'satellite_sha256': sha(SAT / f'{event}.tif'), 'dem_sha256': sha(EXT / f'dem_{event}.tif'),
            'outlines_sha256': sha(EXT / f'rgi7_{event}.geojson'), 'contour_interval_m': 250}


pos = [[.035, .468, .45, .2], [.535, .468, .45, .2], [.035, .238, .45, .2], [.535, .238, .45, .2]]
prov = {}
for e, p_, lab in zip(IDS, pos, 'bcde'):
    prov[e] = site(fig.add_axes(p_), e, lab)

# ------------------------------------------------------------------------------------------- f: frozen ranks and geometry
f_ = fig.add_axes([.215, .045, .40, .14])
f_.axvspan(90, 101, color='#FDE6D8', lw=0, zorder=0)
for y, e in enumerate(IDS[:3]):
    r = E.loc[e]; pv = e.startswith('A11')
    x0, x2 = r.pct_B0 * 100, r.pct_B2 * 100
    f_.plot([x0, x2], [y, y], c='#AEB6BD', lw=1.0, ls=(0, (2.5, 1.5)) if pv else '-', zorder=2)
    f_.plot(x0, y, 'o', ms=3.8, mfc='white' if pv else COL['B0'], mec=COL['B0'], mew=.7, zorder=3)
    f_.plot(x2, y, 'D', ms=4.6, mfc='white' if pv else clsc(x2), mec='#5E0A06', mew=.7, zorder=4)
    f_.text(x0 - 1.8, y, f'{x0:.1f}', ha='right', va='center', fontsize=5.8, color=MID)
    f_.text(x2 + 2.4, y, f'{x2:.1f}', ha='left', va='center', fontsize=6.0, color=HOT1, fontweight='bold')
    if y == 0:
        f_.text(x0, -.5, 'B0', ha='center', va='bottom', fontsize=5.6, color=COL['B0'])
        f_.text(x2, -.5, 'B2', ha='center', va='bottom', fontsize=5.6, color=HOT1, fontweight='bold')
amb = [v['B2'] * 100 for v in AMB.values()]
f_.plot([min(amb), max(amb)], [3, 3], color='#C9A86B', lw=2.0, alpha=.45, solid_capstyle='butt')
f_.scatter(amb, [3] * len(amb), s=14, marker='D', c=[clsc(v) for v in amb], edgecolor='#555555', lw=.5, zorder=3)
f_.text(max(amb) + 1.6, 3, B2PCT['A9_Humantay'], va='center', fontsize=5.8, color=DARK)
f_.axvline(90, c='#9AA4AC', ls=(0, (1, 1.5)), lw=.6, zorder=1)
f_.text(95.5, -1.3, 'top 10%', ha='center', va='center', fontsize=5.6, color='#B23A0E')
f_.set(xlim=(0, 108), ylim=(3.55, -1.6), xticks=[0, 25, 50, 75, 100], yticks=range(4),
       yticklabels=['A1 Langtang Lirung', 'A3 Suldenferner', 'A11 Muztagh Ata', 'A9 Humantay (5 candidates)'])
f_.spines[['left']].set_visible(False); f_.tick_params(axis='y', length=0, pad=4)
f_.set_xlabel('Within-region percentile, models frozen on 15 October 2026')
letter(f_, 'f', fig_xy=(.006, .19))
tr_ = btf(fig.transFigure, f_.transData)
cols = [(.715, 'Area (km²)', 'area_km2', '{:.1f}', 'area'), (.815, 'Relief (m)', 'relief_m', '{:,.0f}', 'relief'),
        (.915, 'Slope (°)', 'slope_deg', '{:.0f}', 'slope')]
keys = ['A1_LangtangLirung', 'A3_Suldenferner', 'A11_MuztaghAta2']
hum = [v for kk, v in CASES.items() if kk.startswith('A9_')]
for x_, head, c_, fmt, pk in cols:
    f_.text(x_, -1.05, head, transform=tr_, ha='center', va='center', fontsize=5.9, color=MID)
    for y, kk in enumerate(keys):
        v = CASES[kk]; hi = pk in ('area', 'relief') and not kk.startswith('A11')
        f_.text(x_, y, f'{fmt.format(v[c_])} ({v["pct_" + pk]:.0f})', transform=tr_, ha='center', va='center', fontsize=6.0,
                color=GRAY if kk.startswith('A11') else (HOT1 if hi else DARK), fontweight='bold' if hi else 'normal')
    lo, hi_ = min(v[c_] for v in hum), max(v[c_] for v in hum)
    f_.text(x_, 3, fmt.format(lo) + '–' + fmt.format(hi_), transform=tr_, ha='center', va='center', fontsize=6.0, color=DARK)
f_.text(.815, 3.95, 'value (within-region percentile)', transform=tr_, ha='center', va='center', fontsize=5.6, color=MID)
save(fig, 'Fig5', dpi=600)
(OUT / 'Fig5_spatial_provenance.json').write_text(json.dumps({
    'imagery': 'Sentinel-2 Level-2A true-colour crops (contains modified Copernicus Sentinel data 2025), converted to luminance and '
               'blended with a multidirectional hillshade of the Copernicus GLO-30 DEM',
    'outlines': 'RGI 7.0 polygons (GLIMS web feature service); assigned glacier blue, neighbouring glaciers pale blue',
    'global_map_n': int(len(U)), 'local_maps': prov}, indent=1) + '\n')
print('Fig5 written; global risk units', len(U), {e: B2PCT[e] for e in IDS})

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H1 主分析 (预注册版本 1.0, 见 WP4/preregistration_H1_v1.0.md). base Python.
冷舌代理 X = 末端高程处的 1981-2010 年均气温 (CHELSA V2.1 bio1, 1 km; 用 CHELSA 自带地形 dem_latlong 订正):
    X = bio1(像元) - Gamma * (zmin_RGI7 - z_CHELSA(像元)),  Gamma = 6.5 K/km (主), 5.0 / 8.0 (敏感性)
    像元取 RGI 7.0 末端点 (termlon, termlat) 所在的 30" 格点.
每条事件冰川: 背景 = 同一 RGI 二级区, 面积在 [A/2, 2A], 去掉海洋型末端 (term_type==1) 与全部事件冰川.
百分位 u = (背景中 X 低于事件 X 的个数 + 0.5 * 相等个数) / n_bg.  主检验: Irwin-Hall 单侧 (偏冷 = u 偏小).
运行前提: 预注册文件已由用户确认 (--confirmed). 只读公开 CHELSA (匿名 Range 请求) 与本地 RGI 7.0 属性表.
用法: /opt/anaconda3/bin/python3 -u compute_h1_cold.py --confirmed
"""

# Portable release adaptation (2026-11-02): path configuration only.
from pathlib import Path as _Path
import os as _os
_CODE_ROOT = _Path(__file__).resolve().parents[1]
_DATA_ROOT = _Path(_os.environ.get('GLACIER_DATA_ROOT', str(_CODE_ROOT / 'data'))).expanduser().resolve()
def _data_path(relative=''):
    return str(_DATA_ROOT / relative)
def _code_path(relative=''):
    return str(_CODE_ROOT / relative)

import argparse, json, os, struct, sys, time, urllib.request, zlib
import numpy as np
import pandas as pd

D = _data_path('')
RGI = f'{D}/data_open/RGI2000-v7.0-G-global-attributes.csv'
BIO1 = 'https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/bio/CHELSA_bio1_1981-2010_V.2.1.tif'
DEM = 'https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/input/dem_latlong.nc'
OUT = f'{D}/WP4/h1_cold_results'
UA = {'User-Agent': 'Mozilla/5.0 (glacier-research, open data)'}
GAMMAS = {'main': 6.5, 'low': 5.0, 'high': 8.0}
AREA_F = 2.0
# 主分析冰川 (以冰川计, 重复事件只计一次; 预注册第 3 节)
PRIMARY = {'Kolka': 'RGI2000-v7.0-G-12-01626', 'Rasht-sk17': 'RGI2000-v7.0-G-13-19343', 'Rasht-dp19': 'RGI2000-v7.0-G-13-19418',
           'Aru-1': 'RGI2000-v7.0-G-13-59664', 'Aru-2': 'RGI2000-v7.0-G-13-59658', 'Amney Machen': 'RGI2000-v7.0-G-13-75558',
           'Sedongpu': 'RGI2000-v7.0-G-13-71687'}
SENS_ADD = {'Flat Creek': 'RGI2000-v7.0-G-01-14140',      # 敏感性: 按 Table 1 的 GLIMS ID; 该 ID 与 Table 1 经纬度相差 15 km
            'Tinguiririca': 'RGI2000-v7.0-G-17-24834'}    # 敏感性: Table 1 点最近的 RGI 冰川 (0.66 km, 0.54 km2), 无 GLIMS ID, 身份未核实
MIN_BG = 30                                               # 背景冰川少于 30 条时, 该冰川在该配置中不计 (预注册第 7 节)
ALL_EVENT_IDS = set(PRIMARY.values()) | set(SENS_ADD.values()) | {
    'RGI2000-v7.0-G-12-01636',                            # Devdorak (仅敏感性事件, 也从背景中剔除)
    'RGI2000-v7.0-G-10-03559', 'RGI2000-v7.0-G-17-25208'}  # Tsambagarav, Lenas (主分析排除, 但不作背景)


def rng(url, a, b, tries=3):
    for k in range(tries):
        try:
            h = dict(UA); h['Range'] = f'bytes={a}-{b}'
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except Exception as e:
            err = e; time.sleep(3 * (k + 1))
    raise err
PREREG = f'{D}/WP4/preregistration_H1_v1.0.md'


def load_rgi():
    cols = ['rgi_id', 'o2region', 'area_km2', 'term_type', 'termlon', 'termlat', 'zmin_m', 'slope_deg', 'src_date']
    g = pd.read_csv(RGI, usecols=cols, dtype={'o2region': str})
    return g


def backgrounds(g, events, area_f=AREA_F, slope_tol=None):
    """每个事件冰川的背景集合 (只用元数据: 区域/面积/末端类型/坡度; 不涉及 X)"""
    ev = g.set_index('rgi_id').loc[list(events.values())]
    pool = g[(g.term_type != 1) & (g.zmin_m > 0) & ~g.rgi_id.isin(ALL_EVENT_IDS)]
    out = {}
    for name, rid in events.items():
        e = ev.loc[rid]
        b = pool[(pool.o2region == e.o2region) & (pool.area_km2 >= e.area_km2 / area_f) & (pool.area_km2 <= e.area_km2 * area_f)]
        if slope_tol is not None:
            b = b[(b.slope_deg - e.slope_deg).abs() <= slope_tol]
        out[name] = b.rgi_id.tolist()
    return out


def pix_rc(lon, lat, lon0=-180.00013888885002, lat0=83.99986041515001, dx=0.0083333333):
    """CHELSA 30" 网格的行列号 (行从北往南)"""
    return np.floor((lat0 - np.asarray(lat)) / dx).astype(int), np.floor((np.asarray(lon) - lon0) / dx).astype(int)


def strip_table():
    raw = rng(BIO1, 242, 83762 + 4 * 20880 - 1)
    cnt = np.frombuffer(raw[:4 * 20880], '<u4')
    off = np.frombuffer(raw[83762 - 242:83762 - 242 + 4 * 20880], '<u4')
    return off.astype(np.int64), cnt.astype(np.int64)


def merge_ranges(spans, gap=65536):
    """spans: [(start, end_inclusive, key)], 按起点排序后合并相邻 (间隙 <= gap) 的字节区间"""
    spans = sorted(spans)
    groups, cur = [], [spans[0]]
    for s in spans[1:]:
        if s[0] - cur[-1][1] <= gap:
            cur.append(s)
        else:
            groups.append(cur); cur = [s]
    groups.append(cur)
    return groups


def budget(g, bg_main, bg_s2):
    """下载预算 (只读 TIFF 的行偏移表, 不读任何像元值)"""
    ids = set(ALL_EVENT_IDS) | {r for v in list(bg_main.values()) + list(bg_s2.values()) for r in v}
    sub = g[g.rgi_id.isin(ids)]
    rows, cols = pix_rc(sub.termlon.values, sub.termlat.values)
    ur = np.unique(rows)
    off, cnt = strip_table()
    groups = merge_ranges([(int(off[r]), int(off[r] + cnt[r] - 1), int(r)) for r in ur])
    tiff_bytes = sum(gr[-1][1] - gr[0][0] + 1 for gr in groups)
    dem_bytes = 0
    for r in ur:
        cs = cols[rows == r]
        dem_bytes += 4 * (cs.max() - cs.min() + 1)
    return dict(n_glaciers=len(sub), n_unique_pixels=len(set(zip(rows, cols))), n_rows=len(ur),
                tiff_requests=len(groups), tiff_MB=tiff_bytes / 1e6, dem_requests=len(ur), dem_MB=dem_bytes / 1e6)
SITES = {'Kolka': ['Kolka'], 'Rasht': ['Rasht-sk17', 'Rasht-dp19'], 'Aru': ['Aru-1', 'Aru-2'],
         'Amney Machen': ['Amney Machen'], 'Sedongpu': ['Sedongpu']}   # 相距 < 20 km 的事件冰川合为一个站点


def site_null_p(u_sites, sizes, nsim=1_000_000, seed=11):
    """站点平均百分位之和的单侧 p 值, 两种界:
       (a) 站内完全正相关: 每个站点 ~ U(0,1) -> Irwin-Hall 精确 (保守, 主判据);
       (b) 站内独立: 两冰川站点 ~ 两个 U 的平均 (模拟; 反保守界)."""
    sys.path.insert(0, _code_path('WP4'))
    from stats_core import irwin_hall_cdf
    s = float(np.sum(u_sites)); n = len(u_sites)
    p_a = irwin_hall_cdf(s, n)
    rng_ = np.random.default_rng(seed)
    sim = np.zeros(nsim)
    for k in sizes:
        sim += rng_.random((nsim, k)).mean(1)
    p_b = float((sim <= s).mean())
    return dict(sum_u=s, mean_u=s / n, n_sites=n, p_conservative=p_a, p_within_site_independent=p_b)


def read_bio1(pixels):
    """pixels: set of (row, col) -> dict (row, col) -> 摄氏度; 读取整行 strip 后解码 (deflate + 水平差分)"""
    off, cnt = strip_table()
    need = sorted({r for r, _ in pixels})
    out = {}
    for gr in merge_ranges([(int(off[r]), int(off[r] + cnt[r] - 1), int(r)) for r in need]):
        blob = rng(BIO1, gr[0][0], gr[-1][1])
        for a, b, r in gr:
            raw = np.frombuffer(zlib.decompress(blob[a - gr[0][0]:b - gr[0][0] + 1]), '<u2')
            row = np.cumsum(raw, dtype=np.uint16)
            for rr, c in pixels:
                if rr == r:
                    v = int(row[c])
                    out[(r, c)] = np.nan if v in (0, 65535) else v * 0.1 - 273.15
    return out


def dem_handle():
    import fsspec, h5py
    f = fsspec.open(DEM, 'rb', block_size=2 ** 20).open()
    h = h5py.File(f, 'r')
    ds = h['dem_latlong']
    assert ds.chunks is None and ds.compression is None and ds.dtype == np.dtype('<f4')
    lat, lon = h['lat'][:], h['lon'][:]
    return ds.id.get_offset(), lat, lon


def read_dem(pixels, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    base, lat, lon = dem_handle()
    ncol = len(lon)
    north_first = lat[0] > lat[-1]
    rows = {}
    for r, c in pixels:
        rows.setdefault(r, []).append(c)

    def one(r):
        cs = rows[r]; c0, c1 = min(cs), max(cs)
        rr = r if north_first else len(lat) - 1 - r
        a = base + 4 * (rr * ncol + c0)
        v = np.frombuffer(rng(DEM, a, a + 4 * (c1 - c0 + 1) - 1), '<f4')
        return {(r, c): (np.nan if v[c - c0] <= -32000 else float(v[c - c0])) for c in cs}
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for d in ex.map(one, sorted(rows)):
            out.update(d)
    return out, dict(lat0=float(lat[0]), lat_last=float(lat[-1]), lon0=float(lon[0]), north_first=bool(north_first))
def percentile(x_ev, x_bg):
    x_bg = np.asarray(x_bg, float); x_bg = x_bg[np.isfinite(x_bg)]
    if len(x_bg) < MIN_BG or not np.isfinite(x_ev):
        return np.nan, len(x_bg)
    return (np.sum(x_bg < x_ev) + 0.5 * np.sum(x_bg == x_ev)) / len(x_bg), len(x_bg)


def site_means(u, sites):
    """站点平均百分位 (忽略 NaN); 全为 NaN 的站点去掉"""
    us, sizes = [], []
    for members in sites.values():
        v = u.reindex(members).dropna()
        if len(v):
            us.append(float(v.mean())); sizes.append(len(v))
    return us, sizes


def sha256(path):
    import hashlib
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(confirmed):
    g = load_rgi()
    ev_all = {**PRIMARY, **SENS_ADD}
    bg2 = backgrounds(g, ev_all, 2.0)
    bg3 = backgrounds(g, ev_all, 3.0)
    bgs = backgrounds(g, ev_all, 2.0, slope_tol=5.0)
    b = budget(g, bg2, bg3)
    print('budget:', json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in b.items()}), flush=True)
    print('background sizes (f2 / f3 / f2+slope):', {k: (len(bg2[k]), len(bg3[k]), len(bgs[k])) for k in ev_all}, flush=True)
    if not confirmed:
        print('not confirmed: stopping before reading any climate or elevation values (blind).'); return
    assert os.path.exists(PREREG), 'preregistration file missing'
    os.makedirs(OUT, exist_ok=True)
    meta = dict(prereg_file=PREREG, prereg_sha256=sha256(PREREG), rgi_sha256=sha256(RGI), bio1_url=BIO1, dem_url=DEM,
                run_started=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(meta, open(f'{OUT}/run_meta.json', 'w'), indent=1)
    print('prereg sha256:', meta['prereg_sha256'], flush=True)
    ids = sorted({r for v in list(bg2.values()) + list(bg3.values()) for r in v} | set(PRIMARY.values()) | set(SENS_ADD.values()))
    sub = g[g.rgi_id.isin(ids)].copy()
    sub['row'], sub['col'] = pix_rc(sub.termlon.values, sub.termlat.values)
    px = set(zip(sub.row, sub.col))
    t0 = time.time(); bio = read_bio1(px); print(f'bio1 read {len(bio)} px in {time.time()-t0:.0f}s', flush=True)
    t0 = time.time(); dem, grid = read_dem(px); print(f'dem read {len(dem)} px in {time.time()-t0:.0f}s | grid {grid}', flush=True)
    sub['bio1_C'] = [bio[(r, c)] for r, c in zip(sub.row, sub.col)]
    sub['z_chelsa'] = [dem[(r, c)] for r, c in zip(sub.row, sub.col)]
    for k, gam in GAMMAS.items():
        sub[f'X_{k}'] = sub.bio1_C - gam / 1000.0 * (sub.zmin_m - sub.z_chelsa)
    sub.to_csv(f'{OUT}/all_glaciers_X.csv', index=False)
    X = sub.set_index('rgi_id')
    rows = []
    for name, rid in ev_all.items():
        for win, bg in (('f2', bg2), ('f3', bg3), ('f2_slope5', bgs)):
            for k in GAMMAS:
                if win != 'f2' and k != 'main':
                    continue
                u, n = percentile(X.at[rid, f'X_{k}'], X.loc[bg[name], f'X_{k}'])
                rows.append(dict(glacier=name, rgi_id=rid, window=win, lapse=k, X_event=X.at[rid, f'X_{k}'], u=u, n_bg=n,
                                 primary=name in PRIMARY))
    res = pd.DataFrame(rows); res.to_csv(f'{OUT}/percentiles.csv', index=False)
    # 预注册第 7-8 节: 主检验 + 6 个敏感性 (不改变判定)
    drop = lambda *names: {k: v for k, v in SITES.items() if k not in names}
    CONFIGS = [('MAIN', 'f2', 'main', SITES), ('area_x3', 'f3', 'main', SITES), ('lapse_5.0', 'f2', 'low', SITES),
               ('lapse_8.0', 'f2', 'high', SITES), ('slope_matched', 'f2_slope5', 'main', SITES),
               ('minus_Kolka', 'f2', 'main', drop('Kolka')),
               ('minus_Aru_hypothesis_source', 'f2', 'main', drop('Aru')),
               ('post2011_events_only', 'f2', 'main', drop('Kolka', 'Amney Machen')),
               ('plus_FlatCreek', 'f2', 'main', dict(SITES, **{'Flat Creek': ['Flat Creek']})),
               ('plus_Tinguiririca', 'f2', 'main', dict(SITES, **{'Tinguiririca': ['Tinguiririca']}))]
    tests = []
    for label, win, k, sites in CONFIGS:
        u = res[(res.window == win) & (res.lapse == k)].set_index('glacier')['u']
        us, sizes = site_means(u, sites)
        tests.append(dict(config=label, window=win, lapse=k, n_sites_below_median=int(sum(x < 0.5 for x in us)),
                          **site_null_p(us, sizes)))
    tst = pd.DataFrame(tests); tst.to_csv(f'{OUT}/tests.csv', index=False)
    pd.set_option('display.width', 200)
    print(res[(res.window == 'f2') & (res.lapse == 'main')].round(3).to_string(index=False))
    print(tst.round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--confirmed', action='store_true', help='预注册已由用户确认后才读取气候/高程数值')
    run(ap.parse_args().confirmed)

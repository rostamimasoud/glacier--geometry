#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2026 年事件 -> RGI 7.0 冰川 (预注册第 15 节的对应规则). 不读任何预测或结果文件.
输入 prospective/events_2026_candidates.csv: event_id, date, lat, lon, loc_basis, named_glacier, type, include, notes
  (include = 1 表示按纳入规则 1-3 纳入; lat/lon = 脱离区位置)
输出 prospective/events_2026_mapped.csv (逐事件判定) 与 prospective/events_2026_candidates_detail.csv (逐候选冰川)
规则: 候选 = 中心距该点 15 km 内、且可能延伸到该点 1 km 内的 RGI 7.0 冰川; 范围用 IceBoost v2 逐冰川网格的有冰像元近似;
  点名的冰川在候选中 (RGI 名称匹配且唯一) -> 取点名者; 否则取范围包含该点的冰川; 都不包含 -> 1 km 内最近者;
  1 km 内有两条以上且都不包含、又没有点名 -> 不确定. 首次报告 = 在研究单元中且事件库中从无事件.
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

import io, os, re, subprocess, time, unicodedata
import numpy as np, pandas as pd
import tifffile
from pyproj import Transformer

W7 = _data_path('WP7'); DD = _data_path('data_open')
P = f'{W7}/prospective'; CACHE = f'{P}/iceboost_cache'
URL = 'https://cluster.klima.uni-bremen.de/~oggm/ice_thickness/iceboost_v2/RGI70G/rgi{r}/{gid}.tif'
R_CAND, R_NEAR = 15.0, 1.0


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()


def fetch(gid, region):
    os.makedirs(CACHE, exist_ok=True)
    f = f'{CACHE}/{gid}.tif'
    if os.path.exists(f):
        return f
    r = subprocess.run(['curl', '-sS', '-L', '--max-time', '120', '-w', '\n%{http_code}', URL.format(r=region, gid=gid)], capture_output=True)
    body, _, code = r.stdout.rpartition(b'\n')
    if code.decode().strip() != '200':
        return None
    open(f, 'wb').write(body)
    return f


def mask_info(path, lon, lat):
    """返回 (点所在像元是否有冰, 点到最近有冰像元中心的距离 km, 有冰像元数)"""
    with tifffile.TiffFile(path) as tf:
        p = tf.pages[0]; a = p.asarray()
        dx, dy = p.tags['ModelPixelScaleTag'].value[:2]; x0, y0 = p.tags['ModelTiepointTag'].value[3:5]
        gk = p.tags['GeoKeyDirectoryTag'].value
    keys = {gk[i]: gk[i + 3] for i in range(4, len(gk), 4)}
    epsg = int(keys[3072])
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    ok = np.isfinite(a[..., 0])
    i, j = int(np.floor((y0 - y) / dy)), int(np.floor((x - x0) / dx))
    inside = bool(0 <= i < ok.shape[0] and 0 <= j < ok.shape[1] and ok[i, j])
    ii, jj = np.nonzero(ok)
    if ii.size == 0:
        return False, np.nan, 0
    d = np.hypot(x0 + (jj + 0.5) * dx - x, y0 - (ii + 0.5) * dy - y).min() / 1000.0
    return inside, float(d), int(ii.size)


def main(inp=f'{P}/events_2026_candidates.csv', out=f'{P}/events_2026'):
    E = pd.read_csv(inp, dtype={'named_glacier': str})
    A = pd.read_csv(f'{DD}/RGI2000-v7.0-G-global-attributes.csv', usecols=['rgi_id', 'o1region', 'cenlon', 'cenlat', 'glac_name', 'area_km2', 'lmax_m'],
                    dtype={'o1region': str})
    units = set(pd.read_csv(_data_path('WP6/units.csv'), usecols=['rgi_id']).rgi_id)
    cat = pd.read_csv(f'{W7}/catalog_v2/events_corrected_v2.csv', usecols=['rgi_id', 'event_name', 'year_v2'], low_memory=False).dropna(subset=['rgi_id'])
    rows, det = [], []
    for _, e in E[E.include == 1].iterrows():
        d = 6371 * np.hypot(np.radians(A.cenlat - e.lat), np.radians(A.cenlon - e.lon) * np.cos(np.radians(e.lat)))
        # 只下载可能延伸到该点 1 km 内的冰川: 中心距 - (1.5 x 最大长度 + 面积平方根) <= 1 km (保守的外接范围)
        reach = 1.5 * A.lmax_m.fillna(0) / 1000 + np.sqrt(A.area_km2)
        sel = (d <= R_CAND) & (d - reach <= R_NEAR)
        C = A[sel].assign(d_cen_km=d[sel]).copy()
        info = [mask_info(f, e.lon, e.lat) if (f := fetch(g, int(r))) else (False, np.nan, 0) for g, r in zip(C.rgi_id, C.o1region)]
        C['inside'], C['d_mask_km'], C['n_px'] = [x[0] for x in info], [x[1] for x in info], [x[2] for x in info]
        C['name_match'] = False
        if isinstance(e.named_glacier, str) and e.named_glacier.strip():
            nm = norm(e.named_glacier)
            C['name_match'] = C.glac_name.map(lambda s: isinstance(s, str) and (nm in norm(s) or norm(s) in nm) and len(norm(s)) > 2)
        nm_hit, ins, near = C[C.name_match], C[C.inside], C[C.d_mask_km <= R_NEAR].sort_values('d_mask_km')
        if len(nm_hit) == 1:
            gid, how = nm_hit.rgi_id.iloc[0], 'named'
        elif len(ins) == 1:
            gid, how = ins.rgi_id.iloc[0], 'contains'
        elif len(ins) > 1:
            gid, how = None, 'ambiguous (point inside several masks)'
        elif len(near) == 1:
            gid, how = near.rgi_id.iloc[0], 'nearest within 1 km'
        elif len(near) > 1:
            gid, how = None, 'ambiguous (several glaciers within 1 km)'
        else:
            gid, how = None, 'no glacier within 1 km'
        prior = cat[cat.rgi_id == gid] if gid else cat.iloc[:0]
        rows.append(dict(event_id=e.event_id, date=e.date, lat=e.lat, lon=e.lon, rgi_id=gid or '', decision=how,
                         glac_name=(A.set_index('rgi_id').glac_name.get(gid, '') if gid else ''),
                         area_km2=(float(A.set_index('rgi_id').area_km2[gid]) if gid else np.nan),
                         in_units=bool(gid in units) if gid else False, prior_catalogue_events=len(prior),
                         prior_events='; '.join(f'{n} ({y:.0f})' if pd.notna(y) else f'{n} (undated)' for n, y in zip(prior.event_name, prior.year_v2)),
                         first_reported=bool(gid and gid in units and len(prior) == 0),
                         candidates_within_1km=';'.join(near.rgi_id), n_candidates=len(C)))
        det.append(C.assign(event_id=e.event_id)[['event_id', 'rgi_id', 'glac_name', 'area_km2', 'd_cen_km', 'inside', 'd_mask_km', 'n_px', 'name_match']])
    M = pd.DataFrame(rows); M.to_csv(f'{out}_mapped.csv', index=False)
    if det:
        pd.concat(det).sort_values(['event_id', 'd_mask_km']).to_csv(f'{out}_candidates_detail.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(M.drop(columns=['candidates_within_1km']).to_string(index=False))


if __name__ == '__main__':
    import sys
    main(*sys.argv[1:3]) if len(sys.argv) > 2 else main()

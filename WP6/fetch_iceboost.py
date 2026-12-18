#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 冰床协变量: 逐冰川读 IceBoost v2.0 (OGGM 镜像, CC BY 4.0, 免登录), 不在本地保留原始 tif (只保留统计量).
每条冰川 (RGI 7.0, 研究单元 132 364 条) 的 5 波段 100 m 网格 (UTM): thickness, thickness_err, jensen_gap, h_wgs84 (地表, TanDEM-X EDEM), n_geoid.
  冰床高程 zb = h_wgs84 - thickness.
统计量 (只读冰川像元, 即 thickness 有值的像元):
  bed_slope_mean: 冰床坡度 (3x3 中心差分, 300 m 尺度) 的面积平均, 度
  surf_slope_mean: 同法地表坡度, 度 (与 RGI 7.0 slope_deg 交叉检查)
  bed_slope_lower: 冰床坡度在高程最低 1/3 面积内的平均, 度 (冰舌冰床, 对应 Kääb 2021 低坡度脱离)
  H_max, H_mean: 冰厚, m;  bed_overdeep_frac: 冰床低于其 3x3 邻域最小值... 不做 (预注册未列)
  n_px, ib_volume_km3 (元数据)
冰川单元清单: units.csv (prep_units.py 生成, 只含 RGI 7.0 属性). 可续跑: 每 2000 条追加一次. 输出 WP6/cov/iceboost_stats.csv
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

import io, os, re, sys, time, subprocess
import numpy as np, pandas as pd
import tifffile
from concurrent.futures import ThreadPoolExecutor

W = _data_path('WP6')
OUT = f'{W}/cov/iceboost_stats.csv'
BASE = 'https://cluster.klima.uni-bremen.de/~oggm/ice_thickness/iceboost_v2/RGI70G/rgi{r}/{gid}.tif'
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def fetch(url, tries=4):
    for k in range(tries):
        r = subprocess.run(['curl', '-sS', '-L', '--max-time', '120', '--retry', '3', '--retry-all-errors', '-w', '\n%{http_code}', url],
                           capture_output=True)
        body, _, code = r.stdout.rpartition(b'\n')
        code = code.decode().strip()
        if r.returncode == 0 and code == '200':
            return body, '200'
        if code == '404':
            return None, '404'
        time.sleep(1 + 2 * k)
    return None, f'fail rc={r.returncode} code={code}'


def slope_deg(z, px):
    gy, gx = np.gradient(z, px)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def stats(gid, region):
    body, st = fetch(BASE.format(r=int(region), gid=gid))
    rec = dict(rgi_id=gid, ib_status=st)
    if body is None:
        return rec
    try:
        with tifffile.TiffFile(io.BytesIO(body)) as tf:
            p = tf.pages[0]
            a = p.asarray().astype(np.float64)
            px = float(p.tags['ModelPixelScaleTag'].value[0])
            md = p.tags['GDAL_METADATA'].value if 'GDAL_METADATA' in p.tags else ''
        m = re.search(r'<Item name="volume">([^<]+)</Item>', md)
        H, zs = a[..., 0], a[..., 3]
        ok = np.isfinite(H) & np.isfinite(zs)
        rec.update(ib_status='ok', n_px=int(ok.sum()), ib_volume_km3=float(m.group(1)) if m else np.nan)
        if ok.sum() < 4:
            rec['ib_status'] = 'too_small'; return rec
        zb = zs - H
        # 坡度只在 3x3 邻域全部有值的像元上计算 (避免边缘外推)
        fill = lambda x: np.where(ok, x, np.nan)
        sb, ss = slope_deg(fill(zb), px), slope_deg(fill(zs), px)
        inner = ok & np.isfinite(sb) & np.isfinite(ss)
        zsel = zs[ok]
        # 网格间距随冰川而变 (实测 15 m 至 100 m), 坡度依赖尺度; 记录 px, 另报 IceBoost 地表坡度以便与 RGI 7.0 交叉检查
        rec.update(px_m=px, H_max=float(np.nanmax(H[ok])), H_mean=float(np.nanmean(H[ok])),
                   bed_slope_mean=float(np.nanmean(sb[inner])) if inner.sum() >= 3 else np.nan,
                   surf_slope_mean=float(np.nanmean(ss[inner])) if inner.sum() >= 3 else np.nan,
                   n_inner=int(inner.sum()))
        # 尺度一致版本 (预注册主用): 冰床高程块平均到约 100 m (f = round(100 / px) 个像元, 块内有值像元 >= 一半), 再求坡度
        f = max(1, int(round(100.0 / px)))
        nr, nc = zb.shape[0] // f * f, zb.shape[1] // f * f
        if nr and nc:
            blk = fill(zb)[:nr, :nc].reshape(nr // f, f, nc // f, f)
            cnt = np.isfinite(blk).sum(axis=(1, 3))
            zz = np.where(cnt >= 0.5 * f * f, np.nanmean(blk, axis=(1, 3)), np.nan)
            zsb = np.where(cnt >= 0.5 * f * f, np.nanmean(fill(zs)[:nr, :nc].reshape(nr // f, f, nc // f, f), axis=(1, 3)), np.nan)
            s100 = slope_deg(zz, px * f)
            v = np.isfinite(s100) & np.isfinite(zsb)
            if v.sum() >= 3:
                rec['bed_slope100_mean'] = float(np.mean(s100[v]))
                low = v & (zsb <= np.quantile(zsb[v], 1 / 3))
                rec['bed_slope100_lower'] = float(np.mean(s100[low])) if low.sum() >= 2 else np.nan
            rec['n100'] = int(v.sum())
        if inner.sum() >= 3:
            z13 = np.quantile(zsel, 1 / 3)
            low = inner & (zs <= z13)
            rec['bed_slope_lower'] = float(np.nanmean(sb[low])) if low.sum() >= 3 else np.nan
    except Exception as e:
        rec['ib_status'] = f'error {type(e).__name__}'
    return rec


if __name__ == '__main__':
    U = pd.read_csv(f'{W}/units.csv', dtype={'o1region': str})
    done = set(pd.read_csv(OUT, usecols=['rgi_id']).rgi_id) if os.path.exists(OUT) else set()
    todo = U[~U.rgi_id.isin(done)]
    if len(sys.argv) > 1:
        todo = todo.head(int(sys.argv[1]))
    log(f'units {len(U)}, done {len(done)}, to do {len(todo)}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    t0, buf = time.time(), []
    with ThreadPoolExecutor(16) as ex:
        for k, rec in enumerate(ex.map(lambda r: stats(r[0], r[1]), zip(todo.rgi_id, todo.o1region))):
            buf.append(rec)
            if len(buf) >= 2000:
                pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); buf = []
                n = k + 1; log(f'{n}/{len(todo)} {(time.time() - t0) / n * 1000:.0f} ms/glacier, ETA {(len(todo) - n) * (time.time() - t0) / n / 3600:.1f} h')
    if buf:
        pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
    log('ICEBOOST DONE', f'{time.time() - t0:.0f}s')

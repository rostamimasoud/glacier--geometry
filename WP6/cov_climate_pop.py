#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 协变量 (预注册 v0.2 第 3 节), 全部单元 132 364 条, 只用 2015 年及以前的数据, 不读事件表:
- dhdt_0015: Hugonnet 2021 逐冰川 dh/dt 2000-2015 = 三个 5 年期 (2000-04, 05-09, 10-14) 等权平均 (各 5 年)
- dhdt_accel: dh/dt(2010-14) - dh/dt(2000-04)
- warm_trend: CRU TS 4.10 tmp, 1980-2015 夏季 (北半球 JJA / 南半球 DJF, DJF 记在 1 月所在年) 气温 OLS 趋势, K/decade, 取冰川中心所在 0.5 度格点
  (格点为海洋/缺测时取 3x3 邻域有值格点的平均)
- pop50: GHS-POP R2023A 2015, 30 角秒; 冰川中心 50 km 半径内人口和 (用 0.5 度汇总格加快: 先把 30" 人口聚合到 2.5' 格, 再按距离 <= 50 km 求和)
输出 WP6/cov/climate_pop_dhdt.csv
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

import gzip, io, os, time, zipfile
import numpy as np, pandas as pd
import netCDF4
import tifffile

W = _data_path('WP6'); DD = _data_path('data_open')
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
U = pd.read_csv(f'{W}/units.csv', dtype={'o1region': str})
out = U[['rgi_id']].copy()

# ---------- Hugonnet ----------
H = pd.read_csv(f'{DD}/hugonnet2021_rgi7_pergla_rates.csv', usecols=['rgiid', 'period', 'dhdt'])
P = H.pivot_table(index='rgiid', columns='period', values='dhdt')
p1, p2, p3 = '2000-01-01_2005-01-01', '2005-01-01_2010-01-01', '2010-01-01_2015-01-01'
hug = pd.DataFrame({'dhdt_0015': P[[p1, p2, p3]].mean(axis=1, skipna=False), 'dhdt_accel': P[p3] - P[p1]})
out = out.merge(hug, left_on='rgi_id', right_index=True, how='left')
log('Hugonnet: missing dhdt_0015', int(out.dhdt_0015.isna().sum()))

# ---------- CRU TS tmp ----------
arrs, times = [], []
for d in ('1971.1980', '1981.1990', '1991.2000', '2001.2010', '2011.2020'):
    raw = gzip.open(f'{DD}/cru_ts410/cru_ts4.10.{d}.tmp.dat.nc.gz').read()
    ds = netCDF4.Dataset('mem', memory=raw)
    v = ds['tmp']; v.set_auto_mask(True)
    arrs.append(np.ma.filled(v[:].astype(np.float32), np.nan))
    t = netCDF4.num2date(ds['time'][:], ds['time'].units)
    times += [(x.year, x.month) for x in t]
    lat, lon = ds['lat'][:].astype(float), ds['lon'][:].astype(float)
    ds.close()
T = np.concatenate(arrs, axis=0)                     # (n_month, 360, 720)
yy = np.array([a for a, b in times]); mm = np.array([b for a, b in times])
log('CRU tmp', T.shape, 'years', yy.min(), yy.max())


def seasonal(months, shift_dec=False):
    """每年季节平均; shift_dec: 12 月计入下一年 (DJF 记在 1 月所在年)"""
    yrs = np.arange(1980, 2016)
    S = np.full((yrs.size,) + T.shape[1:], np.nan, np.float32)
    for k, y in enumerate(yrs):
        sel = np.zeros(yy.size, bool)
        for m in months:
            yr = y - 1 if (shift_dec and m == 12) else y
            sel |= (yy == yr) & (mm == m)
        if sel.sum() == len(months):
            S[k] = T[sel].mean(axis=0)
    return yrs, S


def ols_trend(yrs, S):
    x = yrs - yrs.mean()
    ok = np.isfinite(S).all(axis=0)
    b = np.full(S.shape[1:], np.nan, np.float32)
    b[ok] = (np.tensordot(x, np.where(np.isfinite(S), S, 0), axes=(0, 0))[ok]) / (x ** 2).sum()
    return b * 10                                    # K / decade


yr, Sjja = seasonal([6, 7, 8]); bN = ols_trend(yr, Sjja)
yr, Sdjf = seasonal([12, 1, 2], shift_dec=True); bS = ols_trend(yr, Sdjf)
ri = np.clip(np.searchsorted(lat, U.cenlat.values) - 0, 0, lat.size - 1)
ri = np.array([np.argmin(np.abs(lat - v)) for v in U.cenlat.values]); ci = np.array([np.argmin(np.abs(lon - v)) for v in U.cenlon.values])


def pick(b):
    v = b[ri, ci].astype(float)
    miss = ~np.isfinite(v)
    for k in np.where(miss)[0]:
        w = b[max(ri[k] - 1, 0):ri[k] + 2, max(ci[k] - 1, 0):ci[k] + 2]
        v[k] = np.nanmean(w) if np.isfinite(w).any() else np.nan
    return v, int(miss.sum())


vN, mN = pick(bN); vS, mS = pick(bS)
out['warm_trend'] = np.where(U.cenlat.values >= 0, vN, vS)
log(f'CRU trend: ocean/missing cells filled by 3x3 mean: {mN} (JJA), {mS} (DJF); still missing {int(np.isnan(out.warm_trend).sum())}')

# ---------- GHS-POP 2015, 50 km ----------
z = zipfile.ZipFile(f'{DD}/ghs_pop/GHS_POP_E2015_GLOBE_R2023A_4326_30ss_V1_0.zip')
with tifffile.TiffFile(io.BytesIO(z.read('GHS_POP_E2015_GLOBE_R2023A_4326_30ss_V1_0.tif'))) as tf:
    p = tf.pages[0]
    tie, sc = p.tags['ModelTiepointTag'].value, p.tags['ModelPixelScaleTag'].value
    pop = p.asarray().astype(np.float64)
pop[~np.isfinite(pop) | (pop < 0)] = 0
lon0, lat0, dx = tie[3], tie[4], sc[0]
log('GHS-POP grid', pop.shape, 'origin', lon0, lat0, 'dx', dx)
f = 5                                                # 30" -> 2.5'
nr, nc = pop.shape[0] // f * f, pop.shape[1] // f * f
agg = pop[:nr, :nc].reshape(nr // f, f, nc // f, f).sum(axis=(1, 3)); del pop
dxa = dx * f
glat = lat0 - (np.arange(agg.shape[0]) + 0.5) * dxa; glon = lon0 + (np.arange(agg.shape[1]) + 0.5) * dxa
R = 50.0
pop50 = np.zeros(len(U))
for k, (lo, la) in enumerate(zip(U.cenlon.values, U.cenlat.values)):
    dlat = R / 111.2; dlon = R / (111.2 * max(np.cos(np.radians(la)), 0.05))
    r0, r1 = np.searchsorted(-glat, -(la + dlat)), np.searchsorted(-glat, -(la - dlat))
    c0, c1 = np.searchsorted(glon, lo - dlon), np.searchsorted(glon, lo + dlon)
    sub = agg[r0:r1, c0:c1]
    if sub.size == 0:
        continue
    yy_, xx_ = np.meshgrid(glat[r0:r1], glon[c0:c1], indexing='ij')
    d = 6371 * np.hypot(np.radians(yy_ - la), np.radians(xx_ - lo) * np.cos(np.radians(la)))
    pop50[k] = sub[d <= R].sum()
out['pop50'] = pop50
out['log_pop50'] = np.log1p(pop50)
log('pop50 quantiles 10/50/90:', np.round(np.quantile(pop50, [.1, .5, .9]), 0).tolist())
os.makedirs(f'{W}/cov', exist_ok=True)
out.to_csv(f'{W}/cov/climate_pop_dhdt.csv', index=False)
log('DONE', out.isna().sum().to_dict())

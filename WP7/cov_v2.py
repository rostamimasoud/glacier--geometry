#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP7 v2.0 逐时间窗协变量 (预注册 v2.0 第 3 节). 只读协变量数据与修正后事件库的 "其他冰川历史" (与 v1 cov_history 相同, 不含单元自身结局).
时间窗: W1 2000-04, W2 2005-09, W3 2010-15 (训练), TE 2016-25 (检验). 每个时间窗只用窗口开始以前的信息:
- dh/dt (Hugonnet 2021 逐冰川 5 年期): P1 2000-04, P2 2005-09, P3 2010-14.
    dhdt_lvl: W1 无 (设计性缺失), W2 = P1, W3 = P2, TE = P3
    dhdt_chg: W1, W2 无 (设计性缺失), W3 = P2 - P1, TE = P3 - P2
- warm20: CRU TS 4.10 夏季 (北半球 JJA / 南半球 DJF, 12 月计入下一年) 气温在窗口开始前 20 年的 OLS 趋势 (K/10 年):
    W1 1980-99, W2 1985-2004, W3 1990-2009, TE 1996-2015; 取冰川中心所在 0.5 度格点, 缺测取 3x3 邻域均值 (与 v1 相同)
- log_hist: log(1 + 高斯核 (25 km) 平滑的其他冰川历史事件数), 计入首次事件早于窗口开始 (或年份未知) 的事件冰川, 不含自身;
    有 RGI 编号的用 RGI 中心坐标, 无编号的用事件库坐标 (按事件库 glacier_id 去重)
输出 WP7/cov/cov_windows_v2.csv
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

import gzip, os, time
import numpy as np, pandas as pd
import netCDF4

W6 = _data_path('WP6'); W7 = _data_path('WP7'); DD = _data_path('data_open')
WIN = ['W1', 'W2', 'W3', 'TE']; START = {'W1': 2000, 'W2': 2005, 'W3': 2010, 'TE': 2016}
TREND_YEARS = {'W1': (1980, 1999), 'W2': (1985, 2004), 'W3': (1990, 2009), 'TE': (1996, 2015)}
BW = 25.0
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)

U = pd.read_csv(f'{W6}/units.csv', usecols=['rgi_id', 'cenlon', 'cenlat'])
out = U[['rgi_id']].copy()

# ---------- Hugonnet ----------
H = pd.read_csv(f'{DD}/hugonnet2021_rgi7_pergla_rates.csv', usecols=['rgiid', 'period', 'dhdt'])
P = H.pivot_table(index='rgiid', columns='period', values='dhdt')
P = P.reindex(U.rgi_id)
p1, p2, p3 = (P[c].values for c in ('2000-01-01_2005-01-01', '2005-01-01_2010-01-01', '2010-01-01_2015-01-01'))
out['dhdt_P1'], out['dhdt_P2'], out['dhdt_P3'] = p1, p2, p3
log('Hugonnet missing (P1/P2/P3):', [int(np.isnan(v).sum()) for v in (p1, p2, p3)])

# ---------- CRU 20-yr trailing summer trends ----------
arrs, times = [], []
for d in ('1971.1980', '1981.1990', '1991.2000', '2001.2010', '2011.2020'):
    ds = netCDF4.Dataset('mem', memory=gzip.open(f'{DD}/cru_ts410/cru_ts4.10.{d}.tmp.dat.nc.gz').read())
    v = ds['tmp']; v.set_auto_mask(True)
    arrs.append(np.ma.filled(v[:].astype(np.float32), np.nan))
    times += [(x.year, x.month) for x in netCDF4.num2date(ds['time'][:], ds['time'].units)]
    lat, lon = ds['lat'][:].astype(float), ds['lon'][:].astype(float)
    ds.close()
T = np.concatenate(arrs, axis=0); yy = np.array([a for a, b in times]); mm = np.array([b for a, b in times])
del arrs


def seasonal(months, shift_dec=False):
    yrs = np.arange(1980, 2016)
    S = np.full((yrs.size,) + T.shape[1:], np.nan, np.float32)
    for k, y in enumerate(yrs):
        sel = np.zeros(yy.size, bool)
        for m in months:
            sel |= (yy == (y - 1 if (shift_dec and m == 12) else y)) & (mm == m)
        if sel.sum() == len(months):
            S[k] = T[sel].mean(axis=0)
    return yrs, S


def ols_trend(yrs, S, a, b):
    s = (yrs >= a) & (yrs <= b); x = yrs[s] - yrs[s].mean(); Z = S[s]
    ok = np.isfinite(Z).all(axis=0)
    out_ = np.full(Z.shape[1:], np.nan, np.float32)
    out_[ok] = np.tensordot(x, np.where(np.isfinite(Z), Z, 0), axes=(0, 0))[ok] / (x ** 2).sum()
    return out_ * 10


ri = np.array([np.argmin(np.abs(lat - v)) for v in U.cenlat.values]); ci = np.array([np.argmin(np.abs(lon - v)) for v in U.cenlon.values])


def pick(b):
    v = b[ri, ci].astype(float)
    for k in np.where(~np.isfinite(v))[0]:
        w = b[max(ri[k] - 1, 0):ri[k] + 2, max(ci[k] - 1, 0):ci[k] + 2]
        v[k] = np.nanmean(w) if np.isfinite(w).any() else np.nan
    return v


yrs, Sjja = seasonal([6, 7, 8]); _, Sdjf = seasonal([12, 1, 2], shift_dec=True)
north = U.cenlat.values >= 0
for w, (a, b) in TREND_YEARS.items():
    out[f'warm20_{w}'] = np.where(north, pick(ols_trend(yrs, Sjja, a, b)), pick(ols_trend(yrs, Sdjf, a, b)))
    log(f'warm20_{w} ({a}-{b}): missing {int(out[f"warm20_{w}"].isna().sum())}, median {out[f"warm20_{w}"].median():.3f} K/decade')
del T, Sjja, Sdjf

# ---------- history kernel per window ----------
E = pd.read_csv(f'{W7}/catalog_v2/events_corrected_v2.csv', low_memory=False)
A7 = pd.read_csv(f'{DD}/RGI2000-v7.0-G-global-attributes.csv', usecols=['rgi_id', 'cenlon', 'cenlat'])
E = E.merge(A7, on='rgi_id', how='left')
E['key'] = np.where(E.rgi_id.notna(), E.rgi_id, 'cat:' + E.glacier_id.astype(str))
E['x'] = np.where(E.rgi_id.notna(), E.cenlon, pd.to_numeric(E.lon, errors='coerce'))
E['y'] = np.where(E.rgi_id.notna(), E.cenlat, pd.to_numeric(E.lat, errors='coerce'))
E['yr'] = E.year_v2.fillna(-np.inf)                                    # 年份未知 = 历史
G = E[np.isfinite(E.x) & np.isfinite(E.y)].groupby('key').agg(x=('x', 'first'), y=('y', 'first'), first=('yr', 'min')).reset_index()
lat0 = np.radians(U.cenlat.values)
for w in WIN:
    Gw = G[G['first'] < START[w]]
    k = np.zeros(len(U))
    ids = U.rgi_id.values
    for gx, gy, key in zip(Gw.x.values, Gw.y.values, Gw.key.values):
        d = 6371 * np.hypot(np.radians(U.cenlat.values - gy), np.radians(U.cenlon.values - gx) * np.cos(lat0))
        wgt = np.exp(-0.5 * (d / BW) ** 2)
        wgt[ids == key] = 0.0
        k += wgt
    out[f'log_hist_{w}'] = np.log1p(k)
    log(f'log_hist_{w}: {len(Gw)} event glaciers before {START[w]}; units with kernel > 0.01: {int((k > 0.01).sum())}')

os.makedirs(f'{W7}/cov', exist_ok=True)
out.to_csv(f'{W7}/cov/cov_windows_v2.csv', index=False)
log('DONE', out.shape)

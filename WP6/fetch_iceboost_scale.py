#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
补算: 对 fetch_iceboost.py 早期版本已处理、但缺少尺度一致冰床坡度 (bed_slope100_*) 的冰川, 重新读取 IceBoost 并只计算新增字段.
网格间距 < 60 m 的冰川坡度系统偏高 (200 条非事件冰川抽样: 原生网格比 ~100 m 块平均高 +1.65 度中位, IQR 0.4-3.5), 且细网格主要在小冰川,
与面积混淆. 预注册主用 ~100 m 版本. 输出 WP6/cov/iceboost_scale.csv; 之后与 iceboost_stats.csv 合并.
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

import os, sys, time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, _code_path('WP6'))
import fetch_iceboost as FI

W = _data_path('WP6')
OUT = f'{W}/cov/iceboost_scale.csv'
I = pd.read_csv(f'{W}/cov/iceboost_stats.csv')
U = pd.read_csv(f'{W}/units.csv', dtype={'o1region': str})[['rgi_id', 'o1region']]
need = I[I.ib_status == 'ok'] if 'bed_slope100_mean' not in I else I[(I.ib_status == 'ok') & I.bed_slope100_mean.isna() & I.n100.isna()]
need = need[['rgi_id']].merge(U, on='rgi_id')
done = set(pd.read_csv(OUT, usecols=['rgi_id']).rgi_id) if os.path.exists(OUT) else set()
need = need[~need.rgi_id.isin(done)]
FI.log(f'to recompute {len(need)}')
t0, buf = time.time(), []
keep = ['rgi_id', 'px_m', 'bed_slope100_mean', 'bed_slope100_lower', 'n100']
with ThreadPoolExecutor(16) as ex:
    for k, rec in enumerate(ex.map(lambda r: FI.stats(r[0], r[1]), zip(need.rgi_id, need.o1region))):
        buf.append({c: rec.get(c) for c in keep})
        if len(buf) >= 2000:
            pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); buf = []
            FI.log(f'{k + 1}/{len(need)} {(time.time() - t0) / (k + 1) * 1000:.0f} ms/glacier')
if buf:
    pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
FI.log('SCALE DONE', f'{time.time() - t0:.0f}s')

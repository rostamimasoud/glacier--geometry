#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预注册第 16 节细则 3: 事件库中没有 RGI 编号的旧记录, 若其冰川名称与对应到的冰川相符, 或其坐标距对应冰川的 IceBoost 范围 <= 1 km,
该冰川不算 '首次报告'. 输入 prospective/events_2026_raw_mapped.csv (map_events_2026.py 的机械对应), 输出 prospective/events_2026_mapped.csv.
不读任何预测或结果文件.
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

import sys
import numpy as np, pandas as pd
sys.path.insert(0, _code_path('WP7'))
import map_events_2026 as ME

P = ME.P
GENERIC = {'', 'nan', 'unnamed glacier', 'unnamed', 'no information', 'rock glacier'}


def main():
    Mraw = pd.read_csv(f'{P}/events_2026_raw_mapped.csv', dtype={'rgi_id': str})
    E = pd.read_csv(f'{ME.W7}/catalog_v2/events_corrected_v2.csv', low_memory=False)
    x = pd.ExcelFile(f'{ME.DD}/bashkova2026/glacier_breakoff_database.xlsx')
    Bk = pd.concat([x.parse(s) for s in x.sheet_names if s != 'References'], ignore_index=True)
    E['glacier_name'] = Bk.glacier_name.astype(str).str.strip().values
    N = E[E.rgi_id.isna()].copy()
    A = pd.read_csv(f'{ME.DD}/RGI2000-v7.0-G-global-attributes.csv', usecols=['rgi_id', 'o1region', 'glac_name']).set_index('rgi_id')
    out = []
    for _, m in Mraw.iterrows():
        hits = []
        if isinstance(m.rgi_id, str) and m.rgi_id:
            gname = ME.norm(A.glac_name.get(m.rgi_id, ''))
            f = ME.fetch(m.rgi_id, int(A.o1region[m.rgi_id]))
            for _, r in N.iterrows():
                cn = r.glacier_name.lower()
                name_hit = cn not in GENERIC and len(gname) > 2 and (ME.norm(cn) in gname or gname in ME.norm(cn))
                near = False
                if f and pd.notna(r.lon) and pd.notna(r.lat):
                    d0 = 6371 * np.hypot(np.radians(float(r.lat) - m.lat), np.radians(float(r.lon) - m.lon) * np.cos(np.radians(m.lat)))
                    if d0 < 40:
                        inside, d, _ = ME.mask_info(f, float(r.lon), float(r.lat))
                        near = inside or (np.isfinite(d) and d <= 1.0)
                if name_hit or near:
                    hits.append(f'{str(r.event_name).strip()} ({"undated" if pd.isna(r.year_v2) else int(r.year_v2)}; '
                                f'{"name" if name_hit else ""}{"+" if name_hit and near else ""}{"within 1 km" if near else ""})')
        fr = bool(m.first_reported) and not hits
        out.append(dict(m, noid_prior='; '.join(hits), first_reported=fr))
    Mf = pd.DataFrame(out)
    Mf.to_csv(f'{P}/events_2026_mapped.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(Mf[['event_id', 'rgi_id', 'decision', 'glac_name', 'in_units', 'prior_catalogue_events', 'noid_prior', 'first_reported']].to_string(index=False))


if __name__ == '__main__':
    main()

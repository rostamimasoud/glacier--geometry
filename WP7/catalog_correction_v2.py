#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP7 v2.0 事件库修正 (修订计划 v2.0 第 1 节, 研究者 2026-10-13 确认). 只读事件库、RGI 7.0 属性表与研究单元清单, 不读任何预测值或协变量.
规则 (写定于看任何修正后结果之前):
  编号: 从 rgi_v7_id 单元格中提取 RGI2000-v7.0-G-NN-NNNNN (去掉首尾空白、重复的换行编号); 无编号的记录不匹配 (不做空间匹配).
  年份: 数值 year 优先; 为空时依次 (a) 名称中的四位年份; (b) date_min/date_max 中可解析、且不是 1905 年的日期年份;
        (c) Excel 日期格式错误: 1905 年的日期按 Excel 序列号还原 (序列号 = 日期 - 1899-12-30, 例: 1905-05-19 -> 1966).
        同一记录得到多个年份时取最早的可信年份 (1900-2025); 没有可信年份 -> "年份未知的历史事件".
  年份未知的历史事件: 该冰川在训练期与检验期都不进入任何 "首次" 集合 (偏保守).
另做两项只用于敏感性分析的质量标记 (不改变主标签):
  loc_flag: 事件库坐标到所给 RGI 冰川的中心与末端的较近距离 > max(2 km, 冰川最大长度) -> 编号与位置不一致.
  noid_near: 研究单元的中心或末端距任一无编号事件坐标 <= 5 km -> 可能是未匹配的事件冰川.
时间窗 (离散时间风险模型; 冰川处于风险集 = 窗口开始前无任何事件, 且无年份未知的历史事件):
  W1 2000-2004, W2 2005-2009, W3 2010-2015 (训练); TE 2016-2025 (检验). 结局 = 窗口内至少一次事件.
输出 WP7/catalog_v2/: events_corrected_v2.csv (逐记录), correction_log_v2.csv (逐条修正: 原值, 修正值, 依据), labels_v2.csv (逐单元)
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

import re, json, hashlib, datetime as dt
import numpy as np, pandas as pd

DD = _data_path('data_open'); W6 = _data_path('WP6'); OUT = _data_path('WP7/catalog_v2')
XLSX = f'{DD}/bashkova2026/glacier_breakoff_database.xlsx'
XLSX_SHA = '0a5db9d233194edf53caf159dd2cb34cb0be4e1ac926e034f590fee92ef55c61'
WINDOWS = {'W1': (2000, 2004), 'W2': (2005, 2009), 'W3': (2010, 2015), 'TE': (2016, 2025)}
YMIN, YMAX = 1900, 2025
EXCEL0 = dt.datetime(1899, 12, 30)
RID = re.compile(r'RGI2000-v7\.0-G-\d{2}-\d{5}')


def to_date(v):
    """单元格 -> datetime 或 None; 字符串按 日/月/年 解析"""
    if v is None or v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        return pd.Timestamp(v).to_pydatetime()
    if isinstance(v, dt.date):
        return dt.datetime(v.year, v.month, v.day)
    m = re.fullmatch(r'\s*(\d{1,2})/(\d{1,2})/(\d{4})\s*', str(v))
    if m:
        return dt.datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return None


def year_of(r):
    """返回 (年份或 NaN, 依据, 候选说明). 数值 year 为空时收集 (a)(b)(c) 全部可信候选, 取最早 (规则 3: 冲突取最早可信年份)"""
    if pd.notna(pd.to_numeric(r.year, errors='coerce')):
        return float(r.year), 'numeric_year', ''
    cand, note = [], []
    for v in re.findall(r'(?<!\d)(1[89]\d\d|20[0-2]\d)(?!\d)', str(r.event_name)):
        if YMIN <= int(v) <= YMAX:
            cand.append((int(v), 'a_name')); note.append(f'name {v}')
    for c in ('date_min', 'date_max'):
        d = to_date(r[c])
        if d is None:
            continue
        if d.year != 1905:
            if YMIN <= d.year <= YMAX:
                cand.append((d.year, 'b_date')); note.append(f'{c} {d:%Y-%m-%d}')
        else:
            s = (d - EXCEL0).days
            ok = YMIN <= s <= YMAX
            if ok:
                cand.append((s, 'c_excel_serial'))
            note.append(f'{c} {d:%Y-%m-%d} -> Excel serial {s}' + ('' if ok else ' (not credible)'))
    if not cand:
        return np.nan, 'undated', '; '.join(note)
    y = min(v for v, _ in cand)
    basis = '+'.join(sorted({b for v, b in cand if v == y}))
    return float(y), basis, '; '.join(note)


def main():
    assert hashlib.sha256(open(XLSX, 'rb').read()).hexdigest() == XLSX_SHA, 'event database changed'
    import os
    os.makedirs(OUT, exist_ok=True)
    x = pd.ExcelFile(XLSX)
    B = pd.concat([x.parse(s).assign(sheet=s, excel_row=lambda d: np.arange(len(d)) + 2) for s in x.sheet_names if s != 'References'],
                  ignore_index=True)
    A7 = pd.read_csv(f'{DD}/RGI2000-v7.0-G-global-attributes.csv', usecols=['rgi_id', 'cenlon', 'cenlat', 'termlon', 'termlat', 'lmax_m'])
    U = pd.read_csv(f'{W6}/units.csv', usecols=['rgi_id', 'o2region', 'cenlon', 'cenlat', 'termlon', 'termlat'], dtype={'o2region': str})
    S7, SU = set(A7.rgi_id), set(U.rgi_id)

    # ---- 编号 ----
    def clean_id(v):
        if not isinstance(v, str):
            return None
        ids = sorted(set(RID.findall(v)))
        assert len(ids) <= 1, v
        return ids[0] if ids else None
    B['rgi_id_raw'] = B.rgi_v7_id
    B['rgi_id'] = B.rgi_v7_id.map(clean_id)
    B['id_fixed'] = B.rgi_id.notna() & (B.rgi_id != B.rgi_id_raw)
    B['in_rgi7'] = B.rgi_id.isin(S7); B['in_units'] = B.rgi_id.isin(SU)
    assert not (B.rgi_id.notna() & ~B.in_rgi7).any()

    # ---- 年份 ----
    yb = B.apply(year_of, axis=1, result_type='expand'); yb.columns = ['year_v2', 'year_basis', 'year_note']
    B = pd.concat([B, yb], axis=1)
    B['type_norm'] = B.hazard_type.astype(str).str.strip().str.lower()
    B['type_group'] = np.where(B.type_norm == 'glacier detachment', 'detachment', 'avalanche')
    B['eq_trigger'] = B.triggers.astype(str).str.lower().str.contains('earthquake')   # 事件库 triggers 字段 (只作敏感性标记)

    # ---- 位置一致性 (只作敏感性标记) ----
    M = B.merge(A7, on='rgi_id', how='left')
    lat = M.lat.astype(float); lon = M.lon.astype(float)
    dist = lambda lo, la: 6371 * np.hypot(np.radians(lat - la), np.radians(lon - lo) * np.cos(np.radians(lat)))
    B['loc_dist_km'] = np.fmin(dist(M.cenlon, M.cenlat), dist(M.termlon, M.termlat)).values
    B['lmax_km'] = (M.lmax_m / 1000).values
    B['loc_flag'] = (B.loc_dist_km > np.maximum(2.0, B.lmax_km)).fillna(False).astype(bool)

    keep = ['sheet', 'excel_row', 'glacier_id', 'event_name', 'rgi_id_raw', 'rgi_id', 'id_fixed', 'in_rgi7', 'in_units', 'year', 'date_min', 'date_max',
            'year_v2', 'year_basis', 'year_note', 'hazard_type', 'type_norm', 'type_group', 'triggers', 'eq_trigger', 'lon', 'lat', 'loc_dist_km',
            'lmax_km', 'loc_flag']
    E = B[keep].copy()
    E.to_csv(f'{OUT}/events_corrected_v2.csv', index=False)

    # ---- 逐条修正记录 ----
    log = []
    for _, r in E.iterrows():
        tag = f'{r.sheet} row {r.excel_row} | {str(r.event_name).strip()}'
        if r.id_fixed:
            log.append(dict(record=tag, field='rgi_v7_id', original=repr(r.rgi_id_raw), corrected=r.rgi_id,
                            basis='去掉首尾空白/重复的换行编号后与 RGI 7.0 精确匹配'))
        if r.year_basis != 'numeric_year':
            new = 'undated (历史事件, 冰川退出全部首次集合)' if r.year_basis == 'undated' else str(int(r.year_v2))
            names = {'a_name': '(a) 名称年份', 'b_date': '(b) 日期字段年份', 'c_excel_serial': '(c) Excel 序列号还原'}
            basis = '无可信年份 -> 年份未知的历史事件' if r.year_basis == 'undated' else \
                '规则 ' + ' 与 '.join(names[b] for b in r.year_basis.split('+')) + ' (多个候选取最早)'
            log.append(dict(record=tag, field='year', original=f'year=NaN; date_min={r.date_min}; date_max={r.date_max}', corrected=new,
                            basis=basis + (f' [{r.year_note}]' if r.year_note else '')))
        if r.loc_flag:
            log.append(dict(record=tag, field='location (flag only)', original=f'{r.rgi_id}', corrected='主分析不改; 敏感性分析中该冰川退出全部集合',
                            basis=f'事件坐标距该冰川中心/末端 {r.loc_dist_km:.1f} km > max(2 km, 冰川长度 {r.lmax_km:.1f} km)'))
        if pd.isna(r.rgi_id):
            log.append(dict(record=tag, field='rgi_v7_id (unmatched)', original='NaN', corrected='不匹配 (不做空间匹配)',
                            basis='事件库无编号; 敏感性分析中 5 km 内的研究单元退出全部集合'))
    L = pd.DataFrame(log); L.to_csv(f'{OUT}/correction_log_v2.csv', index=False)

    # ---- 逐单元标签 ----
    D = E[E.in_units]
    first = D[D.year_v2.notna()].groupby('rgi_id').year_v2.min()
    undated = set(D[D.year_v2.isna()].rgi_id)
    lab = U[['rgi_id', 'o2region']].copy()
    lab['first_year_v2'] = lab.rgi_id.map(first)
    lab['undated_hist'] = lab.rgi_id.isin(undated).astype(int)
    Es = D[D.year_v2.notna()].sort_values(['year_v2', 'sheet', 'excel_row'], kind='mergesort')
    for w, (a, b) in WINDOWS.items():
        at_risk = (lab.undated_hist == 0) & ~(lab.first_year_v2 < a)
        pos = lab.first_year_v2.between(a, b)
        lab[f'y_{w}'] = np.where(at_risk, pos.astype(float), np.nan)
        fw = Es[Es.year_v2.between(a, b)].drop_duplicates('rgi_id').set_index('rgi_id')
        lab[f'year_{w}'] = np.where(lab[f'y_{w}'] == 1, lab.rgi_id.map(fw.year_v2), np.nan)
        lab[f'type_{w}'] = np.where(lab[f'y_{w}'] == 1, lab.rgi_id.map(fw.type_norm), '')
        lab[f'name_{w}'] = np.where(lab[f'y_{w}'] == 1, lab.rgi_id.map(fw.event_name.astype(str).str.strip()), '')
    # 训练窗阳性冰川的两项敏感性标记: 首次事件由地震触发; RGI 7.0 轮廓日期不早于首次事件年份 (几何可能是事件后的状态)
    trw = lab[['y_W1', 'y_W2', 'y_W3']].eq(1).any(axis=1)
    fe = Es.drop_duplicates('rgi_id', keep='first').set_index('rgi_id')
    eq_first = Es[Es.year_v2 == Es.rgi_id.map(fe.year_v2)].groupby('rgi_id').eq_trigger.any()
    lab['eq_first_train'] = (trw & lab.rgi_id.map(eq_first).fillna(False).astype(bool)).astype(int)
    src = pd.read_csv(f'{W6}/units.csv', usecols=['rgi_id', 'src_date']).set_index('rgi_id').src_date
    src_year = pd.to_datetime(lab.rgi_id.map(src), errors='coerce').dt.year
    lab['outline_after_train'] = (trw & (src_year >= lab.first_year_v2)).astype(int)
    lab['loc_flag'] = lab.rgi_id.isin(set(E[E.loc_flag].rgi_id)).astype(int)
    noid = E[E.rgi_id.isna() & E.lon.notna() & E.lat.notna()]
    near = np.zeros(len(lab), bool)
    for lo, la in zip(noid.lon.astype(float), noid.lat.astype(float)):
        for cx, cy in (('cenlon', 'cenlat'), ('termlon', 'termlat')):
            d = 6371 * np.hypot(np.radians(U[cy].values - la), np.radians(U[cx].values - lo) * np.cos(np.radians(la)))
            near |= d <= 5.0
    lab['noid_near'] = near.astype(int)
    lab.to_csv(f'{OUT}/labels_v2.csv', index=False)

    # ---- 汇总 (只有计数与名单, 不涉及任何预测) ----
    H = pd.read_csv(f'{W6}/cov/history_outcome.csv', usecols=['rgi_id', 'y_train', 'y_test'])
    assert (H.rgi_id.values == lab.rgi_id.values).all()
    ytr2 = np.where(lab[['y_W1', 'y_W2', 'y_W3']].eq(1).any(axis=1), 1.0, np.where(lab.y_W1.notna(), 0.0, np.nan))
    summ = dict(records=len(E), no_id=int(E.rgi_id.isna().sum()), id_fixed=int(E.id_fixed.sum()), undated_records=int((E.year_basis == 'undated').sum()),
                year_basis=E.year_basis.value_counts().to_dict(), loc_flag_records=int(E.loc_flag.sum()),
                units_undated_hist=int(lab.undated_hist.sum()), units_loc_flag=int(lab.loc_flag.sum()), units_noid_near=int(lab.noid_near.sum()),
                train_eq_first=int(lab.eq_first_train.sum()), train_outline_after=int(lab.outline_after_train.sum()))
    for w in WINDOWS:
        summ[f'{w}_at_risk'] = int(lab[f'y_{w}'].notna().sum()); summ[f'{w}_pos'] = int(np.nansum(lab[f'y_{w}']))
    summ['v1_train_pos'] = int(np.nansum(H.y_train)); summ['v2_train_pos'] = int(np.nansum(ytr2))
    summ['v1_test_pos'] = int(np.nansum(H.y_test)); summ['v2_test_pos'] = int(np.nansum(lab.y_TE))
    summ['TE_types'] = lab.loc[lab.y_TE == 1, 'type_TE'].value_counts().to_dict()
    chg = []
    for i in np.where((np.nan_to_num(H.y_train.values, nan=-1) != np.nan_to_num(ytr2, nan=-1)) |
                      (np.nan_to_num(H.y_test.values, nan=-1) != np.nan_to_num(lab.y_TE.values, nan=-1)))[0]:
        chg.append(dict(rgi_id=lab.rgi_id[i], v1_train=H.y_train[i], v2_train=ytr2[i], v1_test=H.y_test[i], v2_test=lab.y_TE[i],
                        v2_first_year=lab.first_year_v2[i], undated=int(lab.undated_hist[i]),
                        names='; '.join(E[E.rgi_id == lab.rgi_id[i]].event_name.astype(str).str.strip())))
    C = pd.DataFrame(chg); C.to_csv(f'{OUT}/label_changes_v1_to_v2.csv', index=False)
    summ['units_with_label_change'] = len(C)
    json.dump(summ, open(f'{OUT}/summary_v2.json', 'w'), indent=1, ensure_ascii=False, default=int)
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=int))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    print(C.to_string())


if __name__ == '__main__':
    main()

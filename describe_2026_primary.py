"""Describe the two source-supported 2026 cases from original frozen predictions.

No formal test: the preregistered minimum is three eligible events.
This specialized reader does not modify the original three-case record.
"""
from pathlib import Path
import json
import os
import pandas as pd

ROOT = Path(os.environ.get('GLACIER_DATA_ROOT', str(Path(__file__).resolve().parent / 'data'))).expanduser().resolve()


def main():
    f = pd.read_csv(ROOT / 'WP7/prospective/pred_frozen_v2.csv')
    f = f.loc[f.had_event_2016_2025 == 0].copy()
    assert len(f) == 132167
    mapped = pd.read_csv(ROOT / 'WP7/prospective/events_2026_mapped.csv')
    cases = mapped[mapped.event_id.isin(['A1_LangtangLirung', 'A3_Suldenferner'])]
    assert len(cases) == 2, 'Expected A1 and A3 in the original mapping table'
    for name in ['B0', 'B2', 'FULL']:
        group = f.groupby('o2region')['p10_' + name]
        f['percentile_' + name] = 100 * (group.rank(method='min') - 1) / group.transform('size')
    out = cases[['event_id', 'rgi_id']].merge(f, on='rgi_id', validate='one_to_one')
    assert len(out) == 2
    cols = ['event_id', 'rgi_id', 'o2region', 'percentile_B0', 'percentile_B2', 'percentile_FULL']
    print(json.dumps({'status': 'descriptive only; n=2, below the three-event minimum',
                      'risk_units': len(f), 'excluded_provisional_case': 'A11',
                      'events': out[cols].to_dict('records')}, indent=2))


if __name__ == '__main__':
    main()

"""Create empty output directories in the chosen data root. Does not fetch data."""
from pathlib import Path
import os

root = Path(os.environ.get('GLACIER_DATA_ROOT', str(Path(__file__).resolve().parent / 'data'))).expanduser().resolve()
for name in ['data_open', 'WP4', 'WP6/cov', 'WP7/catalog_v2', 'WP7/cov',
             'WP7/results_v2', 'WP7/prospective/iceboost_cache']:
    (root / name).mkdir(parents=True, exist_ok=True)
print(root)

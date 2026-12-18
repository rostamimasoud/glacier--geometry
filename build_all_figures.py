"""Regenerate all nine manuscript figure assets from the bundled frozen inputs.

No downloads, model fitting, permutations or changes to source inputs are made.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FIGURES = ['Fig1', 'Fig2', 'ED_Fig1', 'Fig6', 'Fig3', 'Fig4',
           'ED_Fig2', 'ED_Fig4', 'ED_Fig3']
BUILDERS = ['core/scripts/build_Fig1.py', 'core/scripts/build_Fig4.py',
            'statistics/scripts/build_statistics_figures.py',
            'retained/scripts/build_ed_v2.py']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'rendered',
                        help='Destination for PDF/PNG/SVG files and build diagnostics')
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    # Prevent a mistyped destination from mixing generated files with source data.
    if output == ROOT or (ROOT / 'figure_sources') in (output, *output.parents):
        parser.error('Choose rendered/ or another directory outside figure_sources/')
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment['GLACIER_FIGURE_OUTPUT'] = str(output)
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    # Put font discovery caches outside the source tree and remove after the run.
    with tempfile.TemporaryDirectory(prefix='glacier-matplotlib-') as mpl_cache:
        environment['MPLCONFIGDIR'] = mpl_cache
        for builder in BUILDERS:
            print(f'Building {builder}', flush=True)
            subprocess.run([sys.executable, '-B', str(ROOT / 'figure_sources' / builder)],
                           check=True, env=environment, cwd=ROOT)
    artifacts = []
    for name in FIGURES:
        for extension in ('pdf', 'png', 'svg'):
            path = output / f'{name}.{extension}'
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f'Expected figure was not generated: {path.name}')
            artifacts.append({'file': path.name, 'bytes': path.stat().st_size,
                              'sha256': sha(path)})
    versions = {name: importlib.metadata.version(name) for name in
                ('numpy', 'pandas', 'matplotlib', 'tifffile', 'pyproj', 'Pillow')}
    report = {'python': platform.python_version(), 'packages': versions,
              'figure_count': len(FIGURES),
              'fit_or_permutation_runs': 0, 'network_requests': 0,
              'main_figure_asset_order': FIGURES[:6],
              'extended_data_asset_order': FIGURES[6:], 'artifacts': artifacts}
    (output / 'figure_build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Generated {len(artifacts)} figure files in {output}', flush=True)


if __name__ == '__main__':
    main()

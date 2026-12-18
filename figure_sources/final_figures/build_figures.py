"""Render all manuscript figures (Fig1-Fig7, ED_Fig1-ED_Fig3) from the stored inputs in data/ (no model fitting).

  python build_figures.py [--output-dir DIR]

Writes PDF, SVG and PNG (1,200 dpi; Fig5 600 dpi because it is dominated by satellite imagery) plus per-figure source data.
Fig5 also reads the Sentinel-2 crops and frozen 2026 records in ../core/data; Fig1a reads one IceBoost grid there.
Open map inputs (Copernicus GLO-30 DEM windows, RGI 7.0 outlines, Natural Earth) are stored in data/external
(prepare_external_inputs.py downloads them again)."""
from pathlib import Path
import argparse, os, subprocess, sys, time

HERE = Path(__file__).resolve().parent
SCRIPTS = ['fig1_overview.py', 'fig2_main.py', 'fig3_events.py', 'fig4_scaling.py', 'fig5_2026.py', 'fig6_benchmarks.py',
           'fig7_heldout.py', 'edfig_state_sensitivity_synthetic.py']
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--output-dir', default=str(HERE / 'rendered'))
out = Path(ap.parse_args().output_dir).expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, GLACIER_FIGURE_OUTPUT=str(out), PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
for s in SCRIPTS:
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / 'scripts' / s)], cwd=HERE / 'scripts', env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f'{s} failed:\n{r.stderr}')
    print(f'{s}: {r.stdout.strip().splitlines()[-1]} ({time.time() - t0:.0f} s)')
print('written to', out)

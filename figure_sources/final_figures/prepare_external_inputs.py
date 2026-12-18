#!/usr/bin/env python3
"""Download the open map inputs used by the redrawn figures (run once; the figures read only the stored copies).

  python prepare_external_inputs.py            writes data/external/ and data/external/external_inputs.json

Inputs (all anonymous, open licences):
  - Copernicus GLO-30 DEM windows around the 2026 cases (AWS open-data bucket copernicus-dem-30m; COG range reads).
    Notice required by the licence: "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus
    Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved".
  - RGI 7.0 glacier outlines around the same sites (GLIMS web feature service, layers RGI2000-v7.0-G-<region>; CC BY 4.0).
  - Natural Earth 1:50m grey shaded relief with water (GRAY_50M_SR_W) and 1:50m land, coastline and lake polygons
    (public domain).
No statistical model is fitted and no project data are sent anywhere."""
import json, hashlib, io, subprocess, urllib.parse, zipfile, datetime
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'external'; OUT.mkdir(parents=True, exist_ok=True)
DEM_URL = 'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif'
WFS = 'https://www.glims.org/geoserver/ows'

# lon/lat windows (W, S, E, N); they enclose the map panels of Fig. 1a and Fig. 5 with a margin
SITES = {
    'A1_LangtangLirung': {'tile': 'Copernicus_DSM_COG_10_N28_00_E085_00_DEM', 'rgi_layer': '15_south_asia_east',
                          'bbox': (85.40, 28.20, 85.66, 28.36)},
    'A3_Suldenferner':   {'tile': 'Copernicus_DSM_COG_10_N46_00_E010_00_DEM', 'rgi_layer': '11_central_europe',
                          'bbox': (10.48, 46.40, 10.70, 46.54)},
    'A11_MuztaghAta2':   {'tile': 'Copernicus_DSM_COG_10_N38_00_E075_00_DEM', 'rgi_layer': '13_central_asia',
                          'bbox': (74.95, 38.17, 75.25, 38.36)},
    'A9_Humantay':       {'tile': 'Copernicus_DSM_COG_10_S14_00_W073_00_DEM', 'rgi_layer': '16_low_latitudes',
                          'bbox': (-72.66, -13.37, -72.51, -13.26)},
}
NE = {'GRAY_50M_SR_W': 'https://naciscdn.org/naturalearth/50m/raster/GRAY_50M_SR_W.zip',
      'ne_50m_land': 'https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip',
      'ne_50m_coastline': 'https://naciscdn.org/naturalearth/50m/physical/ne_50m_coastline.zip',
      'ne_50m_lakes': 'https://naciscdn.org/naturalearth/50m/physical/ne_50m_lakes.zip'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def curl(url, dest):
    subprocess.run(['curl', '-sS', '--fail', '--retry', '3', '--max-time', '600', '-o', str(dest), url], check=True)


def main():
    rec = {'accessed_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), 'dem': {}, 'rgi7': {}, 'natural_earth': {}}
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_MAX_RETRY='3')
    for site, s in SITES.items():
        url = DEM_URL.format(n=s['tile'])
        with rasterio.Env(**env), rasterio.open('/vsicurl/' + url) as src:
            w = from_bounds(*s['bbox'], transform=src.transform).round_offsets().round_lengths()
            z = src.read(1, window=w).astype('float32'); tr = src.window_transform(w)
            prof = dict(driver='GTiff', height=z.shape[0], width=z.shape[1], count=1, dtype='float32', crs=src.crs, transform=tr,
                        compress='deflate', predictor=3, tiled=False)
        dest = OUT / f'dem_{site}.tif'
        with rasterio.open(dest, 'w', **prof) as dst:
            dst.write(z, 1)
            dst.update_tags(source=url, notice='produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and '
                                               'Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved')
        rec['dem'][site] = {'source': url, 'bbox_lonlat': s['bbox'], 'shape': list(z.shape), 'min_m': float(np.nanmin(z)),
                            'max_m': float(np.nanmax(z)), 'file': f'data/external/{dest.name}', 'sha256': sha(dest)}
        q = {'service': 'WFS', 'version': '1.1.0', 'request': 'GetFeature', 'typeName': f'GLIMS:RGI2000-v7.0-G-{s["rgi_layer"]}_epsg3857',
             'bbox': ','.join(map(str, s['bbox'])) + ',EPSG:4326', 'outputFormat': 'application/json', 'srsName': 'EPSG:4326'}
        gj = OUT / f'rgi7_{site}.geojson'; curl(WFS + '?' + urllib.parse.urlencode(q), gj)
        d = json.loads(gj.read_text())
        keep = ['rgi_id', 'o2region', 'area_km2', 'zmin_m', 'zmax_m', 'slope_deg', 'src_date', 'glac_name']
        d['features'] = sorted(({'type': 'Feature', 'properties': {k: f['properties'].get(k) for k in keep}, 'geometry': f['geometry']}
                                for f in d['features']), key=lambda f: f['properties']['rgi_id'])
        d = {'type': 'FeatureCollection', 'features': d['features']}
        gj.write_text(json.dumps(d, separators=(',', ':')) + '\n')
        rec['rgi7'][site] = {'service': WFS, 'layer': q['typeName'], 'bbox_lonlat': s['bbox'], 'n_outlines': len(d['features']),
                             'file': f'data/external/{gj.name}', 'sha256': sha(gj), 'licence': 'CC BY 4.0 (RGI 7.0 Consortium)'}
        print(site, z.shape, len(d['features']), 'outlines')
    tmp = OUT / '_tmp.zip'
    for name, url in NE.items():
        curl(url, tmp); zf = zipfile.ZipFile(tmp)
        if name.startswith('GRAY'):
            tif = [n for n in zf.namelist() if n.lower().endswith('.tif')][0]
            with rasterio.MemoryFile(zf.read(tif)) as mf, mf.open() as src:
                a = src.read(1)
                # keep 75N-60S at full 1:50m resolution (the maps never show the polar caps)
                r0, r1 = int((90 - 75) / 180 * src.height), int((90 + 60) / 180 * src.height)
                sub = a[r0:r1]
            dest = OUT / 'ne_gray_50m_sr_w_75N_60S.png'
            from PIL import Image
            Image.fromarray(sub).save(dest, optimize=True)
            rec['natural_earth'][name] = {'source': url, 'file': f'data/external/{dest.name}', 'extent_lonlat': [-180, 180, -60, 75],
                                          'shape': list(sub.shape), 'sha256': sha(dest), 'licence': 'public domain (Natural Earth)'}
        else:
            dest_dir = OUT / name; dest_dir.mkdir(exist_ok=True)
            for n in zf.namelist():
                if n.split('.')[-1] in ('shp', 'shx', 'dbf', 'prj', 'cpg'):
                    (dest_dir / Path(n).name).write_bytes(zf.read(n))
            rec['natural_earth'][name] = {'source': url, 'dir': f'data/external/{name}', 'licence': 'public domain (Natural Earth)',
                                          'sha256': {p.name: sha(p) for p in sorted(dest_dir.iterdir())}}
        tmp.unlink()
    (OUT / 'external_inputs.json').write_text(json.dumps(rec, indent=1) + '\n')
    print('written', OUT)


if __name__ == '__main__':
    main()

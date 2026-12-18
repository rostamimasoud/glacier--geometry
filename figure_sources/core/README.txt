CORE FIGURE SOURCES

Fig1 is the monochrome study-design diagram. Fig4 is a retrospective 2026
ranking display with four single-date Sentinel-2 Level-2A true-colour crops
and static reference IceBoost masks. See the root README for printed labels.

Run scripts/build_Fig1.py and scripts/build_Fig4.py; the default output is
rendered/ here. Prefer the package master runner to generate all nine assets.
GLACIER_FIGURE_OUTPUT overrides the destination. Inputs are local and immutable.

The source image values have not been retouched, recoloured or generated.
Native 10-m TCI pixels, bright snow and natural terrain shadows are preserved.
Static IceBoost masks are not outlines extracted from these 2025 scenes.
These panels give pre-event geography, not 2026 footprints or temporal change.
A1's displayed star is the HiRISK source point; the matching/map centre remains
the archived lookup point. The other plus signs mark summit search points.
A11 is provisional and its glacier-ice eligibility remains unconfirmed.
A9 has five eligible candidate assignments; their rank range is not uncertainty
quantified by a confidence interval. Only A1 and A3 enter the descriptive primary
check, below the preregistered three-event testing minimum.

Attribution: Contains modified Copernicus Sentinel data 2025.
Source catalogue: https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a
Official conditions: https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice
Source scenes, dates and URLs: satellite_sources.txt and data/satellite/.
Local projections, extents, markers and masks: Fig4_spatial_provenance.json.
Immutable rasters in data/iceboost_grids/ were originally collected in a cache;
they are source data needed to reproduce the masks, not temporary runtime files.

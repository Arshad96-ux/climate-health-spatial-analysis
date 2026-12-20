[README.md](https://github.com/user-attachments/files/36611135/README.md)
# Dengue Risk Index (DRI), Gorakhpur district

Code for the study:

> Venkatesh U, Ali A, Ahmed A. An integrated GIS and remote sensing framework for district-level dengue risk assessment in northern India: development of a spatial Dengue Risk Index. *Tropical Medicine and Health*. 2026. DOI: [https://doi.org/10.1186/s41182-026-01096-1]

Funded by the Indian Council of Medical Research (ICMR) Small Grant Research Scheme.

The workflow builds an Environmental Suitability Index (ESI), a Hazard Index (HI) and a Vulnerability Index (VI) from remote-sensing and socio-demographic layers on a 30 m grid (EPSG:32644). It combines them into a Dengue Risk Index using AHP weights, then tests the index against 2025 laboratory-confirmed dengue cases in Gorakhpur's 20 blocks.

## Folder structure

```
dengue-risk-index-gorakhpur/
├── python/                 analysis scripts, run in order with run_all.sh
│   └── extra_checks/       early data checks (see below)
└── gee/                    Google Earth Engine scripts
```

## Provenance of the code

| Files | Status |
|---|---|
| `python/*.py` (except the three listed below) | Scripts used for the published analysis, with all later corrections applied (IMD rainfall, WorldPop 2025, 225 cases, LULC codes). File paths were changed to relative paths. |
| `python/worldpop_prepare.py`, `python/swap_rain.py` | Short steps that were run interactively during the analysis, saved here as scripts. |
| `python/figures_reconstructed.py` | Rewritten. The original figure script was not recoverable. Figures follow the published style, but layout details may differ. |
| `gee/01_original_fragments.js` | Original Earth Engine code, but only two fragments survive. |
| `gee/02_reconstructed_environmental_layers.js` | Written later from the paper's methods. **Not** the original script and not yet run in Earth Engine; pixel values and the LULC map will differ from the published layers. |

## Run order

Run from inside the `python/` folder. `bash run_all.sh` runs every step in order and creates the output folders `supp/`, `figs/` and `out/rasters/` next to `python/`.

| # | Script | Purpose |
|---|---|---|
| – | `gridlib.py` | Helper: reads TIFF, TFW, SHP and DBF; UTM conversion; resampling |
| 1 | `build_grid.py` | Rasterises the 20 blocks to a 30 m grid (EPSG:32644) |
| 2 | `resample_all.py` | Resamples all rasters to the common grid |
| 3 | `worldpop_prepare.py` | WorldPop 2025 block totals and block area |
| 4 | `newcases.py` | 2025 dengue cases (225) by block |
| 5 | `imd_rain.py` | IMD 0.25° daily rainfall (NetCDF) to 2025 annual total |
| 6 | `swap_rain.py` | Replaces the initial rainfall layer with IMD rainfall |
| 7 | `rebuild_v3.py` | AHP weights and consistency ratio, 1–5 scoring, ESI, HI, VI, DRI |
| 8 | `analyse_v3.py` | Jenks classes, area table, Table 6 |
| 9 | `stats_v4.py` | Pearson, Spearman, Kendall, OLS, bootstrap, Shapiro–Wilk, Breusch–Pagan, Cook's distance, negative binomial, Moran's I, LM tests |
| 10 | `spmodels_v3.py` | Spatial lag and spatial error models (robustness check) |
| 11 | `sens_v5.py` | Weight sensitivity; June–October rainfall scenario |
| 12 | `suppstats.py` | Zonal statistics, correlations, eta squared |
| 13 | `supp_data.py` | Supplementary Tables S1–S29 as JSON |
| 14 | `export_v3.py` | GeoTIFF export |
| 15 | `fig2.py` | Workflow figure |
| 16 | `figures_reconstructed.py` | Figures 3–7 and S1 |

`extra_checks/` holds the early tests that found the relative humidity layer identical to rainfall and NDBI equal to −NDMI. Run them from inside that folder, before step 6.

## Input files (not included)

Place these in this folder (`dengue-risk-index-gorakhpur/`), next to `python/`:

- `All Variable/`: LST, RH, rainfall, ndvi, ndmi, mndwi, ndbi, LULC, DEM, Slope, Aspect, TWI, `Diatance frm River`, Population, HH_density, `Health Facility` (`.tif` with `.tfw`)
- `dri/`: evs, HI, VI (`.tif` with `.tfw`)
- `blocks/`: `ALL_B.shp` and `ALL_B.dbf`
- `rain/RF25_ind2025_rfp25.nc` (IMD gridded rainfall)
- `gorakhpur_block_wise_population.xlsx`

Folder and file names must match exactly, including the original spelling `Diatance frm River`.

## Testing

Every Python script was run from start to finish on synthetic test data. The AHP weights do not depend on data and match the paper (ESI: 0.463, 0.241, 0.125, 0.098, 0.042, 0.030; DRI: 0.540, 0.163, 0.297; CR = 0.036). Other published results have not been re-run on the original data. The JavaScript files were checked for syntax only.

## Requirements

numpy, scipy, matplotlib, tifffile, imagecodecs, opencv-python, openpyxl (see `requirements.txt` in the repository root).

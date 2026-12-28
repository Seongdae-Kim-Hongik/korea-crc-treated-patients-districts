# Treated colorectal cancer patients across 229 Korean districts, 2011-2024

Analysis code only. No data are included.

## Inputs
All inputs are public aggregate statistics (KOSIS, National Health Insurance Service,
Health Insurance Review and Assessment Service, Korea Community Health Survey and ministries).
- `panel.csv`: one row per district-year with `region_id` (1-229), `sido`, `year`, `year_id`,
  `y_resp` (residents treated, ICD-10 C18-C20), `E_offset` (age-standardised expected number),
  `population` and the covariates named in `model_config.json`.
- `neighbours.graph`: queen-contiguity graph of the 229 districts in INLA format.
- District boundary shapefile and a `sigungu_cd` to `region_id` index (figures only).

## Run
    python 01_descriptive.py panel.csv neighbours.graph out national_totals.csv
    Rscript 02_models.R panel.csv neighbours.graph model_config.json out
    python 03_figures.py out boundaries.shp index.csv national_totals.csv

Requirements: Python 3 (numpy, pandas, scipy, geopandas, matplotlib, pillow), R with INLA and jsonlite.

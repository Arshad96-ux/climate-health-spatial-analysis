#!/bin/bash
# Run from inside the python/ folder. Order matters.
set -e
mkdir -p ../supp ../figs ../out/rasters
for s in build_grid resample_all worldpop_prepare newcases imd_rain swap_rain rebuild_v3 analyse_v3 stats_v4 spmodels_v3 sens_v5 suppstats supp_data export_v3 fig2 figures_reconstructed; do
  echo "=== $s"; python3 $s.py
done

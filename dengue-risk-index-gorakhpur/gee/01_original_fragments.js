// ORIGINAL: the only surviving fragments of the Earth Engine script used for the published layers (1 Oct 2026). Copied as found, except the closing bracket of palette5, which was missing.
// startDate, endDate and aoi were defined in the part of the script that was not preserved.

// ----------------------------------------------------------------------
// A. RAINFALL (CHIRPS) - 30m
// ----------------------------------------------------------------------
var rainfall30m = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
  .filterDate(startDate, endDate)
  .sum()
  .clip(aoi)
  .resample('bilinear')
  .reproject({crs: 'EPSG:4326', scale: 30});

// ---------------------------------------------------------------------------
var palette5 = [
  '#0044bb', // 1: Water (Blue)
  '#d73027', // 2: Built-up (Red)
  '#ffff00', // 3: Agriculture (Yellow)
  '#006400', // 4: Vegetation (Dark Green)
  '#d9b38c'  // 5: Open Space (Light Brown)
];

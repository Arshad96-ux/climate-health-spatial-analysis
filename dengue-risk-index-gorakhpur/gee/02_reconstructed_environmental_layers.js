// RECONSTRUCTED on 19 Dec 2026 from the paper's methods. This is NOT the original script that made the published layers.
// It has not been run in Earth Engine. Do not cite it as the code behind the paper: pixel values, LULC map and
// accuracy will differ. Lines marked ASSUMPTION are choices that the project records do not state.

// ---------- 0. SETTINGS ----------
var aoi = ee.FeatureCollection('users/YOUR_USERNAME/ALL_B');     // upload the block shapefile ALL_B as an asset
var region = aoi.geometry();
var startDate = '2025-01-01', endDate = '2026-01-01';            // end date is exclusive
var pmStart = '2025-10-01', pmEnd = '2026-01-01';                // ASSUMPTION: post-monsoon = Oct-Dec
var CRS = 'EPSG:32644', SEED = 42;                               // ASSUMPTION: seed
Map.centerObject(aoi, 10);

// ---------- 1. LANDSAT-8/9 COLLECTION 2 LEVEL-2 ----------
function prep(img) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(parseInt('11111', 2)).eq(0);         // fill, dilated cloud, cirrus, cloud, cloud shadow
  var sr = img.select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'])
              .multiply(0.0000275).add(-0.2)
              .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  var lst = img.select('ST_B10').multiply(0.00341802).add(149).subtract(273.15).rename('LST');
  return sr.addBands(lst).updateMask(clear).copyProperties(img, ['system:time_start']);
}
function addIndices(img) {
  return img.addBands([
    img.normalizedDifference(['nir', 'red']).rename('NDVI'),
    img.normalizedDifference(['green', 'swir1']).rename('MNDWI'),
    img.normalizedDifference(['swir1', 'nir']).rename('NDBI')    // NDMI = -NDBI, so NDMI was dropped from the paper
  ]);
}
var landsat = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
  .filterBounds(region).filterDate(startDate, endDate)
  .map(prep).map(addIndices);
print('Landsat scenes in 2025', landsat.size());

// ---------- 2. ANNUAL MEAN LAYERS ----------
var annual = landsat.select(['LST', 'NDVI', 'MNDWI', 'NDBI']).mean().clip(region);
Map.addLayer(annual.select('LST'), {min: 23, max: 45, palette: ['blue', 'yellow', 'red']}, 'LST annual mean (C)');
Map.addLayer(annual.select('NDVI'), {min: -0.2, max: 0.8, palette: ['brown', 'white', 'green']}, 'NDVI', false);

// ---------- 3. LULC: RANDOM FOREST, GLC_FCS30D REFERENCE ----------
var bands = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'NDVI', 'MNDWI', 'NDBI'];   // ASSUMPTION: predictors
var postMonsoon = landsat.filterDate(pmStart, pmEnd).select(bands).median().clip(region); // ASSUMPTION: median

// GLC_FCS30D annual maps: band 23 = 2022, the latest year available
var glc = ee.ImageCollection('projects/sat-io/open-datasets/GLC-FCS30D/annual').mosaic().select('b23');
// ASSUMPTION: grouping of GLC classes into the paper's five classes (codes confirmed: 1 water ... 5 open space)
var from = [210, 190, 10, 11, 12, 20, 51, 52, 61, 62, 71, 72, 81, 82, 91, 92, 120, 121, 122, 130, 150, 152, 153, 200, 201, 202];
var to   = [  1,   2,  3,  3,  3,  3,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,   4,   4,   4,   4,   5,   5,   5,   5,   5,   5];
var reference = glc.remap(from, to).rename('class').toInt();

var samples = postMonsoon.addBands(reference).stratifiedSample({
  numPoints: 1000, classBand: 'class', region: region, scale: 30,   // ASSUMPTION: 1,000 points per class
  seed: SEED, projection: CRS, geometries: true
}).randomColumn('random', SEED);
var training = samples.filter(ee.Filter.lt('random', 0.7));         // 70% training, 30% hold-out
var testing  = samples.filter(ee.Filter.gte('random', 0.7));

var rf = ee.Classifier.smileRandomForest({numberOfTrees: 200, seed: SEED})   // ASSUMPTION: 200 trees
  .train({features: training, classProperty: 'class', inputProperties: bands});
var lulc = postMonsoon.classify(rf).rename('LULC').toByte();

var palette5 = ['#0044bb', '#d73027', '#ffff00', '#006400', '#d9b38c']; // water, built-up, agriculture, vegetation, open
Map.addLayer(lulc, {min: 1, max: 5, palette: palette5}, 'LULC');

// ---------- 4. ACCURACY (rows = reference, columns = classified) ----------
var cm = testing.classify(rf).errorMatrix('class', 'classification', [1, 2, 3, 4, 5]);
print('Confusion matrix', cm);
print('Overall accuracy', cm.accuracy(), 'Kappa', cm.kappa());     // published run: 78.91 %, 0.736 (n = 1,498)
print('Producer accuracy', cm.producersAccuracy(), 'User accuracy', cm.consumersAccuracy());

// ---------- 5. CHIRPS RAINFALL (comparison only; the paper uses IMD 0.25 degree data) ----------
// resample() is applied to each daily image before sum(), because a summed image loses its native projection.
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').filterDate(startDate, endDate)
  .map(function (i) { return i.resample('bilinear'); }).sum().rename('rain_mm').clip(region);

// ---------- 6. EXPORT (30 m, UTM 44N) ----------
function save(img, name) {
  Export.image.toDrive({image: img, description: name, fileNamePrefix: name, folder: 'DRI_GEE',
    region: region, scale: 30, crs: CRS, maxPixels: 1e10});
}
save(annual.select('LST').toFloat(), 'LST');
save(annual.select('NDVI').toFloat(), 'ndvi');
save(annual.select('MNDWI').toFloat(), 'mndwi');
save(annual.select('NDBI').toFloat(), 'ndbi');
save(lulc, 'LULC');
save(chirps.toFloat(), 'CHIRPS_2025_total');

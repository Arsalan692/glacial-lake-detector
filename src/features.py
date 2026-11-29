"""Builds the feature stack in Google Earth Engine.

One function, `feature_stack()`, turns an area + date range into a single image
whose bands are, in this order:

    the 14 features in config.ALL_FEATURES   (what the models learn from)
    label        1 = lake, 0 = not lake      (the answer key, HKH-PK-2020)
    sample_type  0-4, see config.SAMPLE_TYPES (lake / shadow / ice_snow / river / other)
    block_id     which 20 km block the pixel is in (for honest, spatial testing)
    x, y         pixel centre in metres, config.CRS

Everyone uses this same function: pixel sampling (notebook 02), test tiles
(notebook 03) and the lake-change maps (notebook 08). That is what makes the
comparison fair.

Missing values are NOT filled here. If a pixel was cloudy on every date, or has
no radar image, its band stays empty (masked). Notebook 04 handles those, which
is the "missing values" part of the course requirements.

Usage in Colab:
    import sys; sys.path.append("/content/glacial-lake-detector")
    from src import features as F
    F.init("your-cloud-project")
    img = F.feature_stack("hunza", *F.season_dates(2020))
"""

import ee
import numpy as np

from src import config


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def init(project=None):
    """Log in to Earth Engine (opens a sign-in link the first time)."""
    project = project or config.GEE_PROJECT
    if project is None:
        raise ValueError("Set config.GEE_PROJECT or pass your Cloud project id.")
    try:
        ee.Initialize(project=project)
    except Exception as err:
        # Only a missing login is fixed by signing in; a wrong project id must
        # show its real error instead of an endless sign-in loop.
        text = str(err).lower()
        if not any(word in text for word in ("authenticate", "credential", "authorize")):
            raise
        ee.Authenticate()
        ee.Initialize(project=project)


def season_dates(year):
    """Start and end date of the Aug-Oct season for one year (end is exclusive)."""
    start_md, end_md = config.SEASON
    return f"{year}-{start_md}", f"{year}-{end_md}"


def get_region(name):
    """Full geometry of a study area from config.AREAS.

    An area is either {"hybas_level": 7 or 9, "ids": [...]} (union of HydroSHEDS
    basins), an asset id string, or a GeoJSON-like dict.
    """
    if name not in config.AREAS:
        raise KeyError(f"Unknown area '{name}'. Choose from {list(config.AREAS)}.")
    geom = config.AREAS[name]["geometry"]
    if geom is None:
        raise ValueError(f"Area '{name}' has no geometry yet: fill it in config.AREAS.")
    if isinstance(geom, dict) and "hybas_level" in geom:
        basins = (ee.FeatureCollection(config.HYBAS_COLLECTION.format(level=geom["hybas_level"]))
                  .filter(ee.Filter.inList("HYBAS_ID", geom["ids"])))
        return basins.geometry().dissolve(maxError=10)
    if isinstance(geom, str):  # an asset id of a FeatureCollection
        return ee.FeatureCollection(geom).geometry()
    return ee.Geometry(geom)


def train_region():
    """All training areas together (Hunza + east Gilgit)."""
    parts = [ee.Feature(get_region(a)) for a in config.TRAIN_AREAS]
    return ee.FeatureCollection(parts).geometry().dissolve(maxError=10)


def scoring_region(name):
    """Area used for sampling, tiles and scores.

    Training areas are used whole. Test areas lose a strip of BORDER_GAP_M
    next to any training area, so no test pixel sits right beside training land.
    """
    region = get_region(name)
    if config.AREAS[name]["role"] == "train":
        return region
    gap = train_region().buffer(config.BORDER_GAP_M, maxError=100)
    return region.difference(gap, maxError=10)


def glacier_zone(region):
    """1 where a pixel is within ZONE_BUFFER_M of a GLIMS glacier, else 0.

    The same rule decides which tiles exist and where pixels are sampled, so
    the models learn from the same kind of land they are scored on. It does
    not use the lake labels, so it does not peek at the answer key.
    """
    glaciers = ee.FeatureCollection(config.GLACIERS).filterBounds(_region(region))
    painted = ee.Image(0).paint(glaciers, 1).reproject(config.CRS, None, 100)
    return (painted.focalMax(config.ZONE_BUFFER_M, "circle", "meters")
            .rename("zone").toByte())


def get_labels():
    """The 8,808 hand-drawn lakes (HKH-PK-2020), uploaded as a GEE asset."""
    if config.LABELS_ASSET is None:
        raise ValueError("Upload HKH-PK-2020 to GEE and set config.LABELS_ASSET.")
    return ee.FeatureCollection(config.LABELS_ASSET)


def _region(region):
    """Accept an area name or an ee.Geometry."""
    return get_region(region) if isinstance(region, str) else region


# ---------------------------------------------------------------------------
# Sentinel-2: optical bands + water/vegetation indices
# ---------------------------------------------------------------------------
def _s2_collection(region, start, end):
    """Sentinel-2 images with cloudy pixels removed (s2cloudless)."""
    s2 = (ee.ImageCollection(config.S2_COLLECTION)
          .filterBounds(region)
          .filterDate(start, end)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.S2_MAX_SCENE_CLOUD)))
    clouds = (ee.ImageCollection(config.S2_CLOUD_COLLECTION)
              .filterBounds(region)
              .filterDate(start, end))
    joined = ee.Join.saveFirst("cloud").apply(
        primary=s2,
        secondary=clouds,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"),
    )

    def mask_clouds(img):
        img = ee.Image(img)
        prob = ee.Image(img.get("cloud")).select("probability")
        return img.updateMask(prob.lt(config.CLOUD_PROB_MAX))

    return ee.ImageCollection(joined).map(mask_clouds)


def s2_features(region, start, end):
    """Median cloud-free reflectance (0-1) + NDWI, MNDWI, NDVI."""
    region = _region(region)
    bands = ["B2", "B3", "B4", "B8", "B11", "B12"]
    img = _s2_collection(region, start, end).select(bands).median().divide(10000)
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")    # water vs land
    mndwi = img.normalizedDifference(["B3", "B11"]).rename("MNDWI")  # water, using SWIR (better for murky water)
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")     # vegetation
    return img.addBands([ndwi, mndwi, ndvi]).select(config.OPTICAL)


def sun_angles(region, start, end):
    """Average sun azimuth and elevation of the images used (for hillshade)."""
    s2 = (ee.ImageCollection(config.S2_COLLECTION)
          .filterBounds(_region(region))
          .filterDate(start, end))
    azimuth = s2.aggregate_mean("MEAN_SOLAR_AZIMUTH_ANGLE")
    elevation = ee.Number(90).subtract(s2.aggregate_mean("MEAN_SOLAR_ZENITH_ANGLE"))
    return azimuth, elevation


# ---------------------------------------------------------------------------
# Elevation: height, slope, shadow clue
# ---------------------------------------------------------------------------
def dem_features(region, start, end):
    """Elevation (m), slope (degrees) and hillshade (0-255, low = shadow)."""
    region = _region(region)
    col = ee.ImageCollection(config.DEM_COLLECTION).filterBounds(region).select("DEM")
    # mosaic() forgets the projection; slope needs it, so put it back.
    # Bilinear resampling: the DEM is 30 m, so plain 10 m pixels give blocky slopes.
    dem = (col.mosaic().setDefaultProjection(col.first().projection())
           .resample("bilinear").rename("elevation"))
    slope = ee.Terrain.slope(dem).rename("slope")
    azimuth, elevation = sun_angles(region, start, end)
    hillshade = ee.Terrain.hillshade(dem, azimuth, elevation).rename("hillshade")
    return ee.Image.cat([dem, slope, hillshade]).toFloat()


# ---------------------------------------------------------------------------
# Sentinel-1: radar (already in decibels in GEE)
# ---------------------------------------------------------------------------
def s1_features(region, start, end):
    """Median VV and VH backscatter in dB. Calm water is very dark."""
    s1 = (ee.ImageCollection(config.S1_COLLECTION)
          .filterBounds(_region(region))
          .filterDate(start, end)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(config.RADAR))
    return s1.median()


# ---------------------------------------------------------------------------
# Answer key, hard-negative types and spatial blocks
# ---------------------------------------------------------------------------
def label_image(labels=None):
    """1 inside a hand-drawn lake, 0 everywhere else."""
    if labels is None:
        labels = get_labels()
    return ee.Image(0).paint(labels, 1).rename("label").toByte()


def sample_type_image(features, label, region):
    """Tags every pixel so sampling can include tricky non-lakes on purpose.

    0 other, 1 lake, 2 shadow, 3 ice/snow, 4 river (see config.SAMPLE_TYPES).
    Later rules overwrite earlier ones, so a lake is always 'lake'.
    'river' = water in the JRC map that is NOT within LAKE_EDGE_BUFFER_M of a
    labelled lake. Without that gap, the 30 m JRC map would put a ring of
    'river' around every real lake, and the "fair" score (which leaves river
    pixels out) would hide the models' mistakes at lake edges.
    """
    glaciers = ee.Image(0).paint(
        ee.FeatureCollection(config.GLACIERS).filterBounds(_region(region)), 1)
    snow_like = (features.select("MNDWI").gt(config.SNOW_MNDWI_MIN)
                 .And(features.select("B8").gt(config.SNOW_NIR_MIN)))
    ice_snow = glaciers.Or(snow_like)
    shadow = features.select("hillshade").lt(config.SHADOW_HILLSHADE_MAX)
    near_lake = (label.reproject(config.CRS, None, config.SCALE_M)
                 .focalMax(config.LAKE_EDGE_BUFFER_M, "circle", "meters"))
    river = (ee.Image(config.JRC_WATER).select("occurrence")
             .unmask(0).gte(config.RIVER_OCCURRENCE_MIN)
             .And(near_lake.Not()))

    kind = ee.Image(0)
    kind = kind.where(shadow, 2)
    kind = kind.where(ice_snow, 3)
    kind = kind.where(river, 4)
    kind = kind.where(label.eq(1), 1)
    return kind.rename("sample_type").toByte()


def block_image():
    """Block id and pixel coordinates in metres (config.CRS).

    block_id = column * 10000 + row of the BLOCK_SIZE_M grid, so it is unique and the
    same for every person and every run. Folds are given to blocks later,
    in Python, with assign_folds().
    """
    xy = ee.Image.pixelCoordinates(ee.Projection(config.CRS))
    bx = xy.select("x").divide(config.BLOCK_SIZE_M).floor()
    by = xy.select("y").divide(config.BLOCK_SIZE_M).floor()
    block_id = bx.multiply(10000).add(by).toInt32().rename("block_id")
    return ee.Image.cat([block_id, xy.toFloat()])


# ---------------------------------------------------------------------------
# The main function
# ---------------------------------------------------------------------------
def feature_stack(region, start, end, with_labels=True, labels=None):
    """All features (+ label, sample_type, block_id, x, y) for one area and season.

    region: an area name from config.AREAS ("hunza", ...) or an ee.Geometry.
            An area name is turned into scoring_region(name): test areas
            already have the border gap removed.
    with_labels: False for years without labels (2019/2025 change maps).
    The image is clipped to the area; use glacier_zone() to keep only the
    glacier zone (tiles and sampling do this).
    """
    geom = scoring_region(region) if isinstance(region, str) else region
    feats = ee.Image.cat([
        s2_features(geom, start, end),
        dem_features(geom, start, end),
        s1_features(geom, start, end),
    ]).select(config.ALL_FEATURES).toFloat()

    stack = feats
    if with_labels:
        label = label_image(labels)
        stack = stack.addBands([label, sample_type_image(feats, label, geom)])
    return stack.addBands(block_image()).clip(geom)


# ---------------------------------------------------------------------------
# Checks and helpers for the notebooks
# ---------------------------------------------------------------------------
def count_images(region, start, end):
    """How many images exist (IMPLEMENTATION_PLAN.md 5.1). Call .getInfo() on the result."""
    geom = _region(region)
    s2_all = (ee.ImageCollection(config.S2_COLLECTION)
              .filterBounds(geom).filterDate(start, end))
    return ee.Dictionary({
        "s2_all": s2_all.size(),
        "s2_usable": s2_all.filter(
            ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.S2_MAX_SCENE_CLOUD)).size(),
        "s2_cloud_prob": ee.ImageCollection(config.S2_CLOUD_COLLECTION)
                         .filterBounds(geom).filterDate(start, end).size(),
        "s1": ee.ImageCollection(config.S1_COLLECTION)
              .filterBounds(geom).filterDate(start, end).size(),
    })


def load_fold_table(path=None):
    """The shared, balanced block -> fold table (src/block_folds.csv) as a dict.

    Made once from the pixel table so every fold gets about the same number of
    lake pixels (see src/make_block_folds.py). Returns {} if the file is missing.
    """
    path = path or config.FOLD_TABLE
    try:
        with open(path, encoding="utf-8") as f:
            rows = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    except FileNotFoundError:
        return {}
    return {int(b): int(k) for b, k in (r.split(",") for r in rows[1:])}


def assign_folds(block_ids, n_folds=None, seed=None, use_table=True):
    """Give every block a fold number 0..n_folds-1 (pure Python, no GEE).

    1. Blocks listed in the shared fold table (src/block_folds.csv) get their
       balanced fold from it.
    2. Any other block gets a fold from a fixed hash of its own id and the seed.
    Either way, a block's fold never depends on which other blocks are in the
    list, so the pixel table (Ibad) and the tile index (Arsalan) always put the
    same block in the same fold. Returns an array, one fold per input row.
    """
    n_folds = n_folds or config.N_FOLDS
    seed = config.SEED if seed is None else seed
    block_ids = np.asarray(block_ids, dtype=np.int64)
    table = load_fold_table() if use_table else {}
    fold_of = {b: table.get(int(b), int(np.random.default_rng([seed, int(b)]).integers(n_folds)))
               for b in np.unique(block_ids)}
    return np.array([fold_of[b] for b in block_ids])

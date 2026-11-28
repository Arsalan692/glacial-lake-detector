"""Shared settings for the whole project.

Both team members import from here so that every model sees the same areas,
dates, features and test splits. Change a value only after telling the other
person (see PLAN.md, section 3).
"""

# ---------------------------------------------------------------------------
# Earth Engine
# ---------------------------------------------------------------------------
GEE_PROJECT = None          # TODO (Day 1): your Google Cloud project id
LABELS_ASSET = None         # TODO (Day 1): GEE asset id of the uploaded HKH-PK-2020 lakes

# ---------------------------------------------------------------------------
# Study areas
# TODO (Day 1, Ibad): replace None with ee.Geometry polygons or asset ids.
# ---------------------------------------------------------------------------
AREAS = {
    "hunza":   {"range": "karakoram", "role": "train",     "geometry": None},
    "gilgit":  {"range": "karakoram", "role": "train",     "geometry": None},
    "shigar":  {"range": "karakoram", "role": "test_same", "geometry": None},  # Exam A, unseen area
    "chitral": {"range": "hindukush", "role": "test_new",  "geometry": None},  # Exam B
}

# ---------------------------------------------------------------------------
# Dates (labels are from September 2020)
# ---------------------------------------------------------------------------
TRAIN_START, TRAIN_END = "2020-08-01", "2020-10-31"
CHANGE_YEARS = (2016, 2025)   # first year may become 2019: see PLAN.md risk 1
SEASON = ("08-01", "10-31")   # month-day window used for every year

# ---------------------------------------------------------------------------
# Image settings
# ---------------------------------------------------------------------------
SCALE_M = 10
CRS = "EPSG:32643"            # UTM 43N, one projection for all areas
CLOUD_PROB_MAX = 40           # s2cloudless probability threshold
TILE_SIZE = 256               # test-tile size in pixels (also used by the U-Net later)

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
S2_CLOUD_COLLECTION = "COPERNICUS/S2_CLOUD_PROBABILITY"
S1_COLLECTION = "COPERNICUS/S1_GRD"
DEM_COLLECTION = "COPERNICUS/DEM/GLO30"
GLACIERS = "GLIMS/current"

# ---------------------------------------------------------------------------
# Features and ablation sets (order matters: tiles are stacked in this order)
# ---------------------------------------------------------------------------
OPTICAL = ["B2", "B3", "B4", "B8", "B11", "B12", "NDWI", "MNDWI", "NDVI"]
DEM = ["elevation", "slope", "hillshade"]
RADAR = ["VV", "VH"]
ALL_FEATURES = OPTICAL + DEM + RADAR

FEATURE_SETS = {
    "optical": OPTICAL,
    "optical+dem": OPTICAL + DEM,
    "optical+dem+radar": ALL_FEATURES,
}

# ---------------------------------------------------------------------------
# Honest testing: spatial blocks, never random pixels
# ---------------------------------------------------------------------------
BLOCK_SIZE_M = 5000
N_FOLDS = 5
SEED = 42
N_PIXELS = 30000              # pixel table size, half lake / half not lake

# ---------------------------------------------------------------------------
# Prediction format shared by every model (PLAN.md section 3.4)
# outputs/predictions/<model>/<area>/<tile_id>.tif
# ---------------------------------------------------------------------------
MODELS = ["logreg", "otsu", "rf", "xgb", "lgbm", "svm"]
MODELS_LATER = ["unet"]       # deep-learning extension, only after the core work (PLAN.md section 9)
PRED_DIR = "outputs/predictions"
LAKE_SIZE_BINS_M2 = [0, 5400, 20000, 100000, float("inf")]  # tiny, small, medium, large

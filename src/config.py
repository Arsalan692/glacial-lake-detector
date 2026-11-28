"""Shared settings for the whole project.

Both team members import from here so that every model sees the same areas,
dates, features and test splits. Change a value only after telling the other
person (see IMPLEMENTATION_PLAN.md, section 3).
"""

import os

# ---------------------------------------------------------------------------
# Earth Engine
# ---------------------------------------------------------------------------
# Each person runs Earth Engine under their OWN registered Cloud project.
# Set it once per Colab session:  os.environ["GEE_PROJECT"] = "glacial-lake-ibad"
# (Ibad: glacial-lake-ibad · Arsalan: glacial-lake-detector)
GEE_PROJECT = os.environ.get("GEE_PROJECT")

# HKH-PK-2020 lakes (8,808), uploaded by Arsalan, shared with Ibad (Writer).
LABELS_ASSET = "projects/glacial-lake-detector/assets/hkh_pk_2020_lakes"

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
CHANGE_YEARS = (2016, 2025)   # first year may become 2019: decided in notebook 01 (IMPLEMENTATION_PLAN.md 5.1)
SEASON = ("08-01", "10-31")   # month-day window used for every year

# ---------------------------------------------------------------------------
# Image settings
# ---------------------------------------------------------------------------
SCALE_M = 10
CRS = "EPSG:32643"            # UTM 43N, one projection for all areas
CLOUD_PROB_MAX = 40           # s2cloudless probability threshold
TILE_SIZE = 256               # tile size in pixels (2,560 m at 10 m)

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
S2_CLOUD_COLLECTION = "COPERNICUS/S2_CLOUD_PROBABILITY"
S1_COLLECTION = "COPERNICUS/S1_GRD"
DEM_COLLECTION = "COPERNICUS/DEM/GLO30"
GLACIERS = "GLIMS/current"
JRC_WATER = "JRC/GSW1_4/GlobalSurfaceWater"   # used only to find river pixels for hard negatives
S2_MAX_SCENE_CLOUD = 60       # drop whole scenes that are more cloudy than this (%)

# Hard-negative types for the pixel table (IMPLEMENTATION_PLAN.md section 3.6)
SAMPLE_TYPES = {0: "other", 1: "lake", 2: "shadow", 3: "ice_snow", 4: "river"}
SHADOW_HILLSHADE_MAX = 60     # hillshade 0-255; below this = deep shadow
SNOW_MNDWI_MIN = 0.4          # snow/ice is bright in green, dark in SWIR ...
SNOW_NIR_MIN = 0.15           # ... but, unlike water, bright in near-infrared
RIVER_OCCURRENCE_MIN = 30     # JRC water occurrence (%) outside labelled lakes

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
BLOCK_SIZE_M = 5120           # = 2 x 2 tiles, so every tile sits in exactly one block
N_FOLDS = 5
SEED = 42
N_PIXELS = 30000              # pixel table size, half lake / half not lake

# ---------------------------------------------------------------------------
# Shared Google Drive folder (IMPLEMENTATION_PLAN.md section 3.5)
# Owner: k230517@nu.edu.pk, shared as Editor with the team.
# In Colab: from google.colab import drive; drive.mount("/content/drive")
# Team members first right-click the shared folder → "Organize → Add shortcut"
# → My Drive, so it appears at the same path for everyone.
# All data paths are built from DRIVE_ROOT; override with an env variable if needed.
# ---------------------------------------------------------------------------
DRIVE_ROOT = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/glacial-lake-data")
LABELS_DIR = f"{DRIVE_ROOT}/labels"
CSV_DIR = f"{DRIVE_ROOT}/csv"
TILES_DIR = f"{DRIVE_ROOT}/tiles"          # tiles/<year>/<area>/<tile_id>.tif
MODELS_DIR = f"{DRIVE_ROOT}/models"
STATS_DIR = f"{DRIVE_ROOT}/stats"

# ---------------------------------------------------------------------------
# Prediction format shared by every model (IMPLEMENTATION_PLAN.md section 3.8)
# <PRED_DIR>/<model>/<area>/<tile_id>.tif
# ---------------------------------------------------------------------------
MODELS = ["logreg", "otsu", "rf", "xgb", "lgbm", "svm", "unet"]
PRED_DIR = f"{DRIVE_ROOT}/predictions"
LAKE_SIZE_BINS_M2 = [0, 5400, 20000, 100000, float("inf")]  # tiny, small, medium, large

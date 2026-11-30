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
# Study areas: whole river (sub-)basins from HydroSHEDS, LOCKED 29 Nov 2026.
# Each area = the union of the listed basins (WWF/HydroSHEDS/v1/Basins/hybas_<level>).
# Named valleys, not hand-drawn shapes, so anyone can rebuild them exactly.
# Checked in GEE on 29 Nov from exactly these IDs; each lake counted once, by its centre point.
#                                                  whole area               after border gap
#   hunza        Hunza basin (Karakoram)           1,717 lakes, 13,748 km²  (train: no gap)
#   gilgit_east  Ishkoman + lower Gilgit             401 lakes,  5,377 km²  (train: no gap)
#                (Karakoram's western margin; not "pure" Karakoram)
#   shigar       Shigar basin (Karakoram)          1,726 lakes,  7,040 km²  1,711 lakes, 6,521 km²
#   chitral      Chitral above Chitral town        532 lakes, 13,356 km²     526 lakes, 13,066 km²
#                (Hindu Kush)
#   gilgit_west  Ghizer above Gupis: Yasin,          546 lakes,  7,406 km²    479 lakes, 6,809 km²
#                Phander, Shandur (Hindu Raj, borders Chitral; NEVER trained on)
# Training total: 2,118 lakes. Chitral touches gilgit_east at Karambar/Broghil, so it is trimmed too.
# Test areas lose a BORDER_GAP_M strip next to training areas (features.scoring_region).
# ---------------------------------------------------------------------------
AREAS = {
    "hunza": {
        "range": "karakoram", "role": "train",
        "geometry": {"hybas_level": 7, "ids": [
            4070559840, 4070559940, 4070566890, 4070566900,
            4070572760, 4070573010, 4070585600]},
    },
    "gilgit_east": {
        "range": "karakoram_margin", "role": "train",
        "geometry": {"hybas_level": 9, "ids": [
            4090562130, 4090562500, 4090566070, 4090566450, 4090567300,
            4090567310, 4090569530, 4090569700, 4090573790, 4090575700,
            4090575890, 4090578780, 4090578910, 4090579540, 4090579600,
            4090579610, 4090579750, 4090585040, 4090585230, 4090585590]},
    },
    "shigar": {   # Exam A: same range, unseen valley
        "range": "karakoram", "role": "test_same",
        "geometry": {"hybas_level": 7, "ids": [4070603660]},
    },
    "chitral": {  # Exam B: different range
        "range": "hindukush", "role": "test_new",
        "geometry": {"hybas_level": 7, "ids": [
            4070575240, 4070575490, 4070584490, 4070584590,
            4070585830, 4070586020, 4070594820]},
    },
    "gilgit_west": {  # middle test: next to the training area, but a different range
        "range": "hindu_raj", "role": "test_mid",
        "geometry": {"hybas_level": 9, "ids": [
            4090566060, 4090566250, 4090568200, 4090568210, 4090568640,
            4090568760, 4090570560, 4090570570, 4090573980, 4090574450,
            4090574610, 4090575070, 4090575250, 4090575570, 4090575580,
            4090576270, 4090576420, 4090576520, 4090576680, 4090576690,
            4090576850, 4090576990, 4090577100, 4090577200, 4090577390,
            4090577570, 4090577740, 4090579260, 4090579270, 4090580620,
            4090580790, 4090582520, 4090582530, 4090583070, 4090583250]},
    },
}
TRAIN_AREAS = [k for k, v in AREAS.items() if v["role"] == "train"]
TEST_AREAS = [k for k, v in AREAS.items() if v["role"] != "train"]
HYBAS_COLLECTION = "WWF/HydroSHEDS/v1/Basins/hybas_{level}"
BORDER_GAP_M = 5120           # test pixels/tiles closer than this to a training area are dropped
ZONE_BUFFER_M = 2000          # we work only within this distance of a GLIMS glacier (same rule everywhere)

# ---------------------------------------------------------------------------
# Dates (labels are from September 2020)
# ---------------------------------------------------------------------------
# Earth Engine's filterDate end is EXCLUSIVE, so "11-01" means "up to and including 31 Oct".
SEASON = ("08-01", "11-01")   # month-day window used for every year: Aug, Sep, Oct
TRAIN_YEAR = 2020             # use features.season_dates(TRAIN_YEAR)
CHANGE_YEARS = (2019, 2025)   # Sentinel-2 SR is thin over Pakistan before 2019; notebook 01 confirms (plan 5.1)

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
LAKE_EDGE_BUFFER_M = 50       # JRC is 30 m: pixels this close to a labelled lake are NOT tagged river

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
BLOCK_SIZE_M = 20480          # = 8 x 8 tiles; big blocks so neighbouring land rarely sits in different folds
N_FOLDS = 5
SEED = 42
# Balanced block -> fold table (made 29 Nov from the pixel table; see src/make_block_folds.py)
FOLD_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "block_folds.csv")
N_PIXELS = 30000              # pixel table size, half lake / half not lake

# ---------------------------------------------------------------------------
# Shared Google Drive folder (IMPLEMENTATION_PLAN.md section 3.5)
# Lives in Ibad's Gmail Drive (same account as his Earth Engine), shared as Editor with the team.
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


def pred_folder(model):
    """Folder name of a model's predictions. The ML models were predicted again on 30 Nov with the finer
    cut-off search; "<model>" without _v2 is the first try (cut-off could not exceed 0.995): not used."""
    return model if model == "unet" else f"{model}_v2"
LAKE_SIZE_BINS_M2 = [0, 5400, 20000, 100000, float("inf")]  # tiny, small, medium, large

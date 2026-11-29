# Glacial Lake Detector

Do glacial-lake classifiers trained in the Karakoram still work in the Hindu Kush? We map glacial lakes in northern Pakistan with Sentinel-1/2 and elevation data in Google Earth Engine, compare four tuned machine-learning models with a U-Net, test them on mountains they never saw, and measure lake growth up to 2025.

- **Implementation plan (who does what, how, which files):** [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
- **Team brief:** [docs/Glacial_Lake_Team_Brief.pdf](docs/Glacial_Lake_Team_Brief.pdf)
- **Literature search log:** [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)
- **Shared settings:** [src/config.py](src/config.py)

## Data
- Lake labels: HKH-PK-2020, A. Basit and M. A. Siddique, Zenodo, 2025, doi: [10.5281/zenodo.15476013](https://doi.org/10.5281/zenodo.15476013) (CC BY 4.0). Not stored in this repo.
- Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED`), Sentinel-1 (`COPERNICUS/S1_GRD`), Copernicus DEM (`COPERNICUS/DEM/GLO30`) in Google Earth Engine.

## Team
Ibad Ur Rehman, Arsalan, Muhammad Yousuf

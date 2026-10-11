from pathlib import Path

APP_NAME = "HeatSense AI"
APP_TAGLINE = "AI-powered heatwave intelligence from IMD gridded temperature data"

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

IMD_TMAX_ENDPOINT = "https://imdpune.gov.in/cmpg/Griddata/maxtemp.php"
IMD_ARCHIVE_PAGE = "https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html"
IMD_HOME = "https://imdpune.gov.in/lrfindex.php"

GRID_LAT_START = 7.5
GRID_LON_START = 67.5
GRID_STEP = 1.0
GRID_SIZE = 31
IMD_MISSING_TMAX = 99.9

# Coordinates are used only to select the nearest 1° IMD grid point.
CITY_PRESETS = {
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "terrain": "coastal"},
    "Pune": {"lat": 18.5204, "lon": 73.8567, "terrain": "plains"},
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "terrain": "plains"},
    "Ahmedabad": {"lat": 23.0225, "lon": 72.5714, "terrain": "plains"},
    "Jaipur": {"lat": 26.9124, "lon": 75.7873, "terrain": "plains"},
    "Nagpur": {"lat": 21.1458, "lon": 79.0882, "terrain": "plains"},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "terrain": "plains"},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "terrain": "plains"},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "terrain": "coastal"},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "terrain": "coastal"},
    "Bhubaneswar": {"lat": 20.2961, "lon": 85.8245, "terrain": "coastal"},
    "Lucknow": {"lat": 26.8467, "lon": 80.9462, "terrain": "plains"},
    "Patna": {"lat": 25.5941, "lon": 85.1376, "terrain": "plains"},
    "Surat": {"lat": 21.1702, "lon": 72.8311, "terrain": "coastal"},
    "Indore": {"lat": 22.7196, "lon": 75.8577, "terrain": "plains"},
    "Bhopal": {"lat": 23.2599, "lon": 77.4126, "terrain": "plains"},
    "Raipur": {"lat": 21.2514, "lon": 81.6296, "terrain": "plains"},
    "Ranchi": {"lat": 23.3441, "lon": 85.3096, "terrain": "plains"},
    "Visakhapatnam": {"lat": 17.6868, "lon": 83.2185, "terrain": "coastal"},
    "Guwahati": {"lat": 26.1445, "lon": 91.7362, "terrain": "plains"},
    "Chandigarh": {"lat": 30.7333, "lon": 76.7794, "terrain": "plains"},
}

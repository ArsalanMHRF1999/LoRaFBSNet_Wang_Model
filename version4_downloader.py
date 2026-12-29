
import os
import requests
import zipfile
from pathlib import Path

USERNAME = "mohammadmehranfar"
NOTEBOOK = "lorafbsnet-train"
VERSION = 4

OUTPUT_DIR = Path("./version4_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Kaggle credentials
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

# Use the authenticated Kaggle session
session = requests.Session()

response = requests.get(
    f"https://www.kaggle.com/api/v1/kernels/output/download/{USERNAME}/{NOTEBOOK}",
    params={"version_number": VERSION},
    auth=(USERNAME, api.get_config_value("key")),
    stream=True
)

response.raise_for_status()

zip_path = OUTPUT_DIR / "version4.zip"

with open(zip_path, "wb") as f:
    for chunk in response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            f.write(chunk)

print("Downloaded:", zip_path)

"""Download the original Ames Housing tab-separated dataset by De Cock."""
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ames_housing.csv"
URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
request = Request(URL, headers={"User-Agent": "Mozilla/5.0 (educational data science project)"})
with urlopen(request, timeout=45) as response:
    content = response.read()
if len(content) < 100_000:
    raise ValueError("Downloaded file is unexpectedly small; refusing to save it.")
preview = content[:2000].decode("utf-8", errors="ignore")
if "Gr Liv Area" not in preview or "SalePrice" not in preview:
    raise ValueError("The source does not match the expected Ames tab-separated columns.")
OUT.write_bytes(content)
print(f"Downloaded the Ames Housing data to {OUT}")
print(f"Source: {URL}; size: {len(content):,} bytes")

"""Download the Gaia DR3 two-body orbit table (positions, period, type) for the novelty check."""
import io, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

B = "https://gaia-dr4.eu-1.cdn77-storage.com/"
out = Path(__file__).resolve().parent.parent / "data/raw/dr3_nss_two_body_orbit.parquet"
xml = urllib.request.urlopen(B + "?prefix=Gaia/gdr3/Non-single_stars/nss_two_body_orbit/&delimiter=/", timeout=30).read().decode()
keys = re.findall(r"<Key>([^<]*\.csv\.gz)</Key>", xml)
if not keys:
    sys.exit("no DR3 files found")

def get(k):
    raw = urllib.request.urlopen(B + k, timeout=90).read()
    return pd.read_csv(io.BytesIO(raw), compression="gzip", comment="#", usecols=["source_id", "ra", "dec", "period", "nss_solution_type"], na_values="null")

with ThreadPoolExecutor(6) as ex:
    d = pd.concat(ex.map(get, keys), ignore_index=True)
d.to_parquet(out)
print(len(d), "DR3 orbits")

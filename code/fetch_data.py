import os, io, random
from huggingface_hub import HfApi, hf_hub_download
import pandas as pd
os.makedirs("data/cwd12", exist_ok=True); os.makedirs("data/pv", exist_ok=True)
api = HfApi()
files = sorted(f for f in api.list_repo_files("Voxel51/CottonWeedDet12", repo_type="dataset") if f.startswith("data/"))
print("cwd12 total", len(files))
random.Random(0).shuffle(files)
hf_hub_download("Voxel51/CottonWeedDet12", "samples.json", repo_type="dataset", local_dir="data/cwd12")
for f in files[:600]:
    hf_hub_download("Voxel51/CottonWeedDet12", f, repo_type="dataset", local_dir="data/cwd12")
p = hf_hub_download("geraldmc/plantvillage-tiny", "data/train-00000-of-00001.parquet", repo_type="dataset")
df = pd.read_parquet(p); print(df.columns.tolist(), len(df))
for i, row in df.iterrows():
    img = row["image"]; b = img["bytes"] if isinstance(img, dict) else img
    open(f"data/pv/{i:05d}_{row.get('label', 0)}.jpg", "wb").write(b)
print("FETCHDONE")

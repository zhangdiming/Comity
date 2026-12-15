import os, io, pandas as pd
from huggingface_hub import hf_hub_download
os.makedirs("data/pv", exist_ok=True)
p = hf_hub_download("geraldmc/plantvillage-tiny", "data/train-00000-of-00001.parquet", repo_type="dataset")
df = pd.read_parquet(p); print(df.columns.tolist(), len(df))
for i, row in df.iterrows():
    img = row["image"]; b = img["bytes"] if isinstance(img, dict) else img
    open(f"data/pv/{i:05d}_{row.get('label', 0)}.jpg", "wb").write(b)
print(len(os.listdir("data/pv")))

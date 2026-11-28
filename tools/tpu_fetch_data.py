"""Write the WikiText-2 (raw) validation and test splits as plain text into the TPU data directory (see src/tpu/config.py).
Each file is the plain concatenation of the dataset's `text` rows. usage: python tools/tpu_fetch_data.py   (needs huggingface_hub, pyarrow)"""
import hashlib
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import config

out = Path(os.environ.get("TPU_WIKITEXT_DIR") or config.data_dir() / "wikitext2").expanduser()
out.mkdir(parents=True, exist_ok=True)
for split in ("validation", "test"):
    f = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    text = "".join(pq.read_table(f)["text"].to_pylist())
    (out / f"{split}.txt").write_text(text, encoding="utf-8")
    print(f"{out / (split + '.txt')}: {len(text)} chars, sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}")

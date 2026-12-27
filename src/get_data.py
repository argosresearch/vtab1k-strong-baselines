"""Download the preprocessed VTAB-1K release if it is missing, then check it against configs/vtab1k_release.json.

    python src/get_data.py data/vtab-1k
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
release = json.loads((Path(__file__).parent.parent / "configs" / "vtab1k_release.json").read_text())

if not all((root / task / "test.txt").exists() for task in release["tasks"]):
    assert root.name == "vtab-1k", "the archive unpacks into a folder named vtab-1k"
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download("XiN0919/VTAB-1k", release["archive"], repo_type="dataset", local_dir=root.parent)
    sha = hashlib.sha256()
    with open(archive, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            sha.update(block)
    assert sha.hexdigest() == release["archive_sha256"], "archive checksum differs from the release"
    zipfile.ZipFile(archive).extractall(root.parent)

for task, splits in release["tasks"].items():
    for split, want in splits.items():
        lines = (root / task / f"{split}.txt").read_bytes()
        assert hashlib.sha256(lines).hexdigest() == want["sha256"], f"{task}/{split}.txt differs from the release"
print(f"VTAB-1K ok: {root} (19 tasks, all split files match the release)")

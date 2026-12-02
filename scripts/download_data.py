"""Download the source corpus into data/raw/ at pinned commits (requires git).

Usage:  python scripts/download_data.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

SOURCES = [
    {
        "name": "cs229",
        "url": "https://github.com/afshinea/stanford-cs-229-machine-learning.git",
        "commit": "d96dd195ea679ce55acc7a18ed1e63cc5f667434",
        "patterns": ["/LICENSE", "/en/*.pdf"],
    },
    {
        "name": "ai_for_beginners",
        "url": "https://github.com/microsoft/AI-For-Beginners.git",
        "commit": "1ff3c870707ec312f4c4a3bba4eaf0d9e06456a3",
        "patterns": ["/LICENSE", "/lessons/**/*.md"],
    },
]


def git(*args: str, cwd: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch(source: dict) -> None:
    target = RAW_DIR / source["name"]
    if target.exists():
        print(f"{target} already exists, skipping")
        return
    print(f"Downloading {source['name']} ...")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        git("init", "-q", cwd=tmp)
        git("remote", "add", "origin", source["url"], cwd=tmp)
        git("config", "core.longpaths", "true", cwd=tmp)
        git("sparse-checkout", "set", "--no-cone", *source["patterns"], cwd=tmp)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source["commit"], cwd=tmp)
        git("checkout", "-q", "FETCH_HEAD", cwd=tmp)
        shutil.copytree(tmp, target, ignore=shutil.ignore_patterns(".git"))


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for s in SOURCES:
        fetch(s)
    print(f"Done. Documents are in {RAW_DIR}")

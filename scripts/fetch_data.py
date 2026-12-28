"""Download only missing public files from The Movies Dataset and verify contents."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile
import shutil

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.kaggle.com/v1/datasets/download/rounakbanik/the-movies-dataset/"


def fetch(name, digest):
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / name
    if not dest.exists() and (ROOT / name).exists():
        dest = ROOT / name
    with TemporaryDirectory(dir=raw) as temp:
        source = dest
        if not dest.exists():
            archive = Path(temp) / "download"
            with urlopen(URL + name, timeout=180) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            source = archive
            if is_zipfile(archive):
                source = Path(temp) / name
                with ZipFile(archive) as z, z.open(name) as inp, source.open("wb") as out:
                    shutil.copyfileobj(inp, out)
        checksum = sha256()
        with source.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"{name} differs from config/kaggle.sha256. Check the dataset version.")
        if source != dest:
            source.rename(dest)
        print(f"Verified {name}")


if __name__ == "__main__":
    for line in (ROOT / "config/kaggle.sha256").read_text().splitlines():
        digest, name = line.split()
        fetch(name, digest)

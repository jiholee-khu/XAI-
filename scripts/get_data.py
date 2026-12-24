"""Download the corpora into data/. usage: python scripts/get_data.py ravdess crema meld

ravdess  CC BY-NC-SA 4.0, Zenodo record 1188976 (speech audio only, about 200 MB)
crema    ODbL, official GitLab mirror, audio and listener responses (about 600 MB, needs git-lfs)
meld     GPL-3.0, audio repackaged as FLAC on the Hugging Face Hub (about 1.5 GB)

None of the audio is redistributed in this repository.
"""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

from ser_audit.data import DATA


def ravdess():
    url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
    z = DATA / "ravdess.zip"
    urllib.request.urlretrieve(url, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(DATA / "ravdess")
    z.unlink()


def crema():
    src, dst = DATA / "crema-src", DATA / "crema-d"
    env = "GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://gitlab.com/cs-cooper-lab/crema-d-mirror.git"
    subprocess.run(f"{env} {src}", shell=True, check=True)
    want = {p.name: p.read_text().split("oid sha256:")[1][:64] for p in (src / "AudioWAV").glob("*.wav")}
    subprocess.run(["git", "-C", str(src), "lfs", "install", "--local"], check=True)
    subprocess.run(["git", "-C", str(src), "lfs", "pull", "--include", "AudioWAV/*"], check=True)
    bad = [n for n, h in want.items() if hashlib.sha256((src / "AudioWAV" / n).read_bytes()).hexdigest() != h]
    if bad:
        raise SystemExit(f"{len(bad)} files are incomplete, for example {bad[0]}. Run the script again.")
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("AudioWAV", "VideoDemographics.csv", "finishedResponses.csv", "LICENSE.txt"):
        shutil.move(str(src / name), str(dst / name))
    shutil.rmtree(src)


def meld():
    from huggingface_hub import snapshot_download

    dst = DATA / "meld"
    snapshot_download("ajyy/MELD_audio", repo_type="dataset", local_dir=dst, allow_patterns=["*.csv", "archive/*"])
    for split in ("train", "dev", "test"):
        with tarfile.open(dst / "archive" / f"{split}.tar.gz") as t:
            t.extractall(dst, filter="data")
    shutil.rmtree(dst / "archive")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["ravdess", "crema", "meld"]:
        {"ravdess": ravdess, "crema": crema, "meld": meld}[name]()
        print(f"{name}: done")

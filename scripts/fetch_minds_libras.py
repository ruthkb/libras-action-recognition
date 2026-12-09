"""Download a subset of MINDS-Libras (CC BY 4.0) without downloading the 65 GB of zips.

MINDS-Libras: Rezende, Almeida & Guimarães, "Development and validation of a Brazilian sign language database
for human gesture recognition", Neural Computing and Applications 33, 10449-10467 (2021).
Data: https://zenodo.org/records/2667329, licence CC BY 4.0.

Zenodo serves the per-signer zips with HTTP range support. `remotezip` reads the zip's central directory and
fetches only the members we ask for.

The videos are NOT committed to this repository (data/ is git-ignored). They stay under data/videos/minds/.

    python scripts/fetch_minds_libras.py                 # 10 signs x signers 01,02,05,06,08 x 5 takes = 250 videos
    python scripts/fetch_minds_libras.py --list 01       # show what is inside one signer's zip
"""
from __future__ import annotations

import argparse
import re
import struct
import time
import sys
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.dataset import MINDS_SIGNERS, MINDS_SIGNS, VIDEOS  # noqa: E402

from remotezip import RemoteZip  # noqa: E402

URL = "https://zenodo.org/records/2667329/files/Sinalizador{signer}.zip?download=1"


def ascii_lower(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def parse(member: str):
    """'Sinalizador01/01AcontecerSinalizador01-1.mp4' -> ('acontecer', '1')."""
    name = Path(member).name
    m = re.match(r"^\d*([A-Za-zÀ-ÿ]+?)Sinalizador\d+-(\d+)\.mp4$", name)
    if not m:
        return None
    return ascii_lower(m.group(1)), m.group(2)


def fetch_member(url: str, info, dest: Path) -> None:
    """Read one member with HTTP range requests.

    The MINDS zips were written by macOS without proper zip64 records: offsets past 4 GiB are stored modulo 2**32,
    and Python's zipfile then mis-places members. We look for the local header signature at
    (offset mod 2**32) + k * 2**32 and inflate the member ourselves.
    """
    base = info.header_offset % (1 << 32)
    for k in range(4):
        off = base + k * (1 << 32)
        head = requests.get(url, headers={"Range": f"bytes={off}-{off + 29}"}, timeout=60).content
        if head[:4] == b"PK\x03\x04":
            break
    else:
        raise RuntimeError(f"local header not found for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = off + 30 + name_len + extra_len
    end = start + info.compress_size - 1
    inflater = zlib.decompressobj(-15) if info.compress_type == 8 else None
    crc = 0
    tmp = dest.with_suffix(".part")
    with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=120) as r, \
            open(tmp, "wb") as out:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 20):
            data = inflater.decompress(chunk) if inflater else chunk
            crc = zlib.crc32(data, crc)
            out.write(data)
        if inflater:
            data = inflater.flush()
            crc = zlib.crc32(data, crc)
            out.write(data)
    if crc != info.CRC:
        tmp.unlink()
        raise RuntimeError(f"CRC mismatch for {info.filename}")
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signers", nargs="+", default=MINDS_SIGNERS)
    ap.add_argument("--signs", nargs="+", default=MINDS_SIGNS, help="'all' for all 20")
    ap.add_argument("--list", metavar="SIGNER")
    ap.add_argument("--jobs", type=int, default=6, help="parallel downloads")
    args = ap.parse_args()

    if args.list:
        with RemoteZip(URL.format(signer=args.list)) as z:
            for i in z.infolist():
                print(f"{i.file_size / 1e6:8.1f} MB  {i.filename}")
        return

    jobs = []
    for signer in args.signers:
        url = URL.format(signer=signer)
        with RemoteZip(url) as z:
            for info in z.infolist():
                parsed = parse(info.filename)
                if not parsed:
                    continue
                sign, take = parsed
                if args.signs != ["all"] and sign not in args.signs:
                    continue
                dest = VIDEOS / "minds" / f"s{signer}" / sign / f"{int(take):02d}.mp4"
                if dest.exists() and dest.stat().st_size == info.file_size:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                jobs.append((url, info, dest))
    print(f"{len(jobs)} videos to fetch, {sum(j[1].file_size for j in jobs) / 1e9:.2f} GB", flush=True)

    def run(job):
        url, info, dest = job
        for attempt in range(8):
            try:
                fetch_member(url, info, dest)
                print(f"{dest.relative_to(VIDEOS)}  {info.file_size / 1e6:6.1f} MB", flush=True)
                return info.file_size
            except Exception as e:  # network hiccup (Zenodo sometimes answers with a wrong certificate): back off
                print(f"retry {attempt + 1} {dest.relative_to(VIDEOS)}: {str(e)[:120]}", flush=True)
                time.sleep(10 * (attempt + 1))
        print(f"FAILED {dest.relative_to(VIDEOS)} - run the script again to resume", flush=True)
        return 0

    with ThreadPoolExecutor(args.jobs) as ex:
        total = sum(ex.map(run, jobs))
    print(f"done, {total / 1e9:.2f} GB downloaded")


if __name__ == "__main__":
    main()

"""Fetch pinned, public VLA-JEPA assets with resume and integrity checks."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen


REVISIONS = {
    "lerobot/VLA-JEPA-Pretrain": "e946c3e5b538d760f4b4ff239d1b1c12090c041d",
    "coltonhabr/VLA-JEPA-SO101-30": "d0a69fbb44d506387d4414919d051d23eb0f564c",
    "Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
    "facebook/vjepa2-vitl-fpc64-256": "b3c1679b7c34d3255ef3547f27c7b226aefab26f",
}
GIB = 1024**3


def files(root):
    for repo, rev in REVISIONS.items():
        url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        with urlopen(url, timeout=30) as reply:
            info = json.load(reply)
        if info["sha"] != rev:
            raise ValueError(f"{repo}: unexpected revision")
        for entry in info["siblings"]:
            name = entry["rfilename"]
            if Path(name).name != name or not name.endswith((".safetensors", ".json", "merges.txt")):
                continue
            path = root / repo / rev / name
            yield path, f"https://huggingface.co/{repo}/resolve/{rev}/{name}", entry


def verify(path, entry):
    size = path.stat().st_size
    if size != entry["size"]:
        raise ValueError(f"{path}: unexpected size {size}")
    if "lfs" in entry:
        digest, expected = hashlib.sha256(), entry["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path}: digest mismatch")
    return expected


def size(path):
    return path.stat().st_size if path.exists() else 0


def fetch(root):
    entries = list(files(root))
    total = sum(e["size"] for _, _, e in entries)
    base = sum(size(p) + size(p.with_suffix(p.suffix + ".part")) for p, _, _ in entries)
    start = time.monotonic()
    manifest = {}
    saved = base
    print(f"Total {total / GIB:.2f} GiB, already present {base / GIB:.2f} GiB", flush=True)
    for path, url, entry in entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            part = path.with_suffix(path.suffix + ".part")
            saved -= size(part)
            if size(part) < entry["size"]:
                command = ["curl", "-fsSL", "--proto", "=https", "--continue-at", "-",
                           "--connect-timeout", "25", "--speed-limit", "1024", "--speed-time", "90",
                           "--retry", "5", "--retry-all-errors", "--output", str(part), url]
                with subprocess.Popen(command) as process:
                    while process.poll() is None:
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            done = saved + size(part)
                            speed = (done - base) / (time.monotonic() - start)
                            eta = f"{(total - done) / speed:.0f}s" if speed > 0 else "?"
                            bar = "#" * int(30 * done / total)
                            print(f"[{bar:<30}] {done/GIB:.2f}/{total/GIB:.2f} GiB "
                                  f"{speed/2**20:.1f} MiB/s ETA {eta}", flush=True)
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command)
            saved += size(part)
            checksum = verify(part, entry)
            part.rename(path)
        else:
            checksum = verify(path, entry)
        manifest[str(path.relative_to(root))] = checksum
        print("verified", path.relative_to(root), flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    fetch(parser.parse_args().root)

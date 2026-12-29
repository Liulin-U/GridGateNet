"""Install trusted GitHub Release assets after checking their SHA-256 values."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
CHUNK = 1 << 20


def digest(source):
    h = hashlib.sha256()
    for block in iter(lambda: source.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()


def extract(archive, destination, expected):
    with archive.open("rb") as stream:
        if digest(stream) != expected:
            raise ValueError(f"Checksum mismatch: {archive.name}. Download this version again.")
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            relative = PurePosixPath(info.filename)
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination) or target == destination:
                raise ValueError(f"Unexpected entry: {relative}")
            if info.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                with z.open(info) as a, target.open("rb") as b:
                    if digest(a) != digest(b):
                        raise FileExistsError(f"Different file already present: {target}. Use a clean directory.")
            else:
                with z.open(info) as src, target.open("xb") as dest:
                    shutil.copyfileobj(src, dest, CHUNK)
        print(f"Verified and installed {archive.name}: {len(z.infolist())} entries")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, help="Folder containing the release ZIP files")
    p.add_argument("--dest", type=Path, default=ROOT, help="Defaults to the repository root")
    p.add_argument("--full", action="store_true", help="Also install training and validation tiles")
    p.add_argument("--reference", action="store_true", help="Also install both sets of reference predictions")
    args = p.parse_args()
    digests = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        value, name = line.split()
        digests[name] = value
    keys = ["Dataset_test", "Weights"]
    if args.full:
        keys.extend(["Dataset_train", "Dataset_val"])
    if args.reference:
        keys.append("Reference_Masks")
    selected = [args.archives / f"GridGateNet_{key}.zip" for key in keys]
    missing = [str(f) for f in selected if not f.is_file()]
    if missing:
        p.error("Missing files: " + ", ".join(missing))
    for f in selected:
        extract(f, args.dest.resolve(), digests[f.name])


if __name__ == "__main__":
    main()

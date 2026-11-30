import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

RELEASE = "1.0.3"
BUCKET_ROOT = f"s3://physionet-open/ptb-xl/{RELEASE}"
SUPPORT_FILES = (
    "ptbxl_database.csv",
    "scp_statements.csv",
    "LICENSE.txt",
    "RECORDS",
    "SHA256SUMS.txt",
    "ptbxl_v102_changelog.txt",
    "ptbxl_v103_changelog.txt",
)


def parse_sha256sums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    if not path.is_file():
        return checksums
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            checksum, name = parts
            name = name.strip().lstrip("*").lstrip("./").replace("\\", "/")
            checksums[name] = checksum.lower()
    return checksums


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aws(args: list[str], dry_run: bool) -> None:
    command = [sys.executable, "-m", "awscli", *args]
    if dry_run:
        print("DRY RUN:", subprocess.list2cmdline(command))
        return
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Acquire PTB-XL 1.0.3 metadata and 100 Hz recordings from the "
            "official public PhysioNet S3 bucket. Dry-run unless --execute."
        )
    )
    parser.add_argument("--destination", type=Path, default=Path("data/raw/ptbxl"))
    parser.add_argument("--release", default=RELEASE)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.release != RELEASE:
        raise SystemExit(f"This helper is pinned to official PTB-XL release {RELEASE}.")

    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(destination).free / (1024**3)
    print(f"Official release: PTB-XL {RELEASE}")
    print(f"Official source: {BUCKET_ROOT}/")
    print(f"Destination: {destination}")
    print(f"Free disk: {free_gib:.2f} GiB")
    print("S3 objects in records100: 43,598 (21,799 waveform/header pairs).")
    print("Expected full records100 size: 536,340,888 bytes (~511.4 MiB).")
    print("Transfer uses AWS CLI anonymous S3 sync; it does not delete destination files.")
    if free_gib < 1.0:
        raise SystemExit("At least 1 GiB of free space is required.")

    aws(["--version"], dry_run=not args.execute)
    for name in SUPPORT_FILES:
        aws(
            [
                "s3", "cp", f"{BUCKET_ROOT}/{name}",
                str(destination / name),
                "--no-sign-request", "--only-show-errors",
            ],
            dry_run=not args.execute,
        )
    aws(
        [
            "s3", "sync",
            f"{BUCKET_ROOT}/records100/",
            str(destination / "records100"),
            "--no-sign-request",
            "--only-show-errors",
        ],
        dry_run=not args.execute,
    )

    if args.execute:
        checksums = parse_sha256sums(destination / "SHA256SUMS.txt")
        for name in SUPPORT_FILES:
            if name == "SHA256SUMS.txt":
                continue
            local = destination / name
            expected = checksums.get(name)
            if expected and (not local.is_file() or sha256_file(local) != expected):
                raise SystemExit(f"Official SHA-256 verification failed: {name}")
        print("Metadata and supporting-file checksum checks passed.")
        print("Next: run scripts/validate_ptbxl_download.py --root data/raw/ptbxl")


if __name__ == "__main__":
    main()

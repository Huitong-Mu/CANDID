"""Download the CANDID simulation test dataset."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path


DATA_URL = "https://raw.githubusercontent.com/Huitong-Mu/CANDID/main/data/test/adata14.h5ad"
EXPECTED_SHA256 = "1d027e893e06ec0297d9940137d87a77d275365d2b96b19395ccc97fea5d93f1"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "test" / "adata14.h5ad"


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output.with_suffix(output.suffix + ".tmp")
    print(f"Downloading {url}")
    print(f"Saving to {output}")
    with urllib.request.urlopen(url) as response, tmp_path.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    tmp_path.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DATA_URL, help="Dataset download URL.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path for adata14.h5ad.",
    )
    parser.add_argument(
        "--sha256",
        default=EXPECTED_SHA256,
        help="Expected SHA-256 checksum. Use an empty string to skip the check.",
    )
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists():
        print(f"Found existing file: {output}")
    else:
        download(args.url, output)

    if args.sha256:
        observed = sha256sum(output)
        if observed != args.sha256:
            print(
                "Checksum mismatch:\n"
                f"  expected: {args.sha256}\n"
                f"  observed: {observed}",
                file=sys.stderr,
            )
            return 1
        print(f"SHA-256 verified: {observed}")

    print(f"Test dataset ready: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

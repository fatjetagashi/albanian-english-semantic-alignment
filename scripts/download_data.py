"""Download MUSE dictionaries and frequency-limited fastText vectors."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
USER_AGENT = "sq-en-semantic-alignment/1.0 (academic NLP project)"
HEADER_WIDTH = 64

DICTIONARIES = {
    "sq-en.0-5000.txt": (
        "https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.0-5000.txt",
        106_946,
    ),
    "sq-en.5000-6500.txt": (
        "https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.5000-6500.txt",
        31_420,
    ),
}

FASTTEXT_URLS = {
    "sq": "https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.sq.vec",
    "en": "https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec",
}


def open_url(url: str):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    return urlopen(request, timeout=60)


def download_file(
    url: str,
    destination: Path,
    *,
    expected_bytes: int | None = None,
    force: bool = False,
) -> None:
    if destination.exists() and not force and (
        expected_bytes is None or destination.stat().st_size == expected_bytes
    ):
        print(f"skip existing: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"download: {url}")
    try:
        with open_url(url) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    actual_bytes = temporary.stat().st_size
    if expected_bytes is not None and actual_bytes != expected_bytes:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"download size mismatch for {destination.name}: "
            f"expected {expected_bytes}, received {actual_bytes}"
        )
    temporary.replace(destination)
    print(f"saved: {destination} ({destination.stat().st_size:,} bytes)")


def download_fasttext_subset(
    language: str,
    destination: Path,
    *,
    max_vocab: int,
    force: bool = False,
) -> None:
    """Stream only the most frequent vectors instead of the full remote file."""
    if max_vocab < 1:
        raise ValueError("max_vocab must be positive")
    if destination.exists() and not force:
        print(f"skip existing: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    url = FASTTEXT_URLS[language]
    print(f"stream first {max_vocab:,} {language} vectors: {url}")

    try:
        with open_url(url) as response, temporary.open("w+b") as output:
            remote_header = response.readline().decode("utf-8").split()
            if len(remote_header) != 2:
                raise RuntimeError(f"invalid remote fastText header for {language}")
            declared_size, dimension = map(int, remote_header)
            requested = min(max_vocab, declared_size)

            output.write(b" " * (HEADER_WIDTH - 1) + b"\n")
            written = 0
            while written < requested:
                line = response.readline()
                if not line:
                    break
                line.decode("utf-8")
                output.write(line)
                written += 1
                if written % 10_000 == 0:
                    print(f"  {language}: {written:,}/{requested:,}")

            if written != requested:
                raise RuntimeError(
                    f"incomplete fastText download for {language}: "
                    f"expected {requested} vectors, received {written}"
                )

            compact_header = f"{written} {dimension}".encode("ascii")
            if len(compact_header) >= HEADER_WIDTH:
                raise RuntimeError("generated fastText header is unexpectedly long")
            output.seek(0)
            output.write(
                compact_header + b" " * (HEADER_WIDTH - len(compact_header) - 1) + b"\n"
            )
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    temporary.replace(destination)
    print(f"saved: {destination} ({destination.stat().st_size:,} bytes)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download the official MUSE dictionaries. Add --include-embeddings "
            "to stream a frequency-limited fastText subset."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--include-embeddings", action="store_true")
    parser.add_argument("--max-vocab", type=int, default=100_000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for filename, (url, expected_bytes) in DICTIONARIES.items():
        download_file(
            url,
            args.data_dir / filename,
            expected_bytes=expected_bytes,
            force=args.force,
        )

    if args.include_embeddings:
        for language in ("sq", "en"):
            filename = f"wiki.{language}.{args.max_vocab}.vec"
            download_fasttext_subset(
                language,
                args.data_dir / filename,
                max_vocab=args.max_vocab,
                force=args.force,
            )
    else:
        print("embeddings not requested; use --include-embeddings when ready")


if __name__ == "__main__":
    main()

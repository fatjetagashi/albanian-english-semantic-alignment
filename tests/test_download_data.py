from io import BytesIO
from pathlib import Path

import pytest

from scripts import download_data


def test_download_fasttext_subset_rejects_truncated_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = BytesIO(b"10 2\nword1 1.0 0.0\nword2 0.0 1.0\n")
    monkeypatch.setattr(download_data, "open_url", lambda _url: response)
    destination = tmp_path / "wiki.sq.3.vec"

    with pytest.raises(RuntimeError, match="incomplete fastText download"):
        download_data.download_fasttext_subset(
            "sq",
            destination,
            max_vocab=3,
        )

    assert not destination.exists()
    assert not destination.with_suffix(".vec.part").exists()


def test_download_fasttext_subset_saves_requested_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = BytesIO(b"2 2\nword1 1.0 0.0\nword2 0.0 1.0\n")
    monkeypatch.setattr(download_data, "open_url", lambda _url: response)
    destination = tmp_path / "wiki.sq.2.vec"

    download_data.download_fasttext_subset(
        "sq",
        destination,
        max_vocab=3,
    )

    assert destination.exists()
    assert destination.read_text(encoding="utf-8").splitlines()[0].split() == [
        "2",
        "2",
    ]


def test_dictionary_download_failure_preserves_previous_file_and_cleans_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "dictionary.txt"
    destination.write_bytes(b"previous")
    response = BytesIO(b"replacement")
    monkeypatch.setattr(download_data, "open_url", lambda _url: response)

    def interrupted_copy(_response, output, **_kwargs):
        output.write(b"partial")
        raise OSError("connection interrupted")

    monkeypatch.setattr(download_data.shutil, "copyfileobj", interrupted_copy)
    with pytest.raises(OSError, match="interrupted"):
        download_data.download_file("https://example.org", destination, force=True)
    assert destination.read_bytes() == b"previous"
    assert not destination.with_suffix(".txt.part").exists()

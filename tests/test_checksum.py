"""verify_checksum must refuse a changed or an unlisted raw input (A6/E4)."""

import hashlib

import pytest

import eda


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "ROOT", tmp_path)
    eda.verify_checksum.cache_clear()
    good = tmp_path / "good.dat"
    good.write_bytes(b"1 2 3\r\n")
    (tmp_path / "SHA256SUMS").write_text(
        f"{hashlib.sha256(good.read_bytes()).hexdigest()}  good.dat\n"
    )
    yield tmp_path
    eda.verify_checksum.cache_clear()


def test_matching_file_passes(fake_root):
    eda.verify_checksum(fake_root / "good.dat")


def test_mismatch_raises(fake_root):
    (fake_root / "good.dat").write_bytes(b"1 2 4\r\n")
    with pytest.raises(RuntimeError, match="SHA256 mismatch for good.dat"):
        eda.verify_checksum(fake_root / "good.dat")


def test_unlisted_file_raises(fake_root):
    other = fake_root / "other.dat"
    other.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="not listed"):
        eda.verify_checksum(other)

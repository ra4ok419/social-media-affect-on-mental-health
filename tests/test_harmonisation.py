"""A changed SAS layout, variable label or code label must stop the pipeline (R1-60)."""

import shutil

import pytest

import data_loader
import eda
from conftest import ROOT

INPUT_2023 = ROOT / "2023XXH-SAS-Input-Program.sas"
FORMATS_2023 = ROOT / "2023XXH-Formats-Program.sas"


def _patched_copy(src, dst, old, new):
    text = src.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"fixture text {old!r} not found once in {src.name}"
    dst.write_text(text.replace(old, new), encoding="utf-8")
    return dst


def _load_2023_with_input(monkeypatch, sas_input):
    monkeypatch.setitem(eda.WAVE_SPECS, 2023, {**eda.WAVE_SPECS[2023], "sas_input": sas_input})
    eda.load_wave(2023)


def test_unmodified_parsers_read_expected_layout():
    positions, labels = eda.parse_sas_input(INPUT_2023)
    assert positions["Q25"] == (56, 1)
    assert "bullying" in labels["Q25"].lower()
    fmts, var_to_fmt = data_loader.parse_sas_formats_full(FORMATS_2023, INPUT_2023)
    assert fmts[var_to_fmt["Q24"]]["1"] == "Yes"


def test_shifted_column_position_raises(tmp_path, monkeypatch):
    sas = _patched_copy(INPUT_2023, tmp_path / INPUT_2023.name, "@56 Q25 $1.", "@57 Q25 $1.")
    with pytest.raises(ValueError, match="Mismatch for 2023 cyberbullied"):
        _load_2023_with_input(monkeypatch, sas)


def test_missing_variable_raises(tmp_path, monkeypatch):
    sas = _patched_copy(INPUT_2023, tmp_path / INPUT_2023.name, "@56 Q25 $1.", "@56 Q25X $1.")
    with pytest.raises(ValueError, match="Q25 not found"):
        _load_2023_with_input(monkeypatch, sas)


def test_changed_variable_label_raises(tmp_path, monkeypatch):
    sas = _patched_copy(
        INPUT_2023, tmp_path / INPUT_2023.name, 'Q25="Electronic bullying"', 'Q25="Something else"'
    )
    with pytest.raises(ValueError, match="Label check failed"):
        _load_2023_with_input(monkeypatch, sas)


def test_changed_code_label_raises(tmp_path, monkeypatch):
    # Copy the raw inputs into a fake repo root, with one 2023 code label changed (Q24 bullied_school)
    for name in [
        "2023XXH-SAS-Input-Program.sas",
        "2025XXH-SAS-Input-Program.sas",
        "2025XXH-Formats-Program.sas",
        "XXH2023_YRBS_Data.dat",
        "XXH2025_YRBS_Data.dat",
    ]:
        shutil.copyfile(ROOT / name, tmp_path / name)
    _patched_copy(
        FORMATS_2023,
        tmp_path / FORMATS_2023.name,
        'value $H24S\n" "="Missing"\n"1"="Yes"',
        'value $H24S\n" "="Missing"\n"1"="Yes, bullied"',
    )
    monkeypatch.setattr(data_loader, "ROOT", tmp_path)
    with pytest.raises(ValueError, match=r"Unexpected dropped features: .*bullied_school"):
        data_loader.load_aligned_expanded_dataset()

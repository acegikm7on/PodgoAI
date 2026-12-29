import hashlib
import json

import pytest

from podgoai.preset import local_data
from podgoai.preset import catalog, dsp, model_names
from podgoai.preset.local_data import (
    DEFAULT_TEMPLATE_SHA256,
    device_data_dir,
    device_data_path,
    default_preset_path,
    require_default_preset,
)


def clear_local_data_caches():
    catalog._full_catalog.cache_clear()
    catalog._by_wire_id.cache_clear()
    catalog._controls.cache_clear()
    dsp.loads.cache_clear()
    model_names._records.cache_clear()
    model_names._by_name.cache_clear()
    model_names.reload()


@pytest.fixture(autouse=True)
def isolated_local_data(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPODGO_CONFIG", str(tmp_path / "config"))
    yield
    clear_local_data_caches()


def test_missing_device_data_is_empty_and_does_not_read_package_resources(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_DEVICE_DATA", str(tmp_path / "not-installed"))
    clear_local_data_caches()
    assert catalog.model_names() == []
    assert dsp.loads() == {}
    assert model_names.based_on("UnknownModel") is None


def test_synthetic_local_catalog_and_tables_are_loaded(tmp_path, monkeypatch):
    data = tmp_path / "device-data"
    data.mkdir()
    (data / "models.json").write_text(json.dumps({"models": {
        "Synthetic Drive": {
            "type": 1,
            "params": {"Drive": {"min": 0.0, "max": 1.0, "bool": False}},
            "defaults": {"Drive": 0.5},
            "wire_id": 65000,
            "param_order": ["Drive"],
            "wire_category": 1,
            "display_name": "Synthetic Drive",
            "category": "Dist",
            "subcategory": None,
            "uncertain": [],
        }
    }}), encoding="utf-8")
    (data / "controls.json").write_text(json.dumps({
        "synthetic": {"isDiscrete": True, "controlType": "enum", "format": ["A", "B"]}
    }), encoding="utf-8")
    (data / "dsp_load.json").write_text(json.dumps({"Synthetic Drive": 2.5}), encoding="utf-8")
    (data / "based_on.json").write_text(json.dumps({"models": [
        {"name": "Synthetic Drive", "based_on": "Synthetic reference", "section": "Effects"}
    ]}), encoding="utf-8")
    monkeypatch.setenv("PODGOAI_DEVICE_DATA", str(data))
    clear_local_data_caches()
    assert catalog.model_names() == ["Synthetic Drive"]
    assert catalog.model_info("Synthetic Drive").wire_id == 65000
    assert catalog.lookup(65000).params == ("Drive",)
    assert catalog.control_spec("synthetic").labels == ("A", "B")
    assert dsp.loads() == {"Synthetic Drive": 2.5}
    assert model_names.based_on("Synthetic Drive") == "Synthetic reference"
    assert model_names.label("Synthetic Drive") == "Synthetic Drive"
    assert model_names.set_style("hardware") == "hardware"
    model_names.reload()
    assert model_names.label("Synthetic Drive") == "Synthetic reference"


def test_local_path_defaults_and_template_fail_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("PODGOAI_DEVICE_DATA", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert device_data_dir() == tmp_path / "PodgoAI" / "device-data"
    assert device_data_path("models.json") == device_data_dir() / "models.json"
    assert default_preset_path() == device_data_dir() / "New Preset.pgp"
    with pytest.raises(ValueError, match="basename"):
        device_data_path("../models.json")
    with pytest.raises(FileNotFoundError, match="missing"):
        require_default_preset()
    arbitrary = tmp_path / "custom.pgp"
    arbitrary.write_bytes(b"not the approved template")
    with pytest.raises(ValueError, match="does not match"):
        require_default_preset(arbitrary)
    assert len(DEFAULT_TEMPLATE_SHA256) == 64


def test_fingerprint_matched_local_template_is_accepted(tmp_path, monkeypatch):
    template = b"synthetic locally approved template"
    path = tmp_path / "New Preset.pgp"
    path.write_bytes(template)
    monkeypatch.setattr(
        local_data,
        "DEFAULT_TEMPLATE_SHA256",
        hashlib.sha256(template).hexdigest(),
    )
    assert require_default_preset(path) == path


def _synthetic_pgp(model):
    return {"data": {"meta": {"name": "Test"}, "tone": {"dsp0": {
        "block0": {"@position": 0, "@model": model, "@enabled": True}}}}}


def test_import_refuses_models_missing_from_the_catalog(tmp_path, monkeypatch):
    from podgoai.tone.common import ControlError, apply_imported_pgp

    monkeypatch.setenv("PODGOAI_DEVICE_DATA", str(tmp_path / "not-installed"))
    clear_local_data_caches()
    # object() has no device methods: the refusal must come before any device access.
    with pytest.raises(ControlError, match="Synthetic_Unknown"):
        apply_imported_pgp(object(), None, _synthetic_pgp("Synthetic_Unknown"), 1, 2)


def test_blank_template_refuses_models_missing_from_the_catalog(tmp_path, monkeypatch):
    from podgoai.record import output_job

    template = json.dumps(_synthetic_pgp("Synthetic_Unknown")).encode()
    (tmp_path / "New Preset.pgp").write_bytes(template)
    monkeypatch.setenv("PODGOAI_DEVICE_DATA", str(tmp_path))
    monkeypatch.setattr(local_data, "DEFAULT_TEMPLATE_SHA256", hashlib.sha256(template).hexdigest())
    clear_local_data_caches()
    with pytest.raises(RuntimeError, match="Synthetic_Unknown"):
        output_job.blank_template()


def test_model_without_dsp_estimate_cannot_be_introduced(tmp_path, monkeypatch):
    from types import SimpleNamespace

    entry = {"type": 1, "params": {"Drive": {"min": 0.0, "max": 1.0, "bool": False}}, "defaults": {"Drive": 0.5}, "param_order": ["Drive"],
             "wire_category": 1, "category": "Dist"}
    (tmp_path / "models.json").write_text(json.dumps({"models": {
        "Synthetic_A": {**entry, "wire_id": 65001},
        "Synthetic_B": {**entry, "wire_id": 65002}}}), encoding="utf-8")
    monkeypatch.setenv("PODGOAI_DEVICE_DATA", str(tmp_path))
    clear_local_data_caches()

    def chain(first, second=None):
        blocks = [SimpleNamespace(model_id=i) if i else None for i in (first, second)]
        return SimpleNamespace(chain=blocks + [None] * 8)

    current = chain(65001)
    assert dsp.model_blocked(current, 0, "Synthetic_B")
    with pytest.raises(ValueError, match="dsp_load.json"):
        dsp.require_model(current, 0, "Synthetic_B")
    with pytest.raises(ValueError, match="dsp_load.json"):
        dsp.assert_safe_edit(current, chain(65002))
    dsp.assert_safe_edit(current, chain(None, 65001))

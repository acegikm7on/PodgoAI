"""Shared fixtures for the editor tests."""

import os
from pathlib import Path

os.environ.setdefault("PODGOAI_SKIP_PRESET_USB", "1")

import pytest

from podgoai.preset import l6helix
from podgoai.preset.editor import PresetEditor

CAPS = Path(__file__).parent / "fixtures"


@pytest.fixture
def preset_a():
    path = CAPS / "spec02_a.pgp"
    if not path.is_file():
        pytest.skip("local approved preset fixture is not supplied")
    return path


@pytest.fixture
def editor_a():
    path = CAPS / "spec02_knob.bin"
    if not path.is_file():
        pytest.skip("local approved device fixture is not supplied")
    blob = l6helix.extract_blob(path.read_bytes())
    return PresetEditor(l6helix.parse_blob(blob))


@pytest.fixture
def preset_two():
    path = CAPS / "spec02_preset2.pgp"
    if not path.is_file():
        pytest.skip("local approved preset fixture is not supplied")
    return path


_CAPTURE_DEPENDENT_MODULES = {
    "test_amp_cab_restore.py",
    "test_batch_bypass.py",
    "test_batch_params.py",
    "test_batch_snapshot_and_copy.py",
    "test_catalog.py",
    "test_control_reliability.py",
    "test_dsp.py",
    "test_edited_detection.py",
    "test_editor.py",
    "test_fixed_block.py",
    "test_import_pgp.py",
    "test_output_alignment.py",
    "test_output_recovery.py",
    "test_snapshot_settings.py",
    "test_status_cost.py",
    "test_sustain_workflow.py",
    "test_l6helix.py",
    "test_native_snapshot_bypass.py",
    "test_output_measurement.py",
    "test_preset_msgpack.py",
    "test_snapshot_controls.py",
    "test_snapshot_native_writes.py",
    "test_tone_job.py",
    "test_tone_profile_job.py",
    "test_flexible_slots.py",
}
_CAPTURE_DEPENDENT_TESTS = {
    "test_control.py": {"test_describe_preset_from_capture"},
    "test_device_write.py": {
        "test_chain_write_recalls_when_the_models_disappear",
        "test_chain_write_refuses_a_shorter_chain",
        "test_chain_census_counts_slots_and_occupied_blocks",
    },
    "test_integration_write.py": {
        "test_editor_modify_and_to_blob",
        "test_block_index_from_editor",
    },
}
_LOCAL_CATALOG_MODULES = {
    "test_default_ten_band.py",
    "test_job_definition.py",
    "test_p2_tone_profiles.py",
}
_LOCAL_CATALOG_TESTS = {
    "test_comparison_spec.py": {"test_format_param_units_exposes_device_min_max"},
    "test_control.py": {
        "test_block_view_names_cab_params_present_on_the_wire",
        "test_model_search_finds_250_amp",
    },
    "test_event_level.py": {"test_default_requests_and_profile_select_event_metric"},
    "test_execution_contract.py": {
        "test_job_requires_explicit_user_inputs_instead_of_bundled_profile",
        "test_route_check_never_schedules_tone_search_or_whole_takes",
        "test_user_can_choose_level_shape_with_diagnostic_features",
    },
    "test_experiment_completion.py": None,
    "test_experiments.py": {
        "test_tc1_requires_an_explicit_fixed_gain",
        "test_tc1_gain_mismatch_fails_before_parameter_writes_or_capture",
        "test_tc1_adapter_uses_optimizer_and_full_round_save",
    },
    "test_measurement_cache.py": {"test_centigrid_can_explore_short_then_validate_full"},
    "test_note_selection.py": {"test_only_selected_note_is_loaded_for_comparison"},
    "test_requested_improvements.py": {
        "test_real_use_phase_is_required_before_review_and_failed_phase_blocks_candidate",
    },
    "test_standard_perceptual.py": {"test_perceptual_job_requires_explicit_user_inputs"},
}
_LOCAL_TEMPLATE_MODULES = {
    "test_amp_cab_restore.py",
    "test_output_alignment.py",
    "test_output_measurement.py",
    "test_output_recovery.py",
    "test_status_cost.py",
    "test_tone_job.py",
    "test_tone_profile_job.py",
    "test_flexible_slots.py",
}
_REQUIRED_CAPTURE_FIXTURES = {
    "spec02_knob.bin",
    "spec02_a.bin",
    "spec02_obj22_blob.bin",
    "spec02_obj14.bin",
    "spec02_obj22.bin",
    "spec02_preset2.bin",
    "spec02_a.pgp",
    "spec02_preset2.pgp",
    "eq_acoustic_sim_obj22.bin",
    "user_setlist.bin",
    "native_snapshot_controller.json",
}


def pytest_collection_modifyitems(items):
    """Keep capture-coupled tests visible but skipped when private fixtures are absent."""
    capture_available = all((CAPS / name).is_file() for name in _REQUIRED_CAPTURE_FIXTURES)
    from podgoai.preset.local_data import default_preset_path, device_data_path
    catalog_available = device_data_path("models.json").is_file()
    template_available = default_preset_path().is_file()
    for item in items:
        name = item.path.name
        test_name = item.originalname
        if not capture_available and name in _CAPTURE_DEPENDENT_MODULES:
            item.add_marker(pytest.mark.skip(
                reason="test requires local approved POD Go device/preset fixtures; none are bundled"
            ))
        if not capture_available and test_name in _CAPTURE_DEPENDENT_TESTS.get(name, set()):
            item.add_marker(pytest.mark.skip(
                reason="test requires a local approved POD Go capture; none is bundled"
            ))
        if not catalog_available and (name in _LOCAL_CATALOG_MODULES or name in _CAPTURE_DEPENDENT_MODULES
                                      or test_name in _CAPTURE_DEPENDENT_TESTS.get(name, set())):
            item.add_marker(pytest.mark.skip(
                reason="test requires a local approved model catalog; none is bundled"
            ))
        catalog_tests = _LOCAL_CATALOG_TESTS.get(name, set())
        if (not catalog_available and
                (catalog_tests is None or test_name in catalog_tests)):
            item.add_marker(pytest.mark.skip(
                reason="test requires a local approved model catalog; none is bundled"
            ))
        if not template_available and name in _LOCAL_TEMPLATE_MODULES:
            item.add_marker(pytest.mark.skip(
                reason="test requires the local fingerprint-matched preset template; none is bundled"
            ))
        if ((name, test_name) in {
                ("test_usb_idle.py", "test_replug_dialog_asks_to_unplug_when_not_under_pytest"),
                ("test_control_reliability.py", "test_notice_cannot_hold_the_command_lock")}
                and os.name != "nt"):
            item.add_marker(pytest.mark.skip(
                reason="Windows-only reconnect dialog behavior cannot be validated on this host"
            ))


@pytest.fixture(scope="session")
def app():
    """Keep one QApplication alive across all GUI test modules."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()

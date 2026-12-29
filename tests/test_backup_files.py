"""POD Go Edit backup file types: .pgp, .pgs, and .pgb."""

import json
import zlib

from podgoai.preset.backup_files import load_setlist, preset_body, save_setlist


def test_setlist_roundtrip_is_zlib_l6setlist(tmp_path):
    preset = {
        "schema": "L6Preset",
        "version": 6,
        "data": {
            "device": 2162695,
            "meta": {"name": "Example"},
            "tone": {"global": {}},
        },
    }
    path = tmp_path / "User.pgs"
    save_setlist(path, "User", [preset])
    raw = path.read_bytes()
    assert raw[:1] != b"{"
    document = json.loads(zlib.decompress(raw))
    assert document["schema"] == "L6Setlist"
    assert document["version"] == 2
    assert document["data"]["meta"]["name"] == "User"
    assert document["data"]["presets"][0]["tone"] == {"global": {}}
    assert load_setlist(path)["data"]["presets"][0]["meta"]["name"] == "Example"
    assert preset_body(preset)["device"] == 2162695

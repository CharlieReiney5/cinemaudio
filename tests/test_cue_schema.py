from typing import Any

import pytest
from pydantic import ValidationError

from cinemaudio.schemas import CueSheet, CueType, GenerateRequest, LibraryRequest, Script


def _cue(**overrides: Any) -> dict[str, Any]:
    cue: dict[str, Any] = {
        "id": "C1",
        "type": "ambience",
        "anchor": {"line_id": "L1", "offset_ms": -500},
        "duration_ms": "scene_end",
        "intensity": 0.3,
        "mood": ["rain"],
        "request": {"kind": "library", "query": "light rain on window"},
    }
    return cue | overrides


def test_cue_sheet_parses_both_request_kinds() -> None:
    sheet = CueSheet.model_validate(
        {
            "cues": [
                _cue(),
                _cue(
                    id="C2",
                    type="sfx",
                    duration_ms=800,
                    request={"kind": "generate", "prompt": "a heavy door shuts"},
                ),
            ]
        }
    )
    first, second = sheet.cues
    assert first.type is CueType.AMBIENCE
    assert isinstance(first.request, LibraryRequest)
    assert first.duration_ms == "scene_end"
    assert isinstance(second.request, GenerateRequest)
    assert second.duration_ms == 800


def test_asset_records_source_and_license() -> None:
    asset = {"path": "assets/rain.ogg", "source": "starter-library", "license": "CC0-1.0"}
    sheet = CueSheet.model_validate({"cues": [_cue(asset=asset)]})
    resolved = sheet.cues[0].asset
    assert resolved is not None
    assert resolved.license == "CC0-1.0"


@pytest.mark.parametrize(
    "overrides",
    [
        {"intensity": 1.2},
        {"duration_ms": 0},
        {"duration_ms": "forever"},
        {"type": "laser"},
        {"request": {"kind": "library", "prompt": "wrong field"}},
    ],
)
def test_rejects_bad_cues(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CueSheet.model_validate({"cues": [_cue(**overrides)]})


def test_rejects_duplicate_cue_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate cue ids: C1"):
        CueSheet.model_validate({"cues": [_cue(), _cue()]})


def test_check_anchors_against_script(script_data: dict[str, Any]) -> None:
    script = Script.model_validate(script_data)
    CueSheet.model_validate({"cues": [_cue()]}).check_anchors(script)

    stray = CueSheet.model_validate({"cues": [_cue(anchor={"line_id": "L99"})]})
    with pytest.raises(ValueError, match="C1 -> L99"):
        stray.check_anchors(script)

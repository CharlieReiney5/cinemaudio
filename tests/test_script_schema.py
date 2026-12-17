from typing import Any

import pytest
from pydantic import ValidationError

from cinemaudio.schemas import LineKind, Mode, Script


def test_valid_script_round_trips_through_json(script_data: dict[str, Any]) -> None:
    script = Script.model_validate(script_data)
    assert script.mode is Mode.FICTION
    assert [line.id for line in script.lines()] == ["L1", "L2"]
    assert script.chapters[0].scenes[0].lines[1].kind is LineKind.DIALOGUE
    assert Script.model_validate_json(script.model_dump_json()) == script


def test_models_are_immutable(script_data: dict[str, Any]) -> None:
    script = Script.model_validate(script_data)
    with pytest.raises(ValidationError):
        script.title = "Something else"  # type: ignore[misc]


def test_unknown_fields_are_rejected(script_data: dict[str, Any]) -> None:
    script_data["chapters"][0]["scenes"][0]["lines"][0]["speakr"] = "holmes"
    with pytest.raises(ValidationError, match="speakr"):
        Script.model_validate(script_data)


def test_rejects_unknown_schema_version(script_data: dict[str, Any]) -> None:
    script_data["schema_version"] = "9.9"
    with pytest.raises(ValidationError, match="schema_version"):
        Script.model_validate(script_data)


def test_rejects_speaker_missing_from_character_list(script_data: dict[str, Any]) -> None:
    script_data["chapters"][0]["scenes"][0]["lines"][1]["speaker"] = "irene"
    with pytest.raises(ValidationError, match="speakers not in the character list: irene"):
        Script.model_validate(script_data)


def test_rejects_duplicate_line_ids(script_data: dict[str, Any]) -> None:
    script_data["chapters"][0]["scenes"][0]["lines"][1]["id"] = "L1"
    with pytest.raises(ValidationError, match="duplicate line ids: L1"):
        Script.model_validate(script_data)


@pytest.mark.parametrize("bad_id", ["", "has space", "-leading-dash", "a/b"])
def test_rejects_unsafe_ids(script_data: dict[str, Any], bad_id: str) -> None:
    script_data["chapters"][0]["id"] = bad_id
    with pytest.raises(ValidationError):
        Script.model_validate(script_data)


def test_rejects_backwards_source_span(script_data: dict[str, Any]) -> None:
    script_data["chapters"][0]["scenes"][0]["lines"][0]["source"] = {
        "chapter_id": "ch1",
        "start": 10,
        "end": 5,
    }
    with pytest.raises(ValidationError, match="ends"):
        Script.model_validate(script_data)


def test_rejects_confidence_outside_zero_to_one(script_data: dict[str, Any]) -> None:
    script_data["chapters"][0]["scenes"][0]["lines"][1]["attribution_confidence"] = 1.5
    with pytest.raises(ValidationError):
        Script.model_validate(script_data)

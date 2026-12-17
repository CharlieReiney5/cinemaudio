from typing import Any

import pytest


@pytest.fixture
def script_data() -> dict[str, Any]:
    """A small, valid fiction script as plain JSON-style data."""
    return {
        "schema_version": "0.1",
        "title": "A Scandal in Bohemia",
        "mode": "fiction",
        "characters": [
            {"id": "narrator", "name": "Dr. Watson"},
            {"id": "holmes", "name": "Sherlock Holmes", "aliases": ["Holmes"]},
        ],
        "chapters": [
            {
                "id": "ch1",
                "title": "Chapter I",
                "scenes": [
                    {
                        "id": "ch1-s1",
                        "mood": ["warm", "quiet"],
                        "lines": [
                            {
                                "id": "L1",
                                "speaker": "narrator",
                                "kind": "narration",
                                "text": "To Sherlock Holmes she is always the woman.",
                                "source": {"chapter_id": "ch1", "start": 0, "end": 43},
                            },
                            {
                                "id": "L2",
                                "speaker": "holmes",
                                "kind": "dialogue",
                                "text": "Wedlock suits you.",
                                "attribution_confidence": 0.95,
                            },
                        ],
                    }
                ],
            }
        ],
    }

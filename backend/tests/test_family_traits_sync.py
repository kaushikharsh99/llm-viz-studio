"""Verify frontend/src/engine/families/traits.json stays in 1:1 parity with Python trait sets."""
from __future__ import annotations

import json
from pathlib import Path

from app.engine.spec import (
    ENCODER_ONLY_MODEL_TYPES,
    POST_NORM_MODEL_TYPES,
    QK_NORM_MODEL_TYPES,
    SANDWICH_NORM_MODEL_TYPES,
    VISION_ARCHS,
    VISION_MODEL_TYPES,
)
from app.graph.topology import MOE_TYPES

TRAITS_PATH = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "src"
    / "engine"
    / "families"
    / "traits.json"
)


def test_family_traits_json_matches_python() -> None:
    assert TRAITS_PATH.exists(), f"Missing shared traits file: {TRAITS_PATH}"
    traits = json.loads(TRAITS_PATH.read_text(encoding="utf-8"))

    assert set(traits["qkNormModelTypes"]) == QK_NORM_MODEL_TYPES
    assert set(traits["postNormModelTypes"]) == POST_NORM_MODEL_TYPES
    assert set(traits["sandwichNormModelTypes"]) == SANDWICH_NORM_MODEL_TYPES
    assert set(traits["encoderOnlyModelTypes"]) == ENCODER_ONLY_MODEL_TYPES
    assert set(traits["visionModelTypes"]) == VISION_MODEL_TYPES
    assert set(traits["visionArchitectures"]) == VISION_ARCHS
    assert set(traits["moeTypes"]) == MOE_TYPES

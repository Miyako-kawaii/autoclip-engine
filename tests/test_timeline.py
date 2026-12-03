"""Unit tests for BeatSheet v1 schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from autoclip.timeline.models import BeatItem, BeatSheet, KeywordShotCut, OverlayItem


def test_beat_sheet_validation_and_ost_takeover_override() -> None:
    bs = BeatSheet(
        project_id="la_casa_p01",
        series_slug="la_casa_de_papel",
        beats=[
            BeatItem(
                id="b001",
                act="prologue",
                atom_type="NARRATION",
                narration_text="这群劫匪居然在印钞厂里唱起了歌。",
                keyword_cuts=[
                    KeywordShotCut(
                        trigger_word="印钞厂",
                        source_file="S01E01.mp4",
                        src_in_ms=1000,
                        src_out_ms=4200,
                    )
                ],
            ),
            BeatItem(
                id="b002",
                act="climax",
                atom_type="SHOW_OST_TAKEOVER",
                source_file="S01E12.mp4",
                src_in_ms=56000,
                src_out_ms=75000,
                overlays=[
                    OverlayItem(
                        overlay_type="TOP_CONTEXT_NOTE",
                        text="教授说的话正是两人第一次见面时的对话",
                        anchor_norm=(0.5, 0.06),
                        rel_in_ms=500,
                        rel_out_ms=6500,
                    )
                ],
            ),
        ],
    )
    # SHOW_OST_TAKEOVER automatically enforces MUTE_OST_TAKEOVER on BGM
    assert bs.beats[1].bgm_override == "MUTE_OST_TAKEOVER"


def test_narration_requires_text_and_dialogue_requires_source() -> None:
    with pytest.raises(ValidationError):
        BeatItem(id="bad1", act="a", atom_type="NARRATION", narration_text="   ")

    with pytest.raises(ValidationError):
        BeatItem(id="bad2", act="a", atom_type="ORIGINAL_DIALOGUE", source_file="x.mp4")

"""Pydantic v2 contract for beat_sheet.v1.json declarative video editing timelines."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


AtomType = Literal[
    "NARRATION",
    "ORIGINAL_DIALOGUE",
    "SILENT_TENSION_CLIP",
    "SHOW_OST_TAKEOVER",
]

OverlayType = Literal[
    "TOP_CONTEXT_NOTE",
    "TIME_LOCATION_STAMP",
    "SCREEN_UI_TRANSLATION",
    "INLINE_SUBTITLE_NOTE",
    "CHARACTER_SIDE_CALLOUT",
    "FLASHBACK_CENTER_STAMP",
]

TransitionType = Literal["HARD_CUT", "WHITE_FLASH", "FADE_BLACK"]
BgmOverride = Literal["NORMAL", "DUCK", "MUTE_OST_TAKEOVER"]


class KeywordShotCut(BaseModel):
    trigger_word: str = ""
    align_mode: Literal["auto", "sentence_start", "clause_start", "exact_word"] = "auto"
    source_file: str
    src_in_ms: int = Field(ge=0)
    src_out_ms: int = Field(gt=0)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)

    @model_validator(mode="after")
    def _validate_range(self) -> "KeywordShotCut":
        if self.src_out_ms <= self.src_in_ms:
            raise ValueError("src_out_ms must be greater than src_in_ms")
        return self


class TransitionSpec(BaseModel):
    type: TransitionType = "HARD_CUT"
    duration_ms: int = Field(default=0, ge=0, le=1500)
    j_cut_ms: int = Field(default=0, le=0, ge=-1500)
    l_cut_ms: int = Field(default=0, ge=0, le=1500)


class SubtitleLine(BaseModel):
    rel_in_ms: int = Field(ge=0)
    rel_out_ms: int = Field(gt=0)
    text: str


class OverlayItem(BaseModel):
    overlay_type: OverlayType
    text: str
    target_term: str | None = None
    character_id: str | None = None
    orientation: Literal["horizontal", "vertical"] = "horizontal"
    preferred_side: Literal["left", "right", "center"] = "center"
    anchor_norm: tuple[float, float] = (0.5, 0.5)
    rel_in_ms: int = Field(default=0, ge=0)
    rel_out_ms: int = Field(gt=0)
    trigger_reason: str = ""
    color_hex: str | None = None


class BgmSegmentPlan(BaseModel):
    mood: str
    start_beat: str
    end_beat: str
    track_hint: str = ""
    local_audio_path: str | None = None


class BeatItem(BaseModel):
    id: str
    act: str
    atom_type: AtomType
    # Used by NARRATION
    narration_text: str = ""
    keyword_cuts: list[KeywordShotCut] = Field(default_factory=list)
    # Used by ORIGINAL_DIALOGUE / SILENT_TENSION_CLIP / SHOW_OST_TAKEOVER
    source_file: str | None = None
    src_in_ms: int | None = None
    src_out_ms: int | None = None
    reuse_source_hardsub: bool = True
    safe_pre_roll_ms: int | None = None
    safe_tail_bleed_ms: int | None = None
    subtitle_lines: list[SubtitleLine] = Field(default_factory=list)
    overlays: list[OverlayItem] = Field(default_factory=list)
    transition_out: TransitionSpec = Field(default_factory=TransitionSpec)
    bgm_override: BgmOverride | None = None
    source_audio_gain_db: float | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_atom_rules(self) -> "BeatItem":
        if self.atom_type == "NARRATION":
            if not self.narration_text.strip():
                raise ValueError(f"Beat {self.id}: NARRATION requires non-empty narration_text")
        else:
            if not self.source_file or self.src_in_ms is None or self.src_out_ms is None:
                raise ValueError(
                    f"Beat {self.id}: {self.atom_type} requires source_file, src_in_ms and src_out_ms"
                )
            if self.src_out_ms <= self.src_in_ms:
                raise ValueError(f"Beat {self.id}: src_out_ms must be > src_in_ms")
            if self.atom_type == "SHOW_OST_TAKEOVER":
                self.bgm_override = "MUTE_OST_TAKEOVER"
        return self


class BeatSheet(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    project_id: str
    series_slug: str
    season: int = 1
    part_number: int = 1
    style_id: str = "suspense_storyteller"
    fps: float = 25.0
    resolution: tuple[int, int] = (1920, 1080)
    hardsub_mask_mode: Literal[
        "NONE", "BLACK_BAR_COVER", "FROSTED_GRADIENT_NARRATION_ONLY"
    ] = "NONE"
    hardsub_roi_norm: tuple[float, float, float, float] | None = None
    bgm_plan: list[BgmSegmentPlan] = Field(default_factory=list)
    beats: list[BeatItem] = Field(default_factory=list)

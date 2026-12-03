"""Pydantic schemas for the Obsidian 3-tier dual-ledger Vault."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SeriesMeta(BaseModel):
    series_slug: str
    title_zh: str
    title_original: str = ""
    original_language: str = "es"
    edition_note: str = ""
    style_id: str = "suspense_storyteller"
    seasons: list[int] = Field(default_factory=lambda: [1])


class CharacterAlias(BaseModel):
    text: str
    original: str = ""
    clarification_note: str = ""
    audience_familiarity: Literal["low", "medium", "high"] = "low"


class CharacterRelationship(BaseModel):
    target_id: str
    relation: str
    revealed_in_part: int = 1


class CharacterEntry(BaseModel):
    id: str
    canonical_name: str
    tts_pronunciation: dict[str, str] = Field(default_factory=dict)
    aliases: list[CharacterAlias] = Field(default_factory=list)
    forbidden_variants: list[str] = Field(default_factory=list)
    visual_signature: str = ""
    role_tags: list[str] = Field(default_factory=list)
    status: Literal["alive", "dead", "captured", "missing", "unknown"] = "alive"
    first_seen_part: int | None = None
    last_seen_part: int | None = None
    key_relationships: list[CharacterRelationship] = Field(default_factory=list)


class LockedFact(BaseModel):
    id: str
    category: str = "general"
    canonical_value: str
    forbidden_contradictions: list[str] = Field(default_factory=list)
    revealed_in_part: int = 1
    note: str = ""


class ForeshadowEntry(BaseModel):
    id: str
    summary: str
    planted_in_ep: str = ""
    planted_in_part: int | None = None
    payoff_in_ep: str = ""
    payoff_in_part: int | None = None
    status: Literal["UNPLANTED", "PLANTED", "PAID_OFF"] = "UNPLANTED"


class SceneTruthBeat(BaseModel):
    scene_id: str
    start_ms: int
    end_ms: int
    location: str = ""
    characters_present: list[str] = Field(default_factory=list)
    summary: str = ""
    candidate_atom: Literal[
        "NARRATION",
        "ORIGINAL_DIALOGUE",
        "SILENT_TENSION_CLIP",
        "SHOW_OST_TAKEOVER",
    ] = "NARRATION"
    is_masked_or_ambiguous: bool = False
    emotional_peak: int = Field(default=3, ge=1, le=5)
    dialogue_highlights: list[str] = Field(default_factory=list)


class EpisodeTruth(BaseModel):
    season: int
    episode: int
    source_file: str
    duration_ms: int
    subtitle_source_kind: str = "none"
    subtitle_srt_path: str = ""
    hardsub_mask_mode: str = "NONE"
    one_line_logline: str = ""
    plot_threads: list[str] = Field(default_factory=list)
    scenes: list[SceneTruthBeat] = Field(default_factory=list)
    facts_revealed: list[str] = Field(default_factory=list)

    @property
    def episode_code(self) -> str:
        return f"S{self.season:02d}E{self.episode:02d}"


class HighlightClipRef(BaseModel):
    clip_id: str
    description: str
    source_file: str
    start_ms: int
    end_ms: int
    introduced_in_part: int


class AudienceState(BaseModel):
    season: int
    part_number: int
    covered_episodes: list[str] = Field(default_factory=list)
    known_character_ids: list[str] = Field(default_factory=list)
    character_last_seen_part: dict[str, int] = Field(default_factory=dict)
    known_fact_ids: list[str] = Field(default_factory=list)
    revealed_alias_keys: list[str] = Field(default_factory=list)
    dormant_facts_to_recall: list[str] = Field(default_factory=list)
    highlight_bank: list[HighlightClipRef] = Field(default_factory=list)
    unresolved_hooks: list[str] = Field(default_factory=list)


class SeasonRecapCapsule(BaseModel):
    season: int
    summary_bullets: list[str] = Field(default_factory=list)
    key_survivor_statuses: dict[str, str] = Field(default_factory=dict)
    carryover_foreshadow_ids: list[str] = Field(default_factory=list)
    new_viewer_bridge_notes: list[str] = Field(default_factory=list)

"""Deterministic quality guardrails: canonical names, fact consistency, anti-spoiler & callout triggers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from autoclip.vault.schema import AudienceState, CharacterEntry, LockedFact


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    rule: str
    message: str
    offending_token: str = ""
    suggestion: str = ""


class CalloutRecommendation(BaseModel):
    character_id: str
    canonical_name: str
    trigger_reason: Literal[
        "FIRST_APPEARANCE", "REAPPEARANCE_DECAY", "MASKED_OR_AMBIGUOUS_VISUAL"
    ]
    overlay_type: Literal["CHARACTER_SIDE_CALLOUT"] = "CHARACTER_SIDE_CALLOUT"
    orientation: Literal["vertical"] = "vertical"


class AliasClarificationRecommendation(BaseModel):
    character_id: str
    alias_text: str
    clarification_note: str
    formatted_inline: str


def validate_canonical_names(
    script_text: str,
    characters: list[CharacterEntry],
) -> list[ValidationIssue]:
    """Catch homophone name drift and leftover script-tag artifacts like stray '原话'."""
    issues: list[ValidationIssue] = []

    for char in characters:
        for bad in char.forbidden_variants:
            if bad and bad in script_text:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        rule="CANONICAL_NAME_DRIFT",
                        message=f"检测到人名译名漂移 '{bad}'，应统一锁定为 '{char.canonical_name}'。",
                        offending_token=bad,
                        suggestion=char.canonical_name,
                    )
                )

    for residue in ("原话", "[原声]", "【旁白】", "（旁白）"):
        if residue in script_text:
            issues.append(
                ValidationIssue(
                    severity="error",
                    rule="SCRIPT_TAG_RESIDUE",
                    message=f"台词文本残留了脚本标记 '{residue}'，请清理后再送配音与字幕。",
                    offending_token=residue,
                    suggestion="",
                )
            )

    return issues


def validate_locked_facts(
    script_text: str,
    facts: list[LockedFact],
    target_part: int,
) -> list[ValidationIssue]:
    """Catch numerical/setting contradictions and premature spoiler leaks."""
    issues: list[ValidationIssue] = []
    for fact in facts:
        for bad in fact.forbidden_contradictions:
            if bad and bad in script_text:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        rule="FACT_CONTRADICTION",
                        message=(
                            f"事实冲突（{fact.id}）：文中出现 '{bad}'，"
                            f"与 Vault 锁定事实 '{fact.canonical_value}' 矛盾。"
                        ),
                        offending_token=bad,
                        suggestion=fact.canonical_value,
                    )
                )
        if fact.revealed_in_part > target_part and fact.canonical_value in script_text:
            issues.append(
                ValidationIssue(
                    severity="error",
                    rule="ANTI_SPOILER_VIOLATION",
                    message=(
                        f"疑似提前剧透（{fact.id}）：'{fact.canonical_value}' 计划在第 "
                        f"{fact.revealed_in_part} 期揭晓，但当前正在编排第 {target_part} 期！"
                    ),
                    offending_token=fact.canonical_value,
                    suggestion="改为隐晦悬念暗钉，或移除该提前揭晓信息。",
                )
            )
    return issues


def compute_callout_triggers(
    scene_character_ids: list[str],
    *,
    is_masked_or_ambiguous: bool,
    target_part: int,
    characters: list[CharacterEntry],
    audience_state: AudienceState | None,
    reappearance_gap_parts: int = 2,
) -> list[CalloutRecommendation]:
    """Deterministically compute Tier-4 vertical side character callouts for a scene."""
    char_map = {c.id: c for c in characters}
    known_ids = set(audience_state.known_character_ids) if audience_state else set()
    last_seen = audience_state.character_last_seen_part if audience_state else {}

    recs: list[CalloutRecommendation] = []
    seen_in_scene: set[str] = set()
    for cid in scene_character_ids:
        if cid in seen_in_scene or cid not in char_map:
            continue
        seen_in_scene.add(cid)
        char = char_map[cid]

        if is_masked_or_ambiguous:
            recs.append(
                CalloutRecommendation(
                    character_id=cid,
                    canonical_name=char.canonical_name,
                    trigger_reason="MASKED_OR_AMBIGUOUS_VISUAL",
                )
            )
        elif cid not in known_ids:
            recs.append(
                CalloutRecommendation(
                    character_id=cid,
                    canonical_name=char.canonical_name,
                    trigger_reason="FIRST_APPEARANCE",
                )
            )
        elif cid in last_seen and (target_part - last_seen[cid]) >= reappearance_gap_parts:
            recs.append(
                CalloutRecommendation(
                    character_id=cid,
                    canonical_name=char.canonical_name,
                    trigger_reason="REAPPEARANCE_DECAY",
                )
            )
    return recs


def detect_inline_alias_clarifications(
    dialogue_line: str,
    characters: list[CharacterEntry],
    audience_state: AudienceState | None,
) -> list[AliasClarificationRecommendation]:
    """Detect low-familiarity real names/aliases in original dialogue needing Tier-3 parenthetical notes."""
    revealed_keys = set(audience_state.revealed_alias_keys) if audience_state else set()
    recs: list[AliasClarificationRecommendation] = []
    for char in characters:
        for alias in char.aliases:
            key = f"{char.id}:{alias.text}"
            if (
                alias.text
                and alias.clarification_note
                and alias.text in dialogue_line
                and alias.audience_familiarity == "low"
                and key not in revealed_keys
            ):
                recs.append(
                    AliasClarificationRecommendation(
                        character_id=char.id,
                        alias_text=alias.text,
                        clarification_note=alias.clarification_note,
                        formatted_inline=f"{alias.text}（{alias.clarification_note}）",
                    )
                )
    return recs

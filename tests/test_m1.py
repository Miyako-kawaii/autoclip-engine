"""Unit & integration tests for M1 local engine (subtitles, Obsidian Vault, validators)."""

from __future__ import annotations

from pathlib import Path

from autoclip.media.subtitles import parse_ass, parse_srt, write_srt
from autoclip.vault.manager import VaultManager
from autoclip.vault.schema import (
    AudienceState,
    CharacterAlias,
    CharacterEntry,
    EpisodeTruth,
    ForeshadowEntry,
    HighlightClipRef,
    LockedFact,
    SceneTruthBeat,
    SeasonRecapCapsule,
    SeriesMeta,
)
from autoclip.vault.validator import (
    compute_callout_triggers,
    detect_inline_alias_clarifications,
    validate_canonical_names,
    validate_locked_facts,
)


def test_srt_and_ass_roundtrip(tmp_path: Path) -> None:
    srt_text = (
        "1\n00:00:01,200 --> 00:00:03,800\n{\\an8}欢迎来到皇家印钞厂\n\n"
        "2\n00:00:04,500 --> 00:00:07,000\n绝不允许流一滴血。\n"
    )
    cues = parse_srt(srt_text)
    assert len(cues) == 2
    assert cues[0].start_ms == 1200
    assert cues[0].text == "欢迎来到皇家印钞厂"

    out_srt = write_srt(cues, tmp_path / "out.srt")
    reloaded = parse_srt(out_srt.read_text(encoding="utf-8"))
    assert len(reloaded) == 2
    assert reloaded[1].text == "绝不允许流一滴血。"

    ass_text = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:01:02.50,0:01:05.10,Default,,0,0,0,,{\\fs22}赛吉欧！\\N我来殿后\n"
    )
    ass_cues = parse_ass(ass_text)
    assert len(ass_cues) == 1
    assert ass_cues[0].start_ms == 62500
    assert "赛吉欧！" in ass_cues[0].text


def test_obsidian_vault_dual_ledger_and_validators(tmp_path: Path) -> None:
    vm = VaultManager(tmp_path / "la_casa_vault")
    vm.init_series(
        SeriesMeta(
            series_slug="la_casa_de_papel",
            title_zh="纸钞屋",
            title_original="La Casa de Papel",
            original_language="es",
            seasons=[1, 2],
        )
    )

    chars = [
        CharacterEntry(
            id="char_professor",
            canonical_name="教授",
            aliases=[
                CharacterAlias(
                    text="赛吉欧",
                    original="Sergio",
                    clarification_note="教授的真名",
                    audience_familiarity="low",
                )
            ],
            role_tags=["幕后主谋"],
        ),
        CharacterEntry(
            id="char_denver",
            canonical_name="丹佛",
            forbidden_variants=["丹福", "单福", "丹弗"],
            role_tags=["冲动执行者"],
        ),
        CharacterEntry(
            id="char_raquel",
            canonical_name="拉克尔",
            forbidden_variants=["克拉尔"],
            role_tags=["女谈判专家"],
        ),
        CharacterEntry(
            id="char_arturo",
            canonical_name="阿图罗",
            forbidden_variants=["阿杜罗"],
            role_tags=["印钞厂厂长"],
        ),
    ]
    vm.upsert_characters(chars)
    assert len(vm.load_characters()) == 4

    facts = [
        LockedFact(
            id="fact_print_days",
            category="plan",
            canonical_value="13天",
            forbidden_contradictions=["12天"],
            revealed_in_part=1,
        ),
        LockedFact(
            id="fact_berlin_brothers",
            category="relationship",
            canonical_value="柏林是教授的亲哥哥",
            revealed_in_part=10,
        ),
    ]
    vm.upsert_facts(facts)

    vm.save_foreshadowing(
        [
            ForeshadowEntry(
                id="fs_parker_red_phone",
                summary="帕克是英国大使女儿，只有她的手机标注红字",
                planted_in_ep="S01E01",
                planted_in_part=1,
                payoff_in_ep="S01E01",
                payoff_in_part=1,
                status="PAID_OFF",
            )
        ]
    )

    vm.save_episode_truth(
        EpisodeTruth(
            season=1,
            episode=1,
            source_file="S01E01.mp4",
            duration_ms=4200000,
            subtitle_source_kind="hardsub_ocr",
            hardsub_mask_mode="FROSTED_GRADIENT_NARRATION_ONLY",
            one_line_logline="教授率8名劫匪潜入皇家印钞厂开启24亿印钞大计",
            scenes=[
                SceneTruthBeat(
                    scene_id="sc_001",
                    start_ms=10000,
                    end_ms=45000,
                    location="印钞厂大厅",
                    characters_present=["char_denver", "char_arturo"],
                    candidate_atom="ORIGINAL_DIALOGUE",
                    is_masked_or_ambiguous=True,
                    emotional_peak=5,
                )
            ],
        )
    )
    loaded_ep = vm.load_episode_truth(1, 1)
    assert loaded_ep.episode_code == "S01E01"
    assert loaded_ep.scenes[0].is_masked_or_ambiguous is True

    state_p1 = AudienceState(
        season=1,
        part_number=1,
        covered_episodes=["S01E01"],
        known_character_ids=["char_professor", "char_denver"],
        character_last_seen_part={"char_professor": 1, "char_denver": 1},
        known_fact_ids=["fact_print_days"],
        highlight_bank=[
            HighlightClipRef(
                clip_id="hl_team_assemble",
                description="9人庄园集结镜头",
                source_file="S01E01.mp4",
                start_ms=90000,
                end_ms=97000,
                introduced_in_part=1,
            )
        ],
    )
    vm.save_audience_state(state_p1)
    assert vm.load_latest_audience_state(1) is not None

    vm.save_recap_capsule(
        SeasonRecapCapsule(
            season=1,
            summary_bullets=["皇家印钞厂24亿劫案成功脱身，柏林殿后牺牲"],
            new_viewer_bridge_notes=["莫妮卡的孩子生父是阿图罗"],
        )
    )
    assert vm.load_recap_capsule(1) is not None

    # Validate name drift, residue, fact contradiction & spoiler lock
    bad_script = "原话 丹福告诉克拉尔，他们要在12天内印完钱，而且柏林是教授的亲哥哥。"
    issues = validate_canonical_names(bad_script, vm.load_characters()) + validate_locked_facts(
        bad_script, vm.load_facts(), target_part=2
    )
    rules = {i.rule for i in issues}
    assert "CANONICAL_NAME_DRIFT" in rules
    assert "SCRIPT_TAG_RESIDUE" in rules
    assert "FACT_CONTRADICTION" in rules
    assert "ANTI_SPOILER_VIOLATION" in rules

    # Validate Tier-4 callout triggers (masked rooftop + first appearance + reappearance decay)
    masked_recs = compute_callout_triggers(
        ["char_denver", "char_arturo"],
        is_masked_or_ambiguous=True,
        target_part=2,
        characters=chars,
        audience_state=state_p1,
    )
    assert all(r.trigger_reason == "MASKED_OR_AMBIGUOUS_VISUAL" for r in masked_recs)

    normal_recs = compute_callout_triggers(
        ["char_denver", "char_raquel"],
        is_masked_or_ambiguous=False,
        target_part=4,
        characters=chars,
        audience_state=state_p1,
    )
    reason_map = {r.character_id: r.trigger_reason for r in normal_recs}
    assert reason_map["char_denver"] == "REAPPEARANCE_DECAY"
    assert reason_map["char_raquel"] == "FIRST_APPEARANCE"

    # Validate Tier-3 inline alias clarification
    alias_recs = detect_inline_alias_clarifications(
        "赛吉欧！快引爆地道！",
        characters=chars,
        audience_state=state_p1,
    )
    assert len(alias_recs) == 1
    assert alias_recs[0].formatted_inline == "赛吉欧（教授的真名）"

    # Briefing packet works cleanly
    brief = vm.build_context_briefing(season=2, target_part=13)
    assert brief["previous_season_capsule"] is not None

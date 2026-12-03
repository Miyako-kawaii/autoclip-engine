"""Unit tests for M3 pipeline: preview_no_tts, snapper, 4-tier ASS overlays & JianYing draft."""

from __future__ import annotations

import json
from pathlib import Path

from autoclip.exporters.jianying_draft import export_jianying_draft
from autoclip.media.subtitles import SubtitleCue
from autoclip.timeline.dialogue_guard import snap_dialogue_beats_to_complete_cues
from autoclip.timeline.models import (
    BeatItem,
    BeatSheet,
    BgmSegmentPlan,
    KeywordShotCut,
    OverlayItem,
    TransitionSpec,
)
from autoclip.timeline.overlays import (
    build_ass_subtitles,
    format_vertical_ass_text,
    hex_rgb_to_ass_bgr,
)
from autoclip.timeline.snapper import (
    exact_rational_fps,
    export_narration_script_md,
    resolve_beat_sheet,
)
from autoclip.tts.preview_no_tts import PreviewNoTtsAdapter


def test_ass_color_and_vertical_formatting() -> None:
    assert hex_rgb_to_ass_bgr("#E53935") == "&H003539E5"
    assert hex_rgb_to_ass_bgr("#4FC3F7") == "&H00F7C34F"
    assert format_vertical_ass_text("莫斯科") == r"莫\N斯\N科"
    assert exact_rational_fps(23.98) == (24000, 1001)
    assert exact_rational_fps(29.97) == (30000, 1001)
    assert exact_rational_fps(25.0) == (25, 1)


def test_dialogue_guard_prevents_mid_sentence_chopping(tmp_path: Path) -> None:
    src = str((tmp_path / "movie.mp4").resolve())
    sheet = BeatSheet(
        project_id="dg_test",
        series_slug="test",
        beats=[
            BeatItem(
                id="b1",
                act="a",
                atom_type="ORIGINAL_DIALOGUE",
                source_file=src,
                src_in_ms=10500,   # lands mid-cue (10000..12000)
                src_out_ms=14500,  # cuts off mid-cue (14000..15800) with short hanging clause!
            )
        ],
    )
    cues = [
        SubtitleCue(index=1, start_ms=10000, end_ms=12000, text="让我告诉你"),
        SubtitleCue(index=2, start_ms=14000, end_ms=15800, text="我"),
        SubtitleCue(index=3, start_ms=16100, end_ms=18000, text="很感激你！"),
    ]
    patched, adjs = snap_dialogue_beats_to_complete_cues(
        sheet, {src: cues}, use_audio_silence_snap=False
    )
    assert len(adjs) == 1
    assert patched.beats[0].src_in_ms <= 9750
    assert patched.beats[0].src_out_ms >= 18500
    assert adjs[0].last_cue_text == "很感激你！"


def test_dialogue_guard_clamps_clear_of_adjacent_excluded_cues(tmp_path: Path) -> None:
    src = str((tmp_path / "movie.mp4").resolve())
    sheet = BeatSheet(
        project_id="dg_tight_test",
        series_slug="test",
        beats=[
            BeatItem(
                id="b02",
                act="a",
                atom_type="ORIGINAL_DIALOGUE",
                source_file=src,
                src_in_ms=20000,   # touches prev_cue end (20000)
                src_out_ms=24800,  # touches next_cue start (24800)!
            )
        ],
    )
    cues = [
        SubtitleCue(index=1, start_ms=17000, end_ms=20000, text="不然怎会值1千万"),
        SubtitleCue(index=2, start_ms=20000, end_ms=24000, text="金钱比生命更珍贵"),
        SubtitleCue(index=3, start_ms=24800, end_ms=28000, text="读书不成不事生产"),
    ]
    patched, _ = snap_dialogue_beats_to_complete_cues(
        sheet, {src: cues}, use_audio_silence_snap=False
    )
    b = patched.beats[0]
    # Must NEVER pull back into prev_cue (17000..20000)
    assert b.src_in_ms == 20000
    assert b.safe_pre_roll_ms == 0
    # Must end clear of next_cue (24800) and cap safe_tail_bleed_ms strictly before next_cue
    assert b.src_out_ms <= 24660
    assert b.safe_tail_bleed_ms is not None
    assert b.src_out_ms + b.safe_tail_bleed_ms <= 24700


def test_ffmpeg_render_zero_drift_with_slowed_segment(tmp_path: Path) -> None:
    from autoclip.config import get_ffmpeg_bin, run_subprocess
    from autoclip.exporters.ffmpeg_render import render_timeline_to_mp4

    src = tmp_path / "src_23976.mp4"
    run_subprocess(
        [
            get_ffmpeg_bin(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24000/1001:duration=12",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=12",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ]
    )
    # Construct a narration beat whose clip is slightly shorter than speech -> forces speed ~0.82!
    sheet = BeatSheet(
        project_id="drift_test",
        series_slug="test",
        fps=23.98,
        resolution=(320, 180),
        beats=[
            BeatItem(
                id="b1",
                act="a",
                atom_type="NARRATION",
                narration_text="这是一段用来测试慢放拼接绝对不产生音画漂移的解说台词内容。",
                keyword_cuts=[
                    KeywordShotCut(
                        trigger_word="",
                        source_file=str(src),
                        src_in_ms=500,
                        src_out_ms=5500,  # ~5.0s vs ~5.9s narration -> speed ~0.84
                    )
                ],
            ),
            BeatItem(
                id="b2",
                act="a",
                atom_type="ORIGINAL_DIALOGUE",
                source_file=str(src),
                src_in_ms=5500,
                src_out_ms=8000,
            ),
        ],
    )
    adapter = PreviewNoTtsAdapter(speech_rate_cps=5.2)
    tl = resolve_beat_sheet(sheet, adapter, tmp_path / "work")
    assert any(seg.speed < 0.95 for seg in tl.video_segments)

    res = render_timeline_to_mp4(
        tl,
        tmp_path / "out.mp4",
        tmp_path / "work",
        preset="ultrafast",
        crf=28,
        normalize_lufs=True,
    )
    assert abs(res.duration_drift_ms) <= 60, f"Unexpected drift: {res.duration_drift_ms}ms"


def test_natural_zh_subtitle_wrapping_never_splits_words() -> None:
    from autoclip.timeline.snapper import _split_clause_naturally

    lines = _split_clause_naturally("被冷血的兵藤会长剥夺全部地位发配地下帝国劳役", max_chars=16)
    assert len(lines) == 2
    assert all(len(ln) <= 16 for ln in lines)
    # Must NEVER chop the word '全部' into '剥夺全' + '部地位'
    assert not any(ln.endswith("剥夺全") for ln in lines)
    assert any("全部" in ln for ln in lines)


def test_snapper_never_overruns_source_out_boundary(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"fake")
    sheet = BeatSheet(
        project_id="no_overrun_test",
        series_slug="test",
        beats=[
            BeatItem(
                id="b1",
                act="a",
                atom_type="NARRATION",
                narration_text="这是一段长达十秒以上的长旁白解说台词，绝对不允许把画面越界延展到下一个完全无关的电影场景里去。",
                keyword_cuts=[
                    KeywordShotCut(
                        trigger_word="",
                        source_file=str(src),
                        src_in_ms=10000,
                        src_out_ms=15000,  # strict 5s clip vs ~9s narration
                    )
                ],
                source_audio_gain_db=-12.0,
            )
        ],
    )
    tl = resolve_beat_sheet(sheet, PreviewNoTtsAdapter(speech_rate_cps=5.2), tmp_path / "work")
    assert tl.video_segments[0].src_out_ms <= 15000
    assert tl.beats[0].source_audio_gain_db == -12.0


def test_resolve_snapper_ass_script_and_jianying_draft(tmp_path: Path) -> None:
    fake_src = tmp_path / "S01E01.mp4"
    fake_src.write_bytes(b"fake")

    sheet = BeatSheet(
        project_id="unit_test_p01",
        series_slug="la_casa",
        fps=25.0,
        resolution=(1920, 1080),
        hardsub_mask_mode="FROSTED_GRADIENT_NARRATION_ONLY",
        hardsub_roi_norm=(0.10, 0.90, 0.85, 0.97),
        bgm_plan=[BgmSegmentPlan(mood="suspense_pulse", start_beat="b01", end_beat="b03", track_hint="dark_pulse")],
        beats=[
            BeatItem(
                id="b01",
                act="prologue",
                atom_type="NARRATION",
                narration_text="这群戴着达利面具的劫匪，竟然在皇家印钞厂里印起了二十四亿欧元。",
                keyword_cuts=[
                    KeywordShotCut(trigger_word="达利面具", source_file=str(fake_src), src_in_ms=1000, src_out_ms=6000),
                    KeywordShotCut(trigger_word="皇家印钞厂", source_file=str(fake_src), src_in_ms=8000, src_out_ms=14000),
                ],
                overlays=[
                    OverlayItem(
                        overlay_type="TIME_LOCATION_STAMP",
                        text="（两年后 巴拿马南部）",
                        anchor_norm=(0.50, 0.78),
                        rel_in_ms=200,
                        rel_out_ms=2500,
                    ),
                    OverlayItem(
                        overlay_type="INLINE_SUBTITLE_NOTE",
                        text="（西班牙皇家造币厂）",
                        target_term="皇家印钞厂",
                        anchor_norm=(0.50, 0.84),
                        rel_in_ms=500,
                        rel_out_ms=4000,
                    ),
                ],
                transition_out=TransitionSpec(type="HARD_CUT", j_cut_ms=-400),
            ),
            BeatItem(
                id="b02",
                act="climax",
                atom_type="ORIGINAL_DIALOGUE",
                source_file=str(fake_src),
                src_in_ms=20000,
                src_out_ms=25000,
                reuse_source_hardsub=True,
                overlays=[
                    OverlayItem(
                        overlay_type="CHARACTER_SIDE_CALLOUT",
                        character_id="char_denver",
                        text="丹佛",
                        orientation="vertical",
                        anchor_norm=(0.08, 0.36),
                        rel_in_ms=300,
                        rel_out_ms=3500,
                    ),
                    OverlayItem(
                        overlay_type="TOP_CONTEXT_NOTE",
                        text="教授说的话正是两人第一次见面时的对话",
                        anchor_norm=(0.50, 0.06),
                        rel_in_ms=400,
                        rel_out_ms=4200,
                    ),
                ],
                transition_out=TransitionSpec(type="WHITE_FLASH", duration_ms=350),
            ),
            BeatItem(
                id="b03",
                act="finale",
                atom_type="SHOW_OST_TAKEOVER",
                source_file=str(fake_src),
                src_in_ms=30000,
                src_out_ms=36000,
            ),
        ],
    )

    adapter = PreviewNoTtsAdapter(speech_rate_cps=5.4)
    tl = resolve_beat_sheet(sheet, adapter, tmp_path / "work")

    assert tl.total_frames > 0
    assert tl.audio_mode == "preview_no_tts"
    # Narration beat applies hardsub mask; dialogue/OST beats do NOT!
    assert tl.video_segments[0].apply_hardsub_mask is True
    assert tl.video_segments[1].apply_hardsub_mask is True
    assert tl.video_segments[2].apply_hardsub_mask is False
    # J-cut propagated to b02; b03 has MUTE_OST_TAKEOVER
    assert tl.beats[1].j_cut_ms == -400
    assert tl.beats[2].bgm_override == "MUTE_OST_TAKEOVER"
    # Subtitle lines wrapped cleanly <= 18 chars
    assert len(tl.subtitle_events) >= 2
    assert all(len(se.text) <= 18 for se in tl.subtitle_events)

    # Export narration_script.md
    script_md = export_narration_script_md(tl, tmp_path / "narration_script.md")
    md_text = script_md.read_text(encoding="utf-8")
    assert "解说台本与分镜执行单" in md_text
    assert "卡点: `皇家印钞厂`" in md_text
    assert "原剧神曲接管" in md_text

    # Export ASS overlays
    ass_path = build_ass_subtitles(tl, tmp_path / "overlays.ass")
    ass_txt = ass_path.read_text(encoding="utf-8-sig")
    assert r"丹\N佛" in ass_txt
    assert "（两年后 巴拿马南部）" in ass_txt
    assert "教授说的话正是两人第一次见面时的对话" in ass_txt
    assert "Tier3InlineNote" in ass_txt
    assert "（西班牙皇家造币厂）" in ass_txt

    # Export JianYing multi-track draft
    jy_res = export_jianying_draft(tl, tmp_path / "jy_out")
    content = json.loads(Path(jy_res.draft_content_path).read_text(encoding="utf-8"))
    track_names = {t["name"] for t in content["tracks"]}
    assert "V1_MAIN_VIDEO" in track_names
    assert "V2_HARDSUB_MASK_TOGGLE" in track_names
    assert "T1_MAIN_SUBTITLES" in track_names
    assert "T2_TIER1_TOP_CONTEXT" in track_names
    assert "T3_TIER2_TIME_UI_STAMPS" in track_names
    assert "T4_TIER4_CALLOUTS_FLASHBACK" in track_names
    assert "T5_BGM_MOOD_MARKERS" in track_names


def test_cross_sentence_cut_snaps_to_topic_onset_not_tail_noun(tmp_path: Path) -> None:
    from autoclip.timeline.sync_audit import audit_narration_visual_sync

    src = tmp_path / "kaiji.mp4"
    src.write_bytes(b"fake")
    sheet = BeatSheet(
        project_id="onset_sync_test",
        series_slug="kaiji",
        fps=24.0,
        beats=[
            BeatItem(
                id="b13",
                act="act2",
                atom_type="NARRATION",
                narration_text=(
                    "在这里，所有败者要像蚯蚓一样在地底苦干十五年，每天拼死挖隧道的工钱折合才三百五十日元。"
                    "细心的观众一定记牢这个画面：黑衣人往他们皮肤里烙印了微型监控晶片，这枚晶片将在决战时差点要了开司的命！"
                    "熬到发薪日，开司本想一分不花攒钱还债，结果班长递来了一罐冰镇啤酒。"
                ),
                keyword_cuts=[
                    KeywordShotCut(trigger_word="苦干十五年", source_file=str(src), src_in_ms=2024000, src_out_ms=2036000),
                    KeywordShotCut(trigger_word="监控晶片", source_file=str(src), src_in_ms=5645000, src_out_ms=5653500),
                    KeywordShotCut(trigger_word="冰镇啤酒", source_file=str(src), src_in_ms=2388000, src_out_ms=2400000),
                ],
            )
        ],
    )
    tl = resolve_beat_sheet(sheet, PreviewNoTtsAdapter(speech_rate_cps=5.2), tmp_path / "work")
    segs = tl.video_segments
    assert len(segs) == 3

    # Find when "熬到发薪日" subtitle starts
    payday_sub = next(s for s in tl.subtitle_events if "熬到发薪日" in s.text)
    chip_sub = next(s for s in tl.subtitle_events if "细心的观众" in s.text)

    # Cut 1 (microchip branding) must switch ON right when "细心的观众" begins (NOT 5s later at "监控晶片"!)
    assert abs(segs[1].tl_start_ms - chip_sub.tl_start_ms) <= 600
    # Cut 2 (payday/beer) must switch ON right when "熬到发薪日" begins (NOT 5s later at "冰镇啤酒"!)
    assert abs(segs[2].tl_start_ms - payday_sub.tl_start_ms) <= 600

    # Sync auditor must report ZERO stale-scene carryover issues!
    issues = audit_narration_visual_sync(sheet, tl)
    assert not any(i.code == "STALE_SCENE_CARRYOVER" for i in issues)


def test_sync_auditor_detects_missing_trigger_and_stale_carryover(tmp_path: Path) -> None:
    from autoclip.timeline.sync_audit import audit_narration_visual_sync

    src = tmp_path / "kaiji.mp4"
    src.write_bytes(b"fake")
    sheet = BeatSheet(
        project_id="stale_detect_test",
        series_slug="kaiji",
        fps=24.0,
        beats=[
            BeatItem(
                id="b1",
                act="act1",
                atom_type="NARRATION",
                narration_text=(
                    "黑衣人往他们皮肤里烙印了微型监控晶片，这枚晶片将在决战时差点要了开司的命！"
                    "熬到发薪日，开司本想一分不花攒钱还债，结果班长递来了一罐冰镇啤酒。"
                ),
                keyword_cuts=[
                    KeywordShotCut(trigger_word="监控晶片", source_file=str(src), src_in_ms=5645000, src_out_ms=5653500),
                    # Force exact_word on tail noun -> intentionally reproduces stale carryover bug!
                    KeywordShotCut(
                        trigger_word="冰镇啤酒",
                        align_mode="exact_word",
                        source_file=str(src),
                        src_in_ms=2388000,
                        src_out_ms=2400000,
                    ),
                ],
            )
        ],
    )
    tl = resolve_beat_sheet(sheet, PreviewNoTtsAdapter(speech_rate_cps=5.2), tmp_path / "work")
    issues = audit_narration_visual_sync(sheet, tl)
    assert any(i.code == "STALE_SCENE_CARRYOVER" for i in issues)


def test_volc_audio_gen_bgm_opt_in_and_mock_parse(tmp_path: Path, monkeypatch) -> None:
    import base64
    from autoclip.exporters import bgm_library

    called = {"count": 0}
    real_synth = bgm_library.synthesize_mood_bgm_wav

    def _fake_volc(mood: str, hint: str, out_wav: Path, **kw):
        called["count"] += 1
        return real_synth(mood, out_wav, track_hint=hint)

    monkeypatch.setattr(bgm_library, "_try_volc_audio_gen_bgm", _fake_volc)
    monkeypatch.setenv("VOLC_TTS_API_KEY", "dummy-key")
    monkeypatch.delenv("VOLC_AUDIO_GEN_ENABLE", raising=False)

    src = tmp_path / "m.mp4"
    src.write_bytes(b"fake")
    sheet = BeatSheet(
        project_id="bgm_optin_test",
        series_slug="test",
        bgm_plan=[BgmSegmentPlan(mood="cold_open_dread", start_beat="b1", end_beat="b1")],
        beats=[
            BeatItem(
                id="b1",
                act="a",
                atom_type="NARRATION",
                narration_text="测试配乐路由权限开关。",
                keyword_cuts=[KeywordShotCut(source_file=str(src), src_in_ms=0, src_out_ms=3000)],
            )
        ],
    )
    tl1 = resolve_beat_sheet(sheet, PreviewNoTtsAdapter(), tmp_path / "w1")
    bgm_library.ensure_bgm_tracks(tl1, tmp_path / "c1", provider="auto")
    # Default provider="auto" must NOT spend Volcengine audio-gen quota unless explicitly opted in!
    assert called["count"] == 0

    tl2 = resolve_beat_sheet(sheet, PreviewNoTtsAdapter(), tmp_path / "w2")
    res = bgm_library.ensure_bgm_tracks(tl2, tmp_path / "c2", provider="volc_audio_gen")
    assert called["count"] == 1
    assert len(res) == 1 and Path(res[0]).name == "volc_bgm_cold_open_dread.wav"
    # Verify cinema breath lead-in after ORIGINAL_DIALOGUE & hall reverb / BGM dynamics helpers
    from autoclip.exporters.audio_mixer import _level_bgm_dynamics, _synthesize_hall_reverb_ringout
    import numpy as np

    # Build a synthetic crescendo track (quiet first half, loud second half) -> leveller must tame swell
    quiet = np.full((48000 * 3, 2), 0.02, dtype=np.float32)
    loud = np.full((48000 * 3, 2), 0.25, dtype=np.float32)
    leveled = _level_bgm_dynamics(np.concatenate([quiet, loud], axis=0))
    rms_second_half = float(np.sqrt(np.mean(leveled[48000 * 3 :] ** 2)))
    assert rms_second_half <= 0.036

    # Hall reverb ringout must produce smooth decaying stereo tail
    t = np.linspace(0, 1.0, 48000, dtype=np.float32)
    tone = np.stack([np.sin(2 * np.pi * 440 * t) * 0.2, np.sin(2 * np.pi * 440 * t) * 0.2], axis=1)
    ring = _synthesize_hall_reverb_ringout(tone, seed_ms=400, ring_ms=1200)
    assert ring.shape[0] > 48000 and float(np.max(np.abs(ring[-4000:]))) < float(np.max(np.abs(ring[:12000])))

    del base64


def test_english_subtitle_wrapping_and_timing(tmp_path: Path) -> None:
    from autoclip.timeline.snapper import wrap_narration_to_timed_lines
    from autoclip.tts.base import WordTimestamp

    text = (
        "In 1947, banker Andy Dufresne is wrongly convicted of murder and sentenced to two life terms at Shawshank."
    )
    words = text.split()
    wts = [
        WordTimestamp(text=w, start_ms=i * 350, end_ms=(i + 1) * 350)
        for i, w in enumerate(words)
    ]
    events = wrap_narration_to_timed_lines(
        beat_id="b_en",
        text=text,
        word_timestamps=wts,
        beat_tl_start_ms=0,
        beat_duration_ms=len(words) * 350,
    )
    assert len(events) >= 2
    assert all(len(ev.text) <= 50 for ev in events)
    # Must NOT chop at 17-char CJK limit or split words mid-word
    assert any(len(ev.text) > 22 for ev in events)
    assert all("Dufresne" in ev.text or "Dufres" not in ev.text for ev in events)
    # Word timestamps must align monotonically and end cleanly at beat duration
    assert events[0].tl_start_ms == 0
    assert events[-1].tl_end_ms == len(words) * 350
    for a, b in zip(events, events[1:]):
        assert a.tl_end_ms <= b.tl_start_ms

    # Pure English timeline must auto-select a crisp Latin font in build_ass_subtitles
    src = tmp_path / "en_clip.mp4"
    src.write_bytes(b"fake")
    sheet = BeatSheet(
        project_id="en_font_test",
        series_slug="shawshank",
        beats=[
            BeatItem(
                id="b1",
                act="a",
                atom_type="NARRATION",
                narration_text="Andy dreams of Zihuatanejo, a quiet town on the Mexican Pacific coast.",
                keyword_cuts=[KeywordShotCut(trigger_word="Zihuatanejo", source_file=str(src), src_in_ms=0, src_out_ms=5000)],
                overlays=[
                    OverlayItem(
                        overlay_type="INLINE_SUBTITLE_NOTE",
                        text="(Mexican Pacific coastal town)",
                        target_term="Zihuatanejo",
                        anchor_norm=(0.5, 0.84),
                        rel_in_ms=0,
                        rel_out_ms=4000,
                    )
                ],
            )
        ],
    )
    tl = resolve_beat_sheet(sheet, PreviewNoTtsAdapter(), tmp_path / "w_en")
    ass_path = build_ass_subtitles(tl, tmp_path / "en.ass")
    ass_txt = ass_path.read_text(encoding="utf-8-sig")
    assert "Tier3InlineNote" in ass_txt
    assert "(Mexican Pacific coastal town)" in ass_txt
    assert "Microsoft YaHei" not in ass_txt

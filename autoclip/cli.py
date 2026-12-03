"""Command-line interface for Auto-Clip local execution engine (M1 + M3)."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from pathlib import Path

from autoclip import __version__
from autoclip.config import get_ffmpeg_bin
from autoclip.exporters.audio_mixer import mix_four_audio_tracks
from autoclip.exporters.bgm_library import ensure_bgm_tracks
from autoclip.exporters.ffmpeg_render import render_timeline_to_mp4
from autoclip.exporters.jianying_draft import export_jianying_draft
from autoclip.media.probe import probe_media
from autoclip.media.slicer import build_scene_contact_sheets, slice_native_preview_chunks
from autoclip.media.subtitle_ocr import extract_hardsub_ocr
from autoclip.media.subtitles import detect_hardsub_and_letterbox, extract_soft_subtitle
from autoclip.timeline.dialogue_guard import (
    load_cues_from_file,
    snap_dialogue_beats_to_complete_cues,
)
from autoclip.timeline.models import BeatSheet
from autoclip.timeline.shot_guard import trim_stray_shot_boundaries
from autoclip.timeline.snapper import export_narration_script_md, resolve_beat_sheet
from autoclip.timeline.sync_audit import audit_narration_visual_sync
from autoclip.timeline.visual_audit import render_visual_audit_boards
from autoclip.tts.doubao_tts import create_tts_adapter
from autoclip.vault.manager import VaultManager
from autoclip.vault.schema import EpisodeTruth, SeriesMeta
from autoclip.vault.validator import validate_canonical_names, validate_locked_facts


def _print_json(obj: object) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def cmd_doctor(_args: argparse.Namespace) -> int:
    """Report local runtime health, FFmpeg availability, and boolean API env status (never prints secrets)."""
    mods = [
        "pydantic",
        "yaml",
        "PIL",
        "numpy",
        "cv2",
        "rapidocr_onnxruntime",
        "jieba",
        "edge_tts",
        "imageio_ffmpeg",
    ]
    runtime_checks: dict[str, object] = {}
    for mod in mods:
        try:
            importlib.import_module(mod)
            runtime_checks[mod] = True
        except Exception as exc:
            runtime_checks[mod] = str(exc)

    try:
        ffmpeg_bin = get_ffmpeg_bin()
        runtime_checks["ffmpeg_bin"] = ffmpeg_bin
        ffmpeg_ok = bool(ffmpeg_bin)
    except Exception as exc:
        runtime_checks["ffmpeg_bin"] = f"ERR: {exc}"
        ffmpeg_ok = False

    has_key = bool(os.environ.get("VOLC_TTS_API_KEY", "").strip())
    has_appid = bool(os.environ.get("VOLC_TTS_APPID", "").strip())
    has_legacy_token = bool(os.environ.get("VOLC_TTS_TOKEN", "").strip())
    has_audio_gen_key = bool(os.environ.get("VOLC_AUDIO_GEN_API_KEY", "").strip()) or has_key
    audio_gen_enabled = os.environ.get("VOLC_AUDIO_GEN_ENABLE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }

    all_ok = ffmpeg_ok and all(runtime_checks.get(m) is True for m in mods)
    _print_json(
        {
            "status": "ready" if all_ok else "incomplete",
            "version": __version__,
            "os": platform.system(),
            "python": platform.python_version(),
            "executable": sys.executable,
            "runtime_checks": runtime_checks,
            "api_env_status": {
                "preview_no_tts_ready": True,
                "edge_tts_ready": runtime_checks.get("edge_tts") is True,
                "doubao_tts_v3_configured": has_key and has_appid,
                "doubao_tts_v1_configured": has_appid and has_legacy_token,
                "volc_audio_gen_key_configured": has_audio_gen_key,
                "volc_audio_gen_auto_enabled": audio_gen_enabled,
                "volc_tts_resource_id": os.environ.get("VOLC_TTS_RESOURCE_ID", "seed-tts-2.0"),
                "note": "Secret values are never printed. Configure API keys via environment variables only.",
            },
        }
    )
    return 0 if all_ok else 1


def cmd_probe(args: argparse.Namespace) -> int:
    res = probe_media(args.video)
    _print_json(res.model_dump())
    return 0


def cmd_detect_hardsub(args: argparse.Namespace) -> int:
    probe = probe_media(args.video)
    res = detect_hardsub_and_letterbox(
        args.video,
        probe,
        num_samples=args.samples,
        use_ocr_verify=not args.no_ocr_verify,
    )
    _print_json(res.model_dump())
    return 0


def cmd_ocr_subtitles(args: argparse.Namespace) -> int:
    probe = probe_media(args.video)
    roi_override = None
    if args.roi:
        parts = [float(x.strip()) for x in args.roi.split(",")]
        if len(parts) != 4:
            raise ValueError("--roi must be x1,x2,y1,y2 in normalized 0..1 coordinates")
        roi_override = (parts[0], parts[1], parts[2], parts[3])

    res = extract_hardsub_ocr(
        args.video,
        args.out_dir,
        probe,
        sample_fps=args.fps,
        prefer_chinese=not args.keep_all_langs,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        roi_override=roi_override,
    )
    _print_json(
        {
            "source_kind": res.source_kind,
            "srt_path": res.srt_path,
            "cue_count": len(res.cues),
            "sample_cues": [c.model_dump() for c in res.cues[:5]],
        }
    )
    return 0


def cmd_vault_init(args: argparse.Namespace) -> int:
    vm = VaultManager(args.vault_dir)
    meta = SeriesMeta(
        series_slug=args.slug,
        title_zh=args.title_zh,
        title_original=args.title_orig or "",
        original_language=args.lang,
        edition_note=args.edition or "",
        style_id=args.style,
        seasons=args.seasons or [1],
    )
    root = vm.init_series(meta)
    _print_json({"status": "initialized", "vault_root": str(root), "meta": meta.model_dump()})
    return 0


def cmd_vault_brief(args: argparse.Namespace) -> int:
    vm = VaultManager(args.vault_dir)
    brief = vm.build_context_briefing(season=args.season, target_part=args.part)
    _print_json(brief)
    return 0


def cmd_vault_validate(args: argparse.Namespace) -> int:
    vm = VaultManager(args.vault_dir)
    text = Path(args.text_file).read_text(encoding="utf-8")
    chars = vm.load_characters()
    facts = vm.load_facts()
    issues = validate_canonical_names(text, chars) + validate_locked_facts(
        text, facts, target_part=args.part
    )
    _print_json(
        {
            "passed": not any(i.severity == "error" for i in issues),
            "issue_count": len(issues),
            "issues": [i.model_dump() for i in issues],
        }
    )
    return 0 if not any(i.severity == "error" for i in issues) else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    vpath = Path(args.video).resolve()
    vm = VaultManager(args.vault_dir)
    ep_code = f"S{args.season:02d}E{args.episode:02d}"
    cache_dir = (
        Path(args.cache_dir).resolve()
        if args.cache_dir
        else (vm.root.parent / "ingest_cache" / ep_code)
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    probe = probe_media(vpath)
    sub_dir = cache_dir / "subtitles"

    soft_res = extract_soft_subtitle(vpath, sub_dir, probe)
    hardsub_info = detect_hardsub_and_letterbox(vpath, probe, num_samples=args.hardsub_samples)

    sub_res = soft_res
    if sub_res is None and hardsub_info.has_hardsub and not args.skip_ocr:
        sub_res = extract_hardsub_ocr(
            vpath,
            sub_dir,
            probe,
            hardsub_info=hardsub_info,
            sample_fps=args.ocr_fps,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
        )

    cues = sub_res.cues if sub_res else []

    manifests: dict[str, str] = {}
    if args.mode in ("native", "both"):
        m_native = slice_native_preview_chunks(
            vpath,
            cache_dir / "native_chunks",
            probe,
            chunk_sec=args.chunk_sec,
            start_sec=args.start_sec or 0.0,
            end_sec=args.end_sec,
        )
        manifests["native_video"] = str((cache_dir / "native_chunks" / "manifest_native.json").resolve())
        manifests["native_chunk_count"] = str(len(m_native.chunks))

    if args.mode in ("sheets", "both"):
        m_sheets = build_scene_contact_sheets(
            vpath,
            cache_dir / "contact_sheets",
            probe,
            cues=cues,
            start_sec=args.start_sec or 0.0,
            end_sec=args.end_sec,
        )
        manifests["contact_sheet"] = str((cache_dir / "contact_sheets" / "manifest_sheets.json").resolve())
        manifests["contact_sheet_count"] = str(len(m_sheets.contact_sheets))

    ep_truth = EpisodeTruth(
        season=args.season,
        episode=args.episode,
        source_file=str(vpath),
        duration_ms=probe.duration_ms,
        subtitle_source_kind=sub_res.source_kind if sub_res else "none",
        subtitle_srt_path=(sub_res.srt_path or "") if sub_res else "",
        hardsub_mask_mode=hardsub_info.recommended_mask_mode,
    )
    truth_md_path = vm.save_episode_truth(ep_truth)

    _print_json(
        {
            "episode_code": ep_code,
            "probe": {
                "duration_ms": probe.duration_ms,
                "video": probe.video.model_dump() if probe.video else None,
                "audio_count": len(probe.audio_streams),
                "soft_sub_count": len(probe.subtitle_streams),
            },
            "hardsub_detection": hardsub_info.model_dump(),
            "subtitles": {
                "source_kind": sub_res.source_kind if sub_res else "none",
                "cue_count": len(cues),
                "srt_path": sub_res.srt_path if sub_res else None,
            },
            "visual_manifests": manifests,
            "vault_truth_md": str(truth_md_path),
        }
    )
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    sheet_path = Path(args.beat_sheet).resolve()
    sheet = BeatSheet.model_validate_json(sheet_path.read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"

    # Optional Vault pre-flight check + pronunciation hints + protected names + dialogue-sentence guardrail!
    pronunciation_hints: dict[str, str] = {}
    protected_terms: list[str] = []
    vault_issues: list[dict] = []
    cues_by_source: dict[str, list] = {}
    if args.vault_dir:
        vm = VaultManager(args.vault_dir)
        chars = vm.load_characters()
        facts = vm.load_facts()
        for ch in chars:
            pronunciation_hints.update(ch.tts_pronunciation)
            if ch.canonical_name:
                protected_terms.append(ch.canonical_name)
                if len(ch.canonical_name) == 4 and all("\u4e00" <= c <= "\u9fff" for c in ch.canonical_name):
                    protected_terms.append(ch.canonical_name[:2])
                    protected_terms.append(ch.canonical_name[2:])
            for alias in ch.aliases:
                if alias.text:
                    protected_terms.append(alias.text)
        all_narration = "\n".join(b.narration_text for b in sheet.beats if b.narration_text)
        issues = validate_canonical_names(all_narration, chars) + validate_locked_facts(
            all_narration, facts, target_part=sheet.part_number
        )
        vault_issues = [i.model_dump() for i in issues]
        if any(i.severity == "error" for i in issues) and not args.ignore_vault_errors:
            _print_json({"status": "vault_validation_failed", "issues": vault_issues})
            return 2

        # Discover source subtitle files recorded in Vault truth/ for sentence-integrity snapping
        truth_dir = vm.season_dir(sheet.season) / "truth"
        if truth_dir.exists():
            for tmd in sorted(truth_dir.glob("*_truth.md")):
                try:
                    ep_num = int(tmd.stem.split("E")[1].split("_")[0])
                    ep = vm.load_episode_truth(sheet.season, ep_num)
                    if ep.source_file and ep.subtitle_srt_path and Path(ep.subtitle_srt_path).exists():
                        cues_by_source[ep.source_file] = load_cues_from_file(ep.subtitle_srt_path)
                except Exception:
                    continue

    if args.subtitles:
        sub_cues = load_cues_from_file(args.subtitles)
        if sub_cues:
            for b in sheet.beats:
                if b.source_file:
                    cues_by_source[b.source_file] = sub_cues

    dialogue_adjustments = []
    if cues_by_source and not args.no_dialogue_guard:
        sheet, dialogue_adjustments = snap_dialogue_beats_to_complete_cues(
            sheet,
            cues_by_source,
            use_audio_silence_snap=True,
        )

    tts_adapter = create_tts_adapter(
        args.audio_mode,
        speech_rate_cps=args.speech_rate,
        voice=args.voice,
    )
    timeline = resolve_beat_sheet(
        sheet,
        tts_adapter,
        work_dir,
        pronunciation_hints=pronunciation_hints,
        protected_terms=protected_terms,
        narration_source_ambience_db=args.ambience_db,
    )

    shot_guard_adjustments = []
    if not args.no_shot_guard:
        timeline, shot_guard_adjustments = trim_stray_shot_boundaries(timeline)

    sync_audit_issues = audit_narration_visual_sync(sheet, timeline)

    auto_bgm_files: list[str] = []
    if not args.no_auto_bgm and timeline.bgm_spans:
        auto_bgm_files = ensure_bgm_tracks(
            timeline,
            work_dir / "bgm_cache",
            provider=args.bgm_provider,
            bgm_dir=args.bgm_dir,
        )

    tl_json_path = out_dir / "resolved_timeline.json"
    tl_json_path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")

    script_md_path = export_narration_script_md(timeline, out_dir / "narration_script.md")
    audit_manifest = render_visual_audit_boards(timeline, out_dir / "visual_audit")

    summary: dict[str, object] = {
        "status": "audit_ready" if args.audit_only else "rendered",
        "project_id": timeline.project_id,
        "audio_mode": timeline.audio_mode,
        "total_duration_ms": timeline.total_duration_ms,
        "total_frames": timeline.total_frames,
        "original_audio_ratio": timeline.original_audio_ratio,
        "resolved_timeline_json": str(tl_json_path),
        "narration_script_md": str(script_md_path),
        "visual_audit": audit_manifest.model_dump(),
        "vault_issues": vault_issues,
        "dialogue_guard_adjustments": [a.model_dump() for a in dialogue_adjustments],
        "shot_guard_adjustments": [a.model_dump() for a in shot_guard_adjustments],
        "sync_audit_issues": [i.model_dump() for i in sync_audit_issues],
        "bgm_tracks_resolved": auto_bgm_files,
    }

    if args.audit_only:
        _print_json(summary)
        return 0

    audio_mix = None
    if not args.skip_mp4:
        mp4_res = render_timeline_to_mp4(
            timeline,
            out_dir / f"{timeline.project_id}.mp4",
            work_dir,
            crf=args.crf,
            preset=args.preset,
            normalize_lufs=not args.no_lufs,
        )
        audio_mix = mp4_res.audio_mix
        summary["mp4_render"] = mp4_res.model_dump()
    elif not args.skip_jianying:
        audio_mix = mix_four_audio_tracks(
            timeline,
            work_dir / "audio_stems",
            normalize_lufs=not args.no_lufs,
        )

    if not args.skip_jianying:
        jy_res = export_jianying_draft(timeline, out_dir / "jianying_draft", audio_mix=audio_mix)
        summary["jianying_draft"] = jy_res.model_dump()

    _print_json(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autoclip",
        description="Auto-Clip local media ingestion, hard-sub OCR, Obsidian Vault & dual render CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Python deps, bundled FFmpeg, and boolean API env configuration.")
    p_doc.set_defaults(func=cmd_doctor)

    p_probe = sub.add_parser("probe", help="Probe media streams, fps, rotation & soft subtitles.")
    p_probe.add_argument("video")
    p_probe.set_defaults(func=cmd_probe)

    p_hs = sub.add_parser("detect-hardsub", help="Detect letterbox bars and burned-in hard-subtitle ROI.")
    p_hs.add_argument("video")
    p_hs.add_argument("--samples", type=int, default=20)
    p_hs.add_argument("--no-ocr-verify", action="store_true")
    p_hs.set_defaults(func=cmd_detect_hardsub)

    p_ocr = sub.add_parser("ocr-subtitles", help="Extract hardcoded subtitles using ROI pipe + RapidOCR.")
    p_ocr.add_argument("video")
    p_ocr.add_argument("--out-dir", required=True)
    p_ocr.add_argument("--fps", type=float, default=2.0)
    p_ocr.add_argument("--keep-all-langs", action="store_true")
    p_ocr.add_argument("--start-sec", type=float, default=None)
    p_ocr.add_argument("--end-sec", type=float, default=None)
    p_ocr.add_argument("--roi", type=str, default=None, help="Override ROI x1,x2,y1,y2 (0..1)")
    p_ocr.set_defaults(func=cmd_ocr_subtitles)

    p_vi = sub.add_parser("vault-init", help="Initialize an Obsidian 3-tier dual-ledger Vault.")
    p_vi.add_argument("vault_dir")
    p_vi.add_argument("--slug", required=True)
    p_vi.add_argument("--title-zh", required=True)
    p_vi.add_argument("--title-orig", default="")
    p_vi.add_argument("--lang", default="es")
    p_vi.add_argument("--edition", default="")
    p_vi.add_argument("--style", default="suspense_storyteller")
    p_vi.add_argument("--seasons", type=int, nargs="+", default=[1])
    p_vi.set_defaults(func=cmd_vault_init)

    p_vb = sub.add_parser("vault-brief", help="Output compact context briefing JSON for Part K.")
    p_vb.add_argument("vault_dir")
    p_vb.add_argument("--season", type=int, required=True)
    p_vb.add_argument("--part", type=int, required=True)
    p_vb.set_defaults(func=cmd_vault_brief)

    p_vv = sub.add_parser("vault-validate", help="Validate script against Vault names, facts & spoiler lock.")
    p_vv.add_argument("vault_dir")
    p_vv.add_argument("--text-file", required=True)
    p_vv.add_argument("--part", type=int, required=True)
    p_vv.set_defaults(func=cmd_vault_validate)

    p_ing = sub.add_parser("ingest", help="End-to-end M1 episode ingest (probe + subs/OCR + slice + Vault).")
    p_ing.add_argument("video")
    p_ing.add_argument("--vault", dest="vault_dir", required=True)
    p_ing.add_argument("--season", type=int, required=True)
    p_ing.add_argument("--episode", type=int, required=True)
    p_ing.add_argument("--cache-dir", default=None)
    p_ing.add_argument("--mode", choices=["native", "sheets", "both"], default="native")
    p_ing.add_argument("--chunk-sec", type=int, default=180)
    p_ing.add_argument("--ocr-fps", type=float, default=2.0)
    p_ing.add_argument("--hardsub-samples", type=int, default=20)
    p_ing.add_argument("--start-sec", type=float, default=None)
    p_ing.add_argument("--end-sec", type=float, default=None)
    p_ing.add_argument("--skip-ocr", action="store_true")
    p_ing.set_defaults(func=cmd_ingest)

    p_ren = sub.add_parser(
        "render",
        help="Resolve BeatSheet -> narration_script.md + visual audit boards + MP4 + JianYing draft.",
    )
    p_ren.add_argument("beat_sheet", help="Path to beat_sheet.v1.json")
    p_ren.add_argument("--out-dir", required=True)
    p_ren.add_argument(
        "--audio-mode",
        choices=["preview_no_tts", "edge_tts", "doubao_tts"],
        default="preview_no_tts",
    )
    p_ren.add_argument("--voice", default=None)
    p_ren.add_argument("--speech-rate", type=float, default=5.4)
    p_ren.add_argument("--ambience-db", type=float, default=-120.0, help="Source ambience gain on NARRATION (-120=muted)")
    p_ren.add_argument("--vault", dest="vault_dir", default=None)
    p_ren.add_argument("--subtitles", default=None, help="Optional SRT/OCR JSON for dialogue-sentence guard")
    p_ren.add_argument("--no-dialogue-guard", action="store_true")
    p_ren.add_argument("--no-shot-guard", action="store_true")
    p_ren.add_argument("--no-auto-bgm", action="store_true")
    p_ren.add_argument(
        "--bgm-provider",
        choices=["auto", "volc_audio_gen", "synth"],
        default="auto",
        help="BGM track provider: auto (local --bgm-dir > optional Volcengine 音频生成 1.0 > built-in synth)",
    )
    p_ren.add_argument(
        "--bgm-dir",
        default=None,
        help="Optional directory of curated local / Suno instrumental MP3/WAV tracks named by mood.",
    )
    p_ren.add_argument("--ignore-vault-errors", action="store_true")
    p_ren.add_argument("--audit-only", action="store_true", help="Stop after script & visual audit boards.")
    p_ren.add_argument("--skip-mp4", action="store_true")
    p_ren.add_argument("--skip-jianying", action="store_true")
    p_ren.add_argument("--crf", type=int, default=19)
    p_ren.add_argument("--preset", default="fast")
    p_ren.add_argument("--no-lufs", action="store_true")
    p_ren.set_defaults(func=cmd_render)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

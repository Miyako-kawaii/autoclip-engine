"""Editable multi-track JianYing Pro / CapCut draft exporter from ResolvedTimeline."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel

from autoclip.exporters.audio_mixer import AudioMixResult
from autoclip.timeline.snapper import ResolvedTimeline


class JianYingDraftResult(BaseModel):
    draft_dir: str
    draft_content_path: str
    draft_meta_path: str
    track_summary: dict[str, int]


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _ms_to_us(ms: int) -> int:
    return max(0, int(ms) * 1000)


def _norm_to_jy_transform(x_norm: float, y_norm: float) -> dict[str, float]:
    """Convert top-left normalized (0..1, 0..1) into JianYing centered (-1..1, +1..-1) coords."""
    return {
        "x": round((x_norm - 0.5) * 2.0, 4),
        "y": round((0.5 - y_norm) * 2.0, 4),
    }


def _hex_to_rgb_unit(hex_color: str) -> list[float]:
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return [1.0, 1.0, 1.0]
    return [
        round(int(c[0:2], 16) / 255.0, 4),
        round(int(c[2:4], 16) / 255.0, 4),
        round(int(c[4:6], 16) / 255.0, 4),
    ]


def _make_text_material(
    text: str,
    *,
    font_size: float = 9.0,
    color_hex: str = "#FFFFFF",
    vertical: bool = False,
) -> dict[str, Any]:
    display_text = "\n".join(ch for ch in text.strip() if not ch.isspace()) if vertical else text
    rgb = _hex_to_rgb_unit(color_hex)
    content_obj = {
        "styles": [
            {
                "fill": {"alpha": 1.0, "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": rgb}}},
                "strokes": [
                    {
                        "content": {"solid": {"alpha": 1.0, "color": [0.0, 0.0, 0.0]}},
                        "width": 0.08,
                    }
                ],
                "font": {"id": "", "path": ""},
                "range": [0, len(display_text)],
                "size": font_size,
                "bold": True,
                "useLetterColor": True,
            }
        ],
        "text": display_text,
    }
    return {
        "id": _uid(),
        "type": "text",
        "content": json.dumps(content_obj, ensure_ascii=False),
        "font_size": font_size,
        "text_color": color_hex,
        "border_color": "#000000",
        "border_width": 0.08,
        "alignment": 1,
        "bold_width": 0.008,
        "global_alpha": 1.0,
        "check_flag": 7,
    }


def _make_segment(
    material_id: str,
    tl_start_ms: int,
    tl_dur_ms: int,
    *,
    src_start_ms: int | None = None,
    src_dur_ms: int | None = None,
    x_norm: float = 0.5,
    y_norm: float = 0.5,
    alpha: float = 1.0,
    speed: float = 1.0,
    volume: float = 1.0,
) -> dict[str, Any]:
    seg: dict[str, Any] = {
        "id": _uid(),
        "material_id": material_id,
        "target_timerange": {
            "start": _ms_to_us(tl_start_ms),
            "duration": _ms_to_us(tl_dur_ms),
        },
        "visible": True,
        "volume": volume,
        "speed": speed,
        "clip": {
            "alpha": alpha,
            "flip": {"horizontal": False, "vertical": False},
            "rotation": 0.0,
            "scale": {"x": 1.0, "y": 1.0},
            "transform": _norm_to_jy_transform(x_norm, y_norm),
        },
        "extra_material_refs": [],
        "render_index": 0,
    }
    if src_start_ms is not None and src_dur_ms is not None:
        seg["source_timerange"] = {
            "start": _ms_to_us(src_start_ms),
            "duration": _ms_to_us(src_dur_ms),
        }
    return seg


def _create_hardsub_mask_png(
    out_path: Path,
    resolution: tuple[int, int],
    roi_norm: tuple[float, float, float, float],
    mask_mode: str,
) -> Path:
    """Create a clean soft-edge translucent mask image for JianYing editable track V2_HARDSUB_MASK."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = resolution
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = img.load()
    assert px is not None

    x1 = max(0, int(round(roi_norm[0] * w)))
    x2 = min(w, int(round(roi_norm[1] * w)))
    y1 = max(0, int(round(roi_norm[2] * h)))
    y2 = min(h, int(round(roi_norm[3] * h)))

    if mask_mode == "BLACK_BAR_COVER":
        for y in range(y1, h):
            for x in range(w):
                px[x, y] = (0, 0, 0, 255)
    else:
        # Soft vertical cinema fade-in at top of ROI to cover source hardsubs cleanly
        feather = max(8, (y2 - y1) // 4)
        for y in range(max(0, y1 - feather), min(h, y2)):
            if y < y1:
                a = int(round(205 * ((y - (y1 - feather)) / float(feather))))
            else:
                a = 205
            for x in range(x1, x2):
                px[x, y] = (8, 10, 14, a)

    img.save(out_path, format="PNG")
    return out_path


def export_jianying_draft(
    timeline: ResolvedTimeline,
    draft_parent_dir: str | Path,
    audio_mix: AudioMixResult | None = None,
) -> JianYingDraftResult:
    """Export an editable multi-track JianYing Pro / CapCut draft directory."""
    draft_dir = (Path(draft_parent_dir) / timeline.project_id).resolve()
    draft_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = draft_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    w, h = timeline.resolution
    total_us = _ms_to_us(timeline.total_duration_ms)
    now_us = int(time.time() * 1_000_000)

    materials_videos: list[dict[str, Any]] = []
    materials_audios: list[dict[str, Any]] = []
    materials_texts: list[dict[str, Any]] = []
    tracks: list[dict[str, Any]] = []

    # ---- Track V1: Main Non-Destructive Video Track ----
    source_video_mat_cache: dict[str, str] = {}
    v1_segments: list[dict[str, Any]] = []

    for seg in timeline.video_segments:
        src_abs = str(Path(seg.source_file).resolve())
        if src_abs not in source_video_mat_cache:
            mat_id = _uid()
            source_video_mat_cache[src_abs] = mat_id
            materials_videos.append(
                {
                    "id": mat_id,
                    "type": "video",
                    "path": src_abs,
                    "material_name": Path(src_abs).name,
                    "width": w,
                    "height": h,
                    "duration": _ms_to_us(max(seg.src_out_ms + 5000, timeline.total_duration_ms)),
                    "has_audio": True,
                }
            )
        mat_id = source_video_mat_cache[src_abs]
        # Mute embedded video audio because separated A1_source.wav carries mastered J-Cut audio cleanly
        v1_segments.append(
            _make_segment(
                mat_id,
                tl_start_ms=seg.tl_start_ms,
                tl_dur_ms=seg.tl_end_ms - seg.tl_start_ms,
                src_start_ms=seg.src_in_ms,
                src_dur_ms=seg.src_out_ms - seg.src_in_ms,
                speed=seg.speed,
                volume=0.0,
            )
        )

    tracks.append({"id": _uid(), "type": "video", "name": "V1_MAIN_VIDEO", "attribute": 0, "flag": 0, "segments": v1_segments})

    # ---- Track V2 (Optional): Editable Hard-Sub Mask Overlay ONLY on NARRATION beats ----
    v2_segments: list[dict[str, Any]] = []
    if timeline.hardsub_mask_mode != "NONE" and timeline.hardsub_roi_norm is not None:
        mask_png = _create_hardsub_mask_png(
            assets_dir / "hardsub_mask.png",
            timeline.resolution,
            timeline.hardsub_roi_norm,
            timeline.hardsub_mask_mode,
        )
        mask_mat_id = _uid()
        materials_videos.append(
            {
                "id": mask_mat_id,
                "type": "photo",
                "path": str(mask_png.resolve()),
                "material_name": "hardsub_mask.png",
                "width": w,
                "height": h,
                "duration": total_us,
                "has_audio": False,
            }
        )
        for seg in timeline.video_segments:
            if seg.apply_hardsub_mask:
                v2_segments.append(
                    _make_segment(
                        mask_mat_id,
                        tl_start_ms=seg.tl_start_ms,
                        tl_dur_ms=seg.tl_end_ms - seg.tl_start_ms,
                        src_start_ms=0,
                        src_dur_ms=seg.tl_end_ms - seg.tl_start_ms,
                        alpha=0.85,
                    )
                )
        if v2_segments:
            tracks.append({"id": _uid(), "type": "video", "name": "V2_HARDSUB_MASK_TOGGLE", "attribute": 0, "flag": 0, "segments": v2_segments})

    # ---- Text Tracks T1..T4 + BGM Mood Marker Track ----
    t1_sub_segs: list[dict[str, Any]] = []
    sub_y_norm = 0.90
    if timeline.hardsub_roi_norm is not None and timeline.hardsub_mask_mode != "NONE":
        sub_y_norm = round((timeline.hardsub_roi_norm[2] + timeline.hardsub_roi_norm[3]) / 2.0, 4)

    for sub in timeline.subtitle_events:
        mat = _make_text_material(sub.text, font_size=9.5 if sub.kind == "narration" else 8.8, color_hex="#FFFFFF")
        materials_texts.append(mat)
        t1_sub_segs.append(
            _make_segment(
                mat["id"],
                tl_start_ms=sub.tl_start_ms,
                tl_dur_ms=sub.tl_end_ms - sub.tl_start_ms,
                x_norm=0.50,
                y_norm=sub_y_norm,
            )
        )
    if t1_sub_segs:
        tracks.append({"id": _uid(), "type": "text", "name": "T1_MAIN_SUBTITLES", "attribute": 0, "flag": 0, "segments": t1_sub_segs})

    t2_top_segs: list[dict[str, Any]] = []
    t3_stamp_segs: list[dict[str, Any]] = []
    t4_callout_segs: list[dict[str, Any]] = []

    for ov_ev in timeline.overlay_events:
        ov = ov_ev.overlay
        dur = ov_ev.tl_end_ms - ov_ev.tl_start_ms
        if ov.overlay_type == "TOP_CONTEXT_NOTE":
            mat = _make_text_material(ov.text, font_size=7.8, color_hex=ov.color_hex or "#FFFFFF")
            materials_texts.append(mat)
            t2_top_segs.append(_make_segment(mat["id"], ov_ev.tl_start_ms, dur, x_norm=ov.anchor_norm[0], y_norm=ov.anchor_norm[1]))
        elif ov.overlay_type in ("TIME_LOCATION_STAMP", "SCREEN_UI_TRANSLATION"):
            default_col = "#E53935" if ov.overlay_type == "TIME_LOCATION_STAMP" else "#4FC3F7"
            mat = _make_text_material(ov.text, font_size=8.4, color_hex=ov.color_hex or default_col)
            materials_texts.append(mat)
            t3_stamp_segs.append(_make_segment(mat["id"], ov_ev.tl_start_ms, dur, x_norm=ov.anchor_norm[0], y_norm=ov.anchor_norm[1]))
        elif ov.overlay_type in ("CHARACTER_SIDE_CALLOUT", "FLASHBACK_CENTER_STAMP"):
            is_vert = ov.overlay_type == "CHARACTER_SIDE_CALLOUT" and ov.orientation == "vertical"
            fsize = 9.2 if ov.overlay_type == "CHARACTER_SIDE_CALLOUT" else 13.0
            mat = _make_text_material(ov.text, font_size=fsize, color_hex=ov.color_hex or "#FFFFFF", vertical=is_vert)
            materials_texts.append(mat)
            t4_callout_segs.append(_make_segment(mat["id"], ov_ev.tl_start_ms, dur, x_norm=ov.anchor_norm[0], y_norm=ov.anchor_norm[1]))

    if t2_top_segs:
        tracks.append({"id": _uid(), "type": "text", "name": "T2_TIER1_TOP_CONTEXT", "attribute": 0, "flag": 0, "segments": t2_top_segs})
    if t3_stamp_segs:
        tracks.append({"id": _uid(), "type": "text", "name": "T3_TIER2_TIME_UI_STAMPS", "attribute": 0, "flag": 0, "segments": t3_stamp_segs})
    if t4_callout_segs:
        tracks.append({"id": _uid(), "type": "text", "name": "T4_TIER4_CALLOUTS_FLASHBACK", "attribute": 0, "flag": 0, "segments": t4_callout_segs})

    # BGM mood placeholder markers when user hasn't supplied local BGM audio files
    bgm_marker_segs: list[dict[str, Any]] = []
    for sp in timeline.bgm_spans:
        if not sp.get("local_audio_path"):
            label = f"[BGM配乐提示: {sp['mood']} / {sp.get('track_hint', '')}]"
            mat = _make_text_material(label, font_size=6.5, color_hex="#FFD54F")
            materials_texts.append(mat)
            bgm_marker_segs.append(
                _make_segment(
                    mat["id"],
                    tl_start_ms=sp["tl_start_ms"],
                    tl_dur_ms=min(2500, sp["tl_end_ms"] - sp["tl_start_ms"]),
                    x_norm=0.50,
                    y_norm=0.04,
                    alpha=0.0,  # Invisible on export; acts as clean editor cue marker in JianYing!
                )
            )
    if bgm_marker_segs:
        tracks.append({"id": _uid(), "type": "text", "name": "T5_BGM_MOOD_MARKERS", "attribute": 0, "flag": 0, "segments": bgm_marker_segs})

    # ---- Audio Tracks A1..A4 (4 Physically Isolated Stems!) ----
    audio_tracks_added = 0
    if audio_mix is not None:
        stem_specs = [
            ("A1_SOURCE", audio_mix.a1_source_wav),
            ("A2_NARRATION", audio_mix.a2_narration_wav),
            ("A3_BGM", audio_mix.a3_bgm_wav),
            ("A4_SFX", audio_mix.a4_sfx_wav),
        ]
        for track_name, wav_str in stem_specs:
            wav_p = Path(wav_str)
            if not wav_p.exists():
                continue
            amat_id = _uid()
            materials_audios.append(
                {
                    "id": amat_id,
                    "type": "extract_music",
                    "path": str(wav_p.resolve()),
                    "name": wav_p.name,
                    "duration": total_us,
                }
            )
            aseg = _make_segment(
                amat_id,
                tl_start_ms=0,
                tl_dur_ms=timeline.total_duration_ms,
                src_start_ms=0,
                src_dur_ms=timeline.total_duration_ms,
                volume=1.0,
            )
            tracks.append({"id": _uid(), "type": "audio", "name": track_name, "attribute": 0, "flag": 0, "segments": [aseg]})
            audio_tracks_added += 1

    draft_id = _uid()
    draft_content: dict[str, Any] = {
        "id": draft_id,
        "name": timeline.project_id,
        "version": 360000,
        "new_version": "110.0.0",
        "fps": timeline.fps,
        "duration": total_us,
        "canvas_config": {"width": w, "height": h, "ratio": "original"},
        "materials": {
            "videos": materials_videos,
            "audios": materials_audios,
            "texts": materials_texts,
            "effects": [],
            "transitions": [],
            "speeds": [],
        },
        "tracks": tracks,
        "extra_info": {
            "generated_by": "autoclip-engine",
            "audio_mode": timeline.audio_mode,
            "hardsub_mask_mode": timeline.hardsub_mask_mode,
            "original_audio_ratio": timeline.original_audio_ratio,
        },
    }

    draft_meta: dict[str, Any] = {
        "draft_id": draft_id,
        "draft_name": timeline.project_id,
        "draft_fold_path": str(draft_dir),
        "draft_root_path": str(draft_dir.parent),
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_duration": total_us,
        "draft_timeline_materials_size_": len(materials_videos) + len(materials_audios),
        "draft_materials": [
            {"type": 0, "value": [{"file_Path": v["path"], "id": v["id"]} for v in materials_videos]},
            {"type": 1, "value": [{"file_Path": a["path"], "id": a["id"]} for a in materials_audios]},
        ],
    }

    content_path = draft_dir / "draft_content.json"
    info_path = draft_dir / "draft_info.json"
    meta_path = draft_dir / "draft_meta_info.json"

    content_json = json.dumps(draft_content, ensure_ascii=False, indent=2)
    content_path.write_text(content_json, encoding="utf-8")
    info_path.write_text(content_json, encoding="utf-8")
    meta_path.write_text(json.dumps(draft_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return JianYingDraftResult(
        draft_dir=str(draft_dir),
        draft_content_path=str(content_path),
        draft_meta_path=str(meta_path),
        track_summary={
            "video_segments": len(v1_segments),
            "hardsub_mask_segments": len(v2_segments),
            "main_subtitles": len(t1_sub_segs),
            "tier1_top_notes": len(t2_top_segs),
            "tier2_stamps": len(t3_stamp_segs),
            "tier4_callouts": len(t4_callout_segs),
            "bgm_mood_markers": len(bgm_marker_segs),
            "audio_tracks": audio_tracks_added,
        },
    )

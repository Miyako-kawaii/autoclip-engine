"""Dual-mode visual slicing: native preview chunks (Gemini 4) + 3x3 scene contact sheets (universal)."""

from __future__ import annotations

import json
import math
import re
import tempfile
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.media.probe import MediaProbeResult
from autoclip.media.subtitles import SubtitleCue


class PreviewChunkInfo(BaseModel):
    index: int
    file_path: str
    source_start_ms: int
    source_end_ms: int
    duration_ms: int


class SceneShotInfo(BaseModel):
    shot_index: int
    timestamp_ms: int
    sheet_index: int
    tile_index: int
    subtitle_snippet: str = ""


class VisualSliceManifest(BaseModel):
    mode: Literal["native_video", "contact_sheet"]
    source_file: str
    duration_ms: int
    chunks: list[PreviewChunkInfo] = Field(default_factory=list)
    contact_sheets: list[str] = Field(default_factory=list)
    shots: list[SceneShotInfo] = Field(default_factory=list)


def _fmt_mmss(ms: int) -> str:
    sec = ms / 1000.0
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def _subtitle_at_ms(cues: list[SubtitleCue], ts_ms: int) -> str:
    for c in cues:
        if c.start_ms - 250 <= ts_ms <= c.end_ms + 250:
            return c.text.replace("\n", " ")[:32]
    return ""


def slice_native_preview_chunks(
    video_path: str | Path,
    output_dir: str | Path,
    probe: MediaProbeResult,
    *,
    chunk_sec: int = 180,
    target_height: int = 540,
    preview_fps: int = 15,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> VisualSliceManifest:
    """Slice source episode into compact 2~3 min native-video chunks for Gemini 4 / Antigravity review."""
    vpath = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = get_ffmpeg_bin()
    total_sec = probe.duration_ms / 1000.0
    actual_end = min(total_sec, end_sec) if end_sec is not None else total_sec
    actual_start = max(0.0, start_sec)
    span = max(0.0, actual_end - actual_start)

    num_chunks = max(1, int(math.ceil(span / chunk_sec)))
    chunks: list[PreviewChunkInfo] = []

    for i in range(num_chunks):
        c_start = actual_start + i * chunk_sec
        c_end = min(actual_end, c_start + chunk_sec)
        c_dur = c_end - c_start
        if c_dur < 0.5:
            continue
        out_mp4 = out_dir / f"chunk_{i:02d}.mp4"
        run_subprocess(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{c_start:.3f}",
                "-i",
                str(vpath),
                "-t",
                f"{c_dur:.3f}",
                "-vf",
                f"fps={preview_fps},scale=-2:{target_height}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "26",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
        )
        chunks.append(
            PreviewChunkInfo(
                index=i,
                file_path=str(out_mp4.resolve()),
                source_start_ms=int(round(c_start * 1000)),
                source_end_ms=int(round(c_end * 1000)),
                duration_ms=int(round(c_dur * 1000)),
            )
        )

    manifest = VisualSliceManifest(
        mode="native_video",
        source_file=str(vpath.resolve()),
        duration_ms=probe.duration_ms,
        chunks=chunks,
    )
    (out_dir / "manifest_native.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def _detect_shot_timestamps_ms(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    scene_threshold: float = 0.22,
    min_gap_sec: float = 2.0,
    max_gap_sec: float = 8.0,
) -> list[int]:
    """Detect scene changes via FFmpeg showinfo + backfill long takes every max_gap_sec."""
    ffmpeg_bin = get_ffmpeg_bin()
    dur = max(0.5, end_sec - start_sec)
    proc = run_subprocess(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{dur:.3f}",
            "-vf",
            f"fps=4,scale=320:-2,select='gt(scene,{scene_threshold})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ],
        check=False,
    )
    stderr = proc.stderr or ""
    raw_times: list[float] = [start_sec + 0.5]
    for m in re.finditer(r"pts_time:\s*(\d+(?:\.\d+)?)", stderr):
        t = start_sec + float(m.group(1))
        if t < end_sec - 0.2:
            raw_times.append(t)

    raw_times.sort()
    # Enforce min_gap_sec deduplication and max_gap_sec backfill for long dialogue takes
    filtered: list[float] = []
    for t in raw_times:
        if not filtered or (t - filtered[-1]) >= min_gap_sec:
            filtered.append(t)

    filled: list[float] = []
    for t in filtered:
        if filled:
            gap = t - filled[-1]
            if gap > max_gap_sec:
                steps = int(math.floor(gap / max_gap_sec))
                for k in range(1, steps + 1):
                    filled.append(filled[-1] + gap / (steps + 1))
        filled.append(t)

    # Backfill tail if needed
    while filled and (end_sec - filled[-1]) > max_gap_sec:
        filled.append(filled[-1] + max_gap_sec)

    return [int(round(t * 1000)) for t in filled if t < end_sec]


def _load_watermark_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_scene_contact_sheets(
    video_path: str | Path,
    output_dir: str | Path,
    probe: MediaProbeResult,
    *,
    cues: list[SubtitleCue] | None = None,
    grid_cols: int = 3,
    grid_rows: int = 3,
    tile_width: int = 426,
    tile_height: int = 240,
    scene_threshold: float = 0.22,
    min_gap_sec: float = 2.0,
    max_gap_sec: float = 8.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> VisualSliceManifest:
    """Generate timestamped 3x3 contact sheets for image-only hosts (Claude Code / Codex)."""
    vpath = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_cues = cues or []

    total_sec = probe.duration_ms / 1000.0
    actual_start = max(0.0, start_sec)
    actual_end = min(total_sec, end_sec) if end_sec is not None else total_sec

    timestamps_ms = _detect_shot_timestamps_ms(
        vpath,
        start_sec=actual_start,
        end_sec=actual_end,
        scene_threshold=scene_threshold,
        min_gap_sec=min_gap_sec,
        max_gap_sec=max_gap_sec,
    )

    ffmpeg_bin = get_ffmpeg_bin()
    tiles_per_sheet = grid_cols * grid_rows
    font = _load_watermark_font(15)
    shots: list[SceneShotInfo] = []
    sheet_paths: list[str] = []

    with tempfile.TemporaryDirectory(prefix="autoclip_cs_") as tmpdir:
        extracted_imgs: list[tuple[int, Path]] = []
        for idx, ts_ms in enumerate(timestamps_ms):
            img_p = Path(tmpdir) / f"shot_{idx:05d}.jpg"
            proc = run_subprocess(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts_ms / 1000.0:.3f}",
                    "-i",
                    str(vpath),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={tile_width}:{tile_height}:force_original_aspect_ratio=decrease,"
                    f"pad={tile_width}:{tile_height}:(ow-iw)/2:(oh-ih)/2:black",
                    "-q:v",
                    "3",
                    str(img_p),
                ],
                check=False,
            )
            if proc.returncode == 0 and img_p.exists():
                extracted_imgs.append((ts_ms, img_p))

        pad = 6
        sheet_w = grid_cols * tile_width + (grid_cols + 1) * pad
        sheet_h = grid_rows * tile_height + (grid_rows + 1) * pad

        for s_idx in range(0, len(extracted_imgs), tiles_per_sheet):
            batch = extracted_imgs[s_idx : s_idx + tiles_per_sheet]
            sheet_no = s_idx // tiles_per_sheet
            canvas = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
            draw = ImageDraw.Draw(canvas)

            for t_idx, (ts_ms, img_p) in enumerate(batch):
                row = t_idx // grid_cols
                col = t_idx % grid_cols
                ox = pad + col * (tile_width + pad)
                oy = pad + row * (tile_height + pad)
                with Image.open(img_p) as im:
                    canvas.paste(im.convert("RGB"), (ox, oy))

                # Crisp top-left timestamp ribbon
                snippet = _subtitle_at_ms(sub_cues, ts_ms)
                label = f"#{s_idx + t_idx:03d}  {_fmt_mmss(ts_ms)} ({ts_ms}ms)"
                draw.rectangle([ox, oy, ox + tile_width, oy + 24], fill=(0, 0, 0))
                draw.text((ox + 6, oy + 3), label, fill=(255, 224, 102), font=font)

                if snippet:
                    draw.rectangle(
                        [ox, oy + tile_height - 24, ox + tile_width, oy + tile_height],
                        fill=(0, 0, 0),
                    )
                    draw.text((ox + 6, oy + tile_height - 21), snippet, fill=(255, 255, 255), font=font)

                shots.append(
                    SceneShotInfo(
                        shot_index=s_idx + t_idx,
                        timestamp_ms=ts_ms,
                        sheet_index=sheet_no,
                        tile_index=t_idx,
                        subtitle_snippet=snippet,
                    )
                )

            out_sheet = out_dir / f"sheet_{sheet_no:03d}.jpg"
            canvas.save(out_sheet, format="JPEG", quality=88)
            sheet_paths.append(str(out_sheet.resolve()))

    manifest = VisualSliceManifest(
        mode="contact_sheet",
        source_file=str(vpath.resolve()),
        duration_ms=probe.duration_ms,
        contact_sheets=sheet_paths,
        shots=shots,
    )
    (out_dir / "manifest_sheets.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest

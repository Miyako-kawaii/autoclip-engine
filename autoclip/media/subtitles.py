"""Soft subtitle extraction (SRT/ASS/embedded) + hard-subtitle ROI & letterbox detection."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.media.probe import MediaProbeResult


class SubtitleCue(BaseModel):
    index: int
    start_ms: int
    end_ms: int
    text: str
    raw_text: str = ""
    source: Literal["soft_sidecar", "soft_embedded", "hardsub_ocr"] = "soft_sidecar"
    confidence: float = 1.0


class HardSubDetectionResult(BaseModel):
    has_hardsub: bool
    is_letterboxed: bool
    content_y1_norm: float = 0.0
    content_y2_norm: float = 1.0
    roi_x1_norm: float = 0.05
    roi_x2_norm: float = 0.95
    roi_y1_norm: float = 0.80
    roi_y2_norm: float = 0.97
    recommended_mask_mode: Literal[
        "NONE", "BLACK_BAR_COVER", "FROSTED_GRADIENT_NARRATION_ONLY"
    ] = "NONE"
    sample_frames_checked: int = 0
    hit_ratio: float = 0.0
    notes: str = ""


class SubtitleExtractionResult(BaseModel):
    source_kind: Literal["soft_sidecar", "soft_embedded", "hardsub_ocr", "none"]
    language: str = "zh"
    cues: list[SubtitleCue] = Field(default_factory=list)
    hardsub_info: HardSubDetectionResult | None = None
    srt_path: str | None = None


def ms_to_srt_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours = ms // 3_600_000
    rem = ms % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    seconds = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _srt_timestamp_to_ms(ts: str) -> int:
    ts = ts.strip().replace(".", ",")
    m = re.match(r"(\d+):(\d+):(\d+),(\d+)", ts)
    if not m:
        return 0
    h, mn, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4).ljust(3, "0")[:3])
    return ((h * 3600) + (mn * 60) + s) * 1000 + ms


def _ass_timestamp_to_ms(ts: str) -> int:
    m = re.match(r"(\d+):(\d+):(\d+)\.(\d+)", ts.strip())
    if not m:
        return 0
    h, mn, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    cs = int(m.group(4).ljust(2, "0")[:2])
    return ((h * 3600) + (mn * 60) + s) * 1000 + cs * 10


def _clean_sub_text(text: str) -> str:
    # Remove ASS override tags and HTML tags
    cleaned = re.sub(r"\{[^}]*\}", "", text)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = cleaned.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def parse_srt(content: str, source: Literal["soft_sidecar", "soft_embedded"] = "soft_sidecar") -> list[SubtitleCue]:
    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", content.strip())
    cues: list[SubtitleCue] = []
    idx = 1
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_line_idx = -1
        for i, ln in enumerate(lines[:2]):
            if "-->" in ln:
                ts_line_idx = i
                break
        if ts_line_idx == -1:
            continue
        parts = lines[ts_line_idx].split("-->")
        if len(parts) < 2:
            continue
        start_ms = _srt_timestamp_to_ms(parts[0])
        end_ms = _srt_timestamp_to_ms(parts[1].split()[0])
        raw_text = "\n".join(lines[ts_line_idx + 1 :])
        clean = _clean_sub_text(raw_text)
        if not clean or end_ms <= start_ms:
            continue
        cues.append(
            SubtitleCue(
                index=idx,
                start_ms=start_ms,
                end_ms=end_ms,
                text=clean,
                raw_text=raw_text,
                source=source,
            )
        )
        idx += 1
    return cues


def parse_ass(content: str, source: Literal["soft_sidecar", "soft_embedded"] = "soft_sidecar") -> list[SubtitleCue]:
    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[SubtitleCue] = []
    idx = 1
    for line in content.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        payload = line[len("Dialogue:") :].strip()
        # ASS Dialogue format has 9 comma-separated fields before Text
        fields = payload.split(",", 9)
        if len(fields) < 10:
            continue
        start_ms = _ass_timestamp_to_ms(fields[1])
        end_ms = _ass_timestamp_to_ms(fields[2])
        raw_text = fields[9]
        clean = _clean_sub_text(raw_text)
        if not clean or end_ms <= start_ms:
            continue
        cues.append(
            SubtitleCue(
                index=idx,
                start_ms=start_ms,
                end_ms=end_ms,
                text=clean,
                raw_text=raw_text,
                source=source,
            )
        )
        idx += 1
    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    for i, c in enumerate(cues, start=1):
        c.index = i
    return cues


def read_subtitle_file(path: Path, source: Literal["soft_sidecar", "soft_embedded"] = "soft_sidecar") -> list[SubtitleCue]:
    raw_bytes = path.read_bytes()
    text: str | None = None
    for enc in ("utf-8-sig", "utf-8", "utf-16", "gb18030", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

    if path.suffix.lower() in (".ass", ".ssa"):
        return parse_ass(text, source=source)
    return parse_srt(text, source=source)


def write_srt(cues: list[SubtitleCue], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, cue in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{ms_to_srt_timestamp(cue.start_ms)} --> {ms_to_srt_timestamp(cue.end_ms)}")
        lines.append(cue.text)
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _lang_priority(lang_or_name: str, preferred_langs: tuple[str, ...]) -> int:
    low = lang_or_name.lower()
    for i, token in enumerate(preferred_langs):
        if token in low:
            return i
    return len(preferred_langs) + 10


def extract_soft_subtitle(
    video_path: str | Path,
    output_dir: str | Path,
    probe: MediaProbeResult,
    preferred_langs: tuple[str, ...] = ("chs", "zh", "zho", "chi", "sc", "cht", "tc", "en", "eng"),
) -> SubtitleExtractionResult | None:
    """Extract best available sidecar or embedded text subtitle track."""
    vpath = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sidecar subtitles take top priority (often manually curated by creator)
    if probe.sidecar_subtitles:
        best_sidecar = min(
            probe.sidecar_subtitles,
            key=lambda p: _lang_priority(Path(p).name, preferred_langs),
        )
        cues = read_subtitle_file(Path(best_sidecar), source="soft_sidecar")
        if cues:
            normalized_srt = write_srt(cues, out_dir / f"{vpath.stem}.soft.srt")
            return SubtitleExtractionResult(
                source_kind="soft_sidecar",
                language="auto",
                cues=cues,
                srt_path=str(normalized_srt),
            )

    # 2. Embedded text subtitle tracks inside MKV/MP4
    text_tracks = [s for s in probe.subtitle_streams if s.text_based]
    if text_tracks:
        best_track = min(
            text_tracks,
            key=lambda s: _lang_priority(f"{s.language}_{s.title}", preferred_langs),
        )
        extracted_srt = out_dir / f"{vpath.stem}.embedded_s{best_track.subtitle_ordinal}.srt"
        ffmpeg_bin = get_ffmpeg_bin()
        run_subprocess(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(vpath),
                "-map",
                f"0:s:{best_track.subtitle_ordinal}",
                "-c:s",
                "srt",
                str(extracted_srt),
            ]
        )
        cues = read_subtitle_file(extracted_srt, source="soft_embedded")
        if cues:
            return SubtitleExtractionResult(
                source_kind="soft_embedded",
                language=best_track.language,
                cues=cues,
                srt_path=str(extracted_srt),
            )

    return None


def _sample_frames_evenly(
    video_path: Path,
    duration_ms: int,
    num_samples: int,
    target_width: int = 640,
) -> list[np.ndarray]:
    """Sample frames evenly across the middle 86% of the video via FFmpeg."""
    ffmpeg_bin = get_ffmpeg_bin()
    start_s = max(1.0, (duration_ms / 1000.0) * 0.07)
    end_s = max(start_s + 1.0, (duration_ms / 1000.0) * 0.93)
    span = max(1.0, end_s - start_s)
    timestamps = [start_s + span * (i / max(1, num_samples - 1)) for i in range(num_samples)]

    frames: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="autoclip_hsub_") as tmpdir:
        for i, ts in enumerate(timestamps):
            img_path = Path(tmpdir) / f"f_{i:03d}.jpg"
            proc = run_subprocess(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={target_width}:-2",
                    "-q:v",
                    "3",
                    str(img_path),
                ],
                check=False,
            )
            if proc.returncode == 0 and img_path.exists():
                arr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    frames.append(arr)
    return frames


def detect_hardsub_and_letterbox(
    video_path: str | Path,
    probe: MediaProbeResult,
    num_samples: int = 20,
    use_ocr_verify: bool = True,
) -> HardSubDetectionResult:
    """Detect letterbox bars and burned-in bottom hard-subtitle ROI reliably."""
    vpath = Path(video_path)
    frames = _sample_frames_evenly(vpath, probe.duration_ms, num_samples=num_samples)
    if len(frames) < 3:
        return HardSubDetectionResult(
            has_hardsub=False,
            is_letterboxed=False,
            sample_frames_checked=len(frames),
            notes="Insufficient frames sampled for hard-sub detection.",
        )

    gray_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], axis=0)
    _, h, w = gray_stack.shape

    # 1. Letterbox detection using median frame luminance across sampled frames
    median_frame = np.median(gray_stack, axis=0)
    row_means = median_frame.mean(axis=1)
    row_stds = median_frame.std(axis=1)
    is_black_row = (row_means < 14.0) & (row_stds < 10.0)

    top_bar = 0
    while top_bar < int(h * 0.25) and is_black_row[top_bar]:
        top_bar += 1

    bottom_bar_start = h
    while bottom_bar_start > int(h * 0.75) and is_black_row[bottom_bar_start - 1]:
        bottom_bar_start -= 1

    content_y1_norm = round(top_bar / h, 4)
    content_y2_norm = round(bottom_bar_start / h, 4)
    is_letterboxed = (content_y1_norm >= 0.05) and (content_y2_norm <= 0.95)

    # 2. Hard-sub detection in bottom zone (y in [0.74, 0.99])
    # Prefer direct RapidOCR verification on sampled bottom strips for near-100% precision!
    scan_y1 = int(h * 0.74)
    scan_y2 = int(h * 0.99)
    ocr_engine = None
    if use_ocr_verify:
        try:
            from rapidocr_onnxruntime import RapidOCR

            ocr_engine = RapidOCR(use_cls=False, intra_op_num_threads=4, inter_op_num_threads=1)
        except Exception:
            ocr_engine = None

    hit_frames = 0
    y_mins: list[float] = []
    y_maxs: list[float] = []
    x_mins: list[float] = []
    x_maxs: list[float] = []

    if ocr_engine is not None:
        # Stack sampled bottom strips vertically in batches of 10 so DBNet runs 1-2 times total (~10x faster)
        strip_h = scan_y2 - scan_y1
        sep_h = 16
        stride_h = strip_h + sep_h
        sep = np.zeros((sep_h, w, 3), dtype=np.uint8)
        batch_size = 10

        for b_start in range(0, len(frames), batch_size):
            batch_frames = frames[b_start : b_start + batch_size]
            stacked = np.vstack(
                [np.vstack([fr[scan_y1:scan_y2, :], sep]) for fr in batch_frames]
            )
            res, _ = ocr_engine(stacked)
            if not res:
                continue
            per_frame_hits: dict[int, list[tuple[float, float, float, float]]] = {}
            for box, txt, score in res:
                txt_clean = (txt or "").strip()
                if float(score) < 0.65 or len(txt_clean) < 2:
                    continue
                xs = [pt[0] for pt in box]
                ys = [pt[1] for pt in box]
                cy = sum(ys) / len(ys)
                local_idx = int(cy // stride_h)
                if local_idx < 0 or local_idx >= len(batch_frames):
                    continue
                local_y1 = max(0.0, min(ys) - local_idx * stride_h)
                local_y2 = min(float(strip_h), max(ys) - local_idx * stride_h)
                if local_y2 <= local_y1:
                    continue
                cx_norm = (min(xs) + max(xs)) / 2.0 / w
                if 0.15 <= cx_norm <= 0.85:
                    per_frame_hits.setdefault(local_idx, []).append(
                        (
                            min(xs) / w,
                            max(xs) / w,
                            (scan_y1 + local_y1) / h,
                            (scan_y1 + local_y2) / h,
                        )
                    )
            for boxes in per_frame_hits.values():
                hit_frames += 1
                for x1, x2, y1, y2 in boxes:
                    x_mins.append(x1)
                    x_maxs.append(x2)
                    y_mins.append(y1)
                    y_maxs.append(y2)
    else:
        # Fallback heuristic: horizontal bright edge density changing across frames
        bottom_gray = gray_stack[:, scan_y1:scan_y2, :]
        frame_diffs = np.abs(np.diff(bottom_gray.astype(np.int16), axis=0)).mean(axis=0)
        for frame in frames:
            strip = cv2.cvtColor(frame[scan_y1:scan_y2, :], cv2.COLOR_BGR2GRAY)
            bright = (strip > 210).astype(np.uint8)
            edges = cv2.Canny(strip, 100, 220)
            score_map = (bright > 0) & (edges > 0) & (frame_diffs > 8)
            row_hits = score_map.sum(axis=1)
            active_rows = np.where(row_hits > max(8, int(w * 0.015)))[0]
            if len(active_rows) >= 6:
                hit_frames += 1
                y_mins.append((scan_y1 + int(active_rows.min())) / h)
                y_maxs.append((scan_y1 + int(active_rows.max())) / h)
                x_mins.append(0.06)
                x_maxs.append(0.94)

    hit_ratio = round(hit_frames / max(1, len(frames)), 3)
    has_hardsub = hit_ratio >= 0.20 and len(y_mins) >= 2

    if has_hardsub:
        # Use 20th percentile for y1 so stray in-scene signs/credits don't inflate the top edge,
        # and symmetrically widen horizontal span to cover full-width subtitle sentences cleanly.
        roi_y1 = round(max(0.78, float(np.percentile(y_mins, 20)) - 0.025), 4)
        roi_y2 = round(min(0.995, float(np.percentile(y_maxs, 95)) + 0.02), 4)
        roi_x1 = round(min(0.08, max(0.02, float(np.percentile(x_mins, 5)) - 0.04)), 4)
        roi_x2 = round(max(0.92, min(0.98, float(np.percentile(x_maxs, 95)) + 0.04)), 4)

        if is_letterboxed and roi_y1 >= content_y2_norm - 0.015:
            mask_mode: Literal["NONE", "BLACK_BAR_COVER", "FROSTED_GRADIENT_NARRATION_ONLY"] = "BLACK_BAR_COVER"
            notes = "Hard subtitles sit cleanly inside bottom letterbox black bar; pure black cover is seamless."
        else:
            mask_mode = "FROSTED_GRADIENT_NARRATION_ONLY"
            notes = (
                "Hard subtitles sit over active video area; reuse natively in ORIGINAL_DIALOGUE "
                "and apply frosted blur + dark gradient bar ONLY during NARRATION."
            )
    else:
        roi_x1, roi_x2, roi_y1, roi_y2 = 0.05, 0.95, 0.80, 0.97
        mask_mode = "NONE"
        notes = "No persistent bottom hard subtitles detected."

    return HardSubDetectionResult(
        has_hardsub=has_hardsub,
        is_letterboxed=is_letterboxed,
        content_y1_norm=content_y1_norm,
        content_y2_norm=content_y2_norm,
        roi_x1_norm=roi_x1,
        roi_x2_norm=roi_x2,
        roi_y1_norm=roi_y1,
        roi_y2_norm=roi_y2,
        recommended_mask_mode=mask_mode,
        sample_frames_checked=len(frames),
        hit_ratio=hit_ratio,
        notes=notes,
    )

"""Fast CPU hard-subtitle extractor: FFmpeg ROI pipe + mask dedup + batched vertical RapidOCR."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from autoclip.config import get_ffmpeg_bin
from autoclip.media.probe import MediaProbeResult
from autoclip.media.subtitles import (
    HardSubDetectionResult,
    SubtitleCue,
    SubtitleExtractionResult,
    detect_hardsub_and_letterbox,
    write_srt,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_NOISE_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]")


@dataclass
class _CandidateSegment:
    start_ms: int
    end_ms: int
    rep_strip: np.ndarray


def _normalize_for_compare(text: str) -> str:
    return _NOISE_RE.sub("", text).lower()


def _text_similarity(a: str, b: str) -> float:
    na, nb = _normalize_for_compare(a), _normalize_for_compare(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _filter_ocr_boxes(
    boxes_in_strip: list[tuple[list[list[float]], str, float]],
    min_score: float = 0.62,
    prefer_chinese: bool = True,
) -> tuple[str, str, float]:
    """Parse OCR boxes belonging to one strip into (cleaned_text, raw_text, avg_confidence)."""
    if not boxes_in_strip:
        return "", "", 0.0

    items: list[tuple[float, float, str, float]] = []
    for box, txt, score in boxes_in_strip:
        sc = float(score)
        clean = (txt or "").strip()
        if sc < min_score or not clean:
            continue
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        items.append((sum(ys) / len(ys), min(xs), clean, sc))

    if not items:
        return "", "", 0.0

    items.sort(key=lambda x: (x[0], x[1]))
    lines: list[tuple[list[str], list[float], float]] = []
    for cy, _, txt, sc in items:
        if lines and abs(cy - lines[-1][2]) <= 18.0:
            lines[-1][0].append(txt)
            lines[-1][1].append(sc)
        else:
            lines.append(([txt], [sc], cy))

    rendered_lines: list[tuple[str, float]] = []
    for parts, scores, _ in lines:
        joined = " ".join(parts).strip()
        joined = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", joined)
        rendered_lines.append((joined, sum(scores) / len(scores)))

    raw_text = "\n".join(t for t, _ in rendered_lines)
    if prefer_chinese:
        zh_lines = [(t, s) for t, s in rendered_lines if _CJK_RE.search(t)]
        chosen = zh_lines if zh_lines else rendered_lines
    else:
        chosen = rendered_lines

    final_text = "\n".join(t for t, _ in chosen).strip()
    avg_conf = round(sum(s for _, s in chosen) / max(1, len(chosen)), 3)
    return final_text, raw_text, avg_conf


def _compute_text_mask(bgr_strip: np.ndarray) -> np.ndarray:
    """Extract subtitle-like bright high-contrast foreground mask invariant to moving backgrounds."""
    hsv = cv2.cvtColor(bgr_strip, cv2.COLOR_BGR2HSV)
    gray = hsv[:, :, 2]
    sat = hsv[:, :, 1]

    bright_neutral = (gray >= 180) & (sat <= 95)
    bright_yellow = (gray >= 180) & (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 44)
    mask = (bright_neutral | bright_yellow).astype(np.uint8) * 255

    edges = cv2.Canny(gray, 80, 200)
    edges_dilated = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    text_mask = cv2.bitwise_and(mask, edges_dilated)
    text_mask = cv2.dilate(text_mask, np.ones((3, 5), np.uint8), iterations=1)
    return text_mask


def _mask_dice(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = m1 > 0
    b2 = m2 > 0
    denom = int(b1.sum()) + int(b2.sum())
    if denom == 0:
        return 1.0
    inter = int((b1 & b2).sum())
    return (2.0 * inter) / denom


def _ocr_segment_batch(
    ocr_engine: Any,
    batch: list[_CandidateSegment],
    strip_h: int,
    strip_w: int,
    min_score: float,
    prefer_chinese: bool,
) -> list[tuple[str, str, float]]:
    """Run RapidOCR once on up to N stacked subtitle strips (~10-15x faster than single-strip calls)."""
    if not batch:
        return []
    sep_h = 16
    stride_h = strip_h + sep_h
    sep = np.zeros((sep_h, strip_w, 3), dtype=np.uint8)
    stacked = np.vstack([np.vstack([seg.rep_strip, sep]) for seg in batch])

    res, _ = ocr_engine(stacked)
    grouped: list[list[tuple[list[list[float]], str, float]]] = [[] for _ in batch]
    if res:
        for box, txt, score in res:
            ys = [pt[1] for pt in box]
            cy = sum(ys) / len(ys)
            idx = int(cy // stride_h)
            if 0 <= idx < len(batch):
                local_box = [[pt[0], pt[1] - idx * stride_h] for pt in box]
                grouped[idx].append((local_box, txt, float(score)))

    return [
        _filter_ocr_boxes(items, min_score=min_score, prefer_chinese=prefer_chinese)
        for items in grouped
    ]


def extract_hardsub_ocr(
    video_path: str | Path,
    output_dir: str | Path,
    probe: MediaProbeResult,
    *,
    hardsub_info: HardSubDetectionResult | None = None,
    sample_fps: float = 2.0,
    prefer_chinese: bool = True,
    min_score: float = 0.62,
    batch_size: int = 16,
    start_sec: float | None = None,
    end_sec: float | None = None,
    roi_override: tuple[float, float, float, float] | None = None,
) -> SubtitleExtractionResult:
    """Extract hardcoded Chinese/bilingual subtitles via single-pass FFmpeg ROI pipe + batched RapidOCR."""
    from rapidocr_onnxruntime import RapidOCR

    vpath = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if hardsub_info is None and roi_override is None:
        hardsub_info = detect_hardsub_and_letterbox(vpath, probe)

    if roi_override is not None:
        x1_n, x2_n, y1_n, y2_n = roi_override
    elif hardsub_info is not None:
        x1_n = hardsub_info.roi_x1_norm
        x2_n = hardsub_info.roi_x2_norm
        y1_n = hardsub_info.roi_y1_norm
        y2_n = hardsub_info.roi_y2_norm
    else:
        x1_n, x2_n, y1_n, y2_n = 0.05, 0.95, 0.80, 0.98

    if probe.video is None or probe.video.display_width == 0:
        raise ValueError(f"Video stream dimensions missing for {vpath}")

    disp_w = probe.video.display_width
    disp_h = probe.video.display_height

    crop_x = max(0, int(disp_w * x1_n))
    crop_y = max(0, int(disp_h * y1_n))
    crop_w = max(32, min(disp_w - crop_x, int(disp_w * (x2_n - x1_n))))
    crop_h = max(24, min(disp_h - crop_y, int(disp_h * (y2_n - y1_n))))

    # Normalize strip width to <= 768px (even dims) for crisp Chinese recognition + fast DBNet
    out_w = min(768, crop_w)
    out_w = out_w - (out_w % 2)
    out_h = max(24, int(round(crop_h * (out_w / crop_w))))
    out_h = out_h - (out_h % 2)

    ffmpeg_bin = get_ffmpeg_bin()
    vf = f"fps={sample_fps},crop={crop_w}:{crop_h}:{crop_x}:{crop_y},scale={out_w}:{out_h}"

    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    base_offset_ms = 0
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
        base_offset_ms = int(round(start_sec * 1000))
    cmd.extend(["-i", str(vpath)])
    if end_sec is not None and (start_sec is None or end_sec > start_sec):
        dur = end_sec - (start_sec or 0.0)
        cmd.extend(["-t", f"{dur:.3f}"])
    cmd.extend(["-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

    frame_bytes = out_w * out_h * 3
    step_ms = int(round(1000.0 / sample_fps))

    # Stage 1: Fast pure-OpenCV scan & deduplication of stable subtitle segments from FFmpeg pipe
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    segments: list[_CandidateSegment] = []
    cur_seg: _CandidateSegment | None = None
    cur_mask: np.ndarray | None = None
    frames_read = 0

    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break

            t_ms = base_offset_ms + frames_read * step_ms
            frames_read += 1
            strip = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3))
            mask = _compute_text_mask(strip)
            fg_ratio = float((mask > 0).sum()) / float(out_w * out_h)

            if fg_ratio < 0.0012:
                if cur_seg is not None:
                    segments.append(cur_seg)
                    cur_seg = None
                    cur_mask = None
                continue

            if cur_seg is not None and cur_mask is not None and _mask_dice(mask, cur_mask) >= 0.72:
                cur_seg.end_ms = t_ms + step_ms
                continue

            if cur_seg is not None:
                segments.append(cur_seg)
            cur_seg = _CandidateSegment(
                start_ms=t_ms,
                end_ms=t_ms + step_ms,
                rep_strip=strip.copy(),
            )
            cur_mask = mask
    finally:
        proc.stdout.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()
        if ret != 0 and frames_read == 0:
            raise RuntimeError(f"FFmpeg hard-sub OCR pipe failed: {stderr_out.strip()}")

    if cur_seg is not None:
        segments.append(cur_seg)

    # Stage 2: Batched vertical RapidOCR inference (~10-15x faster on CPU!)
    ocr = RapidOCR(use_cls=False, intra_op_num_threads=4, inter_op_num_threads=1)
    raw_cues: list[SubtitleCue] = []
    ocr_batch_calls = 0

    for b_start in range(0, len(segments), batch_size):
        batch = segments[b_start : b_start + batch_size]
        ocr_batch_calls += 1
        outputs = _ocr_segment_batch(
            ocr,
            batch,
            strip_h=out_h,
            strip_w=out_w,
            min_score=min_score,
            prefer_chinese=prefer_chinese,
        )
        for seg, (text, raw_text, conf) in zip(batch, outputs):
            if not text:
                continue
            raw_cues.append(
                SubtitleCue(
                    index=len(raw_cues) + 1,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    text=text,
                    raw_text=raw_text,
                    source="hardsub_ocr",
                    confidence=conf,
                )
            )

    # Stage 3: Merge adjacent identical/similar cues caused by moving bright background behind same text
    merged: list[SubtitleCue] = []
    for cue in raw_cues:
        if (
            merged
            and (cue.start_ms - merged[-1].end_ms) <= 550
            and _text_similarity(merged[-1].text, cue.text) >= 0.78
        ):
            merged[-1].end_ms = cue.end_ms
            if cue.confidence > merged[-1].confidence or (
                cue.confidence >= merged[-1].confidence - 0.03
                and len(cue.text) > len(merged[-1].text)
            ):
                merged[-1].text = cue.text
                merged[-1].raw_text = cue.raw_text
                merged[-1].confidence = cue.confidence
        else:
            cue.index = len(merged) + 1
            merged.append(cue)

    srt_path = write_srt(merged, out_dir / f"{vpath.stem}.ocr.srt")
    meta_path = out_dir / f"{vpath.stem}.ocr.json"
    result = SubtitleExtractionResult(
        source_kind="hardsub_ocr",
        language="zh" if prefer_chinese else "auto",
        cues=merged,
        hardsub_info=hardsub_info,
        srt_path=str(srt_path),
    )
    meta_payload = {
        "stats": {
            "frames_sampled": frames_read,
            "dedup_segments": len(segments),
            "ocr_batch_calls": ocr_batch_calls,
            "cues_extracted": len(merged),
            "sample_fps": sample_fps,
            "roi_norm": [x1_n, x2_n, y1_n, y2_n],
        },
        "result": result.model_dump(),
    }
    meta_path.write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result

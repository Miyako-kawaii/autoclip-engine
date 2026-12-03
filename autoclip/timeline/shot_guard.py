"""Visual shot-boundary guardrail: trim stray <1.4s unrelated head/tail scene flashes on NARRATION clips."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from autoclip.config import get_ffmpeg_bin
from autoclip.timeline.snapper import ResolvedTimeline


class ShotGuardAdjustment(BaseModel):
    segment_id: str
    beat_id: str
    old_in_ms: int
    old_out_ms: int
    new_in_ms: int
    new_out_ms: int
    new_speed: float
    reason: str


def _hsv_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.flatten()


def _sample_edge_frames(
    source_file: str,
    start_ms: int,
    dur_ms: int,
    sample_fps: float = 5.0,
) -> list[tuple[int, np.ndarray]]:
    """Decode tiny 160x90 frames over a short edge window via single FFmpeg pipe (~50ms per clip)."""
    if dur_ms < 250:
        return []
    w, h = 160, 90
    ff = get_ffmpeg_bin()
    proc = subprocess.run(
        [
            ff,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0, start_ms) / 1000.0:.3f}",
            "-t",
            f"{dur_ms / 1000.0:.3f}",
            "-i",
            str(source_file),
            "-vf",
            f"fps={sample_fps},scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []
    fb = w * h * 3
    n = len(proc.stdout) // fb
    step_ms = int(round(1000.0 / sample_fps))
    out: list[tuple[int, np.ndarray]] = []
    for i in range(n):
        frame = np.frombuffer(proc.stdout[i * fb : (i + 1) * fb], dtype=np.uint8).reshape((h, w, 3))
        out.append((start_ms + i * step_ms, _hsv_hist(frame)))
    return out


def trim_stray_shot_boundaries(
    timeline: ResolvedTimeline,
    *,
    cut_corr_threshold: float = 0.42,
    tail_scan_ms: int = 1600,
    head_scan_ms: int = 900,
) -> tuple[ResolvedTimeline, list[ShotGuardAdjustment]]:
    """Trim stray <1.4s flashes of unrelated previous/next scenes on NARRATION clips."""
    patched = timeline.model_copy(deep=True)
    beat_map = {b.id: b for b in patched.beats}
    adjustments: list[ShotGuardAdjustment] = []

    for seg in patched.video_segments:
        if seg.atom_type != "NARRATION":
            continue
        # Never touch continuous ducked-source-OST narration segments (must stay frame-locked with audio!)
        beat = beat_map.get(seg.beat_id)
        if beat is not None and beat.source_audio_gain_db > -90.0:
            continue
        if not Path(seg.source_file).exists():
            continue

        orig_in, orig_out = seg.src_in_ms, seg.src_out_ms
        clip_dur = orig_out - orig_in
        if clip_dur < 3200:
            continue

        new_in, new_out = orig_in, orig_out
        reasons: list[str] = []

        # 1. Check trailing 1.6s for an accidental stray cut into the next unrelated scene
        t_start = max(orig_in + 1000, orig_out - tail_scan_ms)
        tail_frames = _sample_edge_frames(seg.source_file, t_start, orig_out - t_start)
        if len(tail_frames) >= 4:
            # Find the LAST sharp shot cut near the end (leaving a stray tail <= 1.35s)
            cut_pos_ms = None
            for i in range(1, len(tail_frames)):
                corr = float(cv2.compareHist(tail_frames[i - 1][1], tail_frames[i][1], cv2.HISTCMP_CORREL))
                if corr < cut_corr_threshold:
                    cand_ms = tail_frames[i][0]
                    stray_len = orig_out - cand_ms
                    if 120 <= stray_len <= 1350:
                        cut_pos_ms = cand_ms
            if cut_pos_ms is not None and (cut_pos_ms - new_in) >= 2200:
                new_out = max(new_in + 2200, cut_pos_ms - 120)
                reasons.append(f"trimmed {orig_out - new_out}ms stray tail flash")

        # 2. Check opening 0.9s for an accidental <0.65s tail of the previous unrelated scene
        head_frames = _sample_edge_frames(seg.source_file, new_in, min(head_scan_ms, new_out - new_in - 1500))
        if len(head_frames) >= 3:
            for i in range(1, len(head_frames)):
                corr = float(cv2.compareHist(head_frames[i - 1][1], head_frames[i][1], cv2.HISTCMP_CORREL))
                if corr < cut_corr_threshold:
                    cand_ms = head_frames[i][0]
                    stray_head = cand_ms - new_in
                    if 100 <= stray_head <= 650 and (new_out - cand_ms) >= 2200:
                        new_in = cand_ms + 100
                        reasons.append(f"trimmed {new_in - orig_in}ms stray head flash")
                        break

        if new_in != orig_in or new_out != orig_out:
            tl_dur = max(1, seg.tl_end_ms - seg.tl_start_ms)
            new_src_dur = max(500, new_out - new_in)
            new_speed = round(new_src_dur / float(tl_dur), 4)
            # Only apply if speed stays comfortably natural (>= 0.72x)
            if 0.72 <= new_speed <= 1.25:
                seg.src_in_ms = new_in
                seg.src_out_ms = new_out
                seg.speed = new_speed
                adjustments.append(
                    ShotGuardAdjustment(
                        segment_id=seg.segment_id,
                        beat_id=seg.beat_id,
                        old_in_ms=orig_in,
                        old_out_ms=orig_out,
                        new_in_ms=new_in,
                        new_out_ms=new_out,
                        new_speed=new_speed,
                        reason="; ".join(reasons),
                    )
                )

    return patched, adjustments

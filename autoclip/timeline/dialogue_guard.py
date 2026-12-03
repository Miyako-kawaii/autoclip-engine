"""Dialogue sentence-integrity guardrail & acoustic breath-silence boundary snapping."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from autoclip.config import get_ffmpeg_bin
from autoclip.media.subtitles import SubtitleCue, read_subtitle_file
from autoclip.timeline.models import BeatSheet

_SENTENCE_END_PUNCT = tuple("。！？!?…")


class DialogueGuardAdjustment(BaseModel):
    beat_id: str
    old_in_ms: int
    old_out_ms: int
    new_in_ms: int
    new_out_ms: int
    first_cue_text: str = ""
    last_cue_text: str = ""
    reason: str = ""


def load_cues_from_file(sub_path: str | Path) -> list[SubtitleCue]:
    p = Path(sub_path)
    if not p.exists():
        return []
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_cues = data.get("result", {}).get("cues", []) if isinstance(data, dict) else data
        return [SubtitleCue.model_validate(c) for c in raw_cues]
    return read_subtitle_file(p)


def _find_audio_silence_dip_ms(
    source_file: str,
    anchor_ms: int,
    *,
    search_before_ms: int = 0,
    search_after_ms: int = 900,
    window_ms: int = 60,
) -> int:
    """Locate the quietest acoustic dip near anchor_ms so cuts never slice a spoken syllable."""
    start_ms = max(0, anchor_ms - search_before_ms)
    total_ms = search_before_ms + search_after_ms
    if total_ms <= window_ms:
        return anchor_ms

    ffmpeg_bin = get_ffmpeg_bin()
    sr = 16000
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_ms / 1000.0:.4f}",
            "-i",
            str(source_file),
            "-t",
            f"{total_ms / 1000.0:.4f}",
            "-vn",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return anchor_ms

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    win = max(1, int(sr * window_ms / 1000))
    step = max(1, win // 2)
    if len(samples) < win:
        return anchor_ms

    energies: list[tuple[float, int]] = []
    for i in range(0, len(samples) - win, step):
        rms = float(np.sqrt(np.mean(samples[i : i + win] ** 2)))
        pos_ms = start_ms + int(round((i + win / 2) * 1000.0 / sr))
        energies.append((rms, pos_ms))

    if not energies:
        return anchor_ms

    # Pick lowest-energy valley (preferring slightly after anchor for natural tail breathing)
    min_rms = min(e[0] for e in energies)
    threshold = max(min_rms * 1.45, 0.015)
    # Find the earliest quiet valley right after anchor_ms + 150ms (so voice decays cleanly)
    for rms, pos_ms in energies:
        if pos_ms >= anchor_ms + 150 and rms <= threshold:
            return pos_ms

    best_rms, best_pos = min(energies, key=lambda x: x[0])
    del best_rms
    return best_pos


def snap_dialogue_beats_to_complete_cues(
    sheet: BeatSheet,
    cues_by_source: dict[str, list[SubtitleCue]],
    *,
    lead_pad_ms: int = 250,
    tail_pad_ms: int = 500,
    use_audio_silence_snap: bool = True,
) -> tuple[BeatSheet, list[DialogueGuardAdjustment]]:
    """Ensure NO ORIGINAL_DIALOGUE beat starts or ends mid-sentence or clips final spoken syllables."""
    patched = sheet.model_copy(deep=True)
    adjustments: list[DialogueGuardAdjustment] = []

    # Normalize source keys by resolved path + basename fallback
    norm_map: dict[str, list[SubtitleCue]] = {}
    for k, v in cues_by_source.items():
        norm_map[str(Path(k).resolve()).lower()] = v
        norm_map[Path(k).name.lower()] = v

    for beat in patched.beats:
        if beat.atom_type != "ORIGINAL_DIALOGUE":
            continue
        if not beat.source_file or beat.src_in_ms is None or beat.src_out_ms is None:
            continue

        cues = norm_map.get(str(Path(beat.source_file).resolve()).lower()) or norm_map.get(
            Path(beat.source_file).name.lower()
        )
        if not cues:
            continue

        old_in, old_out = beat.src_in_ms, beat.src_out_ms
        new_in, new_out = old_in, old_out
        reasons: list[str] = []

        # Find cues meaningfully overlapping [old_in, old_out]
        overlapping = [
            c for c in cues if c.end_ms > old_in + 120 and c.start_ms < old_out - 120
        ]
        if not overlapping:
            continue

        first_cue = overlapping[0]
        last_cue = overlapping[-1]

        first_idx = cues.index(first_cue)
        prev_cue = cues[first_idx - 1] if first_idx > 0 else None
        min_safe_in = (
            prev_cue.end_ms
            if (prev_cue is not None and prev_cue.end_ms <= first_cue.start_ms)
            else 0
        )

        # 1. Start-boundary protection: never start halfway through a cue,
        #    and NEVER pull back into the preceding excluded cue's hard-sub/audio!
        if first_cue.start_ms < old_in:
            overlap_past = old_in - first_cue.start_ms
            cue_dur = max(1, first_cue.end_ms - first_cue.start_ms)
            if overlap_past / cue_dur <= 0.65:
                new_in = max(min_safe_in, first_cue.start_ms - lead_pad_ms)
                reasons.append(f"start pulled back to cue '{first_cue.text[:14]}'")
            elif len(overlapping) >= 2:
                first_cue = overlapping[1]
                first_idx = cues.index(first_cue)
                prev_cue = cues[first_idx - 1] if first_idx > 0 else None
                min_safe_in = (
                    prev_cue.end_ms
                    if (prev_cue is not None and prev_cue.end_ms <= first_cue.start_ms)
                    else 0
                )
                new_in = max(min_safe_in, first_cue.start_ms - lead_pad_ms)
                reasons.append(f"skipped partial leading cue -> '{first_cue.text[:14]}'")
        elif first_cue.start_ms - old_in < lead_pad_ms:
            target_in = max(min_safe_in, first_cue.start_ms - lead_pad_ms)
            if target_in != old_in:
                new_in = target_in
                reasons.append(f"clamped start cleanly to '{first_cue.text[:14]}'")
        elif new_in < min_safe_in:
            new_in = min_safe_in
            reasons.append(f"avoided trailing overlap with previous cue")

        # 2. Check if the cue immediately after last_cue starts within <= 550ms and completes an unfinished clause
        last_idx = cues.index(last_cue)
        if (
            last_idx + 1 < len(cues)
            and not last_cue.text.strip().endswith(_SENTENCE_END_PUNCT)
            and len(last_cue.text.strip()) <= 8
            and (cues[last_idx + 1].start_ms - last_cue.end_ms) <= 550
        ):
            next_clause = cues[last_idx + 1]
            last_cue = next_clause
            last_idx = cues.index(last_cue)
            new_out = max(new_out, next_clause.end_ms + tail_pad_ms)
            reasons.append(f"completed short hanging clause with '{next_clause.text[:16]}'")

        next_cue = cues[last_idx + 1] if last_idx + 1 < len(cues) else None
        max_safe_out: int | None = None
        if next_cue is not None and next_cue.start_ms > last_cue.end_ms + 300:
            # Leave 320ms safety buffer before next_cue to absorb OCR frame-sampling jitter & speaker inhale
            max_safe_out = max(last_cue.end_ms + 220, next_cue.start_ms - 320)

        # 3. End-boundary protection: never cut off mid-cue, and never encroach on next excluded line!
        min_desired_out = last_cue.end_ms + tail_pad_ms
        if max_safe_out is not None:
            min_desired_out = min(min_desired_out, max_safe_out)

        if new_out < min_desired_out:
            new_out = min_desired_out
            reasons.append(f"extended tail past '{last_cue.text[:16]}'")
        elif max_safe_out is not None and new_out > max_safe_out:
            new_out = max(last_cue.end_ms + 180, max_safe_out)
            reasons.append(f"trimmed tail clear of next cue '{next_cue.text[:12]}'")

        # 4. Acoustic silence dip snap at the trailing edge so the final syllable decays naturally
        if use_audio_silence_snap and Path(beat.source_file).exists():
            max_after = 750
            if max_safe_out is not None:
                max_after = max(180, min(750, max_safe_out - last_cue.end_ms))
            snapped_out = _find_audio_silence_dip_ms(
                beat.source_file,
                last_cue.end_ms,
                search_before_ms=0,
                search_after_ms=max_after,
            )
            if max_safe_out is not None:
                snapped_out = min(snapped_out, max_safe_out)
            if snapped_out >= last_cue.end_ms + 180 and (
                snapped_out > new_out - 250 or (max_safe_out is not None and new_out >= max_safe_out)
            ):
                new_out = snapped_out
                reasons.append(f"snapped tail to audio silence @ {new_out}ms")

        # 5. Compute dialogue-safe J-Cut pre-roll & L-Cut tail-bleed budgets for audio_mixer
        #    (Reserve 350ms before next_cue to account for OCR timestamp quantization & speaker breath-in!)
        prev_gap = max(0, new_in - prev_cue.end_ms) if prev_cue is not None else 400
        next_gap = max(0, next_cue.start_ms - new_out - 350) if next_cue is not None else 1800
        beat.safe_pre_roll_ms = min(250, prev_gap)
        beat.safe_tail_bleed_ms = min(1800, next_gap)

        if new_in != old_in or new_out != old_out:
            beat.src_in_ms = new_in
            beat.src_out_ms = new_out
            adjustments.append(
                DialogueGuardAdjustment(
                    beat_id=beat.id,
                    old_in_ms=old_in,
                    old_out_ms=old_out,
                    new_in_ms=new_in,
                    new_out_ms=new_out,
                    first_cue_text=first_cue.text.replace("\n", " "),
                    last_cue_text=last_cue.text.replace("\n", " "),
                    reason="; ".join(reasons),
                )
            )

    return patched, adjustments

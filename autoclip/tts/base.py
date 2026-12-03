"""Unified TTS adapter interface returning exact WAV audio + character/word millisecond timestamps."""

from __future__ import annotations

import re
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from autoclip.media.probe import probe_media

AudioMode = Literal["preview_no_tts", "edge_tts", "doubao_tts"]


class WordTimestamp(BaseModel):
    text: str
    start_ms: int
    end_ms: int


class TtsSynthesisResult(BaseModel):
    beat_id: str
    text: str
    audio_path: str
    duration_ms: int
    mode: AudioMode
    word_timestamps: list[WordTimestamp] = Field(default_factory=list)


def write_silence_wav(out_path: Path, duration_ms: int, sample_rate: int = 48000) -> Path:
    """Write a crisp 16-bit stereo 48kHz PCM silent WAV of exact duration_ms."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(sample_rate * max(0, duration_ms) / 1000.0)))
    silence = np.zeros((n_frames, 2), dtype=np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(silence.tobytes())
    return out_path


def measure_real_audio_duration_ms(audio_path: Path) -> int:
    """Always measure real rendered audio duration via wave header or probe_media (never guess)."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.getnframes()
                if sr > 0:
                    return int(round(frames * 1000.0 / sr))
        except Exception:
            pass
    probe = probe_media(audio_path)
    return probe.duration_ms


def build_proportional_timestamps(text: str, total_duration_ms: int) -> list[WordTimestamp]:
    """Generate clean per-character timestamps weighted by punctuation pauses."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars or total_duration_ms <= 0:
        return []

    strong_pause = set("。！？!?….")
    mid_pause = set("，；：、,;:—")
    weights = [
        2.5 if ch in strong_pause else (1.5 if ch in mid_pause else 1.0)
        for ch in chars
    ]
    total_w = sum(weights)

    cursor = 0.0
    out: list[WordTimestamp] = []
    for ch, w in zip(chars, weights):
        span = (w / total_w) * total_duration_ms
        s_ms = int(round(cursor))
        cursor += span
        e_ms = max(s_ms + 1, int(round(cursor)))
        out.append(WordTimestamp(text=ch, start_ms=s_ms, end_ms=min(total_duration_ms, e_ms)))
    if out:
        out[-1].end_ms = total_duration_ms
    return out


def find_keyword_start_ms(
    narration_text: str,
    keyword: str,
    word_timestamps: list[WordTimestamp],
    fallback_total_ms: int,
) -> int:
    """Locate the exact millisecond when a trigger keyword begins being spoken."""
    if not keyword or not word_timestamps:
        return 0

    # Concatenate normalized timestamp tokens to locate substring cleanly across CJK & English entries
    strip_rx = re.compile(r"[\s，。！？；：、,!?;:.—\-'\"]+")
    concat = ""
    char_to_ts: list[int] = []
    for wt in word_timestamps:
        norm = strip_rx.sub("", wt.text).lower()
        for _ in norm:
            char_to_ts.append(wt.start_ms)
        concat += norm

    clean_kw = strip_rx.sub("", keyword).lower()
    pos = concat.find(clean_kw)
    if pos != -1 and pos < len(char_to_ts):
        return char_to_ts[pos]

    # Fallback: proportional position inside narration_text
    raw_pos = narration_text.lower().find(keyword.lower())
    if raw_pos > 0 and len(narration_text) > 0:
        return int(round((raw_pos / len(narration_text)) * fallback_total_ms))
    return 0


class BaseTtsAdapter(ABC):
    mode: AudioMode

    @abstractmethod
    def synthesize(
        self,
        beat_id: str,
        text: str,
        out_dir: Path,
        *,
        pronunciation_hints: dict[str, str] | None = None,
        min_duration_ms: int = 0,
    ) -> TtsSynthesisResult:
        """Synthesize beat narration and return exact WAV + word timestamps."""

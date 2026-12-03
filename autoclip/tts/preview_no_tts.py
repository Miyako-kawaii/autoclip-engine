"""Zero-cost silent preview adapter (--audio-mode preview_no_tts) for instant script & edit review."""

from __future__ import annotations

from pathlib import Path

from autoclip.tts.base import (
    BaseTtsAdapter,
    TtsSynthesisResult,
    build_proportional_timestamps,
    write_silence_wav,
)


class PreviewNoTtsAdapter(BaseTtsAdapter):
    """Generates exact reading-pace timing + silent WAV so creators can review cuts, subs & original audio at $0."""

    mode = "preview_no_tts"

    def __init__(self, speech_rate_cps: float = 5.4, tail_pad_ms: int = 250) -> None:
        self.speech_rate_cps = max(2.5, speech_rate_cps)
        self.tail_pad_ms = max(0, tail_pad_ms)

    def synthesize(
        self,
        beat_id: str,
        text: str,
        out_dir: Path,
        *,
        pronunciation_hints: dict[str, str] | None = None,
        min_duration_ms: int = 0,
    ) -> TtsSynthesisResult:
        del pronunciation_hints
        visible_chars = sum(1 for ch in text if not ch.isspace())
        est_ms = int(round((visible_chars / self.speech_rate_cps) * 1000.0)) + self.tail_pad_ms
        dur_ms = max(1200, est_ms, min_duration_ms)

        wav_path = write_silence_wav(out_dir / f"{beat_id}.preview_silent.wav", dur_ms)
        timestamps = build_proportional_timestamps(text, max(1, dur_ms - self.tail_pad_ms))
        return TtsSynthesisResult(
            beat_id=beat_id,
            text=text,
            audio_path=str(wav_path.resolve()),
            duration_ms=dur_ms,
            mode=self.mode,
            word_timestamps=timestamps,
        )

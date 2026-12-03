"""Free zero-key Edge-TTS fallback adapter for 5-trial zero-friction onboarding."""

from __future__ import annotations

import asyncio
from pathlib import Path

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.tts.base import (
    BaseTtsAdapter,
    TtsSynthesisResult,
    WordTimestamp,
    build_proportional_timestamps,
    measure_real_audio_duration_ms,
)


class EdgeTtsAdapter(BaseTtsAdapter):
    """Uses Microsoft Edge neural TTS (free, no API key) with WordBoundary timestamps."""

    mode = "edge_tts"

    def __init__(self, voice: str = "zh-CN-YunjianNeural", rate: str = "+8%") -> None:
        self.voice = voice
        self.rate = rate

    async def _run_edge_tts(self, text: str, mp3_path: Path) -> list[WordTimestamp]:
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                "edge-tts is not installed. Run: pip install edge-tts (or use --audio-mode preview_no_tts)."
            ) from exc

        try:
            communicate = edge_tts.Communicate(
                text, voice=self.voice, rate=self.rate, boundary="WordBoundary"
            )
        except TypeError:
            communicate = edge_tts.Communicate(text, voice=self.voice, rate=self.rate)
        word_ts: list[WordTimestamp] = []
        mp3_path.parent.mkdir(parents=True, exist_ok=True)
        with mp3_path.open("wb") as f:
            async for chunk in communicate.stream():
                ctype = chunk.get("type")
                if ctype == "audio":
                    f.write(chunk["data"])
                elif ctype in ("WordBoundary", "SentenceBoundary"):
                    # Edge-TTS offsets are in 100-nanosecond ticks
                    start_ms = int(round(chunk["offset"] / 10_000))
                    dur_ms = max(1, int(round(chunk["duration"] / 10_000)))
                    token = str(chunk.get("text", "")).strip()
                    if not token:
                        continue
                    if ctype == "SentenceBoundary" or (" " in token and len(token) > 12):
                        sub_ts = build_proportional_timestamps(token, dur_ms)
                        for st in sub_ts:
                            word_ts.append(
                                WordTimestamp(
                                    text=st.text,
                                    start_ms=start_ms + st.start_ms,
                                    end_ms=start_ms + st.end_ms,
                                )
                            )
                    else:
                        word_ts.append(
                            WordTimestamp(
                                text=token,
                                start_ms=start_ms,
                                end_ms=max(start_ms + 1, start_ms + dur_ms),
                            )
                        )
        return word_ts

    def synthesize(
        self,
        beat_id: str,
        text: str,
        out_dir: Path,
        *,
        pronunciation_hints: dict[str, str] | None = None,
        min_duration_ms: int = 0,
    ) -> TtsSynthesisResult:
        del pronunciation_hints, min_duration_ms
        out_dir.mkdir(parents=True, exist_ok=True)
        mp3_path = out_dir / f"{beat_id}.edge.mp3"
        wav_path = out_dir / f"{beat_id}.edge.wav"

        word_ts = asyncio.run(self._run_edge_tts(text, mp3_path))
        ffmpeg_bin = get_ffmpeg_bin()
        run_subprocess(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(mp3_path),
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ]
        )
        real_ms = measure_real_audio_duration_ms(wav_path)
        if not word_ts:
            word_ts = build_proportional_timestamps(text, real_ms)
        return TtsSynthesisResult(
            beat_id=beat_id,
            text=text,
            audio_path=str(wav_path.resolve()),
            duration_ms=real_ms,
            mode=self.mode,
            word_timestamps=word_ts,
        )

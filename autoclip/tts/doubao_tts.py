"""Primary Volcengine / Doubao Speech TTS adapter (supports v3 Seed-TTS 2.0/3.0 x-api-key & v1 legacy)."""

from __future__ import annotations

import base64
import json
import os
import urllib.request
import uuid
from pathlib import Path

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.tts.base import (
    BaseTtsAdapter,
    TtsSynthesisResult,
    WordTimestamp,
    build_proportional_timestamps,
    measure_real_audio_duration_ms,
)


class DoubaoTtsAdapter(BaseTtsAdapter):
    """Volcengine / Doubao Speech HTTP TTS adapter.

    Supports:
    1) New Doubao Speech v3 unidirectional API (Seed-TTS 2.0 / 3.0, e.g. 刘飞 3.0):
       - Single-key auth: VOLC_TTS_API_KEY (+ optional VOLC_TTS_RESOURCE_ID, default seed-tts-2.0)
       - App+AccessKey auth: VOLC_TTS_APPID + VOLC_TTS_ACCESS_TOKEN (+ VOLC_TTS_RESOURCE_ID)
    2) Legacy v1 API (/api/v1/tts):
       - VOLC_TTS_APPID + VOLC_TTS_ACCESS_TOKEN + VOLC_TTS_CLUSTER=volcano_tts
    """

    mode = "doubao_tts"

    def __init__(
        self,
        api_key: str | None = None,
        appid: str | None = None,
        access_token: str | None = None,
        resource_id: str | None = None,
        cluster: str | None = None,
        voice_type: str | None = None,
        speed_ratio: float = 1.05,
        endpoint: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("VOLC_TTS_API_KEY", "").strip()
        self.appid = appid or os.environ.get("VOLC_TTS_APPID", "").strip()
        self.access_token = access_token or os.environ.get("VOLC_TTS_ACCESS_TOKEN", "").strip()
        self.resource_id = resource_id or os.environ.get("VOLC_TTS_RESOURCE_ID", "").strip()
        self.cluster = cluster or os.environ.get("VOLC_TTS_CLUSTER", "volcano_tts").strip()
        self.voice_type = voice_type or os.environ.get(
            "VOLC_TTS_VOICE", "zh_male_liufei_uranus_bigtts"
        ).strip()
        self.speed_ratio = speed_ratio
        self.endpoint = endpoint or os.environ.get("VOLC_TTS_ENDPOINT", "").strip()

    @staticmethod
    def _apply_pronunciation_hints(text: str, hints: dict[str, str] | None) -> str:
        """Apply Volcengine inline pinyin markup for polyphones defined in Vault characters.md."""
        if not hints:
            return text
        out = text
        for word, pinyin in hints.items():
            if word and pinyin and word in out:
                out = out.replace(word, f"{word}[={pinyin}]")
        return out

    def _use_v3(self) -> bool:
        if self.api_key:
            return True
        if self.resource_id:
            return True
        if self.endpoint and "/v3/" in self.endpoint:
            return True
        # Seed-TTS 2.0/3.0 voices (uranus/saturn/v3) always use v3 unidirectional endpoint
        if any(k in self.voice_type.lower() for k in ("uranus", "saturn", "seed", "_3_", "3.0")):
            return True
        return False

    def _synthesize_v3(self, text: str, raw_audio: Path) -> list[WordTimestamp]:
        url = self.endpoint or "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
        # Convert speed_ratio (e.g. 1.08) to v3 speech_rate (-50..100 integer percentage)
        speech_rate = max(-50, min(100, int(round((self.speed_ratio - 1.0) * 100))))

        # Determine candidate resource IDs to try (supports both 2.0 and 3.0 automatically if unset)
        res_candidates = (
            [self.resource_id]
            if self.resource_id
            else ["seed-tts-2.0", "seed-tts-3.0", "volc.service_type.10029"]
        )

        last_err: Exception | None = None
        for res_id in res_candidates:
            headers = {
                "Content-Type": "application/json",
                "X-Api-Resource-Id": res_id,
                "X-Api-Request-Id": str(uuid.uuid4()),
            }
            if self.api_key:
                headers["x-api-key"] = self.api_key
                if self.appid:
                    headers["X-Api-App-Id"] = self.appid
            elif self.appid and self.access_token:
                headers["X-Api-App-Id"] = self.appid
                headers["X-Api-Access-Key"] = self.access_token
            else:
                raise RuntimeError(
                    "Doubao TTS v3 credentials missing. Set VOLC_TTS_API_KEY (or VOLC_TTS_APPID + VOLC_TTS_ACCESS_TOKEN)."
                )

            payload = {
                "user": {"uid": "autoclip_local"},
                "req_params": {
                    "text": text,
                    "speaker": self.voice_type,
                    "audio_params": {
                        "format": "mp3",
                        "sample_rate": 24000,
                        "speech_rate": speech_rate,
                        "enable_timestamp": True,
                    },
                },
            }

            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                audio_chunks: list[bytes] = []
                word_ts: list[WordTimestamp] = []
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")

                # Parse streaming NDJSON / SSE lines or concatenated JSON objects
                for raw_line in raw_body.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    code = obj.get("code", 0)
                    # code 0 / 20000000 / 3000 indicate normal chunk or completion
                    if code not in (0, 20000000, 3000) and not obj.get("data"):
                        raise RuntimeError(
                            f"Doubao v3 TTS error (resource={res_id}, code={code}): {obj.get('message')}"
                        )
                    b64 = obj.get("data")
                    if b64:
                        audio_chunks.append(base64.b64decode(b64))
                    sent = obj.get("sentence")
                    if isinstance(sent, dict):
                        for w in sent.get("words") or []:
                            w_txt = str(w.get("word") or w.get("text") or "").strip()
                            st = float(w.get("start_time", w.get("startTime", 0.0)))
                            et = float(w.get("end_time", w.get("endTime", 0.0)))
                            # Normalize seconds vs milliseconds cleanly
                            if et <= 60.0 and st <= 60.0 and (et - st) < 10.0 and et != int(et):
                                s_ms, e_ms = int(round(st * 1000)), int(round(et * 1000))
                            else:
                                s_ms, e_ms = int(round(st)), int(round(et))
                            if w_txt and e_ms > s_ms:
                                word_ts.append(WordTimestamp(text=w_txt, start_ms=s_ms, end_ms=e_ms))

                if audio_chunks:
                    raw_audio.write_bytes(b"".join(audio_chunks))
                    # Cache working resource_id for subsequent beats!
                    self.resource_id = res_id
                    return word_ts
                last_err = RuntimeError(f"Doubao v3 returned empty audio (resource={res_id}): {raw_body[:300]}")
            except Exception as exc:
                last_err = exc
                continue

        raise RuntimeError(f"Doubao TTS v3 failed across resources {res_candidates}: {last_err}")

    def _synthesize_v1(self, text: str, raw_audio: Path) -> list[WordTimestamp]:
        if not self.appid or not self.access_token:
            raise RuntimeError(
                "Doubao TTS credentials missing. Set VOLC_TTS_API_KEY (v3) or VOLC_TTS_APPID + VOLC_TTS_ACCESS_TOKEN."
            )

        url = self.endpoint or "https://openspeech.bytedance.com/api/v1/tts"
        payload = {
            "app": {
                "appid": self.appid,
                "token": self.access_token,
                "cluster": self.cluster,
            },
            "user": {"uid": "autoclip_local"},
            "audio": {
                "voice_type": self.voice_type,
                "encoding": "mp3",
                "speed_ratio": self.speed_ratio,
                "rate": 24000,
            },
            "request": {
                "reqid": str(uuid.uuid4()),
                "text": text,
                "text_type": "plain",
                "operation": "query",
                "with_frontend": 1,
                "frontend_type": "unitTson",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer;{self.access_token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        if body.get("code") != 3000 or not body.get("data"):
            raise RuntimeError(
                f"Doubao TTS v1 failed (code={body.get('code')}): {body.get('message', 'unknown error')}"
            )

        raw_audio.write_bytes(base64.b64decode(body["data"]))
        word_ts: list[WordTimestamp] = []
        addition = body.get("addition") or {}
        frontend_raw = addition.get("frontend")
        if frontend_raw:
            try:
                frontend_obj = (
                    json.loads(frontend_raw) if isinstance(frontend_raw, str) else frontend_raw
                )
                for w in frontend_obj.get("words", []):
                    w_txt = str(w.get("word", "")).strip()
                    s_ms = int(round(float(w.get("start_time", 0.0)) * 1000))
                    e_ms = int(round(float(w.get("end_time", 0.0)) * 1000))
                    if w_txt and e_ms > s_ms:
                        word_ts.append(WordTimestamp(text=w_txt, start_ms=s_ms, end_ms=e_ms))
            except Exception:
                word_ts = []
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
        del min_duration_ms
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_audio = out_dir / f"{beat_id}.doubao.mp3"
        wav_path = out_dir / f"{beat_id}.doubao.wav"
        meta_path = out_dir / f"{beat_id}.doubao.meta.json"

        spoken_text = self._apply_pronunciation_hints(text, pronunciation_hints)
        cache_sig = {
            "text": spoken_text,
            "voice_type": self.voice_type,
            "speed_ratio": self.speed_ratio,
        }
        if wav_path.exists() and meta_path.exists():
            try:
                cached = json.loads(meta_path.read_text(encoding="utf-8"))
                if cached.get("sig") == cache_sig:
                    real_ms = measure_real_audio_duration_ms(wav_path)
                    w_ts = [WordTimestamp.model_validate(w) for w in cached.get("word_timestamps", [])]
                    if not w_ts:
                        w_ts = build_proportional_timestamps(text, real_ms)
                    return TtsSynthesisResult(
                        beat_id=beat_id,
                        text=text,
                        audio_path=str(wav_path.resolve()),
                        duration_ms=real_ms,
                        mode=self.mode,
                        word_timestamps=w_ts,
                    )
            except Exception:
                pass

        if self._use_v3():
            word_ts = self._synthesize_v3(spoken_text, raw_audio)
        else:
            word_ts = self._synthesize_v1(spoken_text, raw_audio)

        ffmpeg_bin = get_ffmpeg_bin()
        # Normalize voice loudness subtly & append 220ms natural trailing breath pause so beats never rush
        run_subprocess(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_audio),
                "-af",
                "volume=0.82,apad=pad_dur=0.22",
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
            word_ts = build_proportional_timestamps(text, max(1, real_ms - 220))

        meta_path.write_text(
            json.dumps(
                {"sig": cache_sig, "word_timestamps": [w.model_dump() for w in word_ts]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return TtsSynthesisResult(
            beat_id=beat_id,
            text=text,
            audio_path=str(wav_path.resolve()),
            duration_ms=real_ms,
            mode=self.mode,
            word_timestamps=word_ts,
        )


def create_tts_adapter(
    audio_mode: str = "preview_no_tts",
    *,
    speech_rate_cps: float = 5.4,
    voice: str | None = None,
) -> BaseTtsAdapter:
    from autoclip.tts.edge_tts_adapter import EdgeTtsAdapter
    from autoclip.tts.preview_no_tts import PreviewNoTtsAdapter

    if audio_mode == "preview_no_tts":
        return PreviewNoTtsAdapter(speech_rate_cps=speech_rate_cps)
    if audio_mode == "edge_tts":
        return EdgeTtsAdapter(voice=voice or "zh-CN-YunjianNeural")
    if audio_mode == "doubao_tts":
        return DoubaoTtsAdapter(voice_type=voice)
    raise ValueError(f"Unsupported audio_mode: {audio_mode}")

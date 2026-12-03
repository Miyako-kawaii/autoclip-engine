"""Cross-platform media probing with automatic ffmpeg -i fallback when ffprobe is absent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from autoclip.config import get_ffmpeg_bin, get_ffprobe_bin, run_subprocess

TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "webvtt",
    "mov_text",
    "text",
    "ttml",
}

SIDECAR_SUB_EXTENSIONS = (".srt", ".ass", ".ssa", ".vtt")


class VideoStreamInfo(BaseModel):
    stream_index: int = 0
    codec: str = "unknown"
    width: int = 0
    height: int = 0
    fps: float = 25.0
    rotation: int = 0
    display_width: int = 0
    display_height: int = 0


class AudioStreamInfo(BaseModel):
    stream_index: int
    audio_ordinal: int
    codec: str = "unknown"
    language: str = "und"
    sample_rate: int = 48000
    channels: int = 2
    title: str = ""


class SubtitleStreamInfo(BaseModel):
    stream_index: int
    subtitle_ordinal: int
    codec: str = "unknown"
    language: str = "und"
    title: str = ""
    text_based: bool = False


class MediaProbeResult(BaseModel):
    path: str
    file_name: str
    file_size_bytes: int
    duration_ms: int
    video: VideoStreamInfo | None = None
    audio_streams: list[AudioStreamInfo] = Field(default_factory=list)
    subtitle_streams: list[SubtitleStreamInfo] = Field(default_factory=list)
    sidecar_subtitles: list[str] = Field(default_factory=list)
    probe_backend: str = "ffmpeg"

    @property
    def duration_sec(self) -> float:
        return self.duration_ms / 1000.0

    @property
    def has_text_soft_subtitles(self) -> bool:
        return bool(self.sidecar_subtitles) or any(
            s.text_based for s in self.subtitle_streams
        )


def _find_sidecar_subtitles(video_path: Path) -> list[str]:
    parent = video_path.parent
    stem = video_path.stem.lower()
    matches: list[str] = []
    if not parent.exists():
        return matches
    for p in sorted(parent.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in SIDECAR_SUB_EXTENSIONS:
            continue
        p_stem = p.stem.lower()
        if p_stem == stem or p_stem.startswith(stem + ".") or p_stem.startswith(stem + "_"):
            matches.append(str(p.resolve()))
    return matches


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 25.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else 25.0
        except ValueError:
            return 25.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 25.0


def _probe_via_ffprobe(video_path: Path, ffprobe_bin: str) -> MediaProbeResult:
    proc = run_subprocess(
        [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
    )
    data: dict[str, Any] = json.loads(proc.stdout or "{}")
    fmt = data.get("format", {})
    duration_ms = int(round(float(fmt.get("duration", 0.0)) * 1000))

    video_info: VideoStreamInfo | None = None
    audio_streams: list[AudioStreamInfo] = []
    subtitle_streams: list[SubtitleStreamInfo] = []

    a_ord = 0
    s_ord = 0
    for st in data.get("streams", []):
        ctype = st.get("codec_type")
        idx = int(st.get("index", 0))
        tags = {k.lower(): str(v) for k, v in (st.get("tags") or {}).items()}

        if ctype == "video" and video_info is None:
            w = int(st.get("width", 0))
            h = int(st.get("height", 0))
            fps = _parse_rate(st.get("avg_frame_rate") or st.get("r_frame_rate"))
            rotation = int(tags.get("rotate", "0") or 0)
            for sd in st.get("side_data_list") or []:
                if "rotation" in sd:
                    try:
                        rotation = int(round(float(sd["rotation"])))
                    except (TypeError, ValueError):
                        pass
            swapped = abs(rotation) % 180 == 90
            video_info = VideoStreamInfo(
                stream_index=idx,
                codec=str(st.get("codec_name", "unknown")),
                width=w,
                height=h,
                fps=fps,
                rotation=rotation,
                display_width=h if swapped else w,
                display_height=w if swapped else h,
            )
        elif ctype == "audio":
            audio_streams.append(
                AudioStreamInfo(
                    stream_index=idx,
                    audio_ordinal=a_ord,
                    codec=str(st.get("codec_name", "unknown")),
                    language=tags.get("language", "und"),
                    sample_rate=int(st.get("sample_rate") or 48000),
                    channels=int(st.get("channels") or 2),
                    title=tags.get("title", ""),
                )
            )
            a_ord += 1
        elif ctype == "subtitle":
            codec = str(st.get("codec_name", "unknown")).lower()
            subtitle_streams.append(
                SubtitleStreamInfo(
                    stream_index=idx,
                    subtitle_ordinal=s_ord,
                    codec=codec,
                    language=tags.get("language", "und"),
                    title=tags.get("title", ""),
                    text_based=codec in TEXT_SUBTITLE_CODECS,
                )
            )
            s_ord += 1

    return MediaProbeResult(
        path=str(video_path.resolve()),
        file_name=video_path.name,
        file_size_bytes=video_path.stat().st_size,
        duration_ms=duration_ms,
        video=video_info,
        audio_streams=audio_streams,
        subtitle_streams=subtitle_streams,
        sidecar_subtitles=_find_sidecar_subtitles(video_path),
        probe_backend="ffprobe",
    )


def _probe_via_ffmpeg(video_path: Path, ffmpeg_bin: str) -> MediaProbeResult:
    proc = run_subprocess(
        [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
        check=False,
    )
    text = (proc.stderr or "") + "\n" + (proc.stdout or "")

    duration_ms = 0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m_dur:
        hh, mm, ss = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        duration_ms = int(round((hh * 3600 + mm * 60 + ss) * 1000))

    video_info: VideoStreamInfo | None = None
    audio_streams: list[AudioStreamInfo] = []
    subtitle_streams: list[SubtitleStreamInfo] = []

    a_ord = 0
    s_ord = 0
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m_stream = re.match(
            r"^\s*Stream #0:(\d+)(?:\[[^\]]+\])?(?:\(([^)]+)\))?:\s*(Video|Audio|Subtitle):\s*(.+)$",
            line,
        )
        if not m_stream:
            continue

        idx = int(m_stream.group(1))
        lang = (m_stream.group(2) or "und").strip()
        kind = m_stream.group(3)
        details = m_stream.group(4)

        # Look ahead at indented metadata lines belonging to this stream.
        block_lines: list[str] = []
        j = i + 1
        while j < len(lines) and not re.match(r"^\s*Stream #", lines[j]) and not lines[j].startswith("At least one"):
            if lines[j].startswith("    "):
                block_lines.append(lines[j])
                j += 1
            else:
                break
        block_text = "\n".join(block_lines)
        m_title = re.search(r"^\s*title\s*:\s*(.+)$", block_text, re.MULTILINE | re.IGNORECASE)
        title = m_title.group(1).strip() if m_title else ""

        if kind == "Video" and video_info is None:
            codec = details.split(",")[0].strip().split()[0]
            m_res = re.search(r"(\d{2,5})x(\d{2,5})", details)
            w = int(m_res.group(1)) if m_res else 0
            h = int(m_res.group(2)) if m_res else 0
            m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", details) or re.search(
                r"(\d+(?:\.\d+)?)\s*tbr", details
            )
            fps = round(float(m_fps.group(1)), 3) if m_fps else 25.0
            rotation = 0
            m_rot = re.search(
                r"rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees", block_text, re.IGNORECASE
            ) or re.search(r"^\s*rotate\s*:\s*(-?\d+)", block_text, re.MULTILINE | re.IGNORECASE)
            if m_rot:
                rotation = int(round(float(m_rot.group(1))))
            swapped = abs(rotation) % 180 == 90
            video_info = VideoStreamInfo(
                stream_index=idx,
                codec=codec,
                width=w,
                height=h,
                fps=fps,
                rotation=rotation,
                display_width=h if swapped else w,
                display_height=w if swapped else h,
            )
        elif kind == "Audio":
            codec = details.split(",")[0].strip().split()[0]
            m_sr = re.search(r"(\d+)\s*Hz", details)
            sr = int(m_sr.group(1)) if m_sr else 48000
            channels = 1 if "mono" in details else (6 if "5.1" in details else 2)
            audio_streams.append(
                AudioStreamInfo(
                    stream_index=idx,
                    audio_ordinal=a_ord,
                    codec=codec,
                    language=lang,
                    sample_rate=sr,
                    channels=channels,
                    title=title,
                )
            )
            a_ord += 1
        elif kind == "Subtitle":
            codec = details.split(",")[0].strip().split()[0].lower()
            subtitle_streams.append(
                SubtitleStreamInfo(
                    stream_index=idx,
                    subtitle_ordinal=s_ord,
                    codec=codec,
                    language=lang,
                    title=title,
                    text_based=codec in TEXT_SUBTITLE_CODECS,
                )
            )
            s_ord += 1

    return MediaProbeResult(
        path=str(video_path.resolve()),
        file_name=video_path.name,
        file_size_bytes=video_path.stat().st_size,
        duration_ms=duration_ms,
        video=video_info,
        audio_streams=audio_streams,
        subtitle_streams=subtitle_streams,
        sidecar_subtitles=_find_sidecar_subtitles(video_path),
        probe_backend="ffmpeg",
    )


def probe_media(video_path: str | Path) -> MediaProbeResult:
    """Inspect a media file using ffprobe if available, else modern ffmpeg -i parsing."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    ffprobe_bin = get_ffprobe_bin()
    if ffprobe_bin:
        try:
            return _probe_via_ffprobe(path, ffprobe_bin)
        except Exception:
            pass

    ffmpeg_bin = get_ffmpeg_bin()
    return _probe_via_ffmpeg(path, ffmpeg_bin)

"""Runtime configuration and binary discovery for Auto-Clip local engine."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class EngineConfig:
    ffmpeg_bin: str
    ffprobe_bin: str | None
    workspace_root: Path


def get_ffmpeg_bin() -> str:
    """Resolve FFmpeg binary: env override -> imageio-ffmpeg (modern) -> system PATH."""
    env_bin = os.environ.get("AUTOCLIP_FFMPEG_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return bundled
    except Exception:
        pass

    which_bin = shutil.which("ffmpeg")
    if which_bin:
        return which_bin

    raise RuntimeError(
        "FFmpeg not found. Install 'imageio-ffmpeg' or set AUTOCLIP_FFMPEG_BIN."
    )


def get_ffprobe_bin() -> str | None:
    """Resolve optional FFprobe binary; returns None cleanly if unavailable."""
    env_bin = os.environ.get("AUTOCLIP_FFPROBE_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    return shutil.which("ffprobe")


def get_config(workspace_root: Path | None = None) -> EngineConfig:
    root = workspace_root or Path(os.environ.get("AUTOCLIP_WORKSPACE", Path.cwd()))
    return EngineConfig(
        ffmpeg_bin=get_ffmpeg_bin(),
        ffprobe_bin=get_ffprobe_bin(),
        workspace_root=root.resolve(),
    )


def run_subprocess(
    cmd: Sequence[str],
    *,
    check: bool = True,
    capture_output: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run external binary cleanly on Windows/macOS/Linux with UTF-8 decoding."""
    return subprocess.run(
        list(cmd),
        check=check,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )

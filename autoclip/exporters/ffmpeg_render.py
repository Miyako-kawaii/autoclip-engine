"""FFmpeg native-stream MP4 renderer with atom-aware hard-sub frosted masking, transitions & ASS overlays."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.exporters.audio_mixer import AudioMixResult, mix_four_audio_tracks
from autoclip.media.probe import probe_media
from autoclip.timeline.overlays import build_ass_subtitles
from autoclip.timeline.snapper import ResolvedTimeline, ResolvedVideoSegment, exact_rational_fps


class RenderOutputResult(BaseModel):
    mp4_path: str
    ass_path: str
    audio_mix: AudioMixResult
    segment_count: int
    total_duration_ms: int
    actual_duration_ms: int = 0
    duration_drift_ms: int = 0


def _build_segment_video_filter(
    seg: ResolvedVideoSegment,
    timeline: ResolvedTimeline,
    *,
    incoming_transition: str = "HARD_CUT",
    has_dissolve_frame: bool = False,
    dissolve_dur_s: float = 0.48,
    fade_in_hardsub_mask: bool = False,
) -> str:
    w, h = timeline.resolution
    fps_num, fps_den = exact_rational_fps(timeline.fps)
    fps_expr = f"{fps_num}/{fps_den}"
    dur_s = max(0.1, (seg.tl_end_ms - seg.tl_start_ms) / 1000.0)

    # Zero-anchor PTS first, then apply exact speed & rational FPS + clone-pad guard so -frames:v
    # ALWAYS delivers exact integer frame counts with ZERO cumulative concat drift!
    pts_filter = (
        f"setpts=(PTS-STARTPTS)/{seg.speed:.5f}"
        if abs(seg.speed - 1.0) > 0.005
        else "setpts=PTS-STARTPTS"
    )
    base_chain = [
        pts_filter,
        f"scale={w}:{h}:force_original_aspect_ratio=decrease",
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black",
        f"fps={fps_expr}",
        "tpad=stop_mode=clone:stop_duration=0.6",
        "setsar=1",
    ]

    # Apply subtle entrance/exit transitions when requested (95% stay clean HARD_CUT)
    if incoming_transition == "WHITE_FLASH":
        base_chain.append("fade=t=in:st=0:d=0.18:color=white")
    elif incoming_transition == "FADE_BLACK":
        base_chain.append("fade=t=in:st=0:d=0.32:color=black")

    if seg.transition_out.type == "WHITE_FLASH" and dur_s > 0.35:
        st = max(0.0, dur_s - 0.22)
        base_chain.append(f"fade=t=out:st={st:.3f}:d=0.22:color=white")
    elif seg.transition_out.type == "FADE_BLACK" and dur_s > 0.5:
        st = max(0.0, dur_s - 0.40)
        base_chain.append(f"fade=t=out:st={st:.3f}:d=0.40:color=black")

    base_vf = ",".join(base_chain)

    # Build current-segment visual stream (with optional atom-aware hard-sub masking)
    cur_graph = f"[0:v]{base_vf}[cur]"
    if seg.apply_hardsub_mask and timeline.hardsub_roi_norm is not None:
        x1_n, x2_n, y1_n, y2_n = timeline.hardsub_roi_norm
        rx = max(0, int(round(x1_n * w)))
        ry = max(0, int(round(y1_n * h)))
        rw = max(16, min(w - rx, int(round((x2_n - x1_n) * w))))
        rh = max(16, min(h - ry, int(round((y2_n - y1_n) * h))))
        rw = max(16, rw - (rw % 2))
        rh = max(16, rh - (rh % 2))

        if timeline.hardsub_mask_mode == "BLACK_BAR_COVER":
            cur_graph = (
                f"[0:v]{base_vf},"
                f"drawbox=x=0:y={ry}:w={w}:h={h - ry}:color=black@1.0:t=fill[cur]"
            )
        elif timeline.hardsub_mask_mode == "FROSTED_GRADIENT_NARRATION_ONLY":
            blur_rad = max(4, min(14, rh // 5))
            bar_fade = ",format=yuva420p,fade=t=in:st=0:d=0.35:alpha=1" if fade_in_hardsub_mask else ""
            cur_graph = (
                f"[0:v]{base_vf},split[bg][fg];"
                f"[fg]crop={rw}:{rh}:{rx}:{ry},boxblur={blur_rad}:2,"
                f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.44:t=fill{bar_fade}[bar];"
                f"[bg][bar]overlay={rx}:{ry}[cur]"
            )

    # Zero-drift cinema cross-dissolve from previous original-scene final frame into incoming narration!
    if has_dissolve_frame:
        d_s = max(0.20, min(dissolve_dur_s, dur_s * 0.45))
        return (
            f"{cur_graph};"
            f"[1:v]fps={fps_expr},format=rgba,fade=t=out:st=0:d={d_s:.3f}:alpha=1[prev_fade];"
            f"[cur][prev_fade]overlay=0:0:eof_action=pass,format=yuv420p[vout]"
        )

    if cur_graph.endswith("[cur]") and ("[bg]" in cur_graph):
        return cur_graph[:-5] + "[vout]"
    if cur_graph.startswith("[0:v]") and cur_graph.endswith("[cur]"):
        return cur_graph[5:-5]
    return base_vf


def render_timeline_to_mp4(
    timeline: ResolvedTimeline,
    output_mp4: str | Path,
    work_dir: str | Path,
    *,
    crf: int = 19,
    preset: str = "fast",
    normalize_lufs: bool = True,
    font_name: str | None = None,
) -> RenderOutputResult:
    """Render full ResolvedTimeline cleanly to H.264/AAC MP4 with ASS overlays & 4-track mastered audio."""
    out_mp4 = Path(output_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    wdir = Path(work_dir).resolve()
    seg_dir = wdir / "video_segs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = get_ffmpeg_bin()

    # 1. Build 4 isolated audio tracks + -14 LUFS master
    audio_mix = mix_four_audio_tracks(
        timeline,
        wdir / "audio_stems",
        normalize_lufs=normalize_lufs,
    )

    # 2. Build 4-tier ASS overlay & subtitle script
    ass_path = build_ass_subtitles(timeline, wdir / "overlays.ass", font_name=font_name)

    # 3. Render normalized native video segments with EXACT frame counts (-frames:v) & uniform timescale
    #    so concatenating 100+ segments produces ZERO cumulative A/V sync drift!
    fps_num, fps_den = exact_rational_fps(timeline.fps)
    fps_expr = f"{fps_num}/{fps_den}"
    timescale = fps_num if fps_num >= 1000 else fps_num * 1000
    seg_files: list[Path] = []
    prev_trans = "HARD_CUT"
    prev_seg: ResolvedVideoSegment | None = None
    for seg in timeline.video_segments:
        seg_out = seg_dir / f"{seg.segment_id}.mp4"
        seg_frames = max(1, seg.end_frame - seg.start_frame)
        # Put -t BEFORE -i so it limits INPUT read duration (not slowed-down output duration!)
        # Add generous +1.5s buffer so -frames:v ALWAYS gets exact frame count even when speed < 1.0!
        src_read_s = max(0.3, (seg.src_out_ms - seg.src_in_ms) / 1000.0 + 1.5)

        is_from_orig_to_narr = (
            prev_seg is not None
            and prev_seg.atom_type != "NARRATION"
            and seg.atom_type == "NARRATION"
        )
        is_continuous = (
            prev_seg is not None
            and seg.source_file == prev_seg.source_file
            and abs(seg.src_in_ms - prev_seg.src_out_ms) <= 220
        )

        dissolve_png: Path | None = None
        dissolve_dur_s = 0.52 if (prev_seg and prev_seg.atom_type == "SHOW_OST_TAKEOVER") else 0.45
        if is_from_orig_to_narr and not is_continuous and prev_trans == "HARD_CUT" and seg_files:
            cand_png = seg_dir / f"_prev_tail_{seg.segment_id}.png"
            ext = run_subprocess(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-sseof",
                    "-0.08",
                    "-i",
                    str(seg_files[-1]),
                    "-update",
                    "1",
                    "-frames:v",
                    "1",
                    str(cand_png),
                ],
                check=False,
            )
            if ext.returncode == 0 and cand_png.exists():
                dissolve_png = cand_png

        vf_str = _build_segment_video_filter(
            seg,
            timeline,
            incoming_transition=prev_trans,
            has_dissolve_frame=dissolve_png is not None,
            dissolve_dur_s=dissolve_dur_s,
            fade_in_hardsub_mask=(is_from_orig_to_narr and dissolve_png is None),
        )

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{seg.src_in_ms / 1000.0:.4f}",
            "-t",
            f"{src_read_s:.4f}",
            "-i",
            str(seg.source_file),
        ]
        if dissolve_png is not None:
            cmd.extend(["-loop", "1", "-t", f"{dissolve_dur_s + 0.12:.3f}", "-i", str(dissolve_png)])
        if "[vout]" in vf_str:
            cmd.extend(["-filter_complex", vf_str, "-map", "[vout]"])
        else:
            cmd.extend(["-vf", vf_str, "-map", "0:v:0"])

        cmd.extend(
            [
                "-an",
                "-r",
                fps_expr,
                "-frames:v",
                str(seg_frames),
                "-video_track_timescale",
                str(timescale),
                "-c:v",
                "libx264",
                "-bf",
                "0",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                str(seg_out),
            ]
        )
        run_subprocess(cmd)
        seg_files.append(seg_out)
        prev_trans = seg.transition_out.type
        prev_seg = seg

    # 4. Concat video track cleanly via concat demuxer
    concat_list = wdir / "concat_list.txt"
    concat_lines = [
        f"file '{p.as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
        for p in seg_files
    ]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    # 5. Burn ASS overlays (using relative filename with cwd=wdir to avoid Windows path-colon bugs!) + mux audio
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list.name),
            "-i",
            str(audio_mix.master_normalized_wav),
            "-vf",
            f"ass={ass_path.name}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        cwd=str(wdir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Final MP4 mux/ASS render failed: {proc.stderr.strip()}")

    actual_ms = probe_media(out_mp4).duration_ms
    drift_ms = actual_ms - timeline.total_duration_ms
    if timeline.total_duration_ms >= 2000 and abs(drift_ms) > 350:
        raise RuntimeError(
            f"A/V sync drift guard triggered: expected {timeline.total_duration_ms}ms, "
            f"rendered {actual_ms}ms (drift {drift_ms:+d}ms)"
        )

    return RenderOutputResult(
        mp4_path=str(out_mp4),
        ass_path=str(ass_path.resolve()),
        audio_mix=audio_mix,
        segment_count=len(seg_files),
        total_duration_ms=timeline.total_duration_ms,
        actual_duration_ms=actual_ms,
        duration_drift_ms=drift_ms,
    )

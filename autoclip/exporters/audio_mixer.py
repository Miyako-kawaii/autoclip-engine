"""Four-track isolated audio mixer with smooth cosine J-Cut/L-Cut transitions & true 2-pass linear -14 LUFS."""

from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.timeline.snapper import ResolvedTimeline

SAMPLE_RATE = 48000


class AudioMixResult(BaseModel):
    a1_source_wav: str
    a2_narration_wav: str
    a3_bgm_wav: str
    a4_sfx_wav: str
    master_raw_wav: str
    master_normalized_wav: str
    lufs_applied: bool
    lufs_linear: bool = False


def _db_to_linear(db: float) -> float:
    if db <= -90.0:
        return 0.0
    return float(10.0 ** (db / 20.0))


def _ms_to_samples(ms: int) -> int:
    return max(0, int(round(ms * SAMPLE_RATE / 1000.0)))


def _write_stereo_wav(path: Path, stereo_f32: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo_f32, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return path


def _read_wav_as_f32(path: Path) -> np.ndarray:
    """Decode any audio file to 48kHz stereo float32 via FFmpeg pipe."""
    ffmpeg_bin = get_ffmpeg_bin()
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.frombuffer(proc.stdout, dtype=np.int16)
    n = (len(arr) // 2) * 2
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return arr[:n].reshape((-1, 2)).astype(np.float32) / 32768.0


def _extract_source_audio_clip(
    source_file: str,
    start_ms: int,
    duration_ms: int,
) -> np.ndarray:
    """Extract exact PCM stereo float32 segment from a source video/audio file."""
    if duration_ms <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    ffmpeg_bin = get_ffmpeg_bin()
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0, start_ms) / 1000.0:.4f}",
            "-i",
            str(source_file),
            "-t",
            f"{duration_ms / 1000.0:.4f}",
            "-vn",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros((_ms_to_samples(duration_ms), 2), dtype=np.float32)
    arr = np.frombuffer(proc.stdout, dtype=np.int16)
    n = (len(arr) // 2) * 2
    if n == 0:
        return np.zeros((_ms_to_samples(duration_ms), 2), dtype=np.float32)
    return arr[:n].reshape((-1, 2)).astype(np.float32) / 32768.0


def _apply_cosine_fades(
    buf: np.ndarray,
    fade_in_ms: int = 350,
    fade_out_ms: int = 650,
    *,
    exp_tail: bool = False,
) -> np.ndarray:
    """Apply silky cosine fade-in & cosine/exponential perceptual dB fade-out so film scores never drop abruptly."""
    n = buf.shape[0]
    if n <= 4:
        return buf
    out = buf.copy()

    fi = min(n // 2, _ms_to_samples(fade_in_ms))
    if fi > 1:
        t = np.linspace(0.0, math.pi, fi, dtype=np.float32)
        ramp_in = (0.5 * (1.0 - np.cos(t)))[:, None]
        out[:fi] *= ramp_in

    fo = min(n - fi, _ms_to_samples(fade_out_ms))
    if fo > 1:
        if exp_tail:
            u = np.linspace(0.0, 1.0, fo, dtype=np.float32)
            # Smooth perceptual dB fader glide (-34 dB over curve with soft zero closure -> zero sudden drop)
            ramp_out = ((10.0 ** (-34.0 * (u ** 1.30) / 20.0)) * (1.0 - (u ** 4)))[:, None]
        else:
            t = np.linspace(0.0, math.pi, fo, dtype=np.float32)
            ramp_out = (0.5 * (1.0 + np.cos(t)))[:, None]
        out[-fo:] *= ramp_out

    return out


def _synthesize_hall_reverb_ringout(
    raw_clip_pcm: np.ndarray,
    *,
    seed_ms: int = 420,
    ring_ms: int = 1550,
) -> np.ndarray:
    """Create a warm low-pass cinema-hall reverb ring-out strictly from the clean end of raw_clip_pcm.

    Prevents the 'yanked headphone plug' musical cutoff when next_cue blocks long raw tail bleed,
    while guaranteeing ZERO syllable leakage from any subsequent movie line!
    """
    if raw_clip_pcm.shape[0] < _ms_to_samples(120):
        return np.zeros((0, 2), dtype=np.float32)

    seed_n = min(raw_clip_pcm.shape[0], _ms_to_samples(seed_ms))
    seed = raw_clip_pcm[-seed_n:].copy()

    # Warm low-pass (~2.8kHz rolloff) strips harsh vocal consonants, preserving orchestral/ambience warmth
    k = np.array([0.08, 0.14, 0.18, 0.20, 0.18, 0.14, 0.08], dtype=np.float32)
    for _ in range(2):
        seed[:, 0] = np.convolve(seed[:, 0], k, mode="same")
        seed[:, 1] = np.convolve(seed[:, 1], k, mode="same")

    # Smooth Hann window on seed snippet so zero click transients enter the reverb tank
    win = (0.5 * (1.0 - np.cos(np.linspace(0.0, 2.0 * math.pi, seed_n, dtype=np.float32))))[:, None]
    seed *= win

    out_n = _ms_to_samples(ring_ms) + seed_n
    out = np.zeros((out_n, 2), dtype=np.float32)

    # 14 prime-spaced stereo hall reflection taps (warm spacious decay, zero metallic comb ringing)
    taps = [
        (0.031, 0.34, False), (0.059, 0.30, True), (0.097, 0.27, False), (0.149, 0.24, True),
        (0.211, 0.21, False), (0.283, 0.18, True), (0.367, 0.16, False), (0.461, 0.13, True),
        (0.577, 0.11, False), (0.701, 0.09, True), (0.839, 0.075, False), (0.991, 0.06, True),
        (1.153, 0.045, False), (1.327, 0.03, True),
    ]
    for delay_s, g, flip in taps:
        off = int(round(delay_s * SAMPLE_RATE))
        end = min(out_n, off + seed_n)
        if end > off:
            chunk = seed[: end - off]
            if flip:
                chunk = chunk[:, ::-1]
            out[off:end] += chunk * g

    # Gentle exponential decay & silky fade-in/out envelope
    t_s = np.linspace(0.0, out_n / float(SAMPLE_RATE), out_n, dtype=np.float32)
    atk = np.minimum(1.0, t_s / 0.14)
    dec = np.exp(-t_s * 2.4)
    tail_fade = np.minimum(1.0, (out_n / float(SAMPLE_RATE) - t_s) / 0.35)
    env = (atk * dec * np.clip(tail_fade, 0.0, 1.0))[:, None]
    out *= env * 0.42
    return out


def _mix_into(dst: np.ndarray, src: np.ndarray, start_sample: int, gain: float = 1.0) -> None:
    if src.shape[0] == 0 or gain == 0.0:
        return
    dst_len = dst.shape[0]
    src_offset = 0
    if start_sample < 0:
        src_offset = -start_sample
        start_sample = 0
    if src_offset >= src.shape[0] or start_sample >= dst_len:
        return
    copy_len = min(src.shape[0] - src_offset, dst_len - start_sample)
    dst[start_sample : start_sample + copy_len] += src[src_offset : src_offset + copy_len] * gain


def _synth_white_flash_sfx(duration_ms: int = 320) -> np.ndarray:
    n = _ms_to_samples(duration_ms)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    kernel = np.ones(15, dtype=np.float32) / 15.0
    smooth = np.convolve(noise, kernel, mode="same")
    t = np.linspace(0.0, math.pi, n, dtype=np.float32)
    env = (np.sin(t) ** 2) * _db_to_linear(-20.0)
    mono = smooth * env
    return np.stack([mono, mono], axis=1)


def _synth_fade_black_sfx(duration_ms: int = 480) -> np.ndarray:
    n = _ms_to_samples(duration_ms)
    t = np.linspace(0.0, duration_ms / 1000.0, n, dtype=np.float32)
    freq = np.linspace(68.0, 32.0, n, dtype=np.float32)
    phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-t * 6.5) * np.minimum(1.0, t / 0.015) * _db_to_linear(-18.0)
    mono = (np.sin(phase) * env).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _apply_two_pass_linear_loudnorm(
    raw_wav: Path,
    out_wav: Path,
    target_lufs: float = -14.0,
) -> tuple[bool, bool]:
    """Run true 2-pass LINEAR loudnorm so quiet sections NEVER dynamically pump up or drop out."""
    ffmpeg_bin = get_ffmpeg_bin()

    # Pass 1: Measure exact integrated loudness & true peak across full track
    p1 = run_subprocess(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-i",
            str(raw_wav),
            "-af",
            f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        check=False,
    )
    stderr = p1.stderr or ""
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.DOTALL)
    if not m:
        return False, False

    try:
        stats = json.loads(m.group(0))
        input_i = float(stats["input_i"])
        input_tp = float(stats["input_tp"])
        input_lra = float(stats["input_lra"])
        input_thresh = float(stats["input_thresh"])
        target_offset = float(stats["target_offset"])
    except Exception:
        return False, False

    # Reject completely silent / invalid measurements
    if not math.isfinite(input_i) or input_i < -65.0:
        return False, False

    # Pass 2: Apply strict constant linear gain (linear=true) -> ZERO dynamic pumping!
    af = (
        f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11:"
        f"measured_I={input_i:.2f}:measured_TP={input_tp:.2f}:"
        f"measured_LRA={input_lra:.2f}:measured_thresh={input_thresh:.2f}:"
        f"offset={target_offset:.2f}:linear=true"
    )
    p2 = run_subprocess(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_wav),
            "-af",
            af,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=False,
    )
    if p2.returncode == 0 and out_wav.exists():
        return True, True
    return False, False


def _level_bgm_dynamics(
    bgm_pcm: np.ndarray,
    *,
    target_rms: float = 0.026,
    max_window_rms: float = 0.032,
    peak_ceiling: float = 0.14,
) -> np.ndarray:
    """Keep BGM smoothly balanced (~-31.5 dBFS RMS) and tame orchestral crescendos so BGM NEVER overpowers voice."""
    if bgm_pcm.shape[0] == 0:
        return bgm_pcm
    out = bgm_pcm.astype(np.float32, copy=True)
    overall_rms = float(np.sqrt(np.mean(out ** 2)))
    if overall_rms > 1e-5:
        out *= target_rms / overall_rms

    # Smooth 1.5s sliding-RMS crescendo limiter (prevents second-half orchestral swells jumping +8 dB!)
    win = _ms_to_samples(1500)
    if out.shape[0] > win:
        mono_sq = np.mean(out ** 2, axis=1)
        # Fast cumulative-sum moving average
        csum = np.concatenate(([0.0], np.cumsum(mono_sq, dtype=np.float64)))
        half = win // 2
        idx = np.arange(out.shape[0])
        lo = np.clip(idx - half, 0, out.shape[0] - 1)
        hi = np.clip(idx + half, 1, out.shape[0])
        local_rms = np.sqrt(np.maximum(1e-10, (csum[hi] - csum[lo]) / np.maximum(1, hi - lo))).astype(np.float32)
        gain_curve = np.where(local_rms > max_window_rms, max_window_rms / local_rms, 1.0).astype(np.float32)
        out *= gain_curve[:, None]

    peak = float(np.max(np.abs(out)))
    if peak > peak_ceiling:
        out *= peak_ceiling / peak
    return out


def _apply_vocal_sidechain_duck(
    a3_bgm: np.ndarray,
    a2_narration: np.ndarray,
    *,
    duck_db: float = -3.0,
) -> np.ndarray:
    """Gently tuck BGM down -3 dB while narrator voice is actively speaking (silky broadcast sidechain)."""
    n = min(a3_bgm.shape[0], a2_narration.shape[0])
    if n < _ms_to_samples(200):
        return a3_bgm
    vocal_rms = float(np.sqrt(np.mean(a2_narration[:n] ** 2)))
    if vocal_rms < 1e-4:
        return a3_bgm

    # Compute 100ms block vocal energy, smooth over 450ms for pump-free ducking
    hop = _ms_to_samples(50)
    blocks = max(1, n // hop)
    trimmed = a2_narration[: blocks * hop].reshape(blocks, hop, 2)
    blk_rms = np.sqrt(np.mean(trimmed ** 2, axis=(1, 2)))
    active = (blk_rms > 0.012).astype(np.float32)
    k_len = 9  # ~450ms smooth release/attack
    smooth_active = np.convolve(active, np.ones(k_len, dtype=np.float32) / k_len, mode="same")
    duck_lin = _db_to_linear(duck_db)
    blk_gain = 1.0 - smooth_active * (1.0 - duck_lin)
    sample_gain = np.interp(
        np.linspace(0.0, blocks - 1, n, dtype=np.float32),
        np.arange(blocks, dtype=np.float32),
        blk_gain,
    ).astype(np.float32)
    out = a3_bgm.copy()
    out[:n] *= sample_gain[:, None]
    return out


def mix_four_audio_tracks(
    timeline: ResolvedTimeline,
    out_dir: str | Path,
    *,
    normalize_lufs: bool = True,
    target_lufs: float = -14.0,
    l_cut_tail_ms: int = 750,
    orig_fade_in_ms: int = 420,
    enable_synth_sfx: bool = False,
) -> AudioMixResult:
    """Build physically isolated A1..A4 stems + silky J-Cut/L-Cut fades + linear -14 LUFS master."""
    stems_dir = Path(out_dir)
    stems_dir.mkdir(parents=True, exist_ok=True)

    total_samples = max(1, _ms_to_samples(timeline.total_duration_ms))
    a1_source = np.zeros((total_samples, 2), dtype=np.float32)
    a2_narration = np.zeros((total_samples, 2), dtype=np.float32)
    a3_bgm = np.zeros((total_samples, 2), dtype=np.float32)
    a4_sfx = np.zeros((total_samples, 2), dtype=np.float32)

    beat_map = {b.id: b for b in timeline.beats}
    segs = timeline.video_segments

    def _is_continuous_source(a, b) -> bool:
        return (
            a.source_file == b.source_file
            and abs(b.src_in_ms - a.src_out_ms) <= 220
            and abs(a.speed - 1.0) <= 0.02
            and abs(b.speed - 1.0) <= 0.02
        )

    # 1. Track A1: Original source audio with smooth cosine J-Cut entry, L-Cut tail bleed,
    #    AND seamless ducked-narration -> full-volume SHOW_OST_TAKEOVER ending cross-ramp!
    for i, seg in enumerate(segs):
        beat = beat_map[seg.beat_id]
        gain = _db_to_linear(beat.source_audio_gain_db)
        if gain <= 0.0:
            continue

        prev_seg = segs[i - 1] if i > 0 else None
        next_seg = segs[i + 1] if i + 1 < len(segs) else None
        prev_has_audio = (
            prev_seg is not None and _db_to_linear(beat_map[prev_seg.beat_id].source_audio_gain_db) > 0.0
        )
        next_has_audio = (
            next_seg is not None and _db_to_linear(beat_map[next_seg.beat_id].source_audio_gain_db) > 0.0
        )
        prev_is_orig = (prev_seg is not None) and (prev_seg.atom_type != "NARRATION")
        next_is_orig = (next_seg is not None) and (next_seg.atom_type != "NARRATION")
        prev_cont = prev_has_audio and prev_seg is not None and _is_continuous_source(prev_seg, seg)
        next_cont = next_has_audio and next_seg is not None and _is_continuous_source(seg, next_seg)

        if seg.atom_type != "NARRATION":
            if prev_cont:
                # Continuous handoff from ducked ending narration -> full-volume OST!
                # Overlap 400ms cosine crossfade so the ending song swells seamlessly with ZERO dip!
                pre_roll_ms = min(seg.src_in_ms, 400)
                fade_in_ms = 800
            else:
                if beat.j_cut_ms < 0:
                    desired_pre = min(seg.src_in_ms, abs(beat.j_cut_ms))
                elif prev_is_orig:
                    desired_pre = min(seg.src_in_ms, 100)
                else:
                    desired_pre = min(seg.src_in_ms, 250)

                if seg.safe_pre_roll_ms is not None:
                    pre_roll_ms = min(desired_pre, max(0, seg.safe_pre_roll_ms))
                else:
                    pre_roll_ms = desired_pre

                if prev_is_orig:
                    fade_in_ms = min(180, max(80, pre_roll_ms + 80))
                elif pre_roll_ms < 120:
                    fade_in_ms = max(90, pre_roll_ms + 110)
                else:
                    fade_in_ms = max(220, min(orig_fade_in_ms, pre_roll_ms + 170))

            if next_cont:
                tail_bleed_ms = 400
                fade_out_ms = 800
                use_exp_tail = False
            elif next_is_orig:
                desired_tail = 100
                tail_bleed_ms = (
                    min(desired_tail, max(0, seg.safe_tail_bleed_ms))
                    if seg.safe_tail_bleed_ms is not None
                    else desired_tail
                )
                fade_out_ms = 180
                use_exp_tail = False
            else:
                explicit_l = beat.transition_out.l_cut_ms
                if explicit_l > 0:
                    desired_tail = explicit_l
                elif seg.atom_type == "SHOW_OST_TAKEOVER":
                    desired_tail = 2200
                else:
                    desired_tail = max(1500, l_cut_tail_ms)

                if seg.safe_tail_bleed_ms is not None:
                    tail_bleed_ms = min(desired_tail, max(0, seg.safe_tail_bleed_ms))
                else:
                    tail_bleed_ms = desired_tail

                # At literal end of video (SHOW_OST_TAKEOVER finale), give a lush 1.6s ending fade-out!
                if i == len(segs) - 1 and seg.atom_type == "SHOW_OST_TAKEOVER":
                    tail_bleed_ms = 0
                    fade_out_ms = 1600
                    use_exp_tail = True
                else:
                    fade_out_ms = max(550, tail_bleed_ms + 300)
                    use_exp_tail = True
        else:
            # Ducked continuous source OST under closing narration (e.g. -12 dB)!
            pre_roll_ms = min(seg.src_in_ms, 250) if not prev_cont else min(seg.src_in_ms, 400)
            fade_in_ms = 600 if not prev_cont else 800
            tail_bleed_ms = 400 if next_cont else 550
            fade_out_ms = 800 if next_cont else 650
            use_exp_tail = False

        src_start = max(0, seg.src_in_ms - pre_roll_ms)
        clip_dur = (seg.tl_end_ms - seg.tl_start_ms) + pre_roll_ms + tail_bleed_ms
        raw_clip_pcm = _extract_source_audio_clip(seg.source_file, src_start, clip_dur)
        clip_pcm = _apply_cosine_fades(
            raw_clip_pcm,
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
            exp_tail=use_exp_tail,
        )
        dst_start = _ms_to_samples(seg.tl_start_ms - pre_roll_ms)
        _mix_into(a1_source, clip_pcm, dst_start, gain=gain)

        # Cinema hall reverb ring-out when exiting an original/OST scene into silent-source narration
        # with tight next_cue gap (tail_bleed_ms < 1200ms) -> eliminates 'yanked headphone plug' rupture!
        if (
            seg.atom_type != "NARRATION"
            and not next_is_orig
            and not next_cont
            and i < len(segs) - 1
            and tail_bleed_ms < 1200
        ):
            clean_end_idx = min(raw_clip_pcm.shape[0], _ms_to_samples((seg.tl_end_ms - seg.tl_start_ms) + pre_roll_ms))
            ring = _synthesize_hall_reverb_ringout(raw_clip_pcm[:clean_end_idx], seed_ms=420, ring_ms=1550)
            if ring.shape[0] > 0:
                _mix_into(a1_source, ring, _ms_to_samples(seg.tl_end_ms - 180), gain=gain)

    # 2. Track A2: Narration voiceover (shifted by tts_offset_ms breath lead-in after original scenes!)
    for beat in timeline.beats:
        if beat.atom_type == "NARRATION" and beat.tts_audio_path and timeline.audio_mode != "preview_no_tts":
            wav_p = Path(beat.tts_audio_path)
            if wav_p.exists():
                pcm = _read_wav_as_f32(wav_p)
                _mix_into(a2_narration, pcm, _ms_to_samples(beat.tl_start_ms + beat.tts_offset_ms), gain=1.0)

    # 3. Track A3: Mood-segmented BGM playing warmly under pure NARRATION, smoothly cross-fading to 0%
    #    whenever original film/anime audio (dialogue/tension/OST/ducked-ending-OST) takes over -> ZERO clash!
    has_any_bgm = False
    for span in timeline.bgm_spans:
        bgm_path_str = span.get("local_audio_path")
        if not bgm_path_str or not Path(bgm_path_str).exists():
            continue
        bgm_pcm = _read_wav_as_f32(Path(bgm_path_str))
        if bgm_pcm.shape[0] == 0:
            continue
        # Broadcast-calibrated RMS & crescendo leveling (~-31.5 dBFS RMS -> cleanly 16-18 dB below narrator!)
        bgm_pcm = _level_bgm_dynamics(bgm_pcm, target_rms=0.026, max_window_rms=0.032, peak_ceiling=0.14)
        has_any_bgm = True
        s_idx = _ms_to_samples(span["tl_start_ms"])
        e_idx = min(total_samples, _ms_to_samples(span["tl_end_ms"]))
        need = max(0, e_idx - s_idx)
        if need == 0:
            continue
        reps = (need // bgm_pcm.shape[0]) + 1
        tiled = np.tile(bgm_pcm, (reps, 1))[:need]
        tiled = _apply_cosine_fades(tiled, fade_in_ms=1400, fade_out_ms=1400)
        _mix_into(a3_bgm, tiled, s_idx, gain=1.0)

    if has_any_bgm:
        # Stem is already RMS-leveled to ~-26.5 dBFS; smooth cosine envelope drops cleanly to 0% on source audio
        # AND waits for original film score / hall reverb tail to settle before blooming gently back in!
        base_bgm_gain = 1.0
        env = np.full(total_samples, base_bgm_gain, dtype=np.float32)
        fade_out_n = _ms_to_samples(850)

        for beat in timeline.beats:
            s = _ms_to_samples(beat.tl_start_ms)
            e = min(total_samples, _ms_to_samples(beat.tl_end_ms))
            has_source_sound = (
                beat.atom_type != "NARRATION"
                or beat.bgm_override == "MUTE_OST_TAKEOVER"
                or _db_to_linear(beat.source_audio_gain_db) > 0.0
            )
            if has_source_sound:
                pre = max(0, s - fade_out_n)
                if s > pre:
                    t = np.linspace(0.0, math.pi, s - pre, dtype=np.float32)
                    ramp = base_bgm_gain * (0.5 * (1.0 + np.cos(t)))
                    env[pre:s] = np.minimum(env[pre:s], ramp)

                # Hold BGM muted through original beat + deferred key-safe settle window
                post_delay_ms = 950 if beat.atom_type == "SHOW_OST_TAKEOVER" else 650
                fade_in_ms = 2000 if beat.atom_type == "SHOW_OST_TAKEOVER" else 1750
                hold_end = min(total_samples, e + _ms_to_samples(post_delay_ms))
                env[s:hold_end] = 0.0

                post_end = min(total_samples, hold_end + _ms_to_samples(fade_in_ms))
                if post_end > hold_end:
                    t = np.linspace(0.0, math.pi, post_end - hold_end, dtype=np.float32)
                    ramp = base_bgm_gain * (0.5 * (1.0 - np.cos(t)))
                    env[hold_end:post_end] = np.minimum(env[hold_end:post_end], ramp)
        a3_bgm *= env[:, None]
        # Broadcast vocal-active sidechain duck (-3 dB whenever narrator is speaking)
        a3_bgm = _apply_vocal_sidechain_duck(a3_bgm, a2_narration, duck_db=-3.0)

    # 4. Track A4: Optional SFX (disabled by default to keep soundtrack 100% pure & free of synthetic pops!)
    if enable_synth_sfx:
        for beat in timeline.beats:
            t_type = beat.transition_out.type
            if t_type == "WHITE_FLASH":
                sfx = _synth_white_flash_sfx(320)
                _mix_into(a4_sfx, sfx, _ms_to_samples(beat.tl_end_ms - 160), gain=1.0)
            elif t_type == "FADE_BLACK":
                sfx = _synth_fade_black_sfx(480)
                _mix_into(a4_sfx, sfx, _ms_to_samples(beat.tl_end_ms - 240), gain=1.0)

    a1_path = _write_stereo_wav(stems_dir / "A1_source.wav", a1_source)
    a2_path = _write_stereo_wav(stems_dir / "A2_narration.wav", a2_narration)
    a3_path = _write_stereo_wav(stems_dir / "A3_bgm.wav", a3_bgm)
    a4_path = _write_stereo_wav(stems_dir / "A4_sfx.wav", a4_sfx)

    master_raw = np.tanh(a1_source + a2_narration + a3_bgm + a4_sfx)
    master_raw_path = _write_stereo_wav(stems_dir / "master_raw.wav", master_raw)
    master_norm_path = stems_dir / "master_norm.wav"

    rms = float(np.sqrt(np.mean(master_raw ** 2)))
    lufs_applied = False
    lufs_linear = False
    if normalize_lufs and rms > 1e-4:
        lufs_applied, lufs_linear = _apply_two_pass_linear_loudnorm(
            master_raw_path,
            master_norm_path,
            target_lufs=target_lufs,
        )

    if not lufs_applied:
        master_norm_path.write_bytes(master_raw_path.read_bytes())

    return AudioMixResult(
        a1_source_wav=str(a1_path.resolve()),
        a2_narration_wav=str(a2_path.resolve()),
        a3_bgm_wav=str(a3_path.resolve()),
        a4_sfx_wav=str(a4_path.resolve()),
        master_raw_wav=str(master_raw_path.resolve()),
        master_normalized_wav=str(master_norm_path.resolve()),
        lufs_applied=lufs_applied,
        lufs_linear=lufs_linear,
    )

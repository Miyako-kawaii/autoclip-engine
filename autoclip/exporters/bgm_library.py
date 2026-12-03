"""Built-in royalty-free cinematic mood underscore generator & BGM stem resolver."""

from __future__ import annotations

import base64
import json
import math
import os
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.timeline.snapper import ResolvedTimeline

SAMPLE_RATE = 48000


def _midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def _felt_piano_note(freq: float, dur_s: float, vel: float = 0.25) -> np.ndarray:
    """Warm muffled felt-piano timbre (soft attack, smooth harmonic decay, zero harsh buzz)."""
    n = max(1, int(round(dur_s * SAMPLE_RATE)))
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    # Soft felt hammer harmonics (mostly fundamental + gentle 2nd/3rd/4th with fast upper decay)
    sig = (
        1.00 * np.sin(2.0 * math.pi * freq * t) * np.exp(-t * 1.15)
        + 0.36 * np.sin(2.0 * math.pi * (freq * 2.0) * t + 0.2) * np.exp(-t * 2.3)
        + 0.14 * np.sin(2.0 * math.pi * (freq * 3.0) * t + 0.5) * np.exp(-t * 4.0)
        + 0.05 * np.sin(2.0 * math.pi * (freq * 4.0) * t) * np.exp(-t * 6.5)
    )
    attack = np.minimum(1.0, t / 0.022)
    release = np.minimum(1.0, (dur_s - t) / 0.12)
    env = np.clip(attack * release, 0.0, 1.0)
    return (sig * env * vel).astype(np.float32)


def _warm_string_pad(freqs: list[float], dur_s: float, vel: float = 0.14) -> np.ndarray:
    """Rich slow-breathing detuned stereo cello/strings pad with gentle vibrato."""
    n = max(1, int(round(dur_s * SAMPLE_RATE)))
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    l_sig = np.zeros(n, dtype=np.float32)
    r_sig = np.zeros(n, dtype=np.float32)

    for idx, f in enumerate(freqs):
        vib = 1.0 + 0.0022 * np.sin(2.0 * math.pi * (4.2 + idx * 0.3) * t + idx)
        p_l = 2.0 * math.pi * np.cumsum(f * 0.9985 * vib) / SAMPLE_RATE
        p_r = 2.0 * math.pi * np.cumsum(f * 1.0015 * vib) / SAMPLE_RATE
        l_sig += 0.72 * np.sin(p_l) + 0.22 * np.sin(2.0 * p_l + 0.3) + 0.06 * np.sin(3.0 * p_l)
        r_sig += 0.72 * np.sin(p_r) + 0.22 * np.sin(2.0 * p_r + 0.6) + 0.06 * np.sin(3.0 * p_r)

    norm = max(1.0, math.sqrt(len(freqs)))
    l_sig /= norm
    r_sig /= norm

    # Smooth bow swell (0.9s attack, 1.1s release)
    atk = np.minimum(1.0, t / 0.9)
    rel = np.minimum(1.0, (dur_s - t) / 1.1)
    env = 0.5 * (1.0 - np.cos(math.pi * np.clip(atk, 0.0, 1.0))) * 0.5 * (
        1.0 - np.cos(math.pi * np.clip(rel, 0.0, 1.0))
    )
    return np.stack([l_sig * env * vel, r_sig * env * vel], axis=1).astype(np.float32)


def _soft_pulse_hit(freq: float = 55.0, dur_s: float = 0.45, vel: float = 0.16) -> np.ndarray:
    """Deep cinematic muted timpani / heartbeat pulse (strictly warm low-end, zero click)."""
    n = max(1, int(round(dur_s * SAMPLE_RATE)))
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    f_sweep = freq * (1.0 + 0.18 * np.exp(-t * 18.0))
    phase = 2.0 * math.pi * np.cumsum(f_sweep) / SAMPLE_RATE
    env = np.minimum(1.0, t / 0.018) * np.exp(-t * 7.5)
    mono = (np.sin(phase) * env * vel).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _apply_stereo_hall_reverb(stereo: np.ndarray) -> np.ndarray:
    """Lightweight multi-tap stereo hall reverb + warm cinema smoothing."""
    out = stereo.copy()
    taps = [
        (int(0.037 * SAMPLE_RATE), 0.26, True),
        (int(0.071 * SAMPLE_RATE), 0.20, False),
        (int(0.119 * SAMPLE_RATE), 0.15, True),
        (int(0.183 * SAMPLE_RATE), 0.11, False),
        (int(0.267 * SAMPLE_RATE), 0.07, True),
    ]
    n = stereo.shape[0]
    for delay, gain, flip in taps:
        if delay >= n:
            continue
        delayed = stereo[:-delay]
        if flip:
            delayed = delayed[:, ::-1]
        out[delay:] += delayed * gain

    # Gentle moving-average low-pass warmth (~5.5kHz rolloff) to eliminate any digital edge
    kernel = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float32)
    out[:, 0] = np.convolve(out[:, 0], kernel, mode="same")
    out[:, 1] = np.convolve(out[:, 1], kernel, mode="same")
    return out


def _mix_stereo(dst: np.ndarray, src: np.ndarray, start_s: float, pan: float = 0.0) -> None:
    s = int(round(start_s * SAMPLE_RATE))
    if s >= dst.shape[0]:
        return
    if src.ndim == 1:
        l_g = math.cos((pan + 1.0) * math.pi / 4.0)
        r_g = math.sin((pan + 1.0) * math.pi / 4.0)
        src2 = np.stack([src * l_g, src * r_g], axis=1)
    else:
        src2 = src
    e = min(dst.shape[0], s + src2.shape[0])
    if e > s:
        dst[s:e] += src2[: e - s]


def _classify_mood_family(mood: str, track_hint: str = "") -> str:
    txt = f"{mood} {track_hint}".lower()
    if any(k in txt for k in ["warm", "romance", "spring", "campus", "moon", "piano", "breeze", "sweet"]):
        if "moon" in txt or "heart" in txt:
            return "romance_moonlight"
        return "romance_warm"
    if any(k in txt for k in ["duel", "psych", "climax", "ecard", "card", "poker", "gamble", "mindgame"]):
        return "suspense_duel"
    if any(k in txt for k in ["dark", "tense", "suspense", "underbelly", "thrill", "heist", "pulse", "abyss", "dread", "terror", "despair", "cold", "underground"]):
        return "suspense_dark"
    return "drama_reflective"


def synthesize_mood_bgm_wav(mood: str, out_wav: Path, *, track_hint: str = "") -> Path:
    """Synthesize a seamless loopable 32-second warm studio-grade cinematic underscore WAV."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    family = _classify_mood_family(mood, track_hint)

    # 32-second seamless musical cycle (16 bars @ 120 BPM or 12 bars @ 90 BPM)
    if family == "suspense_dark":
        # D-minor brooding cello drone + sparse moody felt-piano ostinato + subtle low pulse
        bpm = 90.0
        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0
        chords = [
            [38, 50, 57, 62],  # Dm
            [38, 50, 57, 62],  # Dm
            [34, 46, 53, 58],  # Bb
            [33, 45, 52, 57],  # A5/Am
            [38, 50, 57, 65],  # Dm(addF)
            [36, 48, 55, 60],  # C
            [34, 46, 53, 62],  # Bbmaj7
            [33, 45, 52, 61],  # A7(dark tension)
        ]
        arp_pattern = [
            (0.0, 62, -0.25), (1.0, 65, 0.15), (2.0, 69, 0.25), (3.0, 65, -0.10),
        ]
        use_pulse = True
    elif family == "suspense_duel":
        # A-minor taut psychological thriller pulse + minimalist ticking felt-piano motif
        bpm = 100.0
        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0
        chords = [
            [45, 52, 57, 60],  # Am
            [41, 48, 53, 57],  # F
            [43, 50, 55, 59],  # G
            [40, 47, 52, 56],  # E
            [45, 52, 57, 64],  # Am
            [41, 48, 53, 60],  # F
            [38, 45, 50, 57],  # Dm
            [40, 47, 52, 59],  # Em
        ]
        arp_pattern = [
            (0.0, 69, -0.20), (0.5, 64, 0.20), (1.5, 67, -0.15), (2.0, 69, 0.15), (3.0, 64, 0.0),
        ]
        use_pulse = True
    elif family == "romance_moonlight":
        # D-major / B-minor tender music-box felt piano + airy warm strings (Tsuki ga Kirei night mood)
        bpm = 78.0
        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0
        chords = [
            [50, 57, 62, 66],  # Dmaj
            [47, 54, 59, 62],  # Bm7
            [43, 50, 55, 59],  # Gmaj
            [45, 52, 57, 61],  # A
            [47, 54, 59, 66],  # Bm
            [42, 49, 54, 57],  # F#m
            [43, 50, 55, 62],  # Gadd9
            [45, 52, 57, 64],  # Asus4->A
        ]
        arp_pattern = [
            (0.0, 74, -0.25), (1.0, 69, 0.10), (2.0, 73, 0.25), (3.0, 66, -0.10),
        ]
        use_pulse = False
    elif family == "romance_warm":
        # G-major sunlit campus felt piano arpeggios + soft warm cello/strings
        bpm = 84.0
        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0
        chords = [
            [43, 50, 55, 59],  # G
            [50, 57, 62, 66],  # D
            [40, 47, 52, 55],  # Em7
            [48, 55, 60, 64],  # Cmaj7
            [43, 50, 55, 62],  # G
            [45, 52, 57, 60],  # Am7
            [48, 55, 60, 64],  # C
            [50, 57, 62, 66],  # D
        ]
        arp_pattern = [
            (0.0, 67, -0.20), (0.75, 71, 0.15), (1.5, 74, 0.25), (2.5, 71, -0.10), (3.25, 67, 0.05),
        ]
        use_pulse = False
    else:
        # Reflective dramatic underscore (C-minor warm cinema strings + piano)
        bpm = 84.0
        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0
        chords = [
            [48, 55, 60, 63],  # Cm
            [44, 51, 56, 60],  # Ab
            [46, 53, 58, 62],  # Bb
            [43, 50, 55, 58],  # Gm
            [48, 55, 60, 63],  # Cm
            [41, 48, 53, 56],  # Fm
            [44, 51, 56, 60],  # Ab
            [43, 50, 55, 59],  # G
        ]
        arp_pattern = [
            (0.0, 67, -0.20), (1.0, 63, 0.15), (2.0, 72, 0.20), (3.0, 67, 0.0),
        ]
        use_pulse = False

    total_s = bar_s * len(chords)
    total_n = int(round(total_s * SAMPLE_RATE))
    mix = np.zeros((total_n, 2), dtype=np.float32)

    for bar_idx, chord in enumerate(chords):
        bar_start = bar_idx * bar_s
        # 1. Warm slow-breathing string pad across the bar (+ slight overlap for legato)
        pad = _warm_string_pad([_midi_to_hz(n) for n in chord], bar_s + 0.85, vel=0.13)
        _mix_stereo(mix, pad, bar_start)

        # 2. Gentle felt-piano chord root + melodic arpeggio
        root_note = _felt_piano_note(_midi_to_hz(chord[1]), bar_s * 0.95, vel=0.19)
        _mix_stereo(mix, root_note, bar_start, pan=-0.12)

        for beat_off, midi_n, pan in arp_pattern:
            # Harmonize slightly with current chord's upper voice
            use_midi = midi_n if bar_idx % 2 == 0 else (chord[-1] + 12)
            note = _felt_piano_note(_midi_to_hz(use_midi), beat_s * 2.2, vel=0.14)
            _mix_stereo(mix, note, bar_start + beat_off * beat_s, pan=pan)

        # 3. Subtle deep muted pulse on suspense moods only (bar beat 1 & 3)
        if use_pulse:
            hit1 = _soft_pulse_hit(_midi_to_hz(chord[0]), 0.50, vel=0.16)
            hit2 = _soft_pulse_hit(_midi_to_hz(chord[0]), 0.42, vel=0.11)
            _mix_stereo(mix, hit1, bar_start)
            _mix_stereo(mix, hit2, bar_start + 2.0 * beat_s)

    wet = _apply_stereo_hall_reverb(mix)
    # Normalize cleanly to -12 dBFS peak so audio_mixer controls exact final gain
    peak = float(np.max(np.abs(wet)))
    if peak > 1e-5:
        wet = wet * (0.25 / peak)

    # Seamless crossfade loop edges (0.6s)
    xf = min(total_n // 8, int(0.6 * SAMPLE_RATE))
    if xf > 10:
        t = np.linspace(0.0, math.pi, xf, dtype=np.float32)
        fi = (0.5 * (1.0 - np.cos(t)))[:, None]
        fo = (0.5 * (1.0 + np.cos(t)))[:, None]
        wet[:xf] *= fi
        wet[-xf:] *= fo

    pcm = (np.clip(wet, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return out_wav


_DEFAULT_VOLC_AUDIO_GEN_URL = "https://openspeech.bytedance.com/api/v3/tts/create"

_MOOD_BGM_PROMPTS_ZH: dict[str, str] = {
    "suspense_dark": (
        "一段时长约{dur}秒的纯器乐暗黑悬疑电影配乐，全程绝对无人声、无旁白、无哼唱、无歌词。"
        "由深沉压抑的低音大提琴长音、克制稀疏的闷音钢琴单音和极轻微的电影感低频脉动构成，D小调，缓慢沉稳，"
        "空间感干净通透，非常适合垫在悬疑解说人声下方作为影视底乐。"
    ),
    "suspense_duel": (
        "一段时长约{dur}秒的纯器乐心理博弈智斗电影配乐，全程绝对无人声、无说话、无吟唱、无歌词。"
        "由紧张克制的拨弦低音提琴、精准节拍的极简钢琴反复音型与若隐若现的钟表滴答质感构成，A小调，中慢速紧凑，"
        "层次清晰不抢人声频段，适合高智商赌局与反转对峙解说。"
    ),
    "high_altitude": (
        "一段时长约{dur}秒的纯器乐高空绝境悬疑电影配乐，全程绝对无人声、无说话、无尖叫、无歌词。"
        "由空灵孤寂的高音弦乐泛音、冰冷克制的钢琴和弦与低沉缓慢递增的管弦低音铺底构成，营造屏息凝神的紧张感，"
        "音色纯净，适合生死考验名场面解说底乐。"
    ),
    "underground_despair": (
        "一段时长约{dur}秒的纯器乐压抑悲凉工业地下城电影配乐，全程绝对无人声、无说话、无吟唱、无歌词。"
        "由沧桑沉重的大提琴独奏、微弱深沉的钢琴低音和弦与克制的冷调氛围铺底构成，缓慢厚重，带有底层挣扎与隐忍张力，"
        "非常适合压抑转折段落解说。"
    ),
    "romance_warm": (
        "一段时长约{dur}秒的纯器乐日式青春校园恋爱动画配乐，全程绝对无人声、无哼唱、无歌词。"
        "由清澈温柔的木质钢琴分解和弦、温暖轻盈的原声吉他与柔和大提琴铺底构成，G大调，阳光微风般的青涩温暖氛围，"
        "旋律细腻舒缓不喧宾夺主，适合恋爱日常解说背景音乐。"
    ),
    "romance_moonlight": (
        "一段时长约{dur}秒的纯器乐月夜初恋抒情动画配乐，全程绝对无人声、无哼唱、无歌词。"
        "由细腻温柔的毛毡钢琴独奏与轻柔空气感室内乐弦乐铺底构成，D大调偏慢速，带着欲言又止的心动与微甜微涩的夜色质感，"
        "干净柔和，适合恋爱暧昧与表白前夕解说底乐。"
    ),
    "drama_reflective": (
        "一段时长约{dur}秒的纯器乐温情深沉剧情片电影配乐，全程绝对无人声、无说话、无吟唱、无歌词。"
        "由温暖克制的钢琴旋律与浑厚舒缓的大提琴弦乐铺底构成，C小调，富有电影质感与叙事呼吸感，"
        "非常适合长视频影视说书解说。"
    ),
    "prison_solitude": (
        "一段时长约{dur}秒的纯器乐庄重深沉的经典院线剧情片配乐，全程绝对无人声、无旁白、无哼唱、无歌词。"
        "由缓慢克制的独奏钢琴、孤寂深厚的大提琴长音与极柔和的室内弦乐铺底构成，带着高墙内漫长岁月的沉静压抑与尊严感，"
        "空间感干净通透，非常适合经典剧情片开场与人物命运解说。"
    ),
    "redemption_hope": (
        "一段时长约{dur}秒的纯器乐温暖动人的经典电影救赎配乐，全程绝对无人声、无哼唱、无合唱、无歌词。"
        "由清澈温柔的钢琴分解和弦、如阳光般逐渐舒展的管弦乐大提琴与中提琴旋律构成，温暖克制又蕴含坚定希望，"
        "极富托马斯·纽曼式电影配乐氛围，非常适合人性微光与友谊升华段落解说。"
    ),
    "freedom_catharsis": (
        "一段时长约{dur}秒的纯器乐荡气回肠的电影自由觉醒配乐，全程绝对无人声、无合唱、无吟唱、无歌词。"
        "由渐强铺陈的史诗感弦乐群、坚定清亮的钢琴高音和弦与浑厚低音大提琴共同推动，从隐忍克制走向豁然开朗的辽阔释然，"
        "音色纯净不刺耳，非常适合绝地反击、越狱高潮与奔向自由解说。"
    ),
}


def _classify_volc_prompt_key(mood: str, track_hint: str = "") -> str:
    txt = f"{mood} {track_hint}".lower()
    if any(k in txt for k in ["warm", "romance", "spring", "campus", "moon", "breeze", "sweet"]):
        return "romance_moonlight" if ("moon" in txt or "heart" in txt or "night" in txt) else "romance_warm"
    if any(k in txt for k in ["freedom", "catharsis", "escape", "rain", "triumph", "ocean", "soar", "liberation"]):
        return "freedom_catharsis"
    if any(k in txt for k in ["redemption", "hope", "rooftop", "library", "friendship", "dignity", "warm_strings"]):
        return "redemption_hope"
    if any(k in txt for k in ["prison", "solitude", "institutional", "brooks", "cell", "melancholy", "somber"]):
        return "prison_solitude"
    if any(k in txt for k in ["altitude", "steel", "beam", "bridge", "height", "terror", "vertigo"]):
        return "high_altitude"
    if any(k in txt for k in ["underground", "despair", "labor", "camp", "slave"]):
        return "underground_despair"
    if any(k in txt for k in ["duel", "psych", "climax", "ecard", "card", "poker", "gamble", "mindgame", "espoir", "conspiracy", "warden"]):
        return "suspense_duel"
    if any(k in txt for k in ["dark", "tense", "suspense", "underbelly", "thrill", "heist", "pulse", "abyss", "dread", "cold"]):
        return "suspense_dark"
    return "drama_reflective"


def _normalize_and_loop_polish_wav(wav_path: Path, target_peak: float = 0.25) -> None:
    """Normalize stereo 48kHz PCM WAV to clean -12 dBFS peak with smooth 0.9s cosine loop edges."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 2:
        arr = arr.reshape(-1, 2)
    else:
        arr = np.stack([arr, arr], axis=1)

    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1e-5:
        arr = arr * (target_peak / peak)

    n = arr.shape[0]
    xf = min(n // 8, int(0.9 * sr))
    if xf > 16:
        t = np.linspace(0.0, math.pi, xf, dtype=np.float32)
        arr[:xf] *= (0.5 * (1.0 - np.cos(t)))[:, None]
        arr[-xf:] *= (0.5 * (1.0 + np.cos(t)))[:, None]

    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _try_volc_audio_gen_bgm(
    mood: str,
    track_hint: str,
    out_wav: Path,
    *,
    duration_sec: int = 42,
) -> Path | None:
    """Optional Provider B: Volcengine 音频生成 1.0 (Seed-Audio 1.0) official HTTP API.

    Endpoint: POST https://openspeech.bytedance.com/api/v3/tts/create (overridable via VOLC_AUDIO_GEN_ENDPOINT)
    Auth:     Single header X-Api-Key from VOLC_AUDIO_GEN_API_KEY or VOLC_TTS_API_KEY
    Model:    seed-audio-1.0 (pure-text instrumental prompt with natural-language duration control, up to 120s)
    Returns out_wav on success, or None to fall back cleanly to built-in cinema synth.
    """
    api_key = (
        os.environ.get("VOLC_AUDIO_GEN_API_KEY", "").strip()
        or os.environ.get("VOLC_TTS_API_KEY", "").strip()
    )
    if not api_key:
        return None

    endpoint = os.environ.get("VOLC_AUDIO_GEN_ENDPOINT", "").strip() or _DEFAULT_VOLC_AUDIO_GEN_URL
    prompt_key = _classify_volc_prompt_key(mood, track_hint)
    base_prompt = _MOOD_BGM_PROMPTS_ZH.get(prompt_key, _MOOD_BGM_PROMPTS_ZH["drama_reflective"]).format(
        dur=max(15, min(115, int(duration_sec)))
    )
    if track_hint:
        base_prompt = f"{base_prompt} 风格氛围参考：{track_hint}。"

    headers = {
        "Content-Type": "application/json",
        "X-Api-Key": api_key,
        "X-Api-Request-Id": str(uuid.uuid4()),
    }
    payload = {
        "model": os.environ.get("VOLC_AUDIO_GEN_MODEL", "seed-audio-1.0"),
        "text_prompt": base_prompt,
        "audio_config": {
            "format": "mp3",
            "sample_rate": 48000,
            "pitch_rate": 0,
            "speech_rate": 0,
            "loudness_rate": 0,
        },
    }
    raw_bytes = b""
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            headers["X-Api-Request-Id"] = str(uuid.uuid4())
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw_bytes = resp.read()
            if raw_bytes:
                break
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                import time

                time.sleep(2.0)
    if not raw_bytes:
        del last_err
        return None

    try:
        obj = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        b64_audio = obj.get("audio")
        if not b64_audio or not isinstance(b64_audio, str):
            return None

        raw_mp3 = out_wav.with_suffix(".seed_audio.mp3")
        raw_mp3.parent.mkdir(parents=True, exist_ok=True)
        raw_mp3.write_bytes(base64.b64decode(b64_audio))

        run_subprocess(
            [
                get_ffmpeg_bin(),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_mp3),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        if not out_wav.exists() or out_wav.stat().st_size < 4096:
            return None
        _normalize_and_loop_polish_wav(out_wav, target_peak=0.25)
        # Write sidecar meta for auditability & cost transparency
        meta_p = out_wav.with_suffix(".seed_audio.meta.json")
        meta_p.write_text(
            json.dumps(
                {
                    "provider": "volc_audio_gen",
                    "model": payload["model"],
                    "mood": mood,
                    "prompt_key": prompt_key,
                    "duration": obj.get("duration"),
                    "original_duration": obj.get("original_duration"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_wav
    except Exception:
        return None


def _find_local_library_track(bgm_dir: Path, mood: str, track_hint: str) -> Path | None:
    """Look up a user-curated Suno / local instrumental track matching mood or mood family."""
    if not bgm_dir.exists():
        return None
    family = _classify_mood_family(mood, track_hint)
    candidates = [mood.lower(), family.lower()]
    for ext in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
        for cand in candidates:
            direct = bgm_dir / f"{cand}{ext}"
            if direct.exists():
                return direct
    for p in sorted(bgm_dir.iterdir()):
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}:
            stem = p.stem.lower()
            if any(c in stem for c in candidates):
                return p
    return None


def ensure_bgm_tracks(
    timeline: ResolvedTimeline,
    cache_dir: str | Path,
    *,
    provider: str = "auto",
    bgm_dir: str | Path | None = None,
) -> list[str]:
    """Ensure every bgm_span has a real playable WAV/MP3 path.

    Priority order (provider='auto'):
      1) Explicit span.local_audio_path (or matching file inside --bgm-dir, e.g. Suno curated library)
      2) Optional Provider B: Volcengine 音频生成 1.0 (when provider in {'auto', 'volc_audio_gen'} & configured)
      3) Built-in royalty-free studio cinema underscore synthesizer (zero-dependency fallback)
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    lib_dir = Path(bgm_dir) if bgm_dir else None
    resolved: list[str] = []

    for span in timeline.bgm_spans:
        existing = span.get("local_audio_path")
        if existing and Path(existing).exists():
            resolved.append(str(Path(existing).resolve()))
            continue

        mood = str(span.get("mood") or "drama_reflective")
        hint = str(span.get("track_hint") or "")
        safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in mood).strip("_") or "bgm"

        # Tier 1: User-curated local / Suno instrumental library directory
        if lib_dir is not None:
            found = _find_local_library_track(lib_dir, mood, hint)
            if found is not None:
                span["local_audio_path"] = str(found.resolve())
                resolved.append(str(found.resolve()))
                continue

        # Tier 2 (Optional Provider B): Volcengine 音频生成 1.0 (Seed-Audio 1.0)
        # Opt-in only (explicit --bgm-provider volc_audio_gen OR VOLC_AUDIO_GEN_ENABLE=1)
        # so Doubao TTS users never accidentally burn audio-generation minutes!
        volc_enabled = provider == "volc_audio_gen" or (
            provider == "auto" and os.environ.get("VOLC_AUDIO_GEN_ENABLE", "").strip().lower() in {"1", "true", "yes"}
        )
        if volc_enabled:
            volc_wav = cdir / f"volc_bgm_{safe_name}.wav"
            if volc_wav.exists():
                span["local_audio_path"] = str(volc_wav.resolve())
                resolved.append(str(volc_wav.resolve()))
                continue
            gen = _try_volc_audio_gen_bgm(mood, hint, volc_wav)
            if gen is not None:
                span["local_audio_path"] = str(gen.resolve())
                resolved.append(str(gen.resolve()))
                continue

        # Tier 3: Built-in royalty-free cinema underscore synthesizer
        wav_p = cdir / f"bgm_{safe_name}.wav"
        if not wav_p.exists():
            synthesize_mood_bgm_wav(mood, wav_p, track_hint=hint)
        span["local_audio_path"] = str(wav_p.resolve())
        resolved.append(str(wav_p.resolve()))

    return resolved

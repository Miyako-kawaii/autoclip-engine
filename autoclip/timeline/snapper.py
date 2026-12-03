"""Integer-frame timeline snapping, keyword-aligned shot mapping & narration_script.md exporter."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from autoclip.timeline.models import (
    AtomType,
    BeatItem,
    BeatSheet,
    BgmOverride,
    OverlayItem,
    TransitionSpec,
)
from autoclip.tts.base import (
    AudioMode,
    BaseTtsAdapter,
    WordTimestamp,
    find_keyword_start_ms,
)


class ResolvedVideoSegment(BaseModel):
    segment_id: str
    beat_id: str
    atom_type: AtomType
    source_file: str
    src_in_ms: int
    src_out_ms: int
    tl_start_ms: int
    tl_end_ms: int
    start_frame: int
    end_frame: int
    speed: float = 1.0
    trigger_word: str = ""
    apply_hardsub_mask: bool = False
    safe_pre_roll_ms: int | None = None
    safe_tail_bleed_ms: int | None = None
    transition_out: TransitionSpec = Field(default_factory=TransitionSpec)


class ResolvedSubtitleEvent(BaseModel):
    beat_id: str
    tl_start_ms: int
    tl_end_ms: int
    text: str
    kind: Literal["narration", "dialogue"] = "narration"


class ResolvedOverlayEvent(BaseModel):
    beat_id: str
    tl_start_ms: int
    tl_end_ms: int
    overlay: OverlayItem
    source_file: str = ""
    source_mid_ms: int = 0


class ResolvedBeat(BaseModel):
    id: str
    act: str
    atom_type: AtomType
    tl_start_ms: int
    tl_end_ms: int
    start_frame: int
    end_frame: int
    narration_text: str = ""
    tts_audio_path: str | None = None
    tts_offset_ms: int = 0
    source_audio_gain_db: float = 0.0
    j_cut_ms: int = 0
    bgm_override: BgmOverride = "NORMAL"
    transition_out: TransitionSpec = Field(default_factory=TransitionSpec)
    notes: str = ""


class ResolvedTimeline(BaseModel):
    project_id: str
    series_slug: str
    season: int
    part_number: int
    style_id: str
    audio_mode: AudioMode
    fps: float
    resolution: tuple[int, int]
    total_duration_ms: int
    total_frames: int
    hardsub_mask_mode: Literal[
        "NONE", "BLACK_BAR_COVER", "FROSTED_GRADIENT_NARRATION_ONLY"
    ] = "NONE"
    hardsub_roi_norm: tuple[float, float, float, float] | None = None
    original_audio_ratio: float = 0.0
    beats: list[ResolvedBeat] = Field(default_factory=list)
    video_segments: list[ResolvedVideoSegment] = Field(default_factory=list)
    subtitle_events: list[ResolvedSubtitleEvent] = Field(default_factory=list)
    overlay_events: list[ResolvedOverlayEvent] = Field(default_factory=list)
    bgm_spans: list[dict] = Field(default_factory=list)


def exact_rational_fps(fps: float) -> tuple[int, int]:
    """Map common rounded NTSC rates (23.98 / 29.97 / 59.94) to exact FFmpeg rational fractions."""
    if abs(fps - 23.976) < 0.02 or abs(fps - 23.98) < 0.02:
        return (24000, 1001)
    if abs(fps - 29.97) < 0.02:
        return (30000, 1001)
    if abs(fps - 59.94) < 0.03:
        return (60000, 1001)
    int_fps = int(round(fps))
    if abs(fps - int_fps) < 0.01:
        return (int_fps, 1)
    return (int(round(fps * 1000)), 1000)


def exact_fps_float(fps: float) -> float:
    num, den = exact_rational_fps(fps)
    return num / den


def frames_to_ms(frames: int, fps: float) -> int:
    num, den = exact_rational_fps(fps)
    return int(round(frames * 1000.0 * den / num))


def ms_to_frames(ms: int, fps: float, *, minimum: int = 0) -> int:
    num, den = exact_rational_fps(fps)
    return max(minimum, int(round(ms * num / (1000.0 * den))))


def _fmt_mmss(ms: int) -> str:
    sec = max(0.0, ms / 1000.0)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


_ATOMIC_SPAN_RE = re.compile(
    r"(《[^》]{1,14}》|“[^”]{1,10}”|「[^」]{1,10}」|[\u4e00-\u9fff]{1,6}·[\u4e00-\u9fff]{1,6})"
)


def _tokenize_zh_words(text: str) -> list[str]:
    """Segment Chinese text into natural lexical words (via jieba), keeping 《titles》 & “quotes” atomic."""
    def _seg_plain(chunk: str) -> list[str]:
        if not chunk:
            return []
        try:
            import jieba  # type: ignore

            jieba.setLogLevel(20)
            toks = [t for t in jieba.lcut(chunk) if t]
            if toks:
                return toks
        except Exception:
            pass
        return [m.group(0) for m in re.finditer(r"[A-Za-z0-9]+|[\u4e00-\u9fff]|[^\s]", chunk)]

    out: list[str] = []
    pos = 0
    for m in _ATOMIC_SPAN_RE.finditer(text):
        if m.start() > pos:
            out.extend(_seg_plain(text[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        out.extend(_seg_plain(text[pos:]))
    return out or [text]


_BREAK_BEFORE_WORDS = frozenset(
    {
        "被", "把", "将", "在", "从", "对", "向", "与", "和", "却", "但", "但是",
        "而", "而且", "并", "并且", "更", "还", "还是", "就", "才", "只", "竟",
        "竟然", "直接", "立刻", "甚至", "于是", "随后", "结果", "最后", "同时",
        "发配", "剥夺", "决定", "开始", "准备", "直到", "为了", "因为", "所以",
        "如果", "只要", "唯有", "原来", "其实", "然而", "不仅", "而是",
    }
)
_NO_BREAK_BEFORE_WORDS = frozenset(
    {"的", "了", "着", "过", "地", "得", "们", "上", "下", "里", "中", "时", "后", "前", "来", "去", "吧", "吗", "呢", "啊", "呀", "！", "？", "。", "，", "：", "”", "》", "）"}
)
_NO_BREAK_AFTER_WORDS = frozenset({"“", "《", "（", "第", "最", "很", "不", "没", "更"})


def _split_clause_naturally(clause: str, max_chars: int = 16) -> list[str]:
    """Split a long Chinese clause strictly at natural word/phrase boundaries (ZERO mid-word chops)."""
    text = clause.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    tokens = _tokenize_zh_words(text)
    if len(tokens) <= 1:
        return [text]

    # Precompute cumulative character lengths at every token boundary
    cum: list[int] = [0]
    for tok in tokens:
        cum.append(cum[-1] + len(tok))
    total_len = cum[-1]

    def _split_span(tok_start: int, tok_end: int) -> list[str]:
        span_len = cum[tok_end] - cum[tok_start]
        if span_len <= max_chars or (tok_end - tok_start) <= 1:
            part = "".join(tokens[tok_start:tok_end]).strip()
            return [part] if part else []

        n_parts = (span_len + max_chars - 1) // max_chars
        target_first = span_len / float(n_parts)
        best_k = None
        best_score = -1e9

        for k in range(tok_start + 1, tok_end):
            left_len = cum[k] - cum[tok_start]
            right_len = cum[tok_end] - cum[k]
            if left_len > max_chars and k > tok_start + 1:
                continue
            # Avoid ugly 1-2 character orphan fragments
            if left_len < 3 or right_len < 3:
                continue

            prev_tok = tokens[k - 1]
            next_tok = tokens[k]

            # Base balance score: closer to target_first is better
            score = -abs(left_len - target_first) * 1.4
            # Strong reward for natural syntactic pause boundaries
            if next_tok in _BREAK_BEFORE_WORDS:
                score += 6.0
            if prev_tok in {"的", "了", "着", "过", "后", "时", "里", "上", "下", "中", "地"}:
                score += 2.0
            # Strong penalty for breaking tightly bound modifiers / particles
            if next_tok in _NO_BREAK_BEFORE_WORDS:
                score -= 10.0
            if prev_tok in _NO_BREAK_AFTER_WORDS:
                score -= 8.0
            # Slight preference for fitting remaining right side cleanly into (n_parts - 1) chunks
            if right_len <= (n_parts - 1) * max_chars:
                score += 4.0

            if score > best_score:
                best_score = score
                best_k = k

        if best_k is None:
            # Fallback: nearest token boundary <= max_chars
            for k in range(tok_end - 1, tok_start, -1):
                if (cum[k] - cum[tok_start]) <= max_chars:
                    best_k = k
                    break
            if best_k is None:
                best_k = tok_start + 1

        left_txt = "".join(tokens[tok_start:best_k]).strip()
        out = [left_txt] if left_txt else []
        out.extend(_split_span(best_k, tok_end))
        return out

    del total_len
    return _split_span(0, len(tokens))


def _is_latin_dominant(text: str) -> bool:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    return latin > cjk * 2 and latin >= 6


def _split_en_clause_naturally(clause: str, max_chars: int = 44) -> list[str]:
    """Split a long English/Latin clause strictly at balanced word boundaries (ZERO mid-word chops)."""
    words = clause.strip().split()
    if not words:
        return []
    joined = " ".join(words)
    if len(joined) <= max_chars or len(words) == 1:
        return [joined]

    n_lines = (len(joined) + max_chars - 1) // max_chars
    target = len(joined) / float(n_lines)

    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for idx, w in enumerate(words):
        add_len = len(w) if not cur else len(w) + 1
        rem_words = len(words) - idx
        # Break before w if adding it exceeds max_chars, or if we are near balanced target and enough words remain
        if cur and (cur_len + add_len > max_chars or (cur_len >= target * 0.88 and rem_words >= 2 and len(out) + 1 < n_lines)):
            out.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add_len
    if cur:
        # Avoid ugly 1-word orphan on final line if previous line can absorb or rebalance
        if len(cur) == 1 and out and len(out[-1]) + 1 + len(cur[0]) <= max_chars + 6:
            out[-1] = f"{out[-1]} {cur[0]}"
        else:
            out.append(" ".join(cur))
    return out


def wrap_narration_to_timed_lines(
    beat_id: str,
    text: str,
    word_timestamps: list[WordTimestamp],
    beat_tl_start_ms: int,
    beat_duration_ms: int,
    max_chars: int = 17,
    lead_in_ms: int = 0,
) -> list[ResolvedSubtitleEvent]:
    """Split canonical narration text into natural word-boundary lines synced to TTS timestamps (CJK & English)."""
    is_latin = _is_latin_dominant(text)
    eff_max = max(max_chars, 44) if is_latin else max_chars

    if is_latin:
        # Split English cleanly on sentence/clause boundaries without breaking decimals or abbreviations
        raw_clauses = [
            c.strip()
            for c in re.split(r"([.!?]+(?=\s|$)|[,;:—]+(?=\s|$))", text.strip())
            if c and c.strip()
        ]
        clauses: list[str] = []
        for part in raw_clauses:
            if re.fullmatch(r"[.!?,;:—]+", part) and clauses:
                clauses[-1] += part
            else:
                clauses.append(part)
    else:
        raw_clauses = [
            c.strip()
            for c in re.split(r"([，。！？；：、,!?;:]+)", text.strip())
            if c and c.strip()
        ]
        clauses = []
        for part in raw_clauses:
            if re.fullmatch(r"[，。！？；：、,!?;:]+", part) and clauses:
                clauses[-1] += part
            else:
                clauses.append(part)

    lines: list[str] = []
    for cl in clauses:
        clean_cl = cl.strip()
        if not clean_cl:
            continue
        display_cl = clean_cl.rstrip("，。；：、,.:;—") if is_latin else clean_cl.rstrip("，。；：、,.:")
        if not display_cl:
            continue
        if len(display_cl) <= eff_max:
            merge_cap = 18 if is_latin else 6
            merge_sum_cap = 38 if is_latin else 14
            if (
                lines
                and len(lines[-1]) <= merge_cap
                and len(display_cl) <= merge_cap
                and (len(lines[-1]) + len(display_cl) + 1) <= merge_sum_cap
                and not lines[-1].endswith(("？", "！", "?", "!", "."))
            ):
                lines[-1] = f"{lines[-1]} {display_cl}"
            else:
                lines.append(display_cl)
        else:
            if is_latin:
                lines.extend(_split_en_clause_naturally(display_cl, max_chars=eff_max))
            else:
                lines.extend(_split_clause_naturally(display_cl, max_chars=eff_max))

    if not lines:
        return []

    # Map each line to word_timestamps sequentially (strip spaces & punctuation consistently on BOTH sides!)
    strip_rx = re.compile(r"[\s，。！？；：、,!?;:.—\-'\"]+")
    concat_tokens = ""
    char_starts: list[int] = []
    char_ends: list[int] = []
    for wt in word_timestamps:
        norm_tok = strip_rx.sub("", wt.text).lower()
        n_ch = len(norm_tok)
        if n_ch == 0:
            continue
        span = max(1, wt.end_ms - wt.start_ms)
        for ci in range(n_ch):
            c_s = wt.start_ms + int(round((ci / n_ch) * span))
            c_e = wt.start_ms + int(round(((ci + 1) / n_ch) * span))
            char_starts.append(c_s)
            char_ends.append(max(c_s + 1, c_e))
        concat_tokens += norm_tok

    events: list[ResolvedSubtitleEvent] = []
    search_cursor = 0
    total_chars = sum(len(ln) for ln in lines)
    fallback_cursor = 0.0

    for ln in lines:
        probe_key = strip_rx.sub("", ln).lower()
        rel_start = None
        rel_end = None
        if probe_key and concat_tokens:
            needle = probe_key[: min(6 if is_latin else 4, len(probe_key))]
            pos = concat_tokens.find(needle, search_cursor)
            if pos != -1:
                end_pos = min(len(char_ends) - 1, pos + len(probe_key) - 1)
                rel_start = char_starts[pos]
                rel_end = char_ends[end_pos]
                search_cursor = end_pos + 1

        if rel_start is None or rel_end is None:
            frac = len(ln) / max(1, total_chars)
            rel_start = int(round(fallback_cursor))
            fallback_cursor += frac * beat_duration_ms
            rel_end = int(round(fallback_cursor))
        else:
            fallback_cursor = float(rel_end)

        s_ms = beat_tl_start_ms + max(0, rel_start)
        e_ms = beat_tl_start_ms + min(beat_duration_ms, max(rel_start + 350, rel_end))
        if events and s_ms < events[-1].tl_end_ms:
            s_ms = events[-1].tl_end_ms
        if e_ms <= s_ms:
            e_ms = s_ms + 350

        events.append(
            ResolvedSubtitleEvent(
                beat_id=beat_id,
                tl_start_ms=s_ms,
                tl_end_ms=min(beat_tl_start_ms + beat_duration_ms, e_ms),
                text=ln,
                kind="narration",
            )
        )

    # Eliminate awkward blank subtitle flicker between consecutive clauses of the same narration beat
    for i in range(len(events) - 1):
        if 0 < (events[i + 1].tl_start_ms - events[i].tl_end_ms) <= 600:
            events[i].tl_end_ms = events[i + 1].tl_start_ms
    if events:
        events[0].tl_start_ms = beat_tl_start_ms + max(0, lead_in_ms)
        events[-1].tl_end_ms = beat_tl_start_ms + beat_duration_ms

    return events


_SENTENCE_BREAK_CHARS = frozenset("。！？!?.")
_CLAUSE_BREAK_CHARS = frozenset("，。！？；：、,!?;:.：—")


def _char_index_to_ms(
    narration_text: str,
    char_pos: int,
    word_timestamps: list[WordTimestamp],
    total_duration_ms: int,
) -> int:
    """Map an exact character offset in narration_text to its acoustic millisecond in word_timestamps."""
    total_len = max(1, len(narration_text))
    clamped = max(0, min(char_pos, total_len - 1))
    # Count non-punctuation/non-space characters before clamped so alignment matches spoken tokens
    spoken_prefix = re.sub(r"[\s，。！？；：、,!?;:.《》“”「」（）()—\-'\"]+", "", narration_text[:clamped])
    target_spoken_idx = len(spoken_prefix)

    if word_timestamps:
        spoken_cursor = 0
        for wt in word_timestamps:
            clean_tok = re.sub(r"[\s，。！？；：、,!?;:.《》“”「」（）()—\-'\"]+", "", wt.text)
            if not clean_tok:
                continue
            if spoken_cursor + len(clean_tok) > target_spoken_idx:
                frac_in_tok = (target_spoken_idx - spoken_cursor) / max(1, len(clean_tok))
                return int(round(wt.start_ms + frac_in_tok * (wt.end_ms - wt.start_ms)))
            spoken_cursor += len(clean_tok)
        return word_timestamps[-1].end_ms

    return int(round((clamped / total_len) * total_duration_ms))


def _resolve_cut_onset(
    narration_text: str,
    cut_trigger_word: str,
    align_mode: str,
    is_scene_jump: bool,
    prev_anchor_pos: int,
    word_timestamps: list[WordTimestamp],
    total_duration_ms: int,
) -> tuple[int, int]:
    """Resolve the visual cut onset (anchor_char_pos, onset_ms) for a NARRATION keyword_cut.

    Eliminates multi-second stale-scene carryover when narration enters a new sentence/topic
    whose trigger_word sits in the middle or tail of that sentence (e.g., triggering on
    '冰镇啤酒' instead of the start of '熬到发薪日，开司本想一分不花攒钱还债...').
    """
    if not cut_trigger_word:
        ms = find_keyword_start_ms(narration_text, cut_trigger_word, word_timestamps, total_duration_ms)
        return prev_anchor_pos, ms

    kw_pos = narration_text.find(cut_trigger_word, max(0, prev_anchor_pos))
    if kw_pos == -1:
        kw_pos = narration_text.find(cut_trigger_word)
    if kw_pos == -1:
        ms = find_keyword_start_ms(narration_text, cut_trigger_word, word_timestamps, total_duration_ms)
        return prev_anchor_pos, ms

    # Locate sentence start (immediately after previous sentence-ending punctuation)
    sent_start = 0
    for i in range(kw_pos - 1, -1, -1):
        if narration_text[i] in _SENTENCE_BREAK_CHARS:
            sent_start = i + 1
            break
    while sent_start < kw_pos and narration_text[sent_start] in " \t\n”」》）":
        sent_start += 1

    # Locate clause start (immediately after previous clause/sentence delimiter)
    clause_start = sent_start
    for i in range(kw_pos - 1, sent_start - 1, -1):
        if narration_text[i] in _CLAUSE_BREAK_CHARS:
            clause_start = i + 1
            break
    while clause_start < kw_pos and narration_text[clause_start] in " \t\n”」》）—":
        clause_start += 1

    anchor_pos = kw_pos
    snapped_to_boundary = False
    if align_mode == "exact_word":
        anchor_pos = kw_pos
    elif align_mode == "sentence_start":
        if sent_start > prev_anchor_pos:
            anchor_pos = sent_start
            snapped_to_boundary = True
        elif clause_start > prev_anchor_pos:
            anchor_pos = clause_start
            snapped_to_boundary = True
    elif align_mode == "clause_start":
        if clause_start > prev_anchor_pos:
            anchor_pos = clause_start
            snapped_to_boundary = True
    else:
        # "auto": prevent stale-scene carryover across sentence/clause topic shifts!
        if sent_start > prev_anchor_pos and (is_scene_jump or (kw_pos - sent_start) >= 6):
            anchor_pos = sent_start
            snapped_to_boundary = True
        elif clause_start > prev_anchor_pos and (is_scene_jump or (kw_pos - clause_start) >= 5):
            anchor_pos = clause_start
            snapped_to_boundary = True

    onset_ms = _char_index_to_ms(narration_text, anchor_pos, word_timestamps, total_duration_ms)
    # Subtle 120ms visual anticipation on cross-sentence/cross-clause scene switches feels razor-tight
    if snapped_to_boundary and onset_ms > 160:
        onset_ms = max(0, onset_ms - 120)
    return anchor_pos, onset_ms


def resolve_beat_sheet(
    sheet: BeatSheet,
    tts_adapter: BaseTtsAdapter,
    work_dir: str | Path,
    *,
    pronunciation_hints: dict[str, str] | None = None,
    protected_terms: list[str] | None = None,
    narration_source_ambience_db: float = -120.0,
) -> ResolvedTimeline:
    """Resolve a BeatSheet into an integer-frame, real-duration ResolvedTimeline."""
    if protected_terms:
        try:
            import jieba  # type: ignore

            jieba.setLogLevel(20)
            for term in protected_terms:
                t = term.strip()
                if len(t) >= 2:
                    jieba.add_word(t, freq=100000)
        except Exception:
            pass
    wdir = Path(work_dir)
    tts_dir = wdir / "tts_audio"
    tts_dir.mkdir(parents=True, exist_ok=True)

    fps = sheet.fps
    cursor_frame = 0
    resolved_beats: list[ResolvedBeat] = []
    video_segments: list[ResolvedVideoSegment] = []
    subtitle_events: list[ResolvedSubtitleEvent] = []
    overlay_events: list[ResolvedOverlayEvent] = []

    orig_frames_total = 0
    pending_j_cut_ms = 0
    seg_counter = 0
    prev_atom_type: AtomType | None = None
    prev_end_src_file: str | None = None
    prev_end_src_ms: int | None = None

    for beat in sheet.beats:
        beat_start_frame = cursor_frame
        beat_tl_start_ms = frames_to_ms(beat_start_frame, fps)

        if beat.atom_type == "NARRATION":
            # Optional min duration if no cuts or short narration
            tts_res = tts_adapter.synthesize(
                beat.id,
                beat.narration_text,
                tts_dir,
                pronunciation_hints=pronunciation_hints,
            )

            # Keyword-aligned shot cut scheduling
            cuts = beat.keyword_cuts
            if not cuts and beat.source_file and beat.src_in_ms is not None and beat.src_out_ms is not None:
                from autoclip.timeline.models import KeywordShotCut

                cuts = [
                    KeywordShotCut(
                        trigger_word="",
                        source_file=beat.source_file,
                        src_in_ms=beat.src_in_ms,
                        src_out_ms=beat.src_out_ms,
                    )
                ]

            if not cuts:
                raise ValueError(f"NARRATION beat {beat.id} has no keyword_cuts or source clip.")

            # Cinema emotional breath lead-in when transitioning from Original Dialogue / Show OST back to Narration!
            # Prevents jarring 0ms vocal jump-in and gives the 480ms visual cross-dissolve & hall tail space to breathe.
            first_cut = cuts[0]
            is_continuous_from_prev = (
                prev_end_src_file is not None
                and prev_end_src_ms is not None
                and first_cut.source_file == prev_end_src_file
                and abs(first_cut.src_in_ms - prev_end_src_ms) <= 220
            )
            lead_in_ms = 0
            if (
                prev_atom_type in {"ORIGINAL_DIALOGUE", "SILENT_TENSION_CLIP", "SHOW_OST_TAKEOVER"}
                and not is_continuous_from_prev
                and (beat.source_audio_gain_db is None or beat.source_audio_gain_db <= -60.0)
            ):
                lead_in_ms = 750 if prev_atom_type == "SHOW_OST_TAKEOVER" else 500

            shifted_wts = (
                [
                    WordTimestamp(
                        text=wt.text,
                        start_ms=wt.start_ms + lead_in_ms,
                        end_ms=wt.end_ms + lead_in_ms,
                    )
                    for wt in tts_res.word_timestamps
                ]
                if lead_in_ms > 0
                else tts_res.word_timestamps
            )

            beat_frames = ms_to_frames(tts_res.duration_ms + lead_in_ms, fps, minimum=1)
            beat_end_frame = beat_start_frame + beat_frames
            beat_tl_end_ms = frames_to_ms(beat_end_frame, fps)
            beat_dur_ms = beat_tl_end_ms - beat_tl_start_ms

            # Compute exact cut frame boundaries inside [beat_start_frame, beat_end_frame]
            # Minimum shot duration 1.2s prevents distracting <0.5s stray flashes!
            min_shot_frames = max(1, ms_to_frames(1200, fps, minimum=1))
            cut_rel_frames: list[int] = [0]
            prev_anchor_pos = 0
            for idx in range(1, len(cuts)):
                prev_cut = cuts[idx - 1]
                cur_cut = cuts[idx]
                is_scene_jump = (
                    cur_cut.source_file != prev_cut.source_file
                    or cur_cut.src_in_ms < prev_cut.src_in_ms
                    or abs(cur_cut.src_in_ms - prev_cut.src_out_ms) > 5000
                )
                prev_anchor_pos, kw_ms = _resolve_cut_onset(
                    beat.narration_text,
                    cur_cut.trigger_word,
                    cur_cut.align_mode,
                    is_scene_jump,
                    prev_anchor_pos,
                    shifted_wts,
                    beat_dur_ms,
                )
                rel_f = ms_to_frames(kw_ms, fps)
                # Ensure strictly monotonic with room for remaining cuts
                min_allowed = cut_rel_frames[-1] + min_shot_frames
                max_allowed = max(min_allowed, beat_frames - (len(cuts) - idx) * min_shot_frames)
                rel_f = max(min_allowed, min(max_allowed, rel_f))
                cut_rel_frames.append(rel_f)
            cut_rel_frames.append(beat_frames)

            apply_mask = sheet.hardsub_mask_mode != "NONE"
            beat_segs: list[ResolvedVideoSegment] = []
            for idx, cut in enumerate(cuts):
                sf = beat_start_frame + cut_rel_frames[idx]
                ef = beat_start_frame + cut_rel_frames[idx + 1]
                if ef <= sf:
                    continue
                tl_s = frames_to_ms(sf, fps)
                tl_e = frames_to_ms(ef, fps)
                need_ms = tl_e - tl_s
                avail_ms = cut.src_out_ms - cut.src_in_ms

                # STRICT BOUNDARY RULE: NEVER overrun past cut.src_out_ms into an unrelated next scene!
                # If clip is shorter than narration slot, gently slow down inside [src_in, src_out].
                if avail_ms >= need_ms:
                    use_src_in = cut.src_in_ms
                    use_src_out = cut.src_in_ms + need_ms
                    use_speed = 1.0
                else:
                    use_src_in = cut.src_in_ms
                    use_src_out = cut.src_out_ms
                    use_speed = max(0.65, round(avail_ms / max(1, need_ms), 4))

                seg_counter += 1
                is_last_seg_of_beat = idx == len(cuts) - 1
                seg = ResolvedVideoSegment(
                    segment_id=f"seg_{seg_counter:04d}",
                    beat_id=beat.id,
                    atom_type=beat.atom_type,
                    source_file=cut.source_file,
                    src_in_ms=use_src_in,
                    src_out_ms=use_src_out,
                    tl_start_ms=tl_s,
                    tl_end_ms=tl_e,
                    start_frame=sf,
                    end_frame=ef,
                    speed=use_speed,
                    trigger_word=cut.trigger_word,
                    apply_hardsub_mask=apply_mask,
                    transition_out=beat.transition_out if is_last_seg_of_beat else TransitionSpec(),
                )
                video_segments.append(seg)
                beat_segs.append(seg)

            # Generate exact zero-ASR narration subtitles (aligned after emotional breath lead_in_ms)
            subtitle_events.extend(
                wrap_narration_to_timed_lines(
                    beat.id,
                    beat.narration_text,
                    shifted_wts,
                    beat_tl_start_ms,
                    beat_dur_ms,
                    lead_in_ms=lead_in_ms,
                )
            )

            # Attach overlays with source frame reference for visual audit
            for ov in beat.overlays:
                ov_s = beat_tl_start_ms + lead_in_ms + ov.rel_in_ms
                ov_e = min(beat_tl_end_ms, beat_tl_start_ms + lead_in_ms + ov.rel_out_ms)
                if ov_e <= ov_s:
                    continue
                mid_tl = (ov_s + ov_e) // 2
                ref_seg = next(
                    (sg for sg in beat_segs if sg.tl_start_ms <= mid_tl <= sg.tl_end_ms),
                    beat_segs[0],
                )
                src_mid = ref_seg.src_in_ms + int((mid_tl - ref_seg.tl_start_ms) * ref_seg.speed)
                overlay_events.append(
                    ResolvedOverlayEvent(
                        beat_id=beat.id,
                        tl_start_ms=ov_s,
                        tl_end_ms=ov_e,
                        overlay=ov,
                        source_file=ref_seg.source_file,
                        source_mid_ms=src_mid,
                    )
                )

            resolved_beats.append(
                ResolvedBeat(
                    id=beat.id,
                    act=beat.act,
                    atom_type=beat.atom_type,
                    tl_start_ms=beat_tl_start_ms,
                    tl_end_ms=beat_tl_end_ms,
                    start_frame=beat_start_frame,
                    end_frame=beat_end_frame,
                    narration_text=beat.narration_text,
                    tts_audio_path=tts_res.audio_path,
                    tts_offset_ms=lead_in_ms,
                    source_audio_gain_db=(
                        beat.source_audio_gain_db
                        if beat.source_audio_gain_db is not None
                        else narration_source_ambience_db
                    ),
                    j_cut_ms=0,
                    bgm_override=beat.bgm_override or "NORMAL",
                    transition_out=beat.transition_out,
                    notes=beat.notes,
                )
            )
            cursor_frame = beat_end_frame
            pending_j_cut_ms = beat.transition_out.j_cut_ms
            prev_atom_type = beat.atom_type
            prev_end_src_file = beat_segs[-1].source_file if beat_segs else None
            prev_end_src_ms = beat_segs[-1].src_out_ms if beat_segs else None

        else:
            # ORIGINAL_DIALOGUE / SILENT_TENSION_CLIP / SHOW_OST_TAKEOVER
            assert beat.source_file is not None
            assert beat.src_in_ms is not None and beat.src_out_ms is not None
            raw_dur_ms = beat.src_out_ms - beat.src_in_ms
            beat_frames = ms_to_frames(raw_dur_ms, fps, minimum=1)
            beat_end_frame = beat_start_frame + beat_frames
            beat_tl_end_ms = frames_to_ms(beat_end_frame, fps)
            snapped_dur_ms = beat_tl_end_ms - beat_tl_start_ms
            orig_frames_total += beat_frames

            seg_counter += 1
            seg = ResolvedVideoSegment(
                segment_id=f"seg_{seg_counter:04d}",
                beat_id=beat.id,
                atom_type=beat.atom_type,
                source_file=beat.source_file,
                src_in_ms=beat.src_in_ms,
                src_out_ms=beat.src_in_ms + snapped_dur_ms,
                tl_start_ms=beat_tl_start_ms,
                tl_end_ms=beat_tl_end_ms,
                start_frame=beat_start_frame,
                end_frame=beat_end_frame,
                speed=1.0,
                apply_hardsub_mask=(
                    sheet.hardsub_mask_mode != "NONE"
                    and beat.atom_type == "ORIGINAL_DIALOGUE"
                    and not beat.reuse_source_hardsub
                ),
                safe_pre_roll_ms=beat.safe_pre_roll_ms,
                safe_tail_bleed_ms=beat.safe_tail_bleed_ms,
                transition_out=beat.transition_out,
            )
            video_segments.append(seg)

            # Only burn dialogue subtitle lines when NOT natively reusing source hardsubs
            should_emit_dialogue_subs = not (
                sheet.hardsub_mask_mode != "NONE" and beat.reuse_source_hardsub
            )
            if should_emit_dialogue_subs:
                for sub_ln in beat.subtitle_lines:
                    s_ms = beat_tl_start_ms + sub_ln.rel_in_ms
                    e_ms = min(beat_tl_end_ms, beat_tl_start_ms + sub_ln.rel_out_ms)
                    if e_ms > s_ms:
                        subtitle_events.append(
                            ResolvedSubtitleEvent(
                                beat_id=beat.id,
                                tl_start_ms=s_ms,
                                tl_end_ms=e_ms,
                                text=sub_ln.text,
                                kind="dialogue",
                            )
                        )

            for ov in beat.overlays:
                ov_s = beat_tl_start_ms + ov.rel_in_ms
                ov_e = min(beat_tl_end_ms, beat_tl_start_ms + ov.rel_out_ms)
                if ov_e <= ov_s:
                    continue
                mid_rel = ((ov_s + ov_e) // 2) - beat_tl_start_ms
                overlay_events.append(
                    ResolvedOverlayEvent(
                        beat_id=beat.id,
                        tl_start_ms=ov_s,
                        tl_end_ms=ov_e,
                        overlay=ov,
                        source_file=beat.source_file,
                        source_mid_ms=beat.src_in_ms + mid_rel,
                    )
                )

            default_bgm: BgmOverride = (
                "MUTE_OST_TAKEOVER" if beat.atom_type == "SHOW_OST_TAKEOVER" else "DUCK"
            )
            resolved_beats.append(
                ResolvedBeat(
                    id=beat.id,
                    act=beat.act,
                    atom_type=beat.atom_type,
                    tl_start_ms=beat_tl_start_ms,
                    tl_end_ms=beat_tl_end_ms,
                    start_frame=beat_start_frame,
                    end_frame=beat_end_frame,
                    tts_audio_path=None,
                    source_audio_gain_db=0.0,
                    j_cut_ms=pending_j_cut_ms,
                    bgm_override=beat.bgm_override or default_bgm,
                    transition_out=beat.transition_out,
                    notes=beat.notes,
                )
            )
            cursor_frame = beat_end_frame
            pending_j_cut_ms = 0
            prev_atom_type = beat.atom_type
            prev_end_src_file = seg.source_file
            prev_end_src_ms = seg.src_out_ms

    total_ms = frames_to_ms(cursor_frame, fps)
    orig_ratio = round(orig_frames_total / max(1, cursor_frame), 3)

    # Resolve BGM mood spans from beat IDs to exact timeline ms
    beat_by_id = {b.id: b for b in resolved_beats}
    bgm_spans: list[dict] = []
    for plan in sheet.bgm_plan:
        b_start = beat_by_id.get(plan.start_beat)
        b_end = beat_by_id.get(plan.end_beat)
        if b_start and b_end and b_end.tl_end_ms > b_start.tl_start_ms:
            bgm_spans.append(
                {
                    "mood": plan.mood,
                    "track_hint": plan.track_hint,
                    "local_audio_path": plan.local_audio_path,
                    "tl_start_ms": b_start.tl_start_ms,
                    "tl_end_ms": b_end.tl_end_ms,
                }
            )

    return ResolvedTimeline(
        project_id=sheet.project_id,
        series_slug=sheet.series_slug,
        season=sheet.season,
        part_number=sheet.part_number,
        style_id=sheet.style_id,
        audio_mode=tts_adapter.mode,
        fps=fps,
        resolution=sheet.resolution,
        total_duration_ms=total_ms,
        total_frames=cursor_frame,
        hardsub_mask_mode=sheet.hardsub_mask_mode,
        hardsub_roi_norm=sheet.hardsub_roi_norm,
        original_audio_ratio=orig_ratio,
        beats=resolved_beats,
        video_segments=video_segments,
        subtitle_events=subtitle_events,
        overlay_events=overlay_events,
        bgm_spans=bgm_spans,
    )


def export_narration_script_md(timeline: ResolvedTimeline, out_path: str | Path) -> Path:
    """Export a clean, reviewer-friendly narration & clip script (narration_script.md)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    badge_map = {
        "NARRATION": "🗣️ 说书旁白",
        "ORIGINAL_DIALOGUE": "🎬 原声对白",
        "SILENT_TENSION_CLIP": "🤫 静默悬疑留白",
        "SHOW_OST_TAKEOVER": "🎵 原剧神曲接管",
    }

    segs_by_beat: dict[str, list[ResolvedVideoSegment]] = {}
    for sg in timeline.video_segments:
        segs_by_beat.setdefault(sg.beat_id, []).append(sg)

    ovs_by_beat: dict[str, list[ResolvedOverlayEvent]] = {}
    for ov in timeline.overlay_events:
        ovs_by_beat.setdefault(ov.beat_id, []).append(ov)

    lines = [
        f"# 解说台本与分镜执行单：{timeline.project_id}",
        "",
        f"- **音频模式**：`{timeline.audio_mode}`",
        f"- **总时长**：`{_fmt_mmss(timeline.total_duration_ms)}`（`{timeline.total_frames}` 帧 @ `{timeline.fps} fps`）",
        f"- **原声/留白/神曲占比**：**`{timeline.original_audio_ratio * 100:.1f}%`**",
        f"- **硬字幕遮罩策略**：`{timeline.hardsub_mask_mode}`",
        "",
        "---",
        "",
    ]

    current_act = None
    for b in timeline.beats:
        if b.act != current_act:
            current_act = b.act
            lines.append(f"## 幕次：`{current_act}`")
            lines.append("")

        badge = badge_map.get(b.atom_type, b.atom_type)
        dur_s = (b.tl_end_ms - b.tl_start_ms) / 1000.0
        jcut_note = f" · `J-Cut {b.j_cut_ms}ms`" if b.j_cut_ms < 0 else ""
        trans_note = (
            f" · 转场 `{b.transition_out.type}`"
            if b.transition_out.type != "HARD_CUT"
            else ""
        )
        lines.append(
            f"### `{b.id}` | `{_fmt_mmss(b.tl_start_ms)} – {_fmt_mmss(b.tl_end_ms)}` ({dur_s:.1f}s) | {badge}{jcut_note}{trans_note}"
        )

        if b.narration_text:
            lines.append(f"> {b.narration_text}")
            lines.append("")

        for sg in segs_by_beat.get(b.id, []):
            kw_tag = f" [卡点: `{sg.trigger_word}`]" if sg.trigger_word else ""
            src_name = Path(sg.source_file).name
            sync_subs = [
                se.text
                for se in timeline.subtitle_events
                if se.beat_id == b.id
                and (min(sg.tl_end_ms, se.tl_end_ms) - max(sg.tl_start_ms, se.tl_start_ms)) >= 350
            ]
            sync_note = f" → 同期旁白：「{' / '.join(sync_subs)}」" if sync_subs else ""
            lines.append(
                f"- 画面 (`{_fmt_mmss(sg.tl_start_ms)}–{_fmt_mmss(sg.tl_end_ms)}`)：`{src_name}` `{_fmt_mmss(sg.src_in_ms)}–{_fmt_mmss(sg.src_out_ms)}`{kw_tag}{sync_note}"
            )

        for ov_ev in ovs_by_beat.get(b.id, []):
            ov = ov_ev.overlay
            lines.append(
                f"- 屏幕注解：`[{ov.overlay_type}]` **{ov.text}** (`{_fmt_mmss(ov_ev.tl_start_ms)}–{_fmt_mmss(ov_ev.tl_end_ms)}`, 坐标 `{ov.anchor_norm}`)"
            )

        if b.notes:
            lines.append(f"- 导演备注：{b.notes}")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out

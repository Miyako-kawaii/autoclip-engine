"""Deterministic narration-to-visual synchronization auditor for NARRATION beats."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from autoclip.timeline.models import BeatSheet
from autoclip.timeline.snapper import ResolvedTimeline


class SyncAuditIssue(BaseModel):
    severity: Literal["warning", "error"]
    code: str
    beat_id: str
    segment_id: str = ""
    tl_ms: int = 0
    message: str


def audit_narration_visual_sync(
    sheet: BeatSheet,
    timeline: ResolvedTimeline,
    *,
    max_single_shot_multi_sentence_ms: int = 12500,
    min_comfortable_speed: float = 0.72,
) -> list[SyncAuditIssue]:
    """Detect stale-scene carryover, missing intermediate scene cuts, or unmatched trigger_words."""
    issues: list[SyncAuditIssue] = []
    sheet_beats = {b.id: b for b in sheet.beats}

    segs_by_beat: dict[str, list] = {}
    for seg in timeline.video_segments:
        segs_by_beat.setdefault(seg.beat_id, []).append(seg)

    subs_by_beat: dict[str, list] = {}
    for sub in timeline.subtitle_events:
        subs_by_beat.setdefault(sub.beat_id, []).append(sub)

    for b in timeline.beats:
        if b.atom_type != "NARRATION":
            continue
        src_beat = sheet_beats.get(b.id)
        segs = segs_by_beat.get(b.id, [])
        subs = subs_by_beat.get(b.id, [])

        # 1. Verify every non-empty trigger_word actually exists in narration_text
        if src_beat is not None:
            for idx, cut in enumerate(src_beat.keyword_cuts):
                if idx > 0 and cut.trigger_word and cut.trigger_word not in src_beat.narration_text:
                    issues.append(
                        SyncAuditIssue(
                            severity="error",
                            code="TRIGGER_WORD_NOT_FOUND",
                            beat_id=b.id,
                            tl_ms=b.tl_start_ms,
                            message=(
                                f"keyword_cuts[{idx}] trigger_word={cut.trigger_word!r} "
                                f"not found in narration_text; cut timing fell back to estimate."
                            ),
                        )
                    )

        # 2. Check each resolved segment for heavy slow-motion or overly long multi-sentence hold
        for seg_idx, seg in enumerate(segs):
            seg_dur = seg.tl_end_ms - seg.tl_start_ms
            if seg.speed < min_comfortable_speed:
                issues.append(
                    SyncAuditIssue(
                        severity="warning",
                        code="HEAVY_SLOWDOWN_SHORT_CLIP",
                        beat_id=b.id,
                        segment_id=seg.segment_id,
                        tl_ms=seg.tl_start_ms,
                        message=(
                            f"{seg.segment_id} slowed to {seg.speed:.2f}x "
                            f"(source {(seg.src_out_ms - seg.src_in_ms)/1000:.1f}s stretched over "
                            f"{seg_dur/1000:.1f}s narration). Extend clip or add a cut."
                        ),
                    )
                )

            # Collect subtitles overlapping this segment by >= 400ms
            overlapping = [
                s
                for s in subs
                if (min(seg.tl_end_ms, s.tl_end_ms) - max(seg.tl_start_ms, s.tl_start_ms)) >= 400
            ]
            joined = " ".join(s.text for s in overlapping)
            # Estimate sentence breaks inside narration covered by this single shot
            if seg_dur > max_single_shot_multi_sentence_ms and len(overlapping) >= 4:
                issues.append(
                    SyncAuditIssue(
                        severity="warning",
                        code="OVERLONG_MULTI_CLAUSE_SHOT",
                        beat_id=b.id,
                        segment_id=seg.segment_id,
                        tl_ms=seg.tl_start_ms,
                        message=(
                            f"{seg.segment_id} holds one shot for {seg_dur/1000:.1f}s across "
                            f"{len(overlapping)} subtitle lines ({joined[:48]}...). "
                            f"Verify no topic change occurs mid-shot."
                        ),
                    )
                )

            # 3. Check stale-scene carryover: if the NEXT cut jumps to a different scene,
            # verify the current shot doesn't linger > 1.8s after a strong sentence end inside narration_text!
            if seg_idx + 1 < len(segs) and src_beat is not None:
                nxt = segs[seg_idx + 1]
                is_jump = (
                    nxt.source_file != seg.source_file
                    or nxt.src_in_ms < seg.src_in_ms
                    or abs(nxt.src_in_ms - seg.src_out_ms) > 5000
                )
                if is_jump and overlapping:
                    # Check if a subtitle line ending with sentence-terminal punctuation in narration_text
                    # finished >= 1800ms BEFORE seg.tl_end_ms while still holding this old scene!
                    raw_text = src_beat.narration_text
                    for s in overlapping[:-1]:
                        clean_s = re.sub(r"\s+", "", s.text)
                        pos = raw_text.find(clean_s)
                        ends_sentence = clean_s.endswith(("。", "！", "？", "!", "?"))
                        if not ends_sentence and pos != -1:
                            after_idx = pos + len(clean_s)
                            if after_idx < len(raw_text) and raw_text[after_idx] in "。！？!?":
                                ends_sentence = True
                        if ends_sentence:
                            linger_ms = seg.tl_end_ms - s.tl_end_ms
                            if linger_ms >= 1800:
                                issues.append(
                                    SyncAuditIssue(
                                        severity="warning",
                                        code="STALE_SCENE_CARRYOVER",
                                        beat_id=b.id,
                                        segment_id=seg.segment_id,
                                        tl_ms=s.tl_end_ms,
                                        message=(
                                            f"{seg.segment_id} lingers {linger_ms/1000:.1f}s past "
                                            f"sentence end ('{s.text}') before jumping to {nxt.segment_id}. "
                                            f"Set trigger_word to the new sentence onset."
                                        ),
                                    )
                                )
                                break

    return issues

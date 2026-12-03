"""Four-tier visual overlay & subtitle ASS renderer calibrated to benchmark specimens."""

from __future__ import annotations

import platform
from pathlib import Path

from autoclip.timeline.snapper import ResolvedTimeline


def default_cjk_font_name() -> str:
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        return "Microsoft YaHei"
    if "darwin" in sys_name:
        return "PingFang SC"
    return "Noto Sans CJK SC"


def default_latin_font_name() -> str:
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        return "Segoe UI"
    if "darwin" in sys_name:
        return "Helvetica Neue"
    return "DejaVu Sans"


def _timeline_has_cjk(timeline: ResolvedTimeline) -> bool:
    texts = [s.text for s in timeline.subtitle_events] + [o.overlay.text for o in timeline.overlay_events]
    return any("\u4e00" <= ch <= "\u9fff" for txt in texts for ch in txt)


def hex_rgb_to_ass_bgr(hex_color: str, alpha_hex: str = "00") -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR format."""
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return f"&H{alpha_hex}FFFFFF"
    rr, gg, bb = c[0:2], c[2:4], c[4:6]
    return f"&H{alpha_hex}{bb.upper()}{gg.upper()}{rr.upper()}"


def ms_to_ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    hours = ms // 3_600_000
    rem = ms % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    seconds = rem // 1000
    centis = (rem % 1000) // 10
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def format_vertical_ass_text(text: str) -> str:
    """Stack characters vertically (e.g. '丹弗' -> '丹\\N弗') matching Ep2 rooftop side callouts."""
    chars = [ch for ch in text.strip() if not ch.isspace()]
    return r"\N".join(_escape_ass_text(ch) for ch in chars)


def build_ass_subtitles(
    timeline: ResolvedTimeline,
    out_ass_path: str | Path,
    *,
    font_name: str | None = None,
) -> Path:
    """Render all narration/dialogue subtitles and 4-tier visual overlays into a single .ass file."""
    out = Path(out_ass_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = timeline.resolution
    scale = h / 1080.0
    is_cjk = _timeline_has_cjk(timeline)
    font = font_name or (default_cjk_font_name() if is_cjk else default_latin_font_name())

    # Align narration vertical margin cleanly with hardsub ROI if present
    if timeline.hardsub_roi_norm is not None and timeline.hardsub_mask_mode != "NONE":
        _, _, roi_y1, roi_y2 = timeline.hardsub_roi_norm
        roi_center_y = (roi_y1 + roi_y2) / 2.0
        main_margin_v = max(18, int(round((1.0 - roi_center_y) * h - 22 * scale)))
    else:
        main_margin_v = max(24, int(round(56 * scale)))

    sz_narr = max(20, int(round(54 * scale)))
    sz_dial = max(18, int(round(50 * scale)))
    sz_t1 = max(16, int(round(42 * scale)))
    sz_t2_red = max(18, int(round(46 * scale)))
    sz_t2_cyan = max(18, int(round(44 * scale)))
    sz_t3_note = max(14, int(round(sz_narr * 0.56)))
    sz_t4_char = max(20, int(round(52 * scale)))
    sz_t4_flash = max(26, int(round(74 * scale)))

    outline_std = round(max(1.5, 3.0 * scale), 1)
    outline_thin = round(max(1.2, 2.5 * scale), 1)
    outline_ruby = round(max(1.0, 2.0 * scale), 1)

    c_white = hex_rgb_to_ass_bgr("#FFFFFF")
    c_warm = hex_rgb_to_ass_bgr("#F5F5F0")
    c_ruby = hex_rgb_to_ass_bgr("#ECECE4")
    c_black = hex_rgb_to_ass_bgr("#000000")
    c_shadow = hex_rgb_to_ass_bgr("#000000", alpha_hex="66")
    c_red = hex_rgb_to_ass_bgr("#E53935")
    c_cyan = hex_rgb_to_ass_bgr("#4FC3F7")

    header_lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: MainNarration,{font},{sz_narr},{c_white},{c_white},{c_black},{c_shadow},-1,0,0,0,100,100,1,0,1,{outline_std},1,2,40,40,{main_margin_v},1",
        f"Style: MainDialogue,{font},{sz_dial},{c_warm},{c_warm},{c_black},{c_shadow},-1,0,0,0,100,100,1,0,1,{outline_std},1,2,40,40,{main_margin_v},1",
        f"Style: Tier1TopContext,{font},{sz_t1},{c_white},{c_white},{c_black},{c_shadow},-1,0,0,0,100,100,1,0,1,{outline_thin},1,8,40,40,36,1",
        f"Style: Tier2TimeLoc,{font},{sz_t2_red},{c_red},{c_red},{c_black},{c_shadow},-1,0,0,0,100,100,1,0,1,{outline_std},1,2,40,40,140,1",
        f"Style: Tier2ScreenUI,{font},{sz_t2_cyan},{c_cyan},{c_cyan},{c_black},{c_shadow},-1,0,0,0,100,100,1,0,1,{outline_thin},1,2,40,40,140,1",
        f"Style: Tier3InlineNote,{font},{sz_t3_note},{c_ruby},{c_ruby},{c_black},{c_shadow},0,0,0,0,100,100,0,0,1,{outline_ruby},1,2,20,20,20,1",
        f"Style: Tier4CharCallout,{font},{sz_t4_char},{c_white},{c_white},{c_black},{c_shadow},-1,0,0,0,100,100,0,0,1,{outline_std},1,5,20,20,20,1",
        f"Style: Tier4Flashback,{font},{sz_t4_flash},{c_white},{c_white},{c_black},{c_shadow},-1,0,0,0,100,100,6,0,1,{outline_std},2,5,20,20,20,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []

    # 1. Main subtitles (Layer 0)
    for sub in timeline.subtitle_events:
        style = "MainNarration" if sub.kind == "narration" else "MainDialogue"
        st = ms_to_ass_time(sub.tl_start_ms)
        et = ms_to_ass_time(sub.tl_end_ms)
        txt = _escape_ass_text(sub.text)
        events.append(f"Dialogue: 0,{st},{et},{style},,0,0,0,,{txt}")

    # 2. Four-tier visual overlays (Layer 2+)
    for ov_ev in timeline.overlay_events:
        ov = ov_ev.overlay
        st = ms_to_ass_time(ov_ev.tl_start_ms)
        et = ms_to_ass_time(ov_ev.tl_end_ms)
        px = int(round(ov.anchor_norm[0] * w))
        py = int(round(ov.anchor_norm[1] * h))

        color_override = f"\\c{hex_rgb_to_ass_bgr(ov.color_hex)}" if ov.color_hex else ""

        if ov.overlay_type == "TOP_CONTEXT_NOTE":
            txt = _escape_ass_text(ov.text)
            events.append(
                f"Dialogue: 2,{st},{et},Tier1TopContext,,0,0,0,,{{\\an8\\pos({px},{py})\\fad(150,150){color_override}}}{txt}"
            )
        elif ov.overlay_type == "TIME_LOCATION_STAMP":
            txt = _escape_ass_text(ov.text)
            events.append(
                f"Dialogue: 2,{st},{et},Tier2TimeLoc,,0,0,0,,{{\\an2\\pos({px},{py})\\fad(120,120){color_override}}}{txt}"
            )
        elif ov.overlay_type == "SCREEN_UI_TRANSLATION":
            txt = _escape_ass_text(ov.text)
            events.append(
                f"Dialogue: 2,{st},{et},Tier2ScreenUI,,0,0,0,,{{\\an2\\pos({px},{py})\\fad(100,100){color_override}}}{txt}"
            )
        elif ov.overlay_type == "CHARACTER_SIDE_CALLOUT":
            txt = (
                format_vertical_ass_text(ov.text)
                if ov.orientation == "vertical"
                else _escape_ass_text(ov.text)
            )
            events.append(
                f"Dialogue: 3,{st},{et},Tier4CharCallout,,0,0,0,,{{\\an5\\pos({px},{py})\\fad(180,180){color_override}}}{txt}"
            )
        elif ov.overlay_type == "FLASHBACK_CENTER_STAMP":
            txt = _escape_ass_text(ov.text)
            events.append(
                f"Dialogue: 3,{st},{et},Tier4Flashback,,0,0,0,,{{\\an5\\pos({px},{py})\\fad(120,180){color_override}}}{txt}"
            )
        elif ov.overlay_type == "INLINE_SUBTITLE_NOTE":
            # Ruby-style smaller superscript hovering directly above target_term in the main subtitle line!
            # NEVER splits the main spoken sentence inline.
            def _char_px(ch: str) -> float:
                if ord(ch) < 128:
                    if ch in "ilftjI1 .,;:'!|":
                        return sz_narr * 0.28 + 1.0
                    if ch in "mwMW@":
                        return sz_narr * 0.72 + 1.0
                    return sz_narr * 0.48 + 1.0
                return float(sz_narr) + 1.0

            ruby_y = max(
                int(round(0.70 * h)),
                h - main_margin_v - int(round(sz_narr * 1.12)) - max(4, int(round(6 * scale))),
            )
            ruby_x = px
            use_st, use_et = st, et

            if ov.target_term:
                matched_sub = next(
                    (
                        sub
                        for sub in timeline.subtitle_events
                        if sub.beat_id == ov_ev.beat_id and ov.target_term in sub.text
                    ),
                    None,
                )
                if matched_sub is not None:
                    use_st = ms_to_ass_time(matched_sub.tl_start_ms)
                    use_et = ms_to_ass_time(matched_sub.tl_end_ms)
                    total_w = sum(_char_px(c) for c in matched_sub.text)
                    idx = matched_sub.text.find(ov.target_term)
                    prefix_w = sum(_char_px(c) for c in matched_sub.text[:idx])
                    term_w = sum(_char_px(c) for c in ov.target_term)
                    raw_x = (w / 2.0 - total_w / 2.0) + prefix_w + (term_w / 2.0)
                    ruby_x = max(int(round(0.14 * w)), min(int(round(0.86 * w)), int(round(raw_x))))

            txt = _escape_ass_text(ov.text)
            events.append(
                f"Dialogue: 2,{use_st},{use_et},Tier3InlineNote,,0,0,0,,{{\\an2\\pos({ruby_x},{ruby_y}){color_override}}}{txt}"
            )

    out.write_text("\n".join(header_lines + events) + "\n", encoding="utf-8-sig")
    return out

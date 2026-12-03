"""Pre-render keyframe visual self-audit gate: composite preview boards for VLM occlusion/placement check."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel, Field

from autoclip.config import get_ffmpeg_bin, run_subprocess
from autoclip.timeline.snapper import ResolvedTimeline


class AuditFrameItem(BaseModel):
    audit_index: int
    beat_id: str
    kind: str
    text: str
    anchor_norm: tuple[float, float]
    source_file: str
    source_ms: int
    board_path: str


class VisualAuditManifest(BaseModel):
    project_id: str
    board_paths: list[str] = Field(default_factory=list)
    sync_board_paths: list[str] = Field(default_factory=list)
    items: list[AuditFrameItem] = Field(default_factory=list)


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_stroked_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    anchor: str = "mm",
    stroke_width: int = 2,
) -> None:
    draw.text(
        xy,
        text,
        font=font,
        fill=fill,
        anchor=anchor,
        stroke_width=stroke_width,
        stroke_fill=(0, 0, 0),
    )


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return (255, 255, 255)
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def _apply_preview_hardsub_mask(
    im: Image.Image,
    mask_mode: str,
    roi_norm: tuple[float, float, float, float] | None,
) -> Image.Image:
    if mask_mode == "NONE" or roi_norm is None:
        return im
    w, h = im.size
    x1 = max(0, int(round(roi_norm[0] * w)))
    x2 = min(w, int(round(roi_norm[1] * w)))
    y1 = max(0, int(round(roi_norm[2] * h)))
    y2 = min(h, int(round(roi_norm[3] * h)))
    if x2 <= x1 or y2 <= y1:
        return im

    out = im.copy()
    if mask_mode == "BLACK_BAR_COVER":
        d = ImageDraw.Draw(out)
        d.rectangle([0, y1, w, h], fill=(0, 0, 0))
    else:
        region = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=9))
        dark = Image.new("RGBA", region.size, (0, 0, 0, 125))
        blended = Image.alpha_composite(region.convert("RGBA"), dark).convert("RGB")
        out.paste(blended, (x1, y1))
    return out


def render_visual_audit_boards(
    timeline: ResolvedTimeline,
    out_dir: str | Path,
    *,
    tile_w: int = 640,
    tile_h: int = 360,
    include_narration_mask_samples: int = 2,
) -> VisualAuditManifest:
    """Render 2x2 visual audit boards for all overlay beats (+ sample hard-sub mask beats)."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = get_ffmpeg_bin()

    # Collect audit targets: every Tier 1/2/4 overlay + sample NARRATION hardsub-masked frames
    targets: list[dict] = []
    for ov_ev in timeline.overlay_events:
        if ov_ev.overlay.overlay_type == "INLINE_SUBTITLE_NOTE":
            continue
        targets.append(
            {
                "beat_id": ov_ev.beat_id,
                "kind": ov_ev.overlay.overlay_type,
                "text": ov_ev.overlay.text,
                "orientation": ov_ev.overlay.orientation,
                "anchor_norm": ov_ev.overlay.anchor_norm,
                "color_hex": ov_ev.overlay.color_hex,
                "source_file": ov_ev.source_file,
                "source_ms": ov_ev.source_mid_ms,
                "apply_mask": False,
                "sample_sub": "",
            }
        )

    if timeline.hardsub_mask_mode != "NONE" and include_narration_mask_samples > 0:
        narr_segs = [s for s in timeline.video_segments if s.apply_hardsub_mask]
        sub_by_beat = {}
        for se in timeline.subtitle_events:
            sub_by_beat.setdefault(se.beat_id, se.text)
        for seg in narr_segs[:include_narration_mask_samples]:
            targets.append(
                {
                    "beat_id": seg.beat_id,
                    "kind": "HARDSUB_MASK_CHECK",
                    "text": sub_by_beat.get(seg.beat_id, "示例解说旁白字幕位置核验"),
                    "orientation": "horizontal",
                    "anchor_norm": (0.50, 0.90),
                    "color_hex": "#FFFFFF",
                    "source_file": seg.source_file,
                    "source_ms": (seg.src_in_ms + seg.src_out_ms) // 2,
                    "apply_mask": True,
                    "sample_sub": sub_by_beat.get(seg.beat_id, ""),
                }
            )

    if not targets:
        manifest = VisualAuditManifest(project_id=timeline.project_id)
        (odir / "audit_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    scale = tile_h / 1080.0
    f_hdr = _load_cjk_font(14)
    f_std = _load_cjk_font(max(14, int(round(48 * scale))))
    f_t1 = _load_cjk_font(max(13, int(round(42 * scale))))
    f_flash = _load_cjk_font(max(18, int(round(72 * scale))))

    rendered_tiles: list[tuple[dict, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="autoclip_audit_") as tmpdir:
        for i, tgt in enumerate(targets):
            img_p = Path(tmpdir) / f"a_{i:04d}.jpg"
            proc = run_subprocess(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{tgt['source_ms'] / 1000.0:.3f}",
                    "-i",
                    str(tgt["source_file"]),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
                    f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black",
                    "-q:v",
                    "2",
                    str(img_p),
                ],
                check=False,
            )
            if proc.returncode != 0 or not img_p.exists():
                continue

            with Image.open(img_p) as raw_im:
                tile = raw_im.convert("RGB")

            if tgt["apply_mask"]:
                tile = _apply_preview_hardsub_mask(
                    tile, timeline.hardsub_mask_mode, timeline.hardsub_roi_norm
                )

            draw = ImageDraw.Draw(tile)
            # Draw subtle dashed safe-zone line at bottom 18% so auditor spots subtitle collisions instantly
            safe_y = int(round(tile_h * 0.82))
            draw.line([(0, safe_y), (tile_w, safe_y)], fill=(255, 220, 80), width=1)

            px = tgt["anchor_norm"][0] * tile_w
            py = tgt["anchor_norm"][1] * tile_h
            kind = tgt["kind"]
            txt = tgt["text"]

            if kind == "CHARACTER_SIDE_CALLOUT":
                fill = _hex_to_rgb(tgt["color_hex"] or "#FFFFFF")
                if tgt["orientation"] == "vertical":
                    chars = [c for c in txt if not c.isspace()]
                    line_step = max(18, int(round(56 * scale)))
                    start_y = py - ((len(chars) - 1) * line_step) / 2.0
                    for ci, ch in enumerate(chars):
                        _draw_stroked_text(draw, (px, start_y + ci * line_step), ch, f_std, fill, anchor="mm")
                else:
                    _draw_stroked_text(draw, (px, py), txt, f_std, fill, anchor="mm")
            elif kind == "TIME_LOCATION_STAMP":
                fill = _hex_to_rgb(tgt["color_hex"] or "#E53935")
                _draw_stroked_text(draw, (px, py), txt, f_std, fill, anchor="mb")
            elif kind == "SCREEN_UI_TRANSLATION":
                fill = _hex_to_rgb(tgt["color_hex"] or "#4FC3F7")
                _draw_stroked_text(draw, (px, py), txt, f_std, fill, anchor="mb")
            elif kind == "TOP_CONTEXT_NOTE":
                fill = _hex_to_rgb(tgt["color_hex"] or "#FFFFFF")
                _draw_stroked_text(draw, (px, max(26, py)), txt, f_t1, fill, anchor="mt")
            elif kind == "FLASHBACK_CENTER_STAMP":
                fill = _hex_to_rgb(tgt["color_hex"] or "#FFFFFF")
                _draw_stroked_text(draw, (px, py), txt, f_flash, fill, anchor="mm")
            elif kind == "HARDSUB_MASK_CHECK":
                _draw_stroked_text(draw, (px, py), txt, f_std, (255, 255, 255), anchor="mm")

            # Compact header badge (top-left, doesn't block top-center annotation)
            hdr = f"#{i:02d} {tgt['beat_id']} [{kind}] ({tgt['anchor_norm'][0]:.2f},{tgt['anchor_norm'][1]:.2f})"
            draw.rectangle([0, 0, min(tile_w, 420), 22], fill=(0, 0, 0))
            draw.text((6, 3), hdr, fill=(130, 255, 160), font=f_hdr)

            rendered_tiles.append((tgt, tile))

    # Stitch 2x2 high-res boards
    board_paths: list[str] = []
    audit_items: list[AuditFrameItem] = []
    pad = 8
    cols, rows = 2, 2
    per_board = cols * rows
    bw = cols * tile_w + (cols + 1) * pad
    bh = rows * tile_h + (rows + 1) * pad

    for b_start in range(0, len(rendered_tiles), per_board):
        batch = rendered_tiles[b_start : b_start + per_board]
        b_no = b_start // per_board
        board = Image.new("RGB", (bw, bh), (20, 20, 24))
        out_jpg = odir / f"audit_board_{b_no:03d}.jpg"

        for local_i, (tgt, tile_im) in enumerate(batch):
            r = local_i // cols
            c = local_i % cols
            ox = pad + c * (tile_w + pad)
            oy = pad + r * (tile_h + pad)
            board.paste(tile_im, (ox, oy))
            audit_items.append(
                AuditFrameItem(
                    audit_index=b_start + local_i,
                    beat_id=tgt["beat_id"],
                    kind=tgt["kind"],
                    text=tgt["text"],
                    anchor_norm=tgt["anchor_norm"],
                    source_file=tgt["source_file"],
                    source_ms=tgt["source_ms"],
                    board_path=str(out_jpg.resolve()),
                )
            )

        board.save(out_jpg, format="JPEG", quality=90)
        board_paths.append(str(out_jpg.resolve()))

    # Also build Narration-Visual Sync Boards (sync_board_*.jpg):
    # Each tile shows a NARRATION segment's midpoint frame + the EXACT spoken narration lines during that shot!
    sync_board_paths: list[str] = []
    narr_segs = [s for s in timeline.video_segments if s.atom_type == "NARRATION"]
    if narr_segs:
        sync_tiles: list[Image.Image] = []
        f_sync_hdr = _load_cjk_font(14)
        f_sync_sub = _load_cjk_font(15)
        with tempfile.TemporaryDirectory(prefix="autoclip_sync_audit_") as tmpdir:
            for seg in narr_segs:
                mid_src_ms = (seg.src_in_ms + seg.src_out_ms) // 2
                img_p = Path(tmpdir) / f"{seg.segment_id}.jpg"
                proc = run_subprocess(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{mid_src_ms / 1000.0:.3f}",
                        "-i",
                        str(seg.source_file),
                        "-frames:v",
                        "1",
                        "-vf",
                        f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
                        f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black",
                        "-q:v",
                        "2",
                        str(img_p),
                    ],
                    check=False,
                )
                if proc.returncode != 0 or not img_p.exists():
                    continue
                with Image.open(img_p) as raw_im:
                    tile = raw_im.convert("RGB")
                draw = ImageDraw.Draw(tile)
                # Top timing bar
                t_s = seg.tl_start_ms / 1000.0
                t_e = seg.tl_end_ms / 1000.0
                hdr = (
                    f"{seg.beat_id} {seg.segment_id} "
                    f"[{int(t_s//60):02d}:{t_s%60:04.1f}-{int(t_e//60):02d}:{t_e%60:04.1f}] "
                    f"src={seg.src_in_ms//1000}s..{seg.src_out_ms//1000}s"
                )
                draw.rectangle([0, 0, tile_w, 24], fill=(0, 0, 0))
                draw.text((6, 4), hdr, fill=(130, 255, 160), font=f_sync_hdr)

                # Bottom spoken-text bar: exact narration subtitles active during this shot
                active_subs = [
                    se.text
                    for se in timeline.subtitle_events
                    if se.beat_id == seg.beat_id
                    and (min(seg.tl_end_ms, se.tl_end_ms) - max(seg.tl_start_ms, se.tl_start_ms)) >= 350
                ]
                joined = " | ".join(active_subs) if active_subs else "(无旁白字幕)"
                line1 = joined[:36]
                line2 = joined[36:72] + ("…" if len(joined) > 72 else "")
                bar_h = 46 if line2 else 26
                draw.rectangle([0, tile_h - bar_h, tile_w, tile_h], fill=(10, 12, 18))
                draw.text((8, tile_h - bar_h + 4), line1, fill=(255, 245, 160), font=f_sync_sub)
                if line2:
                    draw.text((8, tile_h - bar_h + 24), line2, fill=(235, 235, 235), font=f_sync_sub)
                sync_tiles.append(tile)

        for b_start in range(0, len(sync_tiles), per_board):
            batch = sync_tiles[b_start : b_start + per_board]
            b_no = b_start // per_board
            board = Image.new("RGB", (bw, bh), (20, 20, 24))
            out_jpg = odir / f"sync_board_{b_no:03d}.jpg"
            for local_i, tile_im in enumerate(batch):
                r = local_i // cols
                c = local_i % cols
                board.paste(tile_im, (pad + c * (tile_w + pad), pad + r * (tile_h + pad)))
            board.save(out_jpg, format="JPEG", quality=88)
            sync_board_paths.append(str(out_jpg.resolve()))

    manifest = VisualAuditManifest(
        project_id=timeline.project_id,
        board_paths=board_paths,
        sync_board_paths=sync_board_paths,
        items=audit_items,
    )
    (odir / "audit_manifest.json").write_text(
        json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest

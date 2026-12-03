"""Obsidian Markdown + YAML frontmatter persistence for the 3-tier dual-ledger Vault."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autoclip.vault.schema import (
    AudienceState,
    CharacterEntry,
    EpisodeTruth,
    ForeshadowEntry,
    LockedFact,
    SeasonRecapCapsule,
    SeriesMeta,
)


def _dump_obsidian_md(frontmatter: dict[str, Any], body: str) -> str:
    fm_yaml = yaml.safe_dump(
        frontmatter,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    ).strip()
    return f"---\n{fm_yaml}\n---\n\n{body.strip()}\n"


def _load_obsidian_md(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_text(encoding="utf-8")
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---\n", 4)
        if end_idx != -1:
            fm_text = raw[4:end_idx]
            body = raw[end_idx + 5 :]
            data = yaml.safe_load(fm_text) or {}
            return data, body.strip()
    return {}, raw.strip()


def _ms_fmt(ms: int) -> str:
    sec = ms / 1000.0
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


class VaultManager:
    """Manages an Obsidian-compatible 3-tier dual-ledger Vault on local disk."""

    def __init__(self, vault_root: str | Path) -> None:
        self.root = Path(vault_root).resolve()

    @property
    def series_dir(self) -> Path:
        return self.root / "00_Series"

    def season_dir(self, season: int) -> Path:
        return self.root / f"S{season:02d}"

    def ensure_season_dirs(self, season: int) -> Path:
        sdir = self.season_dir(season)
        (sdir / "truth").mkdir(parents=True, exist_ok=True)
        (sdir / "audience_state").mkdir(parents=True, exist_ok=True)
        return sdir

    def init_series(self, meta: SeriesMeta) -> Path:
        """Initialize the Obsidian directory tree and starter ledger Markdown files."""
        self.series_dir.mkdir(parents=True, exist_ok=True)
        for s in meta.seasons:
            self.ensure_season_dirs(s)

        meta_body = (
            f"# {meta.title_zh} ({meta.title_original or meta.series_slug})\n\n"
            f"- **原语**：`{meta.original_language}`\n"
            f"- **片源版本说明**：{meta.edition_note or '待补充'}\n"
            f"- **默认说书风格**：`{meta.style_id}`\n\n"
            "## 核心账本导航\n"
            "- [[characters|全局规范人物表（防译名漂移）]]\n"
            "- [[glossary_facts|硬事实锁表（防数字/设定矛盾）]]\n"
            "- [[foreshadowing_ledger|跨集/跨季伏笔台账]]\n"
        )
        (self.series_dir / "series_meta.md").write_text(
            _dump_obsidian_md(meta.model_dump(), meta_body), encoding="utf-8"
        )

        if not (self.series_dir / "characters.md").exists():
            self.save_characters([])
        if not (self.series_dir / "glossary_facts.md").exists():
            self.save_facts([])
        if not (self.series_dir / "foreshadowing_ledger.md").exists():
            self.save_foreshadowing([])

        return self.root

    def load_series_meta(self) -> SeriesMeta:
        fm, _ = _load_obsidian_md(self.series_dir / "series_meta.md")
        return SeriesMeta.model_validate(fm)

    # ---- Characters ----
    def save_characters(self, characters: list[CharacterEntry]) -> Path:
        lines = [
            "# 全局规范人物表（Canonical Characters）",
            "",
            "> [!IMPORTANT] 所有旁白与字幕严格锁定 `canonical_name`，禁止出现 `forbidden_variants` 中的同音漂移词。",
            "",
            "| ID | 规范译名 | 身份标签 | 状态 | 别名/真名（自动触发行内注解） | 禁止漂移词 | 外貌辨识点 |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in characters:
            aliases_txt = " / ".join(
                f"{a.text}({a.clarification_note})" if a.clarification_note else a.text
                for a in c.aliases
            ) or "—"
            forb_txt = " / ".join(c.forbidden_variants) or "—"
            tags_txt = "、".join(c.role_tags) or "—"
            lines.append(
                f"| `{c.id}` | **{c.canonical_name}** | {tags_txt} | `{c.status}` | "
                f"{aliases_txt} | {forb_txt} | {c.visual_signature or '—'} |"
            )

        out = self.series_dir / "characters.md"
        out.write_text(
            _dump_obsidian_md(
                {"characters": [c.model_dump() for c in characters]},
                "\n".join(lines),
            ),
            encoding="utf-8",
        )
        return out

    def load_characters(self) -> list[CharacterEntry]:
        path = self.series_dir / "characters.md"
        if not path.exists():
            return []
        fm, _ = _load_obsidian_md(path)
        return [CharacterEntry.model_validate(x) for x in fm.get("characters", [])]

    def upsert_characters(self, entries: list[CharacterEntry]) -> list[CharacterEntry]:
        existing = {c.id: c for c in self.load_characters()}
        for e in entries:
            existing[e.id] = e
        merged = list(existing.values())
        self.save_characters(merged)
        return merged

    # ---- Locked Facts ----
    def save_facts(self, facts: list[LockedFact]) -> Path:
        lines = [
            "# 硬事实锁表（Glossary & Locked Facts）",
            "",
            "| ID | 类别 | 规范事实值 | 禁止矛盾说法 | 首次揭晓期 | 说明 |",
            "|---|---|---|---|---|---|",
        ]
        for f in facts:
            forb = " / ".join(f.forbidden_contradictions) or "—"
            lines.append(
                f"| `{f.id}` | `{f.category}` | **{f.canonical_value}** | {forb} | 第 {f.revealed_in_part} 期 | {f.note or '—'} |"
            )
        out = self.series_dir / "glossary_facts.md"
        out.write_text(
            _dump_obsidian_md({"facts": [f.model_dump() for f in facts]}, "\n".join(lines)),
            encoding="utf-8",
        )
        return out

    def load_facts(self) -> list[LockedFact]:
        path = self.series_dir / "glossary_facts.md"
        if not path.exists():
            return []
        fm, _ = _load_obsidian_md(path)
        return [LockedFact.model_validate(x) for x in fm.get("facts", [])]

    def upsert_facts(self, facts: list[LockedFact]) -> list[LockedFact]:
        existing = {f.id: f for f in self.load_facts()}
        for f in facts:
            existing[f.id] = f
        merged = list(existing.values())
        self.save_facts(merged)
        return merged

    # ---- Foreshadowing Ledger ----
    def save_foreshadowing(self, items: list[ForeshadowEntry]) -> Path:
        lines = [
            "# 跨集/跨季伏笔台账（Foreshadowing Ledger）",
            "",
            "| ID | 伏笔内容 | 埋点集/期 | 回收集/期 | 状态 |",
            "|---|---|---|---|---|",
        ]
        for item in items:
            planted = f"{item.planted_in_ep or '—'} / P{item.planted_in_part or '?'}"
            payoff = f"{item.payoff_in_ep or '—'} / P{item.payoff_in_part or '?'}"
            lines.append(
                f"| `{item.id}` | {item.summary} | {planted} | {payoff} | `{item.status}` |"
            )
        out = self.series_dir / "foreshadowing_ledger.md"
        out.write_text(
            _dump_obsidian_md(
                {"foreshadowing": [i.model_dump() for i in items]},
                "\n".join(lines),
            ),
            encoding="utf-8",
        )
        return out

    def load_foreshadowing(self) -> list[ForeshadowEntry]:
        path = self.series_dir / "foreshadowing_ledger.md"
        if not path.exists():
            return []
        fm, _ = _load_obsidian_md(path)
        return [ForeshadowEntry.model_validate(x) for x in fm.get("foreshadowing", [])]

    # ---- Episode Truth Layer (Omniscient) ----
    def save_episode_truth(self, ep: EpisodeTruth) -> Path:
        sdir = self.ensure_season_dirs(ep.season)
        lines = [
            f"# {ep.episode_code} 故事真相库（Truth Layer）",
            "",
            "> [!WARNING] 本文档属于**上帝视角真相层**，编排解说词时严禁跨越 `audience_state` 提前剧透！",
            "",
            f"- **原片路径**：`{ep.source_file}`",
            f"- **时长**：`{_ms_fmt(ep.duration_ms)}` (`{ep.duration_ms} ms`)",
            f"- **字幕来源**：`{ep.subtitle_source_kind}` (`{ep.subtitle_srt_path or '无'}`)",
            f"- **硬字幕遮罩策略**：`{ep.hardsub_mask_mode}`",
            f"- **单句核心梗概**：{ep.one_line_logline or '待视觉精读补充'}",
            "",
            "## 剧情主线（Plot Threads）",
        ]
        if ep.plot_threads:
            for th in ep.plot_threads:
                lines.append(f"- {th}")
        else:
            lines.append("- 待补充")

        lines.extend(
            [
                "",
                "## 场景时间索引（Scenes）",
                "",
                "| ID | 时间段 | 地点 | 出场角色 | 推荐视听原子 | 遮面易混淆 | 情绪峰值 | 概要 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for sc in ep.scenes:
            chars = ", ".join(sc.characters_present) or "—"
            mask_flag = "⚠️ 是" if sc.is_masked_or_ambiguous else "否"
            lines.append(
                f"| `{sc.scene_id}` | `{_ms_fmt(sc.start_ms)}–{_ms_fmt(sc.end_ms)}` | {sc.location or '—'} | "
                f"{chars} | `{sc.candidate_atom}` | {mask_flag} | {sc.emotional_peak}/5 | {sc.summary or '—'} |"
            )

        out = sdir / "truth" / f"{ep.episode_code}_truth.md"
        out.write_text(_dump_obsidian_md(ep.model_dump(), "\n".join(lines)), encoding="utf-8")
        return out

    def load_episode_truth(self, season: int, episode: int) -> EpisodeTruth:
        code = f"S{season:02d}E{episode:02d}"
        path = self.season_dir(season) / "truth" / f"{code}_truth.md"
        fm, _ = _load_obsidian_md(path)
        return EpisodeTruth.model_validate(fm)

    # ---- Audience Knowledge State Layer ----
    def save_audience_state(self, state: AudienceState) -> Path:
        sdir = self.ensure_season_dirs(state.season)
        lines = [
            f"# 第 {state.season} 季 · 第 {state.part_number:02d} 期观众认知状态（Audience State）",
            "",
            f"- **已覆盖原剧集数**：{', '.join(state.covered_episodes) or '无'}",
            f"- **观众已认识角色数**：{len(state.known_character_ids)}",
            f"- **观众已知硬事实数**：{len(state.known_fact_ids)}",
            "",
            "## 待唤醒休眠设定（JIT Recall Queue）",
        ]
        for d in state.dormant_facts_to_recall or ["无"]:
            lines.append(f"- {d}")
        lines.append("")
        lines.append("## 未回收悬念钩子")
        for h in state.unresolved_hooks or ["无"]:
            lines.append(f"- {h}")
        lines.append("")
        lines.append("## 可复用高光回放素材库（Highlight Bank）")
        for clip in state.highlight_bank:
            lines.append(
                f"- `{clip.clip_id}` ({clip.source_file} `{_ms_fmt(clip.start_ms)}–{_ms_fmt(clip.end_ms)}`): {clip.description}"
            )

        out = sdir / "audience_state" / f"part_{state.part_number:02d}_state.md"
        out.write_text(_dump_obsidian_md(state.model_dump(), "\n".join(lines)), encoding="utf-8")
        return out

    def load_latest_audience_state(self, season: int) -> AudienceState | None:
        adir = self.season_dir(season) / "audience_state"
        if not adir.exists():
            return None
        files = sorted(adir.glob("part_*_state.md"))
        if not files:
            return None
        fm, _ = _load_obsidian_md(files[-1])
        return AudienceState.model_validate(fm)

    # ---- Season Recap Capsule ----
    def save_recap_capsule(self, capsule: SeasonRecapCapsule) -> Path:
        sdir = self.ensure_season_dirs(capsule.season)
        lines = [
            f"# S{capsule.season:02d} 季末记忆胶囊（Recap Capsule）",
            "",
            "## 核心剧情浓缩",
        ]
        for b in capsule.summary_bullets:
            lines.append(f"- {b}")
        lines.append("")
        lines.append("## 跨季新观众桥接提示")
        for n in capsule.new_viewer_bridge_notes:
            lines.append(f"- {n}")

        out = sdir / f"S{capsule.season:02d}_Recap_Capsule.md"
        out.write_text(_dump_obsidian_md(capsule.model_dump(), "\n".join(lines)), encoding="utf-8")
        return out

    def load_recap_capsule(self, season: int) -> SeasonRecapCapsule | None:
        path = self.season_dir(season) / f"S{season:02d}_Recap_Capsule.md"
        if not path.exists():
            return None
        fm, _ = _load_obsidian_md(path)
        return SeasonRecapCapsule.model_validate(fm)

    # ---- Lightweight Briefing Packet for Context Hygiene ----
    def build_context_briefing(self, season: int, target_part: int) -> dict[str, Any]:
        """Build a compact, token-efficient briefing for composing Part K without context bloat."""
        meta = self.load_series_meta()
        chars = self.load_characters()
        facts = self.load_facts()
        foreshadows = self.load_foreshadowing()
        prev_state = self.load_latest_audience_state(season)
        prev_capsule = self.load_recap_capsule(season - 1) if season > 1 else None

        return {
            "series": meta.model_dump(),
            "target_season": season,
            "target_part": target_part,
            "canonical_glossary": {
                c.id: {
                    "name": c.canonical_name,
                    "forbidden": c.forbidden_variants,
                    "aliases": [a.model_dump() for a in c.aliases],
                    "status": c.status,
                }
                for c in chars
            },
            "locked_facts": [
                {"id": f.id, "value": f.canonical_value, "revealed_in_part": f.revealed_in_part}
                for f in facts
            ],
            "active_foreshadowing": [
                f.model_dump() for f in foreshadows if f.status != "PAID_OFF"
            ],
            "previous_audience_state": prev_state.model_dump() if prev_state else None,
            "previous_season_capsule": prev_capsule.model_dump() if prev_capsule else None,
        }

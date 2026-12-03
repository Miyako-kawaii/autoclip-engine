# Auto-Clip Local Execution Engine (`autoclip-engine`)

### 官方完整编导 Skill 现已全平台正式上线（全部通过官方安全扫描）

| 平台 / 版本 | 计费方式 | 适用人群与特性 | 官方直达链接 |
| :--- | :--- | :--- | :--- |
| **支付宝 SkillPay（中文订阅版）** | `¥39.9 / 周`（支持免费试用） | 剧情片/悬疑剧/多集连载全套说书编导，兼容 WorkBuddy / QClaw / Claude Code / Codex / Antigravity | 👉 [支付宝 SkillPay 官方商品页](https://skillpay.alipay.com/skillpayshare?merchantId=2088642399007185&productId=P0806000215899057&openbridge_env=prod) |
| **腾讯 SkillHub Pay Skill（按次付费版）** | `¥6.90 / 单片` · `¥19.90 / 整季`（免包月） | 支付宝 AI 付 HTTP 402 按次结算，坐标 `@indiv-lapwing/autoclip-drama-director` | 👉 [腾讯 SkillHub 官方页面](https://skillhub.cn/skills/@indiv-lapwing/autoclip-drama-director) |
| **Agensi（Global English Edition）** | `$29.00` (One-time) | 100% English prompts & workflow for YouTube drama movie & TV recaps (MP4 + 4 isolated 48kHz WAV stems + CapCut draft) | 👉 [Agensi Official Listing](https://www.agensi.io/skills/auto-clip-drama-movie-tv-recap-editor-mp4-stems) |

100% 本地化的确定性影视媒体处理与工程渲染 CLI 引擎：**特别适配剧情片、院线电影、强叙事连续剧与剧情向动漫**，支持视频流探测、硬字幕 ROI 批量 OCR、双模视觉切片（原生视频分片 / 3×3 高清场景故事板）、三层双账本记忆库、四轨物理隔离母带混音（两遍线性 `-14 LUFS` + 原声→旁白四层影院级平滑过渡）以及 **FFmpeg MP4 + 剪映/CapCut 可编辑多轨草稿双轨导出**。

*English summary: 100% local deterministic video ingestion, hard-sub OCR, dual-ledger continuity Vault, cinema 4-track audio mixer (`-14 LUFS` with smooth dialogue-to-narration transitions), native English & CJK subtitle wrapping, and dual MP4 + CapCut/JianYing multi-track draft exporter — built for AI Agent film/series storytelling workflows. Get the complete English director skill on [Agensi](https://www.agensi.io/skills/auto-clip-drama-movie-tv-recap-editor-mp4-stems).*

---

## 片型定位与隐私边界

- **片型定位**：本引擎与配套说书编导工作流**更适配剧情片与强叙事作品**（高占比原声对白完整句保护、人物关系/伏笔账本、情绪分幕配乐与片尾一镜到底原曲接管）。
- **绝对本地隐私**：所有原始视频文件 **100% 在本机处理，绝不上传至任何远程服务器**。
- **开源边界**：本仓库（MIT 协议）仅包含本地确定性媒体与时间线渲染工具，不含商业编导方法论；如需开箱即用的完整剧情片说书编导大脑、整季零剧透分期策划与多套预设风格，请通过上方 **支付宝 SkillPay / 腾讯 SkillHub / Agensi** 官方页面获取。

---

## 快速安装（Windows / macOS / Linux，需 Python >= 3.10）

内嵌 `imageio-ffmpeg`（**免手动安装 FFmpeg**）、`rapidocr-onnxruntime`、`opencv-python-headless`、`jieba`、`edge-tts`。

### 方式 A：国内极速安装（Gitee + 清华源）

**Windows PowerShell：**
```powershell
python -m venv "$HOME\.autoclip-venv"
& "$HOME\.autoclip-venv\Scripts\python.exe" -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
& "$HOME\.autoclip-venv\Scripts\python.exe" -m pip install "git+https://gitee.com/miyako-kawaii/autoclip-engine.git@v1.0.1" -i https://pypi.tuna.tsinghua.edu.cn/simple
& "$HOME\.autoclip-venv\Scripts\autoclip.exe" doctor
```

**macOS / Linux：**
```bash
python3 -m venv "$HOME/.autoclip-venv"
"$HOME/.autoclip-venv/bin/python" -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
"$HOME/.autoclip-venv/bin/python" -m pip install "git+https://gitee.com/miyako-kawaii/autoclip-engine.git@v1.0.1" -i https://pypi.tuna.tsinghua.edu.cn/simple
"$HOME/.autoclip-venv/bin/autoclip" doctor
```

### 方式 B：免 Git 直装（GitHub Release 预编译包）

```bash
pip install "https://github.com/Miyako-kawaii/autoclip-engine/releases/download/v1.0.1/autoclip_engine-1.0.1-py3-none-any.whl"
autoclip doctor
```

---

## 核心 CLI 命令

```bash
# 0. 环境与外部 API 配置自检（绝不打印任何密钥原文）
autoclip doctor

# 1. 初始化剧集 / 电影记忆库 Vault
autoclip vault-init "<run_dir>/vault" \
  --slug "<series_slug>" --title-zh "<中文名>" --title-orig "<原名>" --lang en --seasons 1

# 2. 单集 / 电影入库（原生视频宿主用 --mode native；图文宿主用 --mode sheets）
autoclip ingest "<path_to_video>" \
  --vault "<run_dir>/vault" --season 1 --episode 1 --mode sheets --chunk-sec 180 --ocr-fps 1.5

# 3. 渲染前确定性审计与双自检图板（audit_board_*.jpg + sync_board_*.jpg + narration_script.md）
autoclip render "<run_dir>/beat_sheet.v1.json" \
  --out-dir "<run_dir>/out" --vault "<run_dir>/vault" \
  --subtitles "<subtitle_srt_or_ocr_json>" \
  --audio-mode preview_no_tts --audit-only

# 4. 完整双轨渲染交付（输出 MP4 -14 LUFS + 剪映可编辑多轨草稿 + narration_script.md）
autoclip render "<run_dir>/beat_sheet.v1.json" \
  --out-dir "<run_dir>/out" --vault "<run_dir>/vault" \
  --subtitles "<subtitle_srt_or_ocr_json>" \
  --audio-mode <preview_no_tts|edge_tts|doubao_tts> \
  --bgm-provider <auto|volc_audio_gen|synth>
```

---

## 可选外部音频环境变量（按需配置，默认免配置可用）

- `VOLC_TTS_API_KEY` / `VOLC_TTS_APPID` / `VOLC_TTS_RESOURCE_ID=seed-tts-2.0` / `VOLC_TTS_VOICE`（可选）：接入豆包语音引擎 API（`--audio-mode doubao_tts`）；
- `VOLC_AUDIO_GEN_ENABLE=1`（或显式 `--bgm-provider volc_audio_gen`）：启用火山引擎「音频生成 1.0」纯器乐电影配乐生成。

---

## 单元测试

```bash
pytest -v tests
```

## License

MIT License — see [LICENSE](LICENSE).

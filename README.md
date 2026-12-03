# Auto-Clip Local Execution Engine (`autoclip-engine`)

100% 本地化的确定性影视媒体处理与工程渲染 CLI 引擎：**特别适配剧情片、院线电影、强叙事连续剧与剧情向动漫**，支持视频流探测、硬字幕 ROI 批量 OCR、双模视觉切片（原生视频分片 / 3×3 高清场景故事板）、Obsidian 三层双账本 Vault、四轨物理隔离母带混音（两遍线性 `-14 LUFS` + 原声→旁白四层影院级平滑过渡）以及 **FFmpeg MP4 + 剪映/CapCut 可编辑多轨草稿双轨导出**。

> **片型定位**：本引擎与配套说书编导工作流**更适配剧情片与强叙事作品**（高占比原声对白完整句保护、人物关系/伏笔账本、情绪分幕配乐与片尾一镜到底原曲接管）。
>
> **隐私与边界声明**：
> - 所有原始视频文件 **100% 在本机处理，绝不上传至任何远程服务器**；
> - 本开源包仅包含本地确定性媒体与时间线渲染工具，不含任何商业叙事编导提示词或风格方法论；
> - 可选外部配音/配乐密钥仅从系统环境变量读取，绝不落盘。

---

## 安装方式（Windows / macOS / Linux，需 Python >= 3.10）

内嵌 `imageio-ffmpeg`（**免手动安装 FFmpeg**）、`rapidocr-onnxruntime`、`opencv-python-headless`、`jieba`、`edge-tts`。

### 1. 创建隔离虚拟环境并安装（推荐）

**Windows PowerShell：**
```powershell
python -m venv "$HOME\.autoclip-venv"
& "$HOME\.autoclip-venv\Scripts\python.exe" -m pip install -U pip
& "$HOME\.autoclip-venv\Scripts\python.exe" -m pip install . -i https://pypi.tuna.tsinghua.edu.cn/simple
& "$HOME\.autoclip-venv\Scripts\autoclip.exe" doctor
```

**macOS / Linux：**
```bash
python3 -m venv "$HOME/.autoclip-venv"
"$HOME/.autoclip-venv/bin/python" -m pip install -U pip
"$HOME/.autoclip-venv/bin/python" -m pip install . -i https://pypi.tuna.tsinghua.edu.cn/simple
"$HOME/.autoclip-venv/bin/autoclip" doctor
```

若从公开 Git 仓库远程安装，将上面命令中的 `.` 替换为 `git+<REPO_URL>` 即可（例如 Gitee / GitHub 仓库地址）。

---

## 核心 CLI 命令

```bash
# 0. 环境与外部 API 配置自检（不打印任何密钥原文）
autoclip doctor

# 1. 初始化剧集 / 电影 Obsidian Vault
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

## 可选外部音频环境变量（按需配置，默认 0 密钥可用）

- `VOLC_TTS_API_KEY` / `VOLC_TTS_APPID` / `VOLC_TTS_RESOURCE_ID=seed-tts-2.0`：启用 `--audio-mode doubao_tts` 豆包大模型配音；
- `VOLC_AUDIO_GEN_ENABLE=1`（或显式 `--bgm-provider volc_audio_gen`）：启用火山引擎「音频生成 1.0」（`seed-audio-1.0`）纯器乐电影配乐生成。

---

## 单元测试

```bash
pytest -v tests
```

## License

MIT License — see [LICENSE](LICENSE).

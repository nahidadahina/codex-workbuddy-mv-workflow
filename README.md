# Codex × WorkBuddy 水彩音乐 MV 工作流

作者：风间流序

WorkBuddy 把本地音源做成水彩歌词 MV，Codex 从同一个私有归档读取成片，分别核对抖音、小红书和 Bilibili 的投稿状态。两端独立调度，交接点是一首歌的成片、自检记录与清单。

| 环节 | 谁执行 | 交给下一步的内容 |
| --- | --- | --- |
| 选曲、分析副歌、对齐逐字歌词 | WorkBuddy + 本地音频工具 | 片段起止、节拍、歌词时间轴 |
| 写分镜、渲染、检查音画 | WorkBuddy + 自选渲染器 | 原始成片、分镜、生成结果、生成模型来源 |
| 登记与预检 | 本仓库 Python 工具 | 文件大小、指纹、逐平台待核对项 |
| 投稿、确认、恢复 | Codex + 官方创作后台 | 每个平台的草稿、待审、发布或阻塞记录 |

## 本地试跑

需要 Python 3.10+ 和带音视频解码器的 FFmpeg。将 `ffmpeg` 放进 PATH，或通过环境变量 `FFMPEG` 指定可执行文件。测试还需 FFmpeg 的 lavfi、mpeg4 和 aac。以下命令在仓库根目录运行。

```sh
python -m unittest discover -s tests -v
```

测试在临时目录合成短片和声音，覆盖成片登记、重复登记、指纹冲突和已有平台状态。全程离线。

## 接入两端

1. 把[制作任务说明](workflows/workbuddy.md)交给 WorkBuddy。提供私有音源目录、输出目录以及本地可用的渲染器。
2. 把[投稿任务说明](workflows/codex.md)交给 Codex。两端设置同一个私有输出目录。平台目标账号和发布执行模型在本机填写。
3. 分别建立制作和发布任务，推荐每 30 分钟制作一轮、每 20 分钟扫描一轮。配置发布任务时选择所需执行模型和推理强度。公开仓库里的命令只执行本地预检，真实投稿由配置好的 Codex 任务使用官方后台完成。

私有归档示意（目录名为虚构示例）：

```text
archive/
  纸灯-示例乐队/
    final_video.mp4
    shot_script.md
    check_log.txt
    codex_multi_confirmation_state.json    # 发布侧生成
    codex_multi_publish_log.txt           # 发布侧生成
  _handoff/publish_manifest.json
  multi_platform_published_records.txt
  codex_multi_round_log
```

制作侧自检完成后，把示例路径换成本机归档路径。模型参数来自该首生成记录，可省略，默认记为“未确认”。

```sh
python workflow.py --root ../archive register "纸灯-示例乐队" --model "示例生成模型"
python workflow.py --root ../archive scan
```

`scan` 输出 JSON。看每首的 `result`，再看三个平台的提示。`CHECK_LEDGERS_ACCOUNT_AND_DRAFTS` 表示仍需按投稿说明查本地台账、官方作品与草稿。工具支持识别标准 `platforms` 状态；历史格式由 Codex 结合原始记录复核。归档、音源、账号配置和运行日志保存在仓库外。

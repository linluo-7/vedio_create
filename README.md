# 通义万相 AI 视频生成工作流（可视化）

这个项目提供一个可视化工作流：

- 输入一段长提示词，用 `##` 拆分多个视频段
- 每段异步并发提交通义万相生成任务
- 轮询任务状态直到成功
- 自动下载每个片段并按顺序拼接成一个长视频
- 支持文档中的常用参数：`size`、`negative_prompt`、`prompt_extend`、`watermark`、`seed`、`audio_url`、`shot_type`

## 1) 安装

建议 Python 3.10+

```bash
pip install -r requirements.txt
```

**拼接必须安装 ffmpeg**（否则会报 `WinError 2` / 找不到文件）：

- Windows（推荐）：在终端执行 `winget install Gyan.FFmpeg`，装完后**新开**一个终端再运行 Streamlit
- 或设置环境变量 `FFMPEG_PATH` 为 `ffmpeg.exe` 的完整路径

安装后可在命令行执行 `ffmpeg -version` 确认已加入 PATH。

## 2) 配置

复制环境变量模板并填写：

```bash
cp .env.example .env
```

关键参数：

- `WANX_API_KEY`：通义万相 API Key
- `WANX_SUBMIT_URL`：提交视频任务接口
- `WANX_STATUS_URL_TEMPLATE`：查询任务状态接口，必须包含 `{task_id}`
- `WANX_MODEL`：模型名
- `WANX_SIZE`：分辨率，如 `1280*720`
- `WANX_DURATION`：时长（模型支持范围内）

重要事项：

- 模型、Endpoint、API Key 必须同地域（北京/新加坡/弗吉尼亚）
- HTTP 异步调用必须带 `X-DashScope-Async: enable`
- `task_id` 和 `video_url` 默认仅保留 24 小时，请及时下载/转存

> 不同版本 API 返回字段可能略有差异。项目已经兼容了常见字段路径，如 `output.task_id`、`output.task_status`、`output.video_url` 等。

## 3) 启动可视化界面

```bash
streamlit run streamlit_app.py
```

在浏览器中：

1. 左侧仅需填写 `WANX_API_KEY`（已固定北京地域 URL）
2. 模型下拉选择：`wan2.6-t2v` 或 `wan2.5-t2v-preview`
3. 在文本框输入长提示词，用 `##` 分割每段
4. 点击“开始生成并拼接”

输出目录：

- 每次运行会创建独立目录：`output/YYYYMMDD_HHMMSS/`
- 分段视频：`output/YYYYMMDD_HHMMSS/segments/`
- 最终拼接：`output/YYYYMMDD_HHMMSS/merged.mp4`

## 4) 说明

- 并发数可调，建议从 `2-4` 开始，避免触发限流
- 默认轮询间隔建议 `15s`（官方建议）
- `wan2.2` / `wanx2.1` 系列通常固定 5 秒，界面会自动纠正
- `wan2.6` 可选 `shot_type=multi`（需 `prompt_extend=true`）
- 支持“每段失败自动重试”，可配置重试次数与退避时间

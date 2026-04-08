import asyncio
import os
import shutil
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from wanx_workflow import WanxWorkflow, ensure_env_default, llm_split_prompts, split_prompts


st.set_page_config(page_title="通义万相 AI 视频生成工作流", layout="wide")
st.title("AI 视频生成工作流（通义万相）")
st.caption("输入长提示词，LLM 智能语义切分后，异步并发生成并自动拼接。")

ensure_env_default()
load_dotenv()

with st.sidebar:
    st.subheader("API 配置")
    _ffmpeg_ok = bool(shutil.which("ffmpeg")) or bool(
        (os.environ.get("FFMPEG_PATH") or "").strip()
    )
    if not _ffmpeg_ok:
        st.warning(
            "未检测到 **ffmpeg**，最后一步「拼接」会失败。请先安装并加入 PATH，"
            "或设置环境变量 **FFMPEG_PATH** 指向 `ffmpeg.exe`。"
            " Windows：`winget install Gyan.FFmpeg`"
        )
    st.caption("固定北京地域")
    api_key = st.text_input("WANX_API_KEY", value=os.getenv("WANX_API_KEY", ""), type="password")

    st.subheader("模型与生成参数")
    submit_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
    status_url_template = "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"
    model = st.selectbox("模型", options=["wan2.6-t2v", "wan2.5-t2v-preview"], index=0)
    size = st.selectbox(
        "分辨率 size",
        options=["832*480", "1280*720", "1920x1080", "720*1280", "1080*1920"],
        index=1,
    )
    duration = st.selectbox("单段时长（秒）", options=[5, 10], index=0)

    st.subheader("切分方式")
    smart_split = st.checkbox(
        "开启 LLM 智能语义切分",
        value=True,
        help="开启后，LLM（通义千问）会自动分析叙事结构，在语义断点处切分，"
             "不再需要手动输入 ## 分隔。关闭后回退到 ## 分隔模式。",
    )

    st.subheader("并发与容错")
    concurrency = st.slider("并发数", min_value=1, max_value=10, value=int(os.getenv("WANX_CONCURRENCY", "3")))
    poll_interval = st.number_input(
        "轮询间隔（秒）",
        min_value=1.0,
        max_value=60.0,
        value=float(os.getenv("WANX_POLL_INTERVAL", "15")),
        step=1.0,
    )
    timeout_seconds = st.number_input(
        "单任务超时（秒）",
        min_value=60.0,
        max_value=7200.0,
        value=float(os.getenv("WANX_TIMEOUT_SECONDS", "900")),
        step=30.0,
    )
    max_retries = st.number_input(
        "失败重试次数（每段）",
        min_value=0,
        max_value=10,
        value=int(os.getenv("WANX_MAX_RETRIES", "2")),
        step=1,
    )
    retry_backoff_seconds = st.number_input(
        "重试退避（秒）",
        min_value=0.0,
        max_value=60.0,
        value=float(os.getenv("WANX_RETRY_BACKOFF_SECONDS", "3")),
        step=1.0,
    )

    with st.expander("高级参数（可选，不填也能跑）", expanded=False):
        negative_prompt = st.text_input("negative_prompt（可选）", value=os.getenv("WANX_NEGATIVE_PROMPT", ""))
        audio_url = st.text_input("audio_url（可选）", value=os.getenv("WANX_AUDIO_URL", ""))
        prompt_extend = st.checkbox(
            "prompt_extend",
            value=os.getenv("WANX_PROMPT_EXTEND", "true").lower() == "true",
        )
        watermark = st.checkbox(
            "watermark",
            value=os.getenv("WANX_WATERMARK", "false").lower() == "true",
        )
        shot_type = st.selectbox("shot_type（wan2.6可用）", options=["single", "multi"], index=0)
        seed_text = st.text_input("seed（可选）", value=os.getenv("WANX_SEED", ""))


default_text = """一个赛博朋克城市航拍镜头，霓虹灯反射在雨夜街道，镜头缓慢下降穿过建筑群
然后转到街头行人特写，镜头慢推，广告屏闪烁，一位穿风衣的年轻人快步穿行
最后清晨日出，城市天际线从暗到明，阳光逐渐照亮整座城市"""
raw = st.text_area(
    "视频叙事提示词（LLM 自动按语义切分）",
    value=default_text,
    height=180,
    help="输入一段完整的视频叙事文本。开启智能切分后，LLM 会在语义断点处自动切分每段，"
         "无需手动输入 ## 分隔。关闭智能切分后，回退到 ## 分隔模式。"
)

if st.button("开始生成并拼接", type="primary"):
    if not raw.strip():
        st.error("提示词不能为空。")
        st.stop()
    if not api_key:
        st.error("请先填写 API Key。")
        st.stop()

    if seed_text.strip():
        try:
            seed = int(seed_text)
        except ValueError:
            st.error("seed 必须是整数。")
            st.stop()
    else:
        seed = None

    if model.startswith("wan2.2") or model.startswith("wanx2.1"):
        if duration != 5:
            st.warning(f"当前模型 `{model}` 通常仅支持 5 秒，已自动改为 5 秒。")
            duration = 5

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = Path("output") / run_id
    progress = st.progress(0)
    log_box = st.empty()
    logs: list[str] = []
    completed = {"count": 0}

    def on_update(msg: str) -> None:
        logs.append(msg)
        if "完成 ->" in msg:
            completed["count"] += 1
            progress.progress(min(100, int(completed["count"] / max(len(prompts), 1) * 100)))
        log_box.code("\n".join(logs[-40:]))

    # ---------- 切分 ----------
    if smart_split:
        try:
            prompts = asyncio.run(
                llm_split_prompts(raw, duration, api_key, on_update=on_update)
            )
        except Exception as exc:
            st.error(f"LLM 切分失败，已降级为 ## 分隔模式。错误信息：{exc}")
            prompts = split_prompts(raw)
            if prompts:
                st.info(f"降级切分结果：共 {len(prompts)} 段")
    else:
        prompts = split_prompts(raw)

    if not prompts:
        st.error("没有可用分段，请检查输入内容。")
        st.stop()

    st.info(f"切分完成，共 {len(prompts)} 段，将以并发 {concurrency} 执行。")
    st.info(f"本次输出目录: {run_output_dir}")
    progress.progress(5)

    # ---------- 生成 ----------
    workflow = WanxWorkflow(
        api_key=api_key,
        submit_url=submit_url,
        status_url_template=status_url_template,
        model=model,
        size=size,
        duration=duration,
        negative_prompt=negative_prompt,
        prompt_extend=prompt_extend,
        watermark=watermark,
        seed=seed,
        audio_url=audio_url,
        shot_type=shot_type if prompt_extend else None,
        poll_interval=poll_interval,
        timeout_seconds=timeout_seconds,
        concurrency=concurrency,
        max_retries=int(max_retries),
        retry_backoff_seconds=retry_backoff_seconds,
        output_dir=str(run_output_dir),
    )

    try:
        results = asyncio.run(workflow.run(prompts, on_update=on_update))
        merged_path = workflow.concat_videos(
            [r.local_path for r in results],
            run_output_dir / "merged.mp4",
        )
        progress.progress(100)
        st.success(f"全部完成，拼接成功：{merged_path}")

        with st.expander("查看每段详情"):
            for r in results:
                st.write(f"**段 {r.index}**：`{r.prompt[:60]}{'...' if len(r.prompt) > 60 else ''}`")
                st.write(f"  - task_id: `{r.task_id}`")
                st.write(f"  - 文件: `{r.local_path}`")

        with open(merged_path, "rb") as f:
            st.download_button(
                label="下载拼接视频 merged.mp4",
                data=f.read(),
                file_name="merged.mp4",
                mime="video/mp4",
            )
    except Exception as exc:
        st.error(f"执行失败: {exc}")

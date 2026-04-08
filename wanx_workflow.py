import asyncio
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import aiohttp


def _pick(data: dict[str, Any], paths: list[str]) -> Optional[Any]:
    for path in paths:
        cur: Any = data
        ok = True
        for key in path.split("."):
            if not isinstance(cur, dict) or key not in cur:
                ok = False
                break
            cur = cur[key]
        if ok and cur is not None:
            return cur
    return None


def resolve_ffmpeg_path() -> str:
    """Return path to ffmpeg executable, or raise with install hints."""
    env_path = (os.environ.get("FFMPEG_PATH") or "").strip().strip('"')
    if env_path and Path(env_path).is_file():
        return env_path
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "未找到 ffmpeg，无法拼接视频（WinError 2 通常就是这个原因）。\n\n"
        "请任选其一：\n"
        "1) 安装 ffmpeg 并加入系统 PATH，然后重启终端 / 重启 Streamlit\n"
        "   Windows 可用：winget install Gyan.FFmpeg\n"
        "   或：choco install ffmpeg\n"
        "2) 设置环境变量 FFMPEG_PATH 为 ffmpeg.exe 的完整路径，例如：\n"
        "   C:\\\\ffmpeg\\\\bin\\\\ffmpeg.exe\n\n"
        "分段文件已保存在 output/时间戳/segments/，安装好 ffmpeg 后重新点「开始生成并拼接」"
        " 或单独运行拼接即可。"
    )


# ---------------------------------------------------------------
# LLM 语义切分
# ---------------------------------------------------------------

LLM_SPLIT_MODEL = "qwen-long"
LLM_SPLIT_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"


async def llm_split_prompts(
    raw_text: str,
    duration: int,
    api_key: str,
    on_update: Optional[Callable[[str], None]] = None,
) -> list[str]:
    """
    调用通义千问（qwen-long）将长提示词按语义切分为多个视频片段。
    每段时长约等于 duration 秒。

    返回: ["第一段提示词", "第二段提示词", ...]

    失败时抛出异常，调用方负责降级处理。
    """
    system_prompt = (
        "你是一个专业的视频脚本分镜专家。用户的输入是一段视频叙事文本，"
        "你需要将其拆分为多个语义连贯的片段，每个片段将单独生成一段视频。\n\n"
        "拆分原则：\n"
        "1. 每个片段时长约等于模型单次生成的时长限制（由用户指定秒数）。\n"
        "2. 在自然的叙事断点切分（场景切换、视角切换、时间跳跃等），不要在句子中间断开。\n"
        "3. 保留原文的视觉描述细节（颜色、动作、光线等），这些是生成质量的关键。\n"
        "4. 每个片段的提示词应独立完整，模型拿到后无需额外上下文即可生成合理的视频。\n"
        "5. 如果用户输入已经很短（短于等于指定时长），直接返回原文本，不拆分。\n\n"
        "返回格式：严格纯 JSON 数组，示例：\n"
        '["镜头1描述", "镜头2描述", "镜头3描述"]\n\n'
        "只返回 JSON 数组，不要包含任何其他文字说明。"
    )

    user_prompt = (
        f"单段视频时长：{duration} 秒。\n"
        f"叙事文本如下：\n"
        f"{raw_text}\n\n"
        f"请按上述原则拆分为多个视频片段提示词，返回 JSON 数组。"
    )

    payload = {
        "model": LLM_SPLIT_MODEL,
        "input": {
            "prompt": user_prompt,
            "system_prompt": system_prompt,
        },
        "parameters": {
            "result_format": "message",
            "max_tokens": 2048,
            "temperature": 0.3,
        },
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    if on_update:
        on_update("[LLM] 开始语义切分...")

    async with aiohttp.ClientSession() as session:
        async with session.post(
            LLM_SPLIT_URL,
            headers=headers,
            data=json.dumps(payload),
            timeout=aiohttp.ClientTimeout(total=60, connect=30),
        ) as resp:
            text = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"LLM 切分请求失败: HTTP {resp.status}, body={text}")

            data = json.loads(text)
            # 兼容 result_format=message 的响应结构
            content = _pick(
                data,
                [
                    "output.choices.0.message.content",
                    "output.output_text",
                    "output.text",
                    "content",
                ],
            )
            if not content:
                raise RuntimeError(f"LLM 切分未返回内容，响应: {text}")

            # content 可能是 JSON 字符串（需要 parse 一次）或直接是 list
            if isinstance(content, str):
                try:
                    segments = json.loads(content)
                except json.JSONDecodeError:
                    # 尝试去掉 markdown code block
                    stripped = content.strip()
                    if stripped.startswith("```"):
                        lines = stripped.splitlines()
                        stripped = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
                    segments = json.loads(stripped)

            if not isinstance(segments, list):
                raise RuntimeError(f"LLM 切分返回格式异常，期望 list，实际: {segments}")

            segments = [s.strip() for s in segments if isinstance(s, str) and s.strip()]
            if not segments:
                raise RuntimeError("LLM 切分返回了空数组")

            if on_update:
                on_update(f"[LLM] 切分完成，共 {len(segments)} 段")
            return segments


# ---------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------

@dataclass
class SegmentResult:
    index: int
    prompt: str
    task_id: str
    video_url: str
    local_path: Path


class WanxWorkflow:
    def __init__(
        self,
        api_key: str,
        submit_url: str,
        status_url_template: str,
        model: str,
        duration: Optional[int] = None,
        size: Optional[str] = None,
        negative_prompt: str = "",
        prompt_extend: bool = True,
        watermark: bool = False,
        seed: Optional[int] = None,
        audio_url: str = "",
        shot_type: Optional[str] = None,
        poll_interval: float = 5.0,
        timeout_seconds: float = 900.0,
        concurrency: int = 3,
        max_retries: int = 2,
        retry_backoff_seconds: float = 3.0,
        output_dir: str = "output",
    ) -> None:
        self.api_key = api_key
        self.submit_url = submit_url
        self.status_url_template = status_url_template
        self.model = model
        self.duration = duration
        self.size = size
        self.negative_prompt = negative_prompt
        self.prompt_extend = prompt_extend
        self.watermark = watermark
        self.seed = seed
        self.audio_url = audio_url
        self.shot_type = shot_type
        self.poll_interval = poll_interval
        self.timeout_seconds = timeout_seconds
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.segment_dir = self.output_dir / "segments"
        self.segment_dir.mkdir(parents=True, exist_ok=True)

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }

    async def submit_task(self, session: aiohttp.ClientSession, prompt: str) -> str:
        input_obj: dict[str, Any] = {"prompt": prompt}
        if self.negative_prompt.strip():
            input_obj["negative_prompt"] = self.negative_prompt.strip()
        if self.audio_url.strip():
            input_obj["audio_url"] = self.audio_url.strip()

        parameters: dict[str, Any] = {
            "prompt_extend": self.prompt_extend,
            "watermark": self.watermark,
        }
        if self.duration is not None:
            parameters["duration"] = self.duration
        if self.size:
            parameters["size"] = self.size
        if self.seed is not None:
            parameters["seed"] = self.seed
        if self.shot_type:
            parameters["shot_type"] = self.shot_type

        payload = {
            "model": self.model,
            "input": input_obj,
            "parameters": parameters,
        }
        async with session.post(
            self.submit_url,
            headers=self.headers,
            data=json.dumps(payload),
        ) as resp:
            text = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"提交任务失败: HTTP {resp.status}, body={text}")
            data = json.loads(text)
            task_id = _pick(data, ["output.task_id", "task_id", "id"])
            if not task_id:
                raise RuntimeError(f"未找到 task_id, 响应: {text}")
            return str(task_id)

    async def poll_until_done(
        self,
        session: aiohttp.ClientSession,
        task_id: str,
        on_update: Optional[Callable[[str], None]] = None,
    ) -> str:
        started = time.time()
        status_url = self.status_url_template.format(task_id=task_id)
        while True:
            async with session.get(status_url, headers=self.headers) as resp:
                text = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"查询状态失败 task_id={task_id}: HTTP {resp.status}, body={text}")
                data = json.loads(text)

            status = _pick(
                data,
                [
                    "output.task_status",
                    "task_status",
                    "status",
                    "output.status",
                ],
            )
            status_str = str(status).upper() if status else "UNKNOWN"

            if on_update:
                on_update(f"任务 {task_id} 状态: {status_str}")

            if status_str in {"SUCCEEDED", "SUCCESS"}:
                video_url = _pick(
                    data,
                    [
                        "output.video_url",
                        "output.video_url_list.0",
                        "output.result_url",
                        "video_url",
                        "result_url",
                    ],
                )
                if not video_url:
                    raise RuntimeError(f"任务成功但未返回视频 URL, task_id={task_id}, 响应={text}")
                return str(video_url)

            if status_str in {"FAILED", "FAILURE", "ERROR", "CANCELED", "CANCELLED"}:
                raise RuntimeError(f"任务失败 task_id={task_id}, 响应={text}")
            if status_str == "UNKNOWN":
                raise RuntimeError(f"任务状态 UNKNOWN，可能已过期(24h)或不存在: task_id={task_id}")

            if time.time() - started > self.timeout_seconds:
                raise TimeoutError(f"任务超时 task_id={task_id}")

            await asyncio.sleep(self.poll_interval)

    async def download_video(
        self,
        session: aiohttp.ClientSession,
        url: str,
        save_path: Path,
    ) -> None:
        async with session.get(url) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"下载视频失败: HTTP {resp.status}, body={body}")
            data = await resp.read()
            save_path.write_bytes(data)

    async def process_one(
        self,
        index: int,
        prompt: str,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        on_update: Optional[Callable[[str], None]] = None,
    ) -> SegmentResult:
        async with sem:
            last_exc: Optional[Exception] = None
            for attempt in range(1, self.max_retries + 2):
                try:
                    if on_update:
                        on_update(f"[{index}] 提交任务（第 {attempt}/{self.max_retries + 1} 次）")
                    task_id = await self.submit_task(session, prompt)
                    if on_update:
                        on_update(f"[{index}] 已提交 task_id={task_id}")
                    video_url = await self.poll_until_done(session, task_id, on_update=on_update)
                    local_path = self.segment_dir / f"segment_{index:03d}.mp4"
                    if on_update:
                        on_update(f"[{index}] 下载视频")
                    await self.download_video(session, video_url, local_path)
                    if on_update:
                        on_update(f"[{index}] 完成 -> {local_path}")
                    return SegmentResult(
                        index=index,
                        prompt=prompt,
                        task_id=task_id,
                        video_url=video_url,
                        local_path=local_path,
                    )
                except Exception as exc:
                    last_exc = exc
                    if attempt <= self.max_retries:
                        if on_update:
                            on_update(f"[{index}] 失败：{exc}，准备重试")
                        await asyncio.sleep(self.retry_backoff_seconds * attempt)
                    else:
                        if on_update:
                            on_update(f"[{index}] 最终失败：{exc}")
            raise RuntimeError(f"分段 {index} 生成失败，重试耗尽: {last_exc}")

    async def run(
        self,
        prompts: list[str],
        on_update: Optional[Callable[[str], None]] = None,
    ) -> list[SegmentResult]:
        if not prompts:
            return []
        connector = aiohttp.TCPConnector(limit=max(10, self.concurrency * 3))
        timeout = aiohttp.ClientTimeout(total=None, connect=30)
        sem = asyncio.Semaphore(self.concurrency)

        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            tasks = [
                asyncio.create_task(self.process_one(i + 1, p, session, sem, on_update=on_update))
                for i, p in enumerate(prompts)
            ]
            results = await asyncio.gather(*tasks)
        results.sort(key=lambda x: x.index)
        return results

    def concat_videos(self, files: list[Path], merged_output: Path) -> Path:
        merged_output.parent.mkdir(parents=True, exist_ok=True)
        concat_list = self.output_dir / "concat_list.txt"
        lines = []
        for f in files:
            escaped = str(f.resolve()).replace("\\", "/").replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines), encoding="utf-8")

        ffmpeg = resolve_ffmpeg_path()
        cmd_copy = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(merged_output),
        ]
        proc = subprocess.run(cmd_copy, capture_output=True, text=True)
        if proc.returncode == 0:
            return merged_output

        # 各段编码/音轨不一致时 -c copy 会失败，改为重编码拼接
        cmd_reencode = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(merged_output),
        ]
        proc2 = subprocess.run(cmd_reencode, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(
                "ffmpeg 拼接失败。\n"
                f"尝试无损拼接 stderr:\n{proc.stderr}\n\n"
                f"尝试重编码拼接 stderr:\n{proc2.stderr}"
            )
        return merged_output


def split_prompts(raw_text: str) -> list[str]:
    return [p.strip() for p in raw_text.split("##") if p.strip()]


def ensure_env_default(path: str = ".env") -> None:
    if os.path.exists(path):
        return
    Path(path).write_text(
        "\n".join(
            [
                "WANX_API_KEY=",
                "WANX_SUBMIT_URL=",
                "WANX_STATUS_URL_TEMPLATE=",
                "WANX_MODEL=wanx2.1-t2v-turbo",
                "WANX_SIZE=1280*720",
                "WANX_DURATION=5",
                "WANX_NEGATIVE_PROMPT=",
                "WANX_PROMPT_EXTEND=true",
                "WANX_WATERMARK=false",
                "WANX_SEED=",
                "WANX_AUDIO_URL=",
                "WANX_SHOT_TYPE=single",
                "WANX_CONCURRENCY=3",
                "WANX_POLL_INTERVAL=15",
                "WANX_TIMEOUT_SECONDS=900",
                "WANX_MAX_RETRIES=2",
                "WANX_RETRY_BACKOFF_SECONDS=3",
            ]
        ),
        encoding="utf-8",
    )

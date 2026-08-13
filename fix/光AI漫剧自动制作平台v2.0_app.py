# -*- coding: utf-8 -*-
"""
光AI漫剧自动制作平台
画布工作流式 AI 漫剧/短剧自动制作平台
支持多免费大模型，插件式功能布局
"""

import os
import sys
import json
import time
import tempfile
import shutil
import subprocess
from urllib.parse import quote
import requests
import gradio as gr

# === Runtime patch: fix gradio_client bool schema bug ===
try:
    import gradio_client.utils as _gu
    _orig_get_type = _gu.get_type
    def _safe_get_type(schema):
        if not isinstance(schema, dict):
            return "str"
        return _orig_get_type(schema)
    _gu.get_type = _safe_get_type
except Exception:
    pass

# ============ 可选依赖 ============
try:
    import edge_tts
    import asyncio
    HAS_TTS = True
except ImportError:
    HAS_TTS = False

try:
    import numpy as np
    from scipy.io import wavfile
    HAS_MUSIC = True
except ImportError:
    HAS_MUSIC = False

try:
    from imageio_ffmpeg import get_ffmpeg_exe
    FFMPEG_PATH = get_ffmpeg_exe()
except Exception:
    FFMPEG_PATH = "ffmpeg"

# ============ 配置 ============
NVIDIA_KEY = os.environ.get("NVIDIA_API_KEY", "")
SILICONFLOW_KEY = os.environ.get("SILICONFLOW_API_KEY", "")
ZHIPU_KEY = os.environ.get("ZHIPU_API_KEY", "")
AGNES_KEY = os.environ.get("AGNES_API_KEY", "")
DASHSCOPE_KEY = os.environ.get("DASHSCOPE_API_KEY", "")

POLLINATIONS_TEXT = "https://text.pollinations.ai/"
POLLINATIONS_IMAGE = "https://image.pollinations.ai/prompt/"
POLLINATIONS_VIDEO = "https://gen.pollinations.ai/video/"
NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"
SF_BASE = "https://api.siliconflow.cn/v1"
ZHIPU_BASE = "https://open.bigmodel.cn/api/paas/v4"
AGNES_BASE = "https://apihub.agnes-ai.com/v1"
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/api/v1"

# 视频模型列表
VIDEO_MODELS = [
    ("Agnes AI（无配额限制·推荐）", "agnes-video-v2.0"),
    ("Wan极速（Pollinations免费）", "wan-fast"),
    ("Wan标准（Pollinations免费）", "wan"),
    ("Wan Pro高清（Pollinations免费）", "wan-pro"),
    ("阿里万相视频（DashScope免费）", "wanx2.5-t2v"),
    ("Seedance 2.0（Pollinations免费）", "seedance-2.0"),
    ("Veo（Pollinations免费）", "veo"),
]

# 天青蓝色系
COLOR_BG = "#E0F2FE"
COLOR_PRIMARY = "#0EA5E9"
COLOR_DARK = "#0C4A6E"
COLOR_ACCENT = "#06B6D4"
COLOR_CARD = "#F0F9FF"
COLOR_BORDER = "#7DD3FC"

# ============ LLM 多供应商调用 ============

def call_llm(prompt, system_prompt="你是一个专业的AI助手。", max_tokens=4096, nvidia_key="", sf_key="", zhipu_key=""):
    """多供应商LLM调用，自动降级"""
    nk = nvidia_key or NVIDIA_KEY
    sk = sf_key or SILICONFLOW_KEY
    zk = zhipu_key or ZHIPU_KEY
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    errors = []

    # 供应商1: Pollinations.ai（免费，无需Key）
    try:
        full_prompt = f"[系统指令]{system_prompt}\n\n[用户请求]{prompt}"
        resp = requests.get(f"{POLLINATIONS_TEXT}{quote(full_prompt)}", timeout=90)
        if resp.status_code == 200 and resp.text.strip():
            text = resp.text.strip()
            if len(text) > 20:
                return text
    except Exception as e:
        errors.append(f"Pollinations: {e}")

    # 供应商2: Nvidia NIM
    if nk:
        try:
            resp = requests.post(f"{NVIDIA_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {nk}", "Content-Type": "application/json"},
                json={"model": "deepseek-ai/deepseek-r1", "messages": messages,
                      "max_tokens": max_tokens, "temperature": 0.7}, timeout=90)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            errors.append(f"Nvidia: {e}")

    # 供应商3: SiliconFlow 硅基流动
    if sk:
        try:
            resp = requests.post(f"{SF_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {sk}", "Content-Type": "application/json"},
                json={"model": "Qwen/Qwen2.5-7B-Instruct", "messages": messages,
                      "max_tokens": max_tokens, "temperature": 0.7}, timeout=90)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            errors.append(f"SiliconFlow: {e}")

    # 供应商4: 智谱AI GLM-4-Flash
    if zk:
        try:
            resp = requests.post(f"{ZHIPU_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {zk}", "Content-Type": "application/json"},
                json={"model": "glm-4-flash", "messages": messages,
                      "max_tokens": max_tokens}, timeout=90)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            errors.append(f"Zhipu: {e}")

    return f"❌ 所有AI模型调用失败。\n\n错误详情：\n" + "\n".join(errors) + \
           "\n\n💡 免费API Key获取：\n- 硅基流动: https://cloud.siliconflow.cn\n- 智谱AI: https://bigmodel.cn\n- Nvidia NIM: https://build.nvidia.com"


def call_llm_stream(prompt, system_prompt="你是一个专业的AI助手。", max_tokens=4096, nvidia_key="", sf_key="", zhipu_key=""):
    """流式LLM调用"""
    full_prompt = f"[系统指令]{system_prompt}\n\n[用户请求]{prompt}"
    try:
        resp = requests.get(f"{POLLINATIONS_TEXT}{quote(full_prompt)}", timeout=90, stream=True)
        if resp.status_code == 200:
            result = ""
            for chunk in resp.iter_content(chunk_size=512, decode_unicode=True):
                if chunk:
                    result += chunk
                    yield result
            if len(result) > 20:
                return
    except:
        pass
    # 降级为非流式
    yield call_llm(prompt, system_prompt, max_tokens, nvidia_key, sf_key, zhipu_key)


# ============ 图片生成 ============

def gen_image_url(prompt, width=768, height=768, seed=None):
    """Pollinations.ai 免费图片生成（无需Key）"""
    encoded = quote(prompt)
    url = f"{POLLINATIONS_IMAGE}{encoded}?width={width}&height={height}&nologo=true&model=flux"
    if seed is not None:
        url += f"&seed={seed}"
    return url

def download_image(url, save_dir=None):
    """下载图片到本地"""
    if save_dir is None:
        save_dir = tempfile.mkdtemp()
    path = os.path.join(save_dir, f"img_{int(time.time()*1000)}.jpg")
    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200:
            with open(path, 'wb') as f:
                f.write(resp.content)
            return path
    except:
        pass
    return None


def gen_image_dashscope(prompt, width=768, height=768, api_key=""):
    """通义万相图片生成 - 阿里云百炼DashScope API
    免费额度：每模型500张(90天有效)，多模型叠加可达2500张
    获取Key: https://bailian.console.aliyun.com
    返回: (url, source_name) 或 (None, error_msg)
    """
    key = api_key or DASHSCOPE_KEY
    if not key:
        return None, "未配置DashScope Key"
    try:
        # 创建图片生成任务（异步）
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable"
        }
        size_str = f"{width}*{height}"
        data = {
            "model": "wanx2.1-t2i-turbo",
            "input": {"prompt": prompt},
            "parameters": {"size": size_str, "n": 1}
        }
        resp = requests.post(
            f"{DASHSCOPE_BASE}/services/aigc/text2image/image-synthesis",
            headers=headers, json=data, timeout=30
        )
        if resp.status_code != 200:
            return None, f"DashScope错误: {resp.text[:200]}"
        result = resp.json()
        task_id = result.get("output", {}).get("task_id")
        if not task_id:
            return None, f"DashScope返回异常: {str(result)[:200]}"

        # 轮询任务状态（最多60秒）
        poll_headers = {"Authorization": f"Bearer {key}"}
        for _ in range(30):
            time.sleep(2)
            poll_resp = requests.get(
                f"{DASHSCOPE_BASE}/tasks/{task_id}",
                headers=poll_headers, timeout=30
            )
            poll_data = poll_resp.json()
            status = poll_data.get("output", {}).get("task_status", "")
            if status == "SUCCEEDED":
                results = poll_data.get("output", {}).get("results", [])
                if results:
                    img_url = results[0].get("url")
                    if img_url:
                        return img_url, "DashScope通义万相"
            elif status == "FAILED":
                return None, "DashScope图片生成失败"
        return None, "DashScope图片生成超时"
    except Exception as e:
        return None, f"DashScope图片生成异常: {e}"


def gen_image_multi(prompt, width=768, height=768, seed=None, dashscope_key=""):
    """多供应商图片生成，DashScope优先，Pollinations兜底
    返回: (url, source_name)
    """
    # 供应商1: DashScope通义万相（如果有Key）
    if dashscope_key or DASHSCOPE_KEY:
        url, source = gen_image_dashscope(prompt, width, height, dashscope_key)
        if url:
            return url, source
    # 供应商2: Pollinations（免费，无需Key）
    url = gen_image_url(prompt, width, height, seed)
    return url, "Pollinations"


# ============ 语音合成 ============

TTS_VOICES = [
    ("晓晓（女声·温柔）", "zh-CN-XiaoxiaoNeural"),
    ("云希（男声·沉稳）", "zh-CN-YunxiNeural"),
    ("晓伊（女声·活泼）", "zh-CN-XiaoyiNeural"),
    ("云健（男声·有力）", "zh-CN-YunjianNeural"),
    ("晓秋（女声·知性）", "zh-CN-XiaoqiuNeural"),
    ("云扬（男声·新闻）", "zh-CN-YunyangNeural"),
    ("晓涵（女声·温暖）", "zh-CN-XiaohanNeural"),
    ("云杰（男声·少年）", "zh-CN-YunjianNeural"),
]

def gen_tts(text, voice="zh-CN-XiaoxiaoNeural", rate=0, volume=0):
    """edge-tts 语音合成"""
    if not HAS_TTS:
        return None, "❌ edge-tts 未安装，无法生成语音"
    if not text.strip():
        return None, "❌ 请输入要合成的文本"
    output = tempfile.mktemp(suffix=".mp3")
    try:
        communicate = edge_tts.Communicate(text, voice, rate=f"{rate}%", volume=f"{volume}%")
        asyncio.run(communicate.save(output))
        return output, "✅ 语音生成成功"
    except Exception as e:
        return None, f"❌ 语音生成失败: {e}"


# ============ 背景音乐生成 ============

def gen_bgm(duration=30, mood="calm"):
    """用numpy生成简单的背景音乐"""
    if not HAS_MUSIC:
        return None, "❌ numpy/scipy 未安装，无法生成音乐"
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration))
    if mood == "calm":
        freqs = [220, 277, 330]  # A3, C#4, E4 - 和谐大三和弦
    elif mood == "tense":
        freqs = [220, 311, 370]  # 紧张感
    elif mood == "happy":
        freqs = [262, 330, 392]  # C4, E4, G4 - 明亮
    else:
        freqs = [196, 247, 294]  # G3, B3, D4
    wave = np.zeros_like(t)
    for i, f in enumerate(freqs):
        wave += (0.3 / (i + 1)) * np.sin(2 * np.pi * f * t)
    # LFO调制营造氛围感
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t)
    wave = wave * lfo
    # 淡入淡出
    fade = int(sample_rate * 2)
    wave[:fade] *= np.linspace(0, 1, fade)
    wave[-fade:] *= np.linspace(1, 0, fade)
    wave = wave / np.max(np.abs(wave)) * 0.4
    wave_int = (wave * 32767).astype(np.int16)
    output = tempfile.mktemp(suffix=".wav")
    wavfile.write(output, sample_rate, wave_int)
    return output, f"✅ 背景音乐生成成功（{mood}风格，{duration}秒）"


# ============ 视频合成 ============

def create_video_from_images(image_paths, audio_path=None, duration_per_img=5, output_path=None):
    """用ffmpeg从图片创建视频"""
    if not image_paths:
        return None, "❌ 没有可用的图片"
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp4")
    valid_images = [p for p in image_paths if p and os.path.exists(p)]
    if not valid_images:
        return None, "❌ 图片文件不存在"

    try:
        # 创建concat文件
        concat_file = tempfile.mktemp(suffix=".txt")
        with open(concat_file, 'w') as f:
            for img in valid_images:
                f.write(f"file '{img}'\nduration {duration_per_img}\n")
            f.write(f"file '{valid_images[-1]}'\n")

        cmd = [
            FFMPEG_PATH, "-y", "-f", "concat", "-safe", "0", "-i", concat_file,
            "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
            "-c:v", "libx264", "-r", "24", "-pix_fmt", "yuv420p"
        ]
        if audio_path and os.path.exists(audio_path):
            cmd.extend(["-i", audio_path, "-c:a", "aac", "-b:a", "128k", "-shortest"])
        else:
            cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100", "-c:a", "aac", "-shortest"])
        cmd.append(output_path)

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode == 0 and os.path.exists(output_path):
            return output_path, f"✅ 视频合成成功（{len(valid_images)}张图片）"
        return None, f"❌ ffmpeg错误: {result.stderr[-500:] if result.stderr else 'unknown'}"
    except Exception as e:
        return None, f"❌ 视频合成失败: {e}"


def merge_video_audio(video_path, audio_path, output_path=None):
    """合并视频和音频"""
    if not video_path or not os.path.exists(video_path):
        return None, "❌ 视频文件不存在"
    if not audio_path or not os.path.exists(audio_path):
        return None, "❌ 音频文件不存在"
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp4")
    try:
        cmd = [
            FFMPEG_PATH, "-y", "-i", video_path, "-i", audio_path,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
            "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and os.path.exists(output_path):
            return output_path, "✅ 音视频合并成功"
        # 尝试重新编码
        cmd2 = [
            FFMPEG_PATH, "-y", "-i", video_path, "-i", audio_path,
            "-c:v", "libx264", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
            "-shortest", output_path
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=180)
        if result2.returncode == 0 and os.path.exists(output_path):
            return output_path, "✅ 音视频合并成功"
        return None, f"❌ 合并失败: {result2.stderr[-300:] if result2.stderr else 'unknown'}"
    except Exception as e:
        return None, f"❌ 合并失败: {e}"


# ============ AI视频生成 ============

def gen_video_pollinations(prompt, model="wan-fast", duration=5, aspect_ratio="16:9", image_urls=None):
    """Pollinations 视频生成 - 免费，无需API Key
    支持图生视频：传入图片URL作为参考帧
    支持多图引用：最多5张参考图，锁定角色形象
    """
    encoded = quote(prompt)
    url = f"{POLLINATIONS_VIDEO}{encoded}?model={model}&duration={duration}&aspectRatio={aspect_ratio}"
    # 添加参考图片（最多5张）
    if image_urls:
        for i, img_url in enumerate(image_urls[:5]):
            url += f"&image[{i}]={quote(img_url, safe='')}"

    output_path = tempfile.mktemp(suffix=".mp4")
    try:
        resp = requests.get(url, timeout=300, stream=True)  # 5分钟超时
        if resp.status_code == 200:
            with open(output_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                return output_path, f"✅ AI视频生成成功（模型: {model}，时长: {duration}秒）"
            else:
                return None, "❌ 视频生成失败：返回内容过小"
        return None, f"❌ 视频生成失败: HTTP {resp.status_code}"
    except requests.exceptions.Timeout:
        return None, "❌ 视频生成超时（5分钟），请尝试更短的时长或换Wan极速模型"
    except Exception as e:
        return None, f"❌ 视频生成失败: {e}"


def gen_video_agnes(prompt, image_url=None, duration=5, api_key=""):
    """Agnes AI 视频生成 - 免费无限期，需注册获取Key
    注册地址: platform.agnes-ai.com
    """
    key = api_key or AGNES_KEY
    if not key:
        return None, "❌ Agnes API未配置（免费注册: platform.agnes-ai.com）"
    try:
        # 创建视频生成任务
        data = {"model": "agnes-video-v2.0", "prompt": prompt, "duration": duration}
        if image_url:
            data["image"] = image_url
        resp = requests.post(f"{AGNES_BASE}/videos/generations",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=data, timeout=30)
        if resp.status_code != 200:
            return None, f"❌ Agnes API错误: {resp.text[:200]}"
        result = resp.json()
        task_id = result.get("id") or result.get("task_id") or result.get("requestId")
        if not task_id:
            # 可能直接返回了结果URL
            video_url = result.get("url") or result.get("video_url")
            if video_url:
                return _download_video(video_url, "Agnes")
            return None, f"❌ Agnes API返回异常: {str(result)[:200]}"

        # 轮询等待结果（最多5分钟）
        for _ in range(60):
            time.sleep(5)
            status_resp = requests.get(f"{AGNES_BASE}/videos/generations/{task_id}",
                headers={"Authorization": f"Bearer {key}"}, timeout=30)
            status_data = status_resp.json()
            status = status_data.get("status", "")
            if status in ("succeeded", "completed", "done"):
                video_url = (status_data.get("result", {}).get("url") if isinstance(status_data.get("result"), dict)
                             else status_data.get("url") or status_data.get("video_url"))
                if video_url:
                    return _download_video(video_url, "Agnes")
            elif status in ("failed", "error"):
                return None, "❌ Agnes视频生成失败"
        return None, "❌ Agnes视频生成超时（5分钟）"
    except Exception as e:
        return None, f"❌ Agnes视频生成失败: {e}"


def _download_video(video_url, source=""):
    """下载视频到本地"""
    output_path = tempfile.mktemp(suffix=".mp4")
    try:
        resp = requests.get(video_url, timeout=120, stream=True)
        if resp.status_code == 200:
            with open(output_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                return output_path, f"✅ AI视频生成成功（{source}）"
        return None, f"❌ 视频下载失败: HTTP {resp.status_code}"
    except Exception as e:
        return None, f"❌ 视频下载失败: {e}"


def gen_video_dashscope(prompt, image_url=None, duration=5, api_key=""):
    """阿里万相视频生成 - DashScope API
    免费额度：50秒视频(90天有效)
    获取Key: https://bailian.console.aliyun.com
    """
    key = api_key or DASHSCOPE_KEY
    if not key:
        return None, "❌ DashScope API未配置（免费注册: bailian.console.aliyun.com）"
    try:
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable"
        }
        # 图生视频 vs 文生视频
        if image_url:
            model = "wanx2.5-i2v"
            data = {
                "model": model,
                "input": {"prompt": prompt, "image_url": image_url},
                "parameters": {"duration": duration}
            }
        else:
            model = "wanx2.5-t2v"
            data = {
                "model": model,
                "input": {"prompt": prompt},
                "parameters": {"duration": duration}
            }
        resp = requests.post(
            f"{DASHSCOPE_BASE}/services/aigc/video-generation/video-synthesis",
            headers=headers, json=data, timeout=30
        )
        if resp.status_code != 200:
            return None, f"❌ DashScope视频错误: {resp.text[:200]}"
        result = resp.json()
        task_id = result.get("output", {}).get("task_id")
        if not task_id:
            return None, f"❌ DashScope返回异常: {str(result)[:200]}"

        # 轮询任务状态（最多5分钟）
        poll_headers = {"Authorization": f"Bearer {key}"}
        for _ in range(60):
            time.sleep(5)
            poll_resp = requests.get(
                f"{DASHSCOPE_BASE}/tasks/{task_id}",
                headers=poll_headers, timeout=30
            )
            poll_data = poll_resp.json()
            status = poll_data.get("output", {}).get("task_status", "")
            if status == "SUCCEEDED":
                video_url = poll_data.get("output", {}).get("video_url")
                if not video_url:
                    # 尝试其他字段
                    results = poll_data.get("output", {}).get("results", [])
                    if results:
                        video_url = results[0].get("url")
                if video_url:
                    return _download_video(video_url, "阿里万相DashScope")
            elif status == "FAILED":
                return None, "❌ DashScope视频生成失败"
        return None, "❌ DashScope视频生成超时（5分钟）"
    except Exception as e:
        return None, f"❌ DashScope视频生成异常: {e}"


def gen_video_multi(prompt, model="agnes-video-v2.0", duration=5, aspect_ratio="16:9",
                    image_urls=None, agnes_key="", dashscope_key=""):
    """多供应商视频生成，自动降级
    降级链：Agnes AI → DashScope阿里万相 → Pollinations
    """
    errors = []
    first_img = image_urls[0] if image_urls else None

    # 根据模型名路由
    if "agnes" in model:
        result, msg = gen_video_agnes(prompt, first_img, duration, agnes_key)
        if result:
            return result, msg
        errors.append(f"Agnes: {msg}")
    elif "wanx" in model:
        result, msg = gen_video_dashscope(prompt, first_img, duration, dashscope_key)
        if result:
            return result, msg
        errors.append(f"DashScope: {msg}")
    else:
        # Pollinations模型
        result, msg = gen_video_pollinations(prompt, model, duration, aspect_ratio, image_urls)
        if result:
            return result, msg
        errors.append(f"Pollinations({model}): {msg}")

    # 自动降级到其他供应商
    # 尝试Agnes（如果还没试过）
    if "agnes" not in model:
        result, msg = gen_video_agnes(prompt, first_img, duration, agnes_key)
        if result:
            return result, msg
        errors.append(f"Agnes降级: {msg}")

    # 尝试DashScope（如果还没试过）
    if "wanx" not in model:
        result, msg = gen_video_dashscope(prompt, first_img, duration, dashscope_key)
        if result:
            return result, msg
        errors.append(f"DashScope降级: {msg}")

    # 尝试Pollinations（如果还没试过）
    if "agnes" in model or "wanx" in model:
        result, msg = gen_video_pollinations(prompt, "wan-fast", duration, aspect_ratio, image_urls)
        if result:
            return result, msg
        errors.append(f"Pollinations降级: {msg}")

    return None, "❌ 所有视频生成方式均失败\n" + "\n".join(errors)


def extract_video_prompts(shots_text, nk="", sk="", zk=""):
    """从镜头本中提取视频生成描述"""
    if not shots_text.strip():
        return []
    prompt = f"""根据以下镜头本，为每个镜头提取一句简洁的英文视频生成描述。
要求：
1. 每句描述包含：镜头运动、人物动作、场景氛围
2. 用英文输出，便于AI视频模型理解
3. 每行一个镜头描述，格式：镜头编号|英文描述
4. 最多提取8个镜头

镜头本：
{shots_text}"""
    result = call_llm(prompt, "你是专业的AI视频导演。", 2048, nk, sk, zk)
    prompts = []
    for line in result.strip().split("\n"):
        if "|" in line:
            parts = line.split("|", 1)
            if len(parts) == 2:
                prompts.append((parts[0].strip(), parts[1].strip()))
    if not prompts:
        # 简单按行提取
        for line in result.strip().split("\n"):
            line = line.strip()
            if len(line) > 10:
                prompts.append((f"镜头{len(prompts)+1}", line))
    return prompts[:8]


# ============ 画布工作流 HTML ============

CANVAS_HTML = """
<div style="background: linear-gradient(135deg, #E0F2FE 0%, #F0F9FF 40%, #E0F7FA 100%);
     border-radius: 16px; padding: 25px; margin: 10px 0; border: 1px solid #7DD3FC;">
  <div style="text-align:center; font-size:20px; font-weight:bold; color:#0C4A6E; margin-bottom:18px;">
    🎬 光AI漫剧自动制作平台 v2.0 — 画布工作流
  </div>
  <div style="display:flex; justify-content:center; align-items:center; gap:12px; flex-wrap:wrap; margin:12px 0;">
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">1</div><div style="font-size:13px; color:#0C4A6E;">剧本创作</div></div>
    <div style="font-size:22px; color:#0EA5E9;">→</div>
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">2</div><div style="font-size:13px; color:#0C4A6E;">拆解剧本</div></div>
    <div style="font-size:22px; color:#0EA5E9;">→</div>
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">3</div><div style="font-size:13px; color:#0C4A6E;">镜头本</div></div>
    <div style="font-size:22px; color:#0EA5E9;">→</div>
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">4</div><div style="font-size:13px; color:#0C4A6E;">3D建模图片</div></div>
  </div>
  <div style="display:flex; justify-content:center; align-items:center; gap:12px; flex-wrap:wrap; margin:12px 0;">
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">8</div><div style="font-size:13px; color:#0C4A6E;">合成视频</div></div>
    <div style="font-size:22px; color:#0EA5E9;">←</div>
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">7</div><div style="font-size:13px; color:#0C4A6E;">背景音乐</div></div>
    <div style="font-size:22px; color:#0EA5E9;">←</div>
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">6</div><div style="font-size:13px; color:#0C4A6E;">自动配音</div></div>
    <div style="font-size:22px; color:#0EA5E9;">←</div>
    <div style="background:white; border:2px solid #0EA5E9; border-radius:12px; padding:12px 18px; text-align:center; min-width:120px; box-shadow:0 2px 8px rgba(14,165,233,0.15);">
      <div style="font-size:24px; font-weight:bold; color:#0EA5E9;">5</div><div style="font-size:13px; color:#0C4A6E;">AI视频生成</div></div>
  </div>
  <div style="text-align:center; color:#0369A1; font-size:12px; margin-top:10px;">
    💡 点击下方按钮选择功能模块，依次完成各步骤
  </div>
</div>
"""

CUSTOM_CSS = """
.gradio-container { background: #F0F9FF !important; }
.module-card { background: #F0F9FF; border: 1px solid #7DD3FC; border-radius: 12px; padding: 20px; }
"""


# ============ 系统提示词 ============

SYS_SCRIPT = """你是一位专业的漫剧编剧。根据用户的创意描述，创作一个完整的漫剧剧本。
要求：
1. 包含标题、角色介绍（姓名、性格、外貌简述）
2. 分为3-5个场景，每个场景有明确的对话和动作描述
3. 语言生动有趣，适合制作成漫剧
4. 对话要自然，动作描述要具体
5. 使用Markdown格式输出，结构清晰"""

SYS_BREAKDOWN = """你是一位专业的剧本分析师。将给定的剧本拆解为分幕剧本。
要求：
1. 将剧本按幕划分（每幕是一个独立场景）
2. 每幕包含：场景编号、场景描述、出场人物、对话内容、动作指示、预估时长
3. 标注每幕的情绪氛围（如：紧张、温馨、搞笑等）
4. 使用清晰的Markdown格式输出"""

SYS_SHOTS = """你是一位专业的分镜师。根据分幕剧本创建详细的镜头本。
要求：
1. 为每幕设计3-5个镜头
2. 每个镜头包含：镜头编号、镜头类型（特写/中景/远景/全景）、画面描述、人物动作、对白、时长（秒）
3. 画面描述要具体详细，便于后续3D建模
4. 标注需要建模的人物、道具、场景
5. 使用表格格式输出，包含列：镜头编号 | 类型 | 画面描述 | 人物动作 | 对白 | 时长 | 建模需求"""

SYS_EXTRACT = """你是一位3D建模需求分析师。根据镜头本，提取所有需要3D建模的元素。
要求：
1. 分为三类：人物、道具、场景
2. 每个元素给出详细的英文描述（用于AI图片生成）
3. 描述格式：3D rendered style, [具体描述], high quality, detailed, professional lighting, octane render
4. 使用JSON格式输出：{"characters": [...], "props": [...], "scenes": [...]}
5. 每个元素包含name(中文名)和prompt(英文生成提示词)"""


# ============ 构建应用 ============

def build_app():
    with gr.Blocks(
        title="光AI漫剧自动制作平台 v2.0",
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue="sky",
            secondary_hue="cyan",
            neutral_hue="slate",
        ),
    ) as app:
        gr.HTML(CANVAS_HTML)

        # 全局状态
        state = gr.State({
            "script": "", "breakdown": "", "shots": "",
            "images": [], "videos": [], "voiceover": "",
            "bgm": "", "final_video": ""
        })

        # API Key 设置
        with gr.Accordion("⚙️ API设置（可选 — 配置后可使用更多AI模型和更高质量生成）", open=False):
            with gr.Row():
                nvidia_input = gr.Textbox(label="Nvidia NIM Key", value=NVIDIA_KEY, type="password",
                                          placeholder="nvapi-...", scale=1)
                sf_input = gr.Textbox(label="硅基流动 Key", value=SILICONFLOW_KEY, type="password",
                                      placeholder="sk-...", scale=1)
                zhipu_input = gr.Textbox(label="智谱AI Key", value=ZHIPU_KEY, type="password",
                                         placeholder="...", scale=1)
            with gr.Row():
                agnes_input = gr.Textbox(label="Agnes AI Key（视频生成）", value=AGNES_KEY, type="password",
                                         placeholder="免费注册: platform.agnes-ai.com", scale=1)
                dashscope_input = gr.Textbox(label="阿里百炼 DashScope Key（图片+视频）", value=DASHSCOPE_KEY, type="password",
                                             placeholder="免费注册: bailian.console.aliyun.com", scale=1)
            gr.HTML("""
            <div style="font-size:13px; color:#0369A1; line-height:1.8;">
            💡 <b>免费API Key获取链接：</b><br>
            • <a href="https://bailian.console.aliyun.com" target="_blank">阿里云百炼 DashScope</a> — 通义万相图片(500张×5模型=2500张免费)+视频(50秒免费)，<b>强烈推荐</b><br>
            • <a href="https://platform.agnes-ai.com" target="_blank">Agnes AI</a> — 视频生成API，无配额限制，免费无需绑卡，<b>推荐</b><br>
            • <a href="https://cloud.siliconflow.cn" target="_blank">硅基流动 SiliconFlow</a> — 注册即送14元，Qwen2.5-7B等模型永久免费<br>
            • <a href="https://bigmodel.cn" target="_blank">智谱AI BigModel</a> — GLM-4-Flash 永久免费<br>
            • <a href="https://build.nvidia.com" target="_blank">Nvidia NIM</a> — 注册可获得1000次免费调用<br>
            • <b>Pollinations.ai</b> — 文本、图片、视频生成，完全免费，无需Key<br>
            <b>不填写Key也能使用</b>，系统会自动使用Pollinations免费服务。配置DashScope+Agnes后图片和视频质量大幅提升。
            </div>
            """)

        # 模块导航按钮
        with gr.Row():
            btn_names = ["1.剧本创作", "2.拆解剧本", "3.镜头本", "4.3D建模", "5.AI视频", "6.配音", "7.背景音乐", "8.合成视频"]
            nav_btns = [gr.Button(n, size="sm", variant="secondary") for n in btn_names]

        # ===== 模块1: 剧本创作 =====
        with gr.Column(visible=True) as col1:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">📝 模块1：剧本创作</h3><p style="color:#0369A1;">输入你的创意想法，AI自动生成完整漫剧剧本</p></div>')
            script_input = gr.Textbox(label="创意描述", placeholder="例如：一个关于猫咪侦探在赛博朋克城市中破案的故事...", lines=4)
            with gr.Row():
                script_style = gr.Dropdown(["搞笑喜剧", "热血冒险", "悬疑推理", "温馨日常", "科幻未来", "古风仙侠"], label="风格", value="热血冒险")
                script_btn = gr.Button("🚀 生成剧本", variant="primary")
            script_output = gr.Markdown(label="生成的剧本")
            def do_script(idea, style, nk, sk, zk, st):
                if not idea.strip():
                    return "请输入创意描述", st or {}
                prompt = f"创意：{idea}\n风格：{style}\n请创作一个完整的漫剧剧本。"
                result = call_llm(prompt, SYS_SCRIPT, 4096, nk, sk, zk)
                if st is None:
                    st = {}
                st["script"] = result
                return result, st
            script_btn.click(do_script, [script_input, script_style, nvidia_input, sf_input, zhipu_input, state],
                            [script_output, state])

        # ===== 模块2: 拆解剧本 =====
        with gr.Column(visible=False) as col2:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">📋 模块2：拆解剧本</h3><p style="color:#0369A1;">将剧本拆解为分幕剧本，按场景划分</p></div>')
            with gr.Row():
                import_btn2 = gr.Button("📋 从剧本导入", size="sm")
            breakdown_input = gr.Textbox(label="剧本内容", placeholder="点击上方按钮导入剧本，或直接粘贴...", lines=8)
            breakdown_btn = gr.Button("🔍 拆解剧本", variant="primary")
            breakdown_output = gr.Markdown(label="分幕剧本")
            def import_script(st):
                return st.get("script", "") if st else ""
            import_btn2.click(import_script, state, breakdown_input)
            def do_breakdown(text, nk, sk, zk, st):
                if not text.strip():
                    return "请先导入或输入剧本内容", st or {}
                result = call_llm(f"请将以下剧本拆解为分幕剧本：\n\n{text}", SYS_BREAKDOWN, 4096, nk, sk, zk)
                if st is None:
                    st = {}
                st["breakdown"] = result
                return result, st
            breakdown_btn.click(do_breakdown, [breakdown_input, nvidia_input, sf_input, zhipu_input, state],
                               [breakdown_output, state])

        # ===== 模块3: 镜头本 =====
        with gr.Column(visible=False) as col3:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">🎬 模块3：镜头本</h3><p style="color:#0369A1;">根据分幕剧本生成详细镜头本</p></div>')
            with gr.Row():
                import_btn3 = gr.Button("📋 从分幕剧本导入", size="sm")
            shots_input = gr.Textbox(label="分幕剧本", placeholder="点击上方按钮导入，或直接粘贴...", lines=8)
            shots_btn = gr.Button("🎬 生成镜头本", variant="primary")
            shots_output = gr.Markdown(label="镜头本")
            def import_breakdown(st):
                return st.get("breakdown", "") if st else ""
            import_btn3.click(import_breakdown, state, shots_input)
            def do_shots(text, nk, sk, zk, st):
                if not text.strip():
                    return "请先导入或输入分幕剧本", st or {}
                result = call_llm(f"根据以下分幕剧本创建详细镜头本：\n\n{text}", SYS_SHOTS, 4096, nk, sk, zk)
                if st is None:
                    st = {}
                st["shots"] = result
                return result, st
            shots_btn.click(do_shots, [shots_input, nvidia_input, sf_input, zhipu_input, state],
                           [shots_output, state])

        # ===== 模块4: 3D建模图片 =====
        with gr.Column(visible=False) as col4:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">🎨 模块4：3D建模图片</h3><p style="color:#0369A1;">根据镜头本生成人物、道具、场景的3D建模图片</p></div>')
            with gr.Row():
                import_btn4 = gr.Button("📋 从镜头本导入", size="sm")
            model_input = gr.Textbox(label="镜头本", placeholder="点击上方按钮导入，或直接粘贴...", lines=8)
            with gr.Row():
                img_width = gr.Slider(256, 1024, value=768, step=64, label="图片宽度")
                img_height = gr.Slider(256, 1024, value=768, step=64, label="图片高度")
            model_btn = gr.Button("🎨 生成3D建模图片", variant="primary")
            model_status = gr.Markdown("")
            model_gallery = gr.Gallery(label="3D建模图片", columns=3, height=500)
            def import_shots(st):
                return st.get("shots", "") if st else ""
            import_btn4.click(import_shots, state, model_input)
            def do_3d(text, w, h, nk, sk, zk, dk, st):
                if not text.strip():
                    return "请先导入或输入镜头本", [], st
                # 用LLM提取建模需求
                extract = call_llm(f"根据以下镜头本提取3D建模需求：\n\n{text}", SYS_EXTRACT, 2048, nk, sk, zk)
                # 解析JSON（容错）
                items = []
                try:
                    start = extract.find("{")
                    end = extract.rfind("}") + 1
                    if start >= 0 and end > start:
                        data = json.loads(extract[start:end])
                        for key in ["characters", "props", "scenes"]:
                            for item in data.get(key, []):
                                name = item.get("name", "未命名")
                                prompt = item.get("prompt", name)
                                items.append((name, prompt))
                except:
                    pass
                # 如果解析失败，直接用镜头本生成图片
                if not items:
                    # 简单分句生成
                    lines = [l.strip() for l in text.split("\n") if l.strip() and ("画面" in l or "场景" in l or "人物" in l)]
                    for i, line in enumerate(lines[:6]):
                        items.append((f"镜头{i+1}", f"3D rendered style, {line}, high quality, detailed, professional lighting, octane render"))
                if not items:
                    items.append(("默认场景", "3D rendered style, cinematic scene, high quality, detailed, professional lighting, octane render"))
                # 生成图片（多供应商：DashScope优先，Pollinations兜底）
                images = []
                sources = []
                for i, (name, prompt) in enumerate(items):
                    url, source = gen_image_multi(prompt, w, h, seed=i*100, dashscope_key=dk)
                    images.append((url, name))
                    sources.append(source)
                # 更新状态
                if st is None:
                    st = {}
                st["images"] = [img[0] for img in images]
                source_summary = {}
                for s in sources:
                    source_summary[s] = source_summary.get(s, 0) + 1
                source_str = "、".join([f"{k}({v}张)" for k, v in source_summary.items()])
                return f"✅ 生成了 {len(images)} 张3D建模图片（来源: {source_str}）", images, st
            model_btn.click(do_3d, [model_input, img_width, img_height, nvidia_input, sf_input, zhipu_input, dashscope_input, state],
                           [model_status, model_gallery, state])

        # ===== 模块5: AI视频生成 =====
        with gr.Column(visible=False) as col5:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">🎬 模块5：AI视频生成</h3><p style="color:#0369A1;">将角色图片通过AI模型生成动态视频，支持多图引用锁定角色形象</p></div>')

            # 生成模式切换
            video_mode = gr.Radio(
                ["🎬 AI动态视频生成（免费）", "🖼️ 图片轮播视频（备选）"],
                value="🎬 AI动态视频生成（免费）",
                label="生成模式"
            )

            # --- AI视频生成区域 ---
            with gr.Group() as ai_video_group:
                with gr.Row():
                    video_model_sel = gr.Dropdown(
                        [m[0] for m in VIDEO_MODELS], value=VIDEO_MODELS[0][0],
                        label="视频模型"
                    )
                    video_duration = gr.Slider(3, 10, value=5, step=1, label="视频时长（秒）")
                with gr.Row():
                    video_aspect = gr.Dropdown(
                        ["16:9 横屏", "9:16 竖屏", "1:1 方形"],
                        value="16:9 横屏", label="画面比例"
                    )

                gr.HTML('<div style="font-size:13px; color:#0369A1; margin:5px 0;">'
                        '💡 <b>视频模型说明</b>：<br>'
                        '• <b>Agnes AI</b>（推荐）— 无配额限制，免费，需在上方API设置中配置Key<br>'
                        '• <b>阿里万相</b> — 50秒免费额度，高质量，需在上方API设置中配置DashScope Key<br>'
                        '• <b>Pollinations系列</b> — 完全免费无需Key，速度较快但质量一般<br>'
                        '💡 <b>图生视频</b>：导入模块4的角色图片作为参考，AI会基于图片生成动态视频<br>'
                        '💡 <b>多图引用</b>：最多5张参考图，第一张为首帧，可锁定角色形象保证一致性<br>'
                        '💡 <b>自动降级</b>：首选模型失败时自动尝试其他供应商'
                        '</div>')

                # 参考图片选择
                with gr.Row():
                    import_imgs_btn5 = gr.Button("📋 从模块4导入图片", size="sm")
                    clear_imgs_btn5 = gr.Button("🗑️ 清空图片", size="sm")
                ref_gallery = gr.Gallery(label="参考图片（最多5张，第1张为角色首帧）", columns=5, height=200)
                # 隐藏的状态用于存储选中的图片URL
                ref_img_state = gr.State([])

                # 视频描述
                with gr.Row():
                    auto_prompt_btn5 = gr.Button("🔍 从镜头本自动提取描述", size="sm")
                video_prompt_input = gr.Textbox(
                    label="视频画面描述（英文效果更好）",
                    placeholder="例如：A young warrior walking through a neon-lit cyberpunk city street, cinematic camera following, rain falling, dramatic lighting",
                    lines=3
                )

                gen_ai_video_btn = gr.Button("🎬 生成AI视频", variant="primary")

            # --- 图片轮播区域（备选） ---
            with gr.Group(visible=False) as slideshow_group:
                gr.HTML('<div style="font-size:13px; color:#0369A1; margin:5px 0;">'
                        '💡 备选方案：用ffmpeg将静态图片拼接为轮播视频，速度快但无动态效果'
                        '</div>')
                duration_per = gr.Slider(2, 15, value=5, step=1, label="每张图片显示时长（秒）")
                slideshow_btn = gr.Button("🖼️ 生成轮播视频", variant="secondary")

            video_status = gr.Markdown("")
            video_output = gr.Video(label="生成的视频")

            # --- 事件处理 ---
            def import_images_5(st):
                if not st or not st.get("images"):
                    return [], [], "❌ 请先在模块4生成3D建模图片"
                urls = st["images"][:5]
                gallery_items = [(url, f"参考图{i+1}") for i, url in enumerate(urls)]
                return gallery_items, urls, f"✅ 已导入{len(urls)}张参考图片（最多5张）"

            import_imgs_btn5.click(import_images_5, state,
                [ref_gallery, ref_img_state, video_status])

            def clear_images_5():
                return [], [], ""

            clear_imgs_btn5.click(clear_images_5, None,
                [ref_gallery, ref_img_state, video_status])

            def auto_extract_prompt_5(st, nk, sk, zk):
                if not st or not st.get("shots"):
                    return "❌ 请先在模块3生成镜头本"
                prompts = extract_video_prompts(st["shots"], nk, sk, zk)
                if prompts:
                    # 拼接成文本
                    text = "\n".join([f"{p[0]}: {p[1]}" for p in prompts])
                    # 取第一个作为默认视频描述
                    first_prompt = prompts[0][1] if prompts else ""
                    return first_prompt
                return "❌ 未能提取视频描述，请手动输入"

            auto_prompt_btn5.click(auto_extract_prompt_5,
                [state, nvidia_input, sf_input, zhipu_input],
                video_prompt_input)

            def do_ai_video(st, prompt, model_name, duration, aspect_text, ref_urls, agnes_k, ds_k):
                if not prompt.strip():
                    return "❌ 请输入视频画面描述", None, st or {}
                # 解析模型名称
                model_id = dict([(m[0], m[1]) for m in VIDEO_MODELS]).get(model_name, "agnes-video-v2.0")
                # 解析画面比例
                aspect_map = {"16:9 横屏": "16:9", "9:16 竖屏": "9:16", "1:1 方形": "1:1"}
                aspect = aspect_map.get(aspect_text, "16:9")
                # 获取参考图片URL（最多5张）
                image_urls = ref_urls[:5] if ref_urls else None

                status_msg = f"⏳ 正在生成AI视频...\n模型: {model_name}\n时长: {duration}秒\n参考图片: {len(image_urls) if image_urls else 0}张\n请耐心等待1-5分钟"

                video_path, msg = gen_video_multi(
                    prompt, model_id, duration, aspect, image_urls, agnes_k, ds_k
                )
                if video_path:
                    if st is None:
                        st = {}
                    st["videos"] = [video_path]
                    return msg, video_path, st
                return msg, None, st or {}

            gen_ai_video_btn.click(do_ai_video,
                [state, video_prompt_input, video_model_sel, video_duration,
                 video_aspect, ref_img_state, agnes_input, dashscope_input],
                [video_status, video_output, state])

            def do_slideshow(st, dur):
                if not st or not st.get("images"):
                    return "❌ 请先在模块4生成3D建模图片", None, st or {}
                img_dir = tempfile.mkdtemp()
                local_imgs = []
                for i, url in enumerate(st["images"]):
                    path = download_image(url, img_dir)
                    if path:
                        local_imgs.append(path)
                if not local_imgs:
                    return "❌ 图片下载失败", None, st or {}
                video_path, msg = create_video_from_images(local_imgs, duration_per_img=dur)
                if video_path:
                    if st is None:
                        st = {}
                    st["videos"] = [video_path]
                    return msg, video_path, st
                return msg, None, st or {}

            slideshow_btn.click(do_slideshow, [state, duration_per],
                [video_status, video_output, state])

            # 模式切换显示/隐藏
            def switch_video_mode(mode):
                if "AI动态" in mode:
                    return gr.update(visible=True), gr.update(visible=False)
                else:
                    return gr.update(visible=False), gr.update(visible=True)
            video_mode.change(switch_video_mode, video_mode,
                [ai_video_group, slideshow_group])

        # ===== 模块6: 自动配音 =====
        with gr.Column(visible=False) as col6:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">🎙️ 模块6：自动配音</h3><p style="color:#0369A1;">将剧本对话转换为语音配音</p></div>')
            with gr.Row():
                import_btn6 = gr.Button("📋 从剧本导入", size="sm")
            tts_input = gr.Textbox(label="要配音的文本（对话内容）", placeholder="导入剧本或粘贴对话...", lines=8)
            with gr.Row():
                voice_sel = gr.Dropdown([v[0] for v in TTS_VOICES], value=TTS_VOICES[0][0], label="语音角色")
                tts_rate = gr.Slider(-50, 100, value=0, step=10, label="语速调节(%)")
            tts_btn = gr.Button("🎙️ 生成配音", variant="primary")
            tts_status = gr.Markdown("")
            tts_output = gr.Audio(label="配音音频")
            def import_for_tts(st):
                return st.get("script", "") if st else ""
            import_btn6.click(import_for_tts, state, tts_input)
            def do_tts(text, voice_name, rate, st):
                if not HAS_TTS:
                    return "❌ edge-tts 未安装，请在requirements.txt中添加 edge-tts", None
                if not text.strip():
                    return "❌ 请输入要配音的文本", None
                voice_id = dict(TTS_VOICES).get(voice_name, "zh-CN-XiaoxiaoNeural")
                audio_path, msg = gen_tts(text, voice_id, rate)
                if audio_path:
                    if st is None:
                        st = {}
                    st["voiceover"] = audio_path
                    return msg, audio_path
                return msg, None
            tts_btn.click(do_tts, [tts_input, voice_sel, tts_rate, state], [tts_status, tts_output])

        # ===== 模块7: 背景音乐 =====
        with gr.Column(visible=False) as col7:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">🎵 模块7：背景音乐</h3><p style="color:#0369A1;">自动生成背景音乐，或上传自己的音乐文件</p></div>')
            with gr.Row():
                music_mood = gr.Dropdown(["calm（宁静）", "tense（紧张）", "happy（欢快）", "sad（忧伤）"], value="calm（宁静）", label="音乐风格")
                music_dur = gr.Slider(10, 120, value=30, step=5, label="时长（秒）")
            with gr.Row():
                music_btn = gr.Button("🎵 生成背景音乐", variant="primary")
                music_upload = gr.Audio(label="或上传音乐文件", type="filepath")
            music_status = gr.Markdown("")
            music_output = gr.Audio(label="背景音乐")
            def do_music(mood_text, dur, upload, st):
                # 优先使用上传的文件
                if upload and os.path.exists(upload):
                    if st is None:
                        st = {}
                    st["bgm"] = upload
                    return "✅ 已使用上传的音乐文件", upload
                # 生成音乐
                mood_key = mood_text.split("（")[0] if "（" in mood_text else "calm"
                path, msg = gen_bgm(dur, mood_key)
                if path:
                    if st is None:
                        st = {}
                    st["bgm"] = path
                    return msg, path
                return msg, None
            music_btn.click(do_music, [music_mood, music_dur, music_upload, state], [music_status, music_output])

        # ===== 模块8: 合成视频 =====
        with gr.Column(visible=False) as col8:
            gr.HTML('<div class="module-card"><h3 style="color:#0C4A6E;">🎞️ 模块8：合成单集视频</h3><p style="color:#0369A1;">将分镜头视频、配音、背景音乐合成为最终视频</p></div>')
            with gr.Row():
                use_voiceover = gr.Checkbox(value=True, label="包含配音")
                use_bgm = gr.Checkbox(value=True, label="包含背景音乐")
            final_btn = gr.Button("🎞️ 合成最终视频", variant="primary")
            final_status = gr.Markdown("")
            final_output = gr.Video(label="最终视频")
            def do_final(st, use_vo, use_bg):
                if not st or not st.get("videos"):
                    return "❌ 请先在模块5生成分镜头视频", None
                video_path = st["videos"][0]
                audio_path = None
                # 选择音频源
                if use_vo and st.get("voiceover"):
                    audio_path = st["voiceover"]
                elif use_bg and st.get("bgm"):
                    audio_path = st["bgm"]
                if use_vo and use_bg and st.get("voiceover") and st.get("bgm"):
                    # 先合并配音和背景音乐
                    merged_audio = tempfile.mktemp(suffix=".mp3")
                    try:
                        cmd = [FFMPEG_PATH, "-y", "-i", st["voiceover"], "-i", st["bgm"],
                               "-filter_complex", "[0:a]volume=1.0[a1];[1:a]volume=0.3[a2];[a1][a2]amix=inputs=2:duration=first",
                               "-c:a", "aac", merged_audio]
                        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                        if result.returncode == 0 and os.path.exists(merged_audio):
                            audio_path = merged_audio
                    except:
                        audio_path = st["voiceover"]  # 降级只用配音
                if not audio_path:
                    return "✅ 未选择音频，输出纯视频", video_path
                # 合并视频和音频
                output, msg = merge_video_audio(video_path, audio_path)
                if output:
                    if st is None:
                        st = {}
                    st["final_video"] = output
                    return msg, output
                return msg, None
            final_btn.click(do_final, [state, use_voiceover, use_bgm], [final_status, final_output])

        # ===== 模块切换逻辑 =====
        all_cols = [col1, col2, col3, col4, col5, col6, col7, col8]
        for i, btn in enumerate(nav_btns):
            btn.click(
                lambda idx=i: [gr.update(visible=(j == idx)) for j in range(8)],
                outputs=all_cols
            )

    return app


# ============ 启动 ============

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=True,
        inbrowser=True,
    )

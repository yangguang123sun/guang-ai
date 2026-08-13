#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
光之暗面 | 免费AI全能平台 v1.1
综合AI使用平台 - 聊天、图像、语音、编程、视频、工具导航
新增 GPT-5.6 Luna 模型支持
部署到魔搭社区(ModelScope)，端口 7860
"""

import os
import json
import random
import time
import asyncio
import requests
import edge_tts
import gradio as gr
from urllib.parse import quote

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


# ==================== 全局配置 ====================

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = "https://api.openai.com/v1"

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(WORK_DIR, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

# 模型映射（显示名 -> 模型ID）
# GPT-5.6 系列走 OpenAI API，其余走 NVIDIA NIM API
# 模型ID可前往 https://build.nvidia.com 查看最新列表
MODELS = {
    "GPT-5.6 Luna (OpenAI·推荐)": "gpt-5.6-luna",
    "GPT-5.6 Terra (OpenAI)": "gpt-5.6-terra",
    "DeepSeek V4 Flash": "deepseek-ai/deepseek-v4-flash",
    "DeepSeek V4 Pro": "deepseek-ai/deepseek-v4-pro",
    "Llama 3.1 70B": "meta/llama-3.1-70b-instruct",
    "Llama 3.1 405B": "meta/llama-3.1-405b-instruct",
    "GLM-4 9B": "zai-org/glm-4-9b-chat",
    "Qwen2.5 7B": "qwen/qwen2.5-7b-instruct",
}

# TTS 语音列表（显示名 -> edge-tts 语音ID）
TTS_VOICES = {
    "晓晓 (女·温柔)": "zh-CN-XiaoxiaoNeural",
    "云扬 (男·沉稳)": "zh-CN-YunyangNeural",
    "云希 (男·成熟)": "zh-CN-YunxiNeural",
    "晓辰 (女·活泼)": "zh-CN-XiaochenNeural",
    "晓涵 (女·知性)": "zh-CN-XiaohanNeural",
    "晓梦 (女·甜美)": "zh-CN-XiaomengNeural",
    "晓秋 (女·温暖)": "zh-CN-XiaoqiuNeural",
    "晓睿 (女·干练)": "zh-CN-XiaoruiNeural",
    "晓双 (女·邻家)": "zh-CN-XiaoshuangNeural",
    "晓颜 (女·清新)": "zh-CN-XiaoyanNeural",
    "晓悠 (女·治愈)": "zh-CN-XiaoyouNeural",
    "云枫 (男·磁性)": "zh-CN-YunfengNeural",
    "Jenny (EN·Female)": "en-US-JennyNeural",
    "Guy (EN·Male)": "en-US-GuyNeural",
    "Aria (EN·Female)": "en-US-AriaNeural",
    "Davis (EN·Male)": "en-US-DavisNeural",
}

# 编程助手系统提示词
CODE_SYSTEM_PROMPT = (
    "你是一个专业的编程助手，精通Python、JavaScript、Java、C++、Go、Rust等多种编程语言。"
    "请提供准确、高效、安全的代码，并附带必要的注释和说明。"
)

# 快捷提示模板
QUICK_PROMPTS = {
    "🐍 Python代码": "请帮我写一段Python代码，实现以下功能：\n\n",
    "🌐 前端开发": "请帮我实现一个前端页面，具体需求如下：\n\n",
    "⚡ 算法题解": "请帮我分析和解决以下算法题：\n\n题目描述：\n",
    "🔍 代码审查": "请帮我审查以下代码，指出潜在问题并给出优化建议：\n\n```\n\n```",
    "🐛 Bug修复": "我遇到了一个Bug，请帮我分析和修复：\n\n错误信息：\n\n相关代码：\n```",
}


# ==================== CSS 样式 ====================

CUSTOM_CSS = """
/* ===== 全局 ===== */
.gradio-container {
    max-width: 1400px !important;
    background: #0a0a0f !important;
    color: #e2e8f0 !important;
}
body {
    background: #0a0a0f !important;
}

/* ===== 顶部标题 ===== */
.app-header {
    text-align: center;
    padding: 28px 0 16px;
    border-bottom: 1px solid rgba(139, 92, 246, 0.12);
    margin-bottom: 16px;
}
.gradient-title {
    background: linear-gradient(90deg, #8b5cf6, #06b6d4, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.6rem;
    font-weight: 900;
    letter-spacing: 3px;
    display: inline-block;
}
.app-subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-top: 6px;
    letter-spacing: 1px;
}
.app-badges {
    margin-top: 12px;
    display: flex;
    justify-content: center;
    gap: 10px;
    flex-wrap: wrap;
}
.app-badge {
    background: rgba(139, 92, 246, 0.1);
    border: 1px solid rgba(139, 92, 246, 0.25);
    color: #a78bfa;
    padding: 3px 14px;
    border-radius: 20px;
    font-size: 0.8rem;
}
.app-version-badge {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.2), rgba(6, 182, 212, 0.15));
    border: 1px solid rgba(139, 92, 246, 0.35);
    color: #c4b5fd;
    padding: 3px 14px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}

/* ===== Tab 导航 ===== */
.gradio-container .tab-nav {
    background: rgba(18, 18, 26, 0.6);
    border-radius: 10px;
    padding: 5px;
    gap: 3px;
    border: 1px solid rgba(139, 92, 246, 0.1);
    flex-wrap: wrap !important;
}
.gradio-container .tab-nav button {
    color: #94a3b8 !important;
    font-weight: 500;
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 0.9rem;
    transition: all 0.25s;
}
.gradio-container .tab-nav button:hover {
    color: #c4b5fd !important;
}
.gradio-container .tab-nav button.selected {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.25), rgba(6, 182, 212, 0.15)) !important;
    color: #e2e8f0 !important;
    box-shadow: 0 0 12px rgba(139, 92, 246, 0.15);
}

/* ===== 面板/卡片 ===== */
.gradio-container .gr-block,
.gradio-container .gr-panel {
    background: rgba(26, 26, 46, 0.5) !important;
    border: 1px solid rgba(139, 92, 246, 0.1) !important;
    border-radius: 10px !important;
}

/* ===== 按钮 ===== */
.gradio-container .gr-button-primary,
.gradio-container button.primary {
    background: linear-gradient(135deg, #8b5cf6, #7c3aed) !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600;
    border-radius: 8px !important;
    transition: all 0.25s;
}
.gradio-container .gr-button-primary:hover,
.gradio-container button.primary:hover {
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.35);
    transform: translateY(-1px);
}
.gradio-container .gr-button-secondary {
    background: rgba(139, 92, 246, 0.08) !important;
    border: 1px solid rgba(139, 92, 246, 0.2) !important;
    color: #a78bfa !important;
    border-radius: 8px !important;
}
.gradio-container .gr-button-secondary:hover {
    background: rgba(139, 92, 246, 0.15) !important;
    border-color: rgba(139, 92, 246, 0.4) !important;
}

/* ===== 输入框 ===== */
.gradio-container input[type="text"],
.gradio-container textarea,
.gradio-container .gr-textbox input,
.gradio-container .gr-textbox textarea {
    background: rgba(10, 10, 15, 0.7) !important;
    border: 1px solid rgba(139, 92, 246, 0.15) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}
.gradio-container input[type="text"]:focus,
.gradio-container textarea:focus {
    border-color: rgba(139, 92, 246, 0.4) !important;
    box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.1) !important;
}

/* ===== 下拉框 ===== */
.gradio-container .gr-dropdown {
    background: rgba(10, 10, 15, 0.7) !important;
    border: 1px solid rgba(139, 92, 246, 0.15) !important;
    border-radius: 8px !important;
}

/* ===== 滑块 ===== */
.gradio-container input[type="range"] {
    accent-color: #8b5cf6;
}

/* ===== 聊天框 ===== */
.gradio-container .gr-chatbot,
.gradio-container .chatbot {
    background: rgba(10, 10, 15, 0.6) !important;
    border: 1px solid rgba(139, 92, 246, 0.12) !important;
    border-radius: 12px !important;
}
.gradio-container .message-wrap .message {
    border-radius: 10px !important;
}

/* ===== Gallery ===== */
.gradio-container .gr-gallery,
.gradio-container .gallery {
    background: rgba(10, 10, 15, 0.4) !important;
    border: 1px solid rgba(139, 92, 246, 0.1) !important;
    border-radius: 12px !important;
}

/* ===== 工具卡片 HTML ===== */
.tools-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
    gap: 18px;
    padding: 8px 0;
}
.tool-card {
    background: linear-gradient(135deg, rgba(26, 26, 46, 0.8), rgba(18, 18, 26, 0.9));
    border: 1px solid rgba(139, 92, 246, 0.15);
    border-radius: 14px;
    padding: 22px;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.tool-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(139, 92, 246, 0.4), transparent);
}
.tool-card:hover {
    border-color: rgba(139, 92, 246, 0.4);
    box-shadow: 0 4px 24px rgba(139, 92, 246, 0.12);
    transform: translateY(-2px);
}
.tool-card h3 {
    color: #e2e8f0;
    font-size: 1.25rem;
    margin: 0 0 6px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.tool-card .tool-desc {
    color: #94a3b8;
    font-size: 0.9rem;
    line-height: 1.6;
    margin: 8px 0 14px;
}
.tool-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 14px;
}
.tool-tags .tag {
    background: rgba(139, 92, 246, 0.1);
    color: #a78bfa;
    padding: 3px 10px;
    border-radius: 16px;
    font-size: 0.75rem;
    border: 1px solid rgba(139, 92, 246, 0.15);
}
.tool-tags .tag-free {
    background: rgba(6, 182, 212, 0.1);
    color: #67e8f9;
    border-color: rgba(6, 182, 212, 0.15);
}
.tool-tags .tag-hot {
    background: rgba(236, 72, 153, 0.1);
    color: #f9a8d4;
    border-color: rgba(236, 72, 153, 0.15);
}
.visit-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: linear-gradient(135deg, #8b5cf6, #06b6d4);
    color: #fff !important;
    padding: 8px 20px;
    border-radius: 8px;
    text-decoration: none;
    font-weight: 600;
    font-size: 0.88rem;
    transition: all 0.25s;
}
.visit-btn:hover {
    box-shadow: 0 0 16px rgba(139, 92, 246, 0.35);
    transform: translateY(-1px);
}

/* ===== 分类标题 ===== */
.category-title {
    color: #a78bfa;
    font-size: 1.35rem;
    font-weight: 700;
    margin: 28px 0 14px;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(139, 92, 246, 0.15);
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ===== 快捷按钮 ===== */
.quick-btn {
    background: rgba(139, 92, 246, 0.06) !important;
    border: 1px solid rgba(139, 92, 246, 0.2) !important;
    color: #c4b5fd !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    text-align: left !important;
    font-size: 0.88rem !important;
    transition: all 0.25s;
    cursor: pointer;
    width: 100%;
}
.quick-btn:hover {
    background: rgba(139, 92, 246, 0.14) !important;
    border-color: rgba(139, 92, 246, 0.4) !important;
}

/* ===== 页脚 ===== */
.app-footer {
    text-align: center;
    padding: 24px 0;
    color: #64748b;
    font-size: 0.82rem;
    border-top: 1px solid rgba(139, 92, 246, 0.08);
    margin-top: 20px;
}
.app-footer a {
    color: #8b5cf6;
    text-decoration: none;
}

/* ===== 滚动条 ===== */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb {
    background: rgba(139, 92, 246, 0.25);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(139, 92, 246, 0.4); }

/* ===== 面板标签 ===== */
.gradio-container label,
.gradio-container .gr-box label {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
}

/* ===== 标签页内容区 ===== */
.gradio-container .tabitem {
    padding: 16px 0 !important;
}
"""


# ==================== API 功能函数 ====================

def nim_chat_stream(message, history, model_name, system_prompt, temperature, max_tokens):
    """Nvidia NIM API 流式聊天 - 通用函数"""
    if not message or not message.strip():
        yield history, ""
        return

    if not NVIDIA_API_KEY:
        new_history = list(history) if history else []
        new_history.append({"role": "user", "content": message})
        new_history.append({"role": "assistant", "content": ""})
        error_msg = (
            "⚠️ **未检测到 NVIDIA_API_KEY 环境变量**\n\n"
            "请按以下步骤配置：\n"
            "1. 访问 [NVIDIA build](https://build.nvidia.com) 注册并获取 API Key\n"
            "2. 在环境变量中设置 `NVIDIA_API_KEY`\n"
            "3. 重启应用后即可使用\n\n"
            "💡 图像生成、语音合成、视频导航和工具导航功能无需 API Key，可直接使用。"
        )
        new_history[-1]["content"] = error_msg
        yield new_history, ""
        return

    model_id = MODELS.get(model_name, list(MODELS.values())[0])

    # 构建 API 请求消息
    api_messages = []
    if system_prompt and system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})

    if history:
        for msg in history:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role and content:
                api_messages.append({"role": role, "content": content})

    api_messages.append({"role": "user", "content": message})

    # 添加用户消息到历史
    new_history = list(history) if history else []
    new_history.append({"role": "user", "content": message})
    new_history.append({"role": "assistant", "content": ""})

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    payload = {
        "model": model_id,
        "messages": api_messages,
        "temperature": max(0.0, min(2.0, float(temperature))),
        "max_tokens": int(max_tokens),
        "stream": True,
    }

    try:
        response = requests.post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=120,
        )

        if response.status_code != 200:
            error_text = response.text
            try:
                error_json = response.json()
                error_detail = error_json.get("detail", "")
                if error_detail:
                    if isinstance(error_detail, list):
                        error_msg = "; ".join(str(d) for d in error_detail[:3])
                    else:
                        error_msg = str(error_detail)
                else:
                    error_msg = error_json.get("message", error_text[:500])
            except Exception:
                error_msg = error_text[:500] if error_text else "未知错误"

            new_history[-1]["content"] = f"⚠️ **API 请求失败** (HTTP {response.status_code})\n\n模型: `{model_id}`\n错误: {error_msg}"
            yield new_history, ""
            return

        partial = ""
        in_reasoning = False
        in_response = False

        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            if not line_str.startswith("data: "):
                continue
            data = line_str[6:]
            if data.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                # 处理 reasoning_content（DeepSeek R1 系列的思考过程）
                reasoning = delta.get("reasoning_content", "")
                content = delta.get("content", "")

                if reasoning:
                    if not in_reasoning:
                        partial += "> 🧠 **思考过程**\n\n"
                        in_reasoning = True
                    partial += reasoning

                if content:
                    if in_reasoning and not in_response:
                        partial += "\n\n---\n\n**回答：**\n\n"
                        in_response = True
                    partial += content

                if partial:
                    new_history[-1]["content"] = partial
                    yield new_history, ""

            except json.JSONDecodeError:
                continue

        if not partial:
            partial = "（模型返回了空响应，请尝试重新提问或更换模型。）"
            new_history[-1]["content"] = partial
            yield new_history, ""

    except requests.exceptions.Timeout:
        new_history[-1]["content"] = "⚠️ 请求超时，请稍后重试。如果持续超时，请尝试切换到更小的模型。"
        yield new_history, ""
    except requests.exceptions.ConnectionError:
        new_history[-1]["content"] = "⚠️ 网络连接失败，请检查网络后重试。"
        yield new_history, ""
    except Exception as e:
        new_history[-1]["content"] = f"⚠️ 发生错误：{str(e)}"
        yield new_history, ""


def openai_chat_stream(message, history, model_name, system_prompt, temperature, max_tokens):
    """OpenAI API 流式聊天 - 支持 GPT-5.6 Luna/Terra 等模型"""
    if not message or not message.strip():
        yield history, ""
        return

    if not OPENAI_API_KEY:
        new_history = list(history) if history else []
        new_history.append({"role": "user", "content": message})
        new_history.append({"role": "assistant", "content": ""})
        error_msg = (
            "⚠️ **未检测到 OPENAI_API_KEY 环境变量**\n\n"
            "GPT-5.6 系列模型需要 OpenAI API Key 才能使用。\n\n"
            "请按以下步骤配置：\n"
            "1. 访问 [OpenAI Platform](https://platform.openai.com/api-keys) 获取 API Key\n"
            "2. 在环境变量中设置 `OPENAI_API_KEY`\n"
            "3. 重启应用后即可使用 GPT-5.6 Luna\n\n"
            "💡 如果没有 OpenAI Key，请选择 DeepSeek、Llama 等模型（走 NVIDIA NIM，免费使用）。"
        )
        new_history[-1]["content"] = error_msg
        yield new_history, ""
        return

    model_id = MODELS.get(model_name, "gpt-5.6-luna")

    # 构建 API 请求消息
    api_messages = []
    if system_prompt and system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})

    if history:
        for msg in history:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role and content:
                api_messages.append({"role": role, "content": content})

    api_messages.append({"role": "user", "content": message})

    # 添加用户消息到历史
    new_history = list(history) if history else []
    new_history.append({"role": "user", "content": message})
    new_history.append({"role": "assistant", "content": ""})

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model_id,
        "messages": api_messages,
        "temperature": max(0.0, min(2.0, float(temperature))),
        "max_tokens": int(max_tokens),
        "stream": True,
    }

    try:
        response = requests.post(
            f"{OPENAI_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=120,
        )

        if response.status_code != 200:
            error_text = response.text
            try:
                error_json = response.json()
                error_detail = error_json.get("detail", "")
                if error_detail:
                    if isinstance(error_detail, list):
                        error_msg = "; ".join(str(d) for d in error_detail[:3])
                    else:
                        error_msg = str(error_detail)
                else:
                    error_msg = error_json.get("message", error_text[:500])
            except Exception:
                error_msg = error_text[:500] if error_text else "未知错误"

            new_history[-1]["content"] = f"⚠️ **OpenAI API 请求失败** (HTTP {response.status_code})\n\n模型: `{model_id}`\n错误: {error_msg}"
            yield new_history, ""
            return

        partial = ""
        in_reasoning = False
        in_response = False

        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            if not line_str.startswith("data: "):
                continue
            data = line_str[6:]
            if data.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                # 处理 reasoning_content（GPT-5.6 Luna 的 Think 功能）
                reasoning = delta.get("reasoning_content", "")
                content = delta.get("content", "")

                if reasoning:
                    if not in_reasoning:
                        partial += "> 🧠 **思考过程 (GPT-5.6 Think)**\n\n"
                        in_reasoning = True
                    partial += reasoning

                if content:
                    if in_reasoning and not in_response:
                        partial += "\n\n---\n\n**回答：**\n\n"
                        in_response = True
                    partial += content

                if partial:
                    new_history[-1]["content"] = partial
                    yield new_history, ""

            except json.JSONDecodeError:
                continue

        if not partial:
            partial = "（模型返回了空响应，请尝试重新提问或更换模型。）"
            new_history[-1]["content"] = partial
            yield new_history, ""

    except requests.exceptions.Timeout:
        new_history[-1]["content"] = "⚠️ 请求超时，请稍后重试。如果持续超时，请尝试切换到更小的模型。"
        yield new_history, ""
    except requests.exceptions.ConnectionError:
        new_history[-1]["content"] = "⚠️ 网络连接失败，请检查网络后重试。"
        yield new_history, ""
    except Exception as e:
        new_history[-1]["content"] = f"⚠️ 发生错误：{str(e)}"
        yield new_history, ""


def smart_chat_stream(message, history, model_name, system_prompt, temperature, max_tokens):
    """智能路由函数 - 根据模型名称自动选择 API 端点

    - GPT-5.6 系列模型 + 有 OPENAI_API_KEY → 走 OpenAI API
    - 其他模型 → 走 NVIDIA NIM API
    """
    model_id = MODELS.get(model_name, "")
    if model_id.startswith("gpt-5.6") and OPENAI_API_KEY:
        yield from openai_chat_stream(message, history, model_name, system_prompt, temperature, max_tokens)
    else:
        yield from nim_chat_stream(message, history, model_name, system_prompt, temperature, max_tokens)


def generate_images(prompt, width, height, seed, num_images, lock_seed):
    """使用 Pollinations.ai 生成图片"""
    if not prompt or not prompt.strip():
        raise gr.Error("请输入图片描述提示词")

    prompt = prompt.strip()
    images = []
    errors = []

    for i in range(num_images):
        actual_seed = int(seed) if (lock_seed and seed is not None and int(seed) >= 0) else random.randint(0, 999999)
        encoded_prompt = quote(prompt, safe="")
        url = (
            f"https://image.pollinations.ai/prompt/{encoded_prompt}"
            f"?width={width}&height={height}&seed={actual_seed}&nologo=true"
        )

        try:
            resp = requests.get(url, timeout=180)
            if resp.status_code == 200 and len(resp.content) > 1000:
                img_path = os.path.join(TEMP_DIR, f"img_{int(time.time() * 1000)}_{i}.png")
                with open(img_path, "wb") as f:
                    f.write(resp.content)
                images.append((img_path, f"Seed: {actual_seed} · {width}×{height}"))
            else:
                errors.append(f"图片{i+1}生成失败 (HTTP {resp.status_code})")
        except requests.exceptions.Timeout:
            errors.append(f"图片{i+1}生成超时")
        except Exception as e:
            errors.append(f"图片{i+1}错误: {str(e)[:80]}")

    if not images:
        error_detail = "\n".join(errors) if errors else "未知错误"
        raise gr.Error(f"图片生成失败：\n{error_detail}\n\n请检查网络连接或稍后重试。")

    return images


async def generate_tts(text, voice_name, rate, volume):
    """使用 edge-tts 生成语音"""
    if not text or not text.strip():
        raise gr.Error("请输入要合成的文本内容")

    if len(text) > 5000:
        raise gr.Error("文本长度不能超过 5000 字符，请缩短后重试")

    voice_id = TTS_VOICES.get(voice_name, "zh-CN-XiaoxiaoNeural")
    rate_str = f"{int(rate):+d}%"
    volume_str = f"{int(volume):+d}%"

    try:
        communicate = edge_tts.Communicate(text, voice_id, rate=rate_str, volume=volume_str)
        audio_path = os.path.join(TEMP_DIR, f"tts_{int(time.time() * 1000)}.mp3")
        await communicate.save(audio_path)
        return audio_path
    except Exception as e:
        raise gr.Error(f"语音合成失败：{str(e)}")


# ==================== HTML 模板 ====================

def get_video_tools_html():
    """Tab 5: AI 视频创作 - 导航卡片"""
    tools = [
        {
            "name": "🎬 Gnes AI",
            "desc": "全模态API免费开放，支持自动化视频流水线，从文本到视频一键生成。",
            "tags": [("视频生成", ""), ("API开放", ""), ("自动化", "free")],
            "url": "https://gnes.ai",
        },
        {
            "name": "📱 Vivideo",
            "desc": "专注 TikTok / Reels / Shorts 短视频创作，AI自动剪辑、字幕、特效。",
            "tags": [("短视频", ""), ("自动剪辑", ""), ("免费", "free")],
            "url": "https://www.google.com/search?q=Vivideo+AI",
        },
        {
            "name": "🎭 Pavo",
            "desc": "不限时免费图片、视频、短剧创作平台，一站式AI内容生产。",
            "tags": [("图片视频", ""), ("短剧", ""), ("不限时免费", "free")],
            "url": "https://pavo.ai",
        },
        {
            "name": "🎨 SeaArt",
            "desc": "集图片与视频创作编辑于一体，提供丰富的AI艺术风格和模板。",
            "tags": [("图片视频", ""), ("编辑器", ""), ("免费", "free")],
            "url": "https://www.seaart.ai",
        },
        {
            "name": "🔮 Stable Diffusion",
            "desc": "开源图像生成模型，支持本地部署，完全免费，社区生态丰富。",
            "tags": [("开源", ""), ("本地部署", ""), ("完全免费", "free")],
            "url": "https://stability.ai",
        },
        {
            "name": "⚡ FLUX",
            "desc": "由 Black Forest Labs 开发的开源图像生成模型，质量出色，可本地运行。",
            "tags": [("开源", ""), ("高质量", ""), ("免费", "free")],
            "url": "https://blackforestlabs.ai",
        },
    ]

    cards_html = ""
    for t in tools:
        tags_html = ""
        for label, tag_type in t["tags"]:
            cls = f"tag tag-{tag_type}" if tag_type else "tag"
            tags_html += f'<span class="{cls}">{label}</span>'

        cards_html += f"""
        <div class="tool-card">
            <h3>{t['name']}</h3>
            <p class="tool-desc">{t['desc']}</p>
            <div class="tool-tags">{tags_html}</div>
            <a href="{t['url']}" target="_blank" rel="noopener noreferrer" class="visit-btn">访问工具 →</a>
        </div>
        """

    intro = """
    <div style="margin-bottom: 20px; color: #94a3b8; font-size: 0.95rem; line-height: 1.7;">
        📽️ 以下收录了多款优秀的 <strong style="color:#a78bfa;">免费 AI 视频与图像创作工具</strong>。
        点击「访问工具」即可在新窗口打开。部分工具为开源项目，可本地部署完全免费使用。
    </div>
    """

    return f'<div>{intro}<div class="tools-grid">{cards_html}</div></div>'


def get_tools_nav_html():
    """Tab 6: 免费 AI 工具导航"""
    categories = [
        {
            "title": "💬 AI 聊天",
            "tools": [
                ("DeepSeek", "免费AI聊天，深度推理能力强", "免费使用", "https://chat.deepseek.com"),
                ("Kimi", "200万字超长上下文，文档分析利器", "免费使用", "https://kimi.moonshot.cn"),
                ("Microsoft Copilot", "深度集成Windows，GPT-4驱动", "免费使用", "https://copilot.microsoft.com"),
                ("ChatGPT 免费版", "GPT-5.6 Luna免费无限聊天", "免费版", "https://chat.openai.com"),
                ("Claude 免费版", "Anthropic出品，擅长长文分析和写作", "免费版", "https://claude.ai"),
                ("Gemini 免费版", "Google出品，多模态理解能力强", "免费版", "https://gemini.google.com"),
            ],
        },
        {
            "title": "🎨 AI 图像",
            "tools": [
                ("智谱清言", "免费2K高清图片生成，中文理解优秀", "免费2K", "https://image.z.ai"),
                ("Meta Muse", "Instagram/WhatsApp可直接使用的AI绘图", "免费", "https://muse.meta.com"),
                ("Pollinations AI", "完全免费无水印，API开放可集成", "完全免费", "https://pollinations.ai"),
                ("SeaArt", "免费图片视频创作，风格丰富", "免费额度", "https://www.seaart.ai"),
            ],
        },
        {
            "title": "🔊 AI 音频",
            "tools": [
                ("Voicebox", "开源语音克隆，支持自定义声音", "开源免费", "https://github.com/statsconsole/voicebox"),
                ("Clear Speak", "免费离线TTS，多语言支持", "免费离线", "https://www.google.com/search?q=Clear+Speak+TTS"),
                ("Echo AI Audio", "AI音频工作室，音乐与语音一体化", "免费试用", "https://www.google.com/search?q=Echo+AI+Audio"),
                ("acemusic.ai", "免费可商用AI音乐生成", "免费可商用", "https://acemusic.ai"),
            ],
        },
        {
            "title": "🎬 AI 视频",
            "tools": [
                ("Gnes AI", "全模态API免费开放，自动化视频流水线", "免费API", "https://gnes.ai"),
                ("Vivideo", "专注TikTok/Reels/Shorts短视频创作", "免费", "https://www.google.com/search?q=Vivideo+AI"),
                ("Pavo", "不限时免费图片视频短剧创作", "不限时免费", "https://pavo.ai"),
            ],
        },
        {
            "title": "🛠️ 其他工具",
            "tools": [
                ("awesome-free-ai-tools", "230+免费AI工具合集，持续更新", "开源项目", "https://github.com/xxx/awesome-free-ai-tools"),
            ],
        },
    ]

    html_parts = []
    for cat in categories:
        cards = ""
        for name, desc, free_label, url in cat["tools"]:
            cards += f"""
            <div class="tool-card">
                <h3>{name}</h3>
                <p class="tool-desc">{desc}</p>
                <div class="tool-tags">
                    <span class="tag tag-free">{free_label}</span>
                </div>
                <a href="{url}" target="_blank" rel="noopener noreferrer" class="visit-btn">访问工具 →</a>
            </div>
            """
        html_parts.append(f'<div class="category-title">{cat["title"]}</div><div class="tools-grid">{cards}</div>')

    intro = """
    <div style="margin-bottom: 8px; color: #94a3b8; font-size: 0.95rem; line-height: 1.7;">
        🔍 精选 <strong style="color:#a78bfa;">免费 AI 工具大全</strong>，涵盖聊天、图像、音频、视频、编程等领域。
        所有工具均提供免费使用或免费额度，点击卡片即可访问。
    </div>
    """

    return f'<div>{intro}{"".join(html_parts)}</div>'


# ==================== Gradio UI 构建 ====================

def build_app():
    """构建 Gradio 应用"""

    with gr.Blocks(
        title="光之暗面 | 免费AI全能平台 v1.1",
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="cyan",
            neutral_hue="slate",
        ),
    ) as app:

        # ===== 顶部标题 =====
        gr.HTML("""
        <div class="app-header">
            <div class="gradient-title">🌌 光之暗面</div>
            <div class="app-subtitle">免费AI全能平台 · 聊天 · 图像 · 语音 · 编程 · 视频 · 工具</div>
            <div class="app-badges">
                <span class="app-badge">🤖 多模型支持</span>
                <span class="app-badge">🎨 免费图像生成</span>
                <span class="app-badge">🔊 免费语音合成</span>
                <span class="app-badge">💻 编程助手</span>
                <span class="app-badge">🧰 230+工具导航</span>
                <span class="app-version-badge">✨ v1.1 · 新增 GPT-5.6 Luna</span>
            </div>
        </div>
        """)

        with gr.Tabs() as tabs:

            # ===================== Tab 1: AI 聊天与助手 =====================
            with gr.Tab("🤖 AI 聊天"):
                gr.HTML('<div style="color:#a78bfa; font-size:1.1rem; font-weight:600; margin-bottom:12px;">AI 聊天与助手</div><div style="color:#94a3b8; font-size:0.88rem; margin-bottom:16px;">支持 GPT-5.6 Luna、DeepSeek、Llama 等多模型切换，流式输出、多轮对话，智能路由自动选择最佳 API</div>')

                with gr.Row():
                    # 左侧对话区
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            value=[],
                            height=520,
                            show_label=False,
                            placeholder="💬 开始与 AI 对话吧！推荐使用 GPT-5.6 Luna 体验最新 AI 能力。在下方输入消息并按回车发送。",
                        )
                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="输入消息，按回车发送...",
                                show_label=False,
                                scale=8,
                                lines=1,
                                max_lines=4,
                            )
                            send_btn = gr.Button("发送", variant="primary", scale=1)
                            clear_btn = gr.Button("清空", variant="secondary", scale=1)

                    # 右侧设置面板
                    with gr.Column(scale=1):
                        gr.HTML('<div style="color:#a78bfa; font-size:0.9rem; font-weight:600; margin-bottom:8px;">⚙️ 模型设置</div>')
                        model_dd = gr.Dropdown(
                            choices=list(MODELS.keys()),
                            value=list(MODELS.keys())[0],
                            label="选择模型",
                            show_label=False,
                            interactive=True,
                        )
                        sys_prompt = gr.Textbox(
                            value="你是一个智能AI助手，请用中文友好地回答用户的问题。你可以帮助用户解答各种问题，包括知识问答、创意写作、翻译等。",
                            label="系统提示词",
                            lines=4,
                            max_lines=8,
                        )
                        temp_slider = gr.Slider(
                            minimum=0.0, maximum=2.0, value=0.7, step=0.1,
                            label="温度 (Temperature)",
                        )
                        max_tokens_slider = gr.Slider(
                            minimum=256, maximum=8192, value=2048, step=256,
                            label="最大 Token 数",
                        )

                        # API 状态提示
                        if NVIDIA_API_KEY:
                            gr.HTML('<div style="color:#67e8f9; font-size:0.8rem; padding:8px; background:rgba(6,182,212,0.06); border-radius:6px; border:1px solid rgba(6,182,212,0.15);">✅ 已检测到 NVIDIA_API_KEY</div>')
                        else:
                            gr.HTML('<div style="color:#f9a8d4; font-size:0.8rem; padding:8px; background:rgba(236,72,153,0.06); border-radius:6px; border:1px solid rgba(236,72,153,0.15);">⚠️ 未检测到 NVIDIA_API_KEY，请设置环境变量</div>')

                        if OPENAI_API_KEY:
                            gr.HTML('<div style="color:#67e8f9; font-size:0.8rem; padding:8px; background:rgba(6,182,212,0.06); border-radius:6px; border:1px solid rgba(6,182,212,0.15); margin-top:8px;">✅ 已检测到 OPENAI_API_KEY（GPT-5.6 可用）</div>')
                        else:
                            gr.HTML('<div style="color:#f9a8d4; font-size:0.8rem; padding:8px; background:rgba(236,72,153,0.06); border-radius:6px; border:1px solid rgba(236,72,153,0.15); margin-top:8px;">⚠️ 未检测到 OPENAI_API_KEY，GPT-5.6 模型不可用</div>')

                # 事件绑定（使用智能路由函数）
                chat_inputs = [msg_input, chatbot, model_dd, sys_prompt, temp_slider, max_tokens_slider]
                chat_outputs = [chatbot, msg_input]

                send_btn.click(smart_chat_stream, inputs=chat_inputs, outputs=chat_outputs)
                msg_input.submit(smart_chat_stream, inputs=chat_inputs, outputs=chat_outputs)
                clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg_input])

            # ===================== Tab 2: AI 图像生成 =====================
            with gr.Tab("🎨 AI 图像生成"):
                gr.HTML('<div style="color:#a78bfa; font-size:1.1rem; font-weight:600; margin-bottom:12px;">AI 图像生成</div><div style="color:#94a3b8; font-size:0.88rem; margin-bottom:16px;">基于 Pollinations.ai 免费API，无需 API Key，支持多尺寸、随机种子、批量生成</div>')

                with gr.Row():
                    # 左侧参数面板
                    with gr.Column(scale=1):
                        img_prompt = gr.Textbox(
                            label="提示词",
                            placeholder="描述你想要生成的图片，例如：一只在星空下奔跑的猫，赛博朋克风格，霓虹灯光...",
                            lines=4,
                            max_lines=8,
                        )
                        with gr.Row():
                            img_width = gr.Dropdown(
                                choices=["512", "768", "1024", "1280", "1920"],
                                value="1024",
                                label="宽度",
                            )
                            img_height = gr.Dropdown(
                                choices=["512", "768", "1024", "1280", "1920"],
                                value="1024",
                                label="高度",
                            )
                        img_seed = gr.Number(
                            label="随机种子（留空则随机）",
                            value=-1,
                            minimum=-1,
                            maximum=999999,
                        )
                        lock_seed = gr.Checkbox(
                            label="锁定种子（不随机）",
                            value=False,
                        )
                        num_images = gr.Slider(
                            minimum=1, maximum=4, value=1, step=1,
                            label="生成数量",
                        )
                        gen_btn = gr.Button("🎨 生成图片", variant="primary")
                        random_seed_btn = gr.Button("🎲 随机种子", variant="secondary")

                    # 右侧图片展示
                    with gr.Column(scale=2):
                        gallery = gr.Gallery(
                            label="生成结果",
                            show_label=False,
                            columns=2,
                            height=560,
                            object_fit="contain",
                            preview=True,
                        )
                        gr.HTML('<div style="color:#64748b; font-size:0.8rem; text-align:center; margin-top:8px;">💡 点击图片可放大预览，右键可保存。生成可能需要 10-60 秒，请耐心等待。</div>')

                # 事件绑定
                gen_btn.click(
                    generate_images,
                    inputs=[img_prompt, img_width, img_height, img_seed, num_images, lock_seed],
                    outputs=[gallery],
                )
                random_seed_btn.click(
                    lambda: random.randint(0, 999999),
                    outputs=[img_seed],
                )

            # ===================== Tab 3: AI 语音合成 =====================
            with gr.Tab("🔊 AI 语音合成"):
                gr.HTML('<div style="color:#a78bfa; font-size:1.1rem; font-weight:600; margin-bottom:12px;">AI 语音合成</div><div style="color:#94a3b8; font-size:0.88rem; margin-bottom:16px;">基于微软 Edge TTS，免费无需 API Key，支持中英文多种语音</div>')

                # 上方文本输入
                tts_text = gr.Textbox(
                    label="输入要合成的文本",
                    placeholder="在此输入要转换为语音的文本内容...",
                    lines=8,
                    max_lines=15,
                )

                with gr.Row():
                    with gr.Column(scale=3):
                        voice_dd = gr.Dropdown(
                            choices=list(TTS_VOICES.keys()),
                            value="晓晓 (女·温柔)",
                            label="选择语音",
                        )
                        with gr.Row():
                            tts_rate = gr.Slider(
                                minimum=-50, maximum=50, value=0, step=1,
                                label="语速调节 (%)",
                            )
                            tts_volume = gr.Slider(
                                minimum=-50, maximum=50, value=0, step=1,
                                label="音量调节 (%)",
                            )
                        tts_btn = gr.Button("🔊 生成语音", variant="primary")

                    with gr.Column(scale=2):
                        audio_output = gr.Audio(
                            label="生成的音频",
                            type="filepath",
                        )
                        gr.HTML('<div style="color:#64748b; font-size:0.8rem; margin-top:8px;">💡 支持下载 MP3 文件。语速/音量为百分比调节，0 为默认值。</div>')

                # 事件绑定
                tts_btn.click(
                    generate_tts,
                    inputs=[tts_text, voice_dd, tts_rate, tts_volume],
                    outputs=[audio_output],
                )

            # ===================== Tab 4: AI 编程助手 =====================
            with gr.Tab("💻 AI 编程助手"):
                gr.HTML('<div style="color:#a78bfa; font-size:1.1rem; font-weight:600; margin-bottom:12px;">AI 编程助手</div><div style="color:#94a3b8; font-size:0.88rem; margin-bottom:16px;">专为编程优化，支持多种语言，代码高亮显示，支持 GPT-5.6 Luna 模型</div>')

                with gr.Row():
                    # 左侧快捷按钮
                    with gr.Column(scale=1):
                        gr.HTML('<div style="color:#a78bfa; font-size:0.9rem; font-weight:600; margin-bottom:8px;">⚡ 快捷模板</div>')
                        btn_python = gr.Button("🐍 Python代码", elem_classes=["quick-btn"])
                        btn_frontend = gr.Button("🌐 前端开发", elem_classes=["quick-btn"])
                        btn_algo = gr.Button("⚡ 算法题解", elem_classes=["quick-btn"])
                        btn_review = gr.Button("🔍 代码审查", elem_classes=["quick-btn"])
                        btn_bug = gr.Button("🐛 Bug修复", elem_classes=["quick-btn"])

                        gr.HTML('<div style="margin-top:16px;"></div>')
                        gr.HTML('<div style="color:#a78bfa; font-size:0.9rem; font-weight:600; margin-bottom:8px;">⚙️ 设置</div>')
                        code_model_dd = gr.Dropdown(
                            choices=list(MODELS.keys()),
                            value="GPT-5.6 Luna (OpenAI·推荐)",
                            label="选择模型",
                            show_label=False,
                            interactive=True,
                        )
                        code_temp = gr.Slider(
                            minimum=0.0, maximum=1.5, value=0.3, step=0.1,
                            label="温度",
                        )
                        code_max_tokens = gr.Slider(
                            minimum=512, maximum=8192, value=4096, step=256,
                            label="最大 Token",
                        )
                        code_clear_btn = gr.Button("🗑️ 清空对话", variant="secondary")

                    # 右侧对话区
                    with gr.Column(scale=3):
                        code_chatbot = gr.Chatbot(
                            value=[],
                            height=500,
                            show_label=False,
                            placeholder="💻 在下方描述你的编程需求，AI 将为你生成代码和解决方案。",
                        )
                        with gr.Row():
                            code_msg = gr.Textbox(
                                placeholder="描述你的编程问题或需求...",
                                show_label=False,
                                scale=8,
                                lines=1,
                                max_lines=4,
                            )
                            code_send = gr.Button("发送", variant="primary", scale=1)

                # 编程助手流式函数（使用编程专用系统提示词，走智能路由）
                def code_stream(message, history, model_name, temperature, max_tokens):
                    yield from smart_chat_stream(message, history, model_name, CODE_SYSTEM_PROMPT, temperature, max_tokens)

                code_inputs = [code_msg, code_chatbot, code_model_dd, code_temp, code_max_tokens]
                code_outputs = [code_chatbot, code_msg]

                code_send.click(code_stream, inputs=code_inputs, outputs=code_outputs)
                code_msg.submit(code_stream, inputs=code_inputs, outputs=code_outputs)
                code_clear_btn.click(lambda: ([], ""), outputs=[code_chatbot, code_msg])

                # 快捷按钮事件
                btn_python.click(lambda: QUICK_PROMPTS["🐍 Python代码"], outputs=[code_msg])
                btn_frontend.click(lambda: QUICK_PROMPTS["🌐 前端开发"], outputs=[code_msg])
                btn_algo.click(lambda: QUICK_PROMPTS["⚡ 算法题解"], outputs=[code_msg])
                btn_review.click(lambda: QUICK_PROMPTS["🔍 代码审查"], outputs=[code_msg])
                btn_bug.click(lambda: QUICK_PROMPTS["🐛 Bug修复"], outputs=[code_msg])

            # ===================== Tab 5: AI 视频创作 =====================
            with gr.Tab("🎬 AI 视频创作"):
                gr.HTML(get_video_tools_html())

            # ===================== Tab 6: 免费 AI 工具导航 =====================
            with gr.Tab("🧰 免费AI工具导航"):
                gr.HTML(get_tools_nav_html())

        # ===== 页脚 =====
        gr.HTML("""
        <div class="app-footer">
            <p>🌌 <strong>光之暗面</strong> · 免费AI全能平台 v1.1 | Powered by OpenAI GPT-5.6 Luna · NVIDIA NIM · Pollinations.ai · Edge TTS</p>
            <p style="margin-top:4px;">所有 API Key 通过环境变量安全读取，不硬编码在代码中</p>
        </div>
        """)

    return app


# ==================== 启动应用 ====================

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=True,
        inbrowser=True,
    )

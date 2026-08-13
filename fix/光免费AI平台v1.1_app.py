# -*- coding: utf-8 -*-
"""
光免费AI平台 v1.1 - 基于 Nvidia NIM API 和 OpenAI API 的免费 AI 聊天平台
部署在 Hugging Face Spaces 上，使用 Docker SDK

v1.1 更新内容：
- 新增 OpenAI GPT-5.6 Luna 模型支持
- 智能路由：GPT-5.6 走 OpenAI API，其他模型走 Nvidia NIM
- API 状态卡片新增 OpenAI 连接状态
"""

import os
import json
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

# ============================================================
# 配置区域
# ============================================================

# 从环境变量读取 Nvidia NIM API Key
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

# Nvidia NIM API Base URL（兼容 OpenAI API 格式）
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

# 从环境变量读取 OpenAI API Key
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# OpenAI API Base URL
OPENAI_BASE_URL = "https://api.openai.com/v1"

# 可用模型列表
MODEL_CHOICES = [
    ("GPT-5.6 Luna (OpenAI·推荐)", "gpt-5.6-luna"),
    ("DeepSeek V4 Flash (深度求索)", "deepseek-ai/deepseek-v4-flash"),
    ("DeepSeek V4 Pro (深度求索)", "deepseek-ai/deepseek-v4-pro"),
    ("Llama 3.1 70B (Meta)", "meta/llama-3.1-70b-instruct"),
    ("Llama 3.1 405B (Meta)", "meta/llama-3.1-405b-instruct"),
    ("Llama 3.3 70B (Meta)", "meta/llama-3.3-70b-instruct"),
    ("GLM-4 9B (智谱)", "THUDM/glm-4-9b-chat"),
    ("Qwen2.5 7B (阿里)", "qwen/qwen2.5-7b-instruct"),
    ("Mistral NeMo 12B (Mistral)", "mistralai/mistral-nemo-12b-instruct"),
    ("Nemotron Mini 4B (NVIDIA)", "nvidia/nemotron-mini-4b-instruct"),
    ("Phi-3.5 Mini (Microsoft)", "microsoft/phi-3.5-mini-instruct"),
]

# 系统提示词
SYSTEM_PROMPT = (
    "你是「光免费AI平台」的AI助手。你乐于助人、知识渊博，"
    "能够用中文和英文回答用户的问题。请给出准确、有帮助的回答。"
)

# ============================================================
# 核心函数：调用 Nvidia NIM API
# ============================================================

def call_nim_api(messages, model, temperature=0.7, max_tokens=2048):
    """
    调用 Nvidia NIM API（兼容 OpenAI Chat Completions 格式）
    返回流式生成器，逐字输出回复内容。
    """
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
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
        response.raise_for_status()

        full_text = ""
        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            if not line_str.startswith("data: "):
                continue
            data_str = line_str[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                data = json.loads(data_str)
                delta = data.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    full_text += content
                    yield full_text
            except json.JSONDecodeError:
                continue

        yield full_text

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response else "未知"
        error_detail = ""
        try:
            error_detail = e.response.json().get("detail", str(e))
        except Exception:
            error_detail = str(e)
        yield f"❌ API 请求失败（HTTP {status_code}）：{error_detail}\n\n请检查 API Key 是否正确，或稍后重试。"
    except requests.exceptions.ConnectionError:
        yield "❌ 网络连接失败，请检查网络后重试。"
    except requests.exceptions.Timeout:
        yield "❌ 请求超时，请稍后重试。"
    except Exception as e:
        yield f"❌ 发生未知错误：{str(e)}"


# ============================================================
# 核心函数：调用 OpenAI API
# ============================================================

def call_openai_api(messages, model, temperature=0.7, max_tokens=2048):
    """
    调用 OpenAI Chat Completions API
    返回流式生成器，逐字输出回复内容。
    """
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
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
        response.raise_for_status()

        full_text = ""
        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            if not line_str.startswith("data: "):
                continue
            data_str = line_str[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                data = json.loads(data_str)
                delta = data.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    full_text += content
                    yield full_text
            except json.JSONDecodeError:
                continue

        yield full_text

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response else "未知"
        error_detail = ""
        try:
            error_detail = e.response.json().get("error", {}).get("message", str(e))
        except Exception:
            error_detail = str(e)
        yield f"❌ OpenAI API 请求失败（HTTP {status_code}）：{error_detail}\n\n请检查 OPENAI_API_KEY 是否正确，或稍后重试。"
    except requests.exceptions.ConnectionError:
        yield "❌ 网络连接失败，请检查网络后重试。"
    except requests.exceptions.Timeout:
        yield "❌ 请求超时，请稍后重试。"
    except Exception as e:
        yield f"❌ 发生未知错误：{str(e)}"


# ============================================================
# 核心函数：聊天流式回调（智能路由）
# ============================================================

def chat_stream(message, history, model_choice, temperature, max_tokens):
    """
    Gradio 聊天回调函数，支持流式输出和多轮对话。
    智能路由：GPT-5.6 系列走 OpenAI API，其他模型走 Nvidia NIM API。
    """
    if not message.strip():
        yield history + [(message, "请输入有效内容。")]
        return

    # 构建消息列表（包含系统提示 + 历史对话 + 当前消息）
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    # 智能路由：判断使用 OpenAI 还是 Nvidia NIM
    if model_choice.startswith("gpt-5.6"):
        # GPT-5.6 Luna → OpenAI API
        if not OPENAI_API_KEY:
            yield history + [(message, "⚠️ 未检测到 OPENAI_API_KEY 环境变量。\n\nGPT-5.6 Luna 需要 OpenAI API Key 才能使用。\n\n请在 Hugging Face Space 的 **Settings → Secrets** 中添加 `OPENAI_API_KEY`，值为你的 OpenAI API Key。\n\n获取地址：https://platform.openai.com/api-keys")]
            return

        # 流式输出 - OpenAI
        partial_response = ""
        for partial in call_openai_api(messages, model_choice, temperature, max_tokens):
            partial_response = partial
            yield history + [(message, partial_response)]
    else:
        # 其他模型 → Nvidia NIM API
        if not NVIDIA_API_KEY:
            yield history + [(message, "⚠️ 未检测到 NVIDIA_API_KEY 环境变量。\n\n请在 Hugging Face Space 的 **Settings → Secrets** 中添加 `NVIDIA_API_KEY`，值为你的 Nvidia NIM API Key。\n\n获取地址：https://build.nvidia.com")]
            return

        # 流式输出 - Nvidia NIM
        partial_response = ""
        for partial in call_nim_api(messages, model_choice, temperature, max_tokens):
            partial_response = partial
            yield history + [(message, partial_response)]


# ============================================================
# Gradio 界面构建
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 960px !important;
}
.main-title {
    text-align: center;
    padding: 20px 0 10px 0;
}
.main-title h1 {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.4em !important;
    font-weight: 800 !important;
    margin-bottom: 8px;
}
.subtitle {
    text-align: center;
    color: #888;
    font-size: 1.05em;
    margin-bottom: 6px;
}
.badge-row {
    text-align: center;
    margin-bottom: 16px;
}
.badge {
    display: inline-block;
    padding: 4px 14px;
    margin: 0 4px;
    border-radius: 20px;
    font-size: 0.82em;
    font-weight: 600;
}
.badge-free { background: #e8f5e9; color: #2e7d32; }
.badge-models { background: #f3e5f5; color: #7b1fa2; }
.badge-online { background: #e3f2fd; color: #1565c0; }
.footer {
    text-align: center;
    margin-top: 20px;
    padding: 12px;
    color: #aaa;
    font-size: 0.82em;
    border-top: 1px solid #eee;
}
.status-card {
    background: #f8f9fa;
    border-radius: 10px;
    padding: 12px 16px;
    margin-top: 10px;
}
.status-card p { margin: 4px 0; font-size: 0.88em; }
"""

with gr.Blocks(
    title="光免费AI平台 v1.1",
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="purple",
        neutral_hue="slate",
    ),
    css=CUSTOM_CSS,
) as demo:

    gr.HTML(
        """
        <div class="main-title">
            <h1>🌟 光免费AI平台 <span style="font-size:0.5em; color:#764ba2;">v1.1</span></h1>
        </div>
        <div class="subtitle">基于 Nvidia NIM & OpenAI API · 支持 GPT-5.6 Luna、Llama、GLM-4 等大模型</div>
        <div class="badge-row">
            <span class="badge badge-free">✅ 完全免费</span>
            <span class="badge badge-models">🤖 9 个模型可选</span>
            <span class="badge badge-online">🌐 在线部署</span>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(
                label="对话区",
                height=520,
                bubble_full_width=False,
                avatar_images=("👤", "🌟"),
                render_markdown=True,
                value=[(None, "👋 你好！我是光免费AI平台的 AI 助手。\n\n你可以随时向我提问，我会尽力帮助你。试试在下方输入框中输入你的问题吧！\n\n🆕 v1.1 新增 GPT-5.6 Luna 模型，在右侧设置中切换即可体验！")],
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="💬 在这里输入你的问题，按回车键或点击发送按钮...",
                    label="",
                    lines=2,
                    scale=8,
                    show_label=False,
                )
                send_btn = gr.Button("🚀 发送", variant="primary", scale=1)
            with gr.Row():
                clear_btn = gr.Button("🗑️ 清空对话", scale=1)
                stop_btn = gr.Button("⏹️ 停止生成", variant="stop", scale=1)

        with gr.Column(scale=1, min_width=240):
            gr.Markdown("### ⚙️ 设置")
            model_dropdown = gr.Dropdown(
                choices=[(m[0], m[1]) for m in MODEL_CHOICES],
                value=MODEL_CHOICES[0][1],
                label="🤖 选择模型",
                info="点击切换不同 AI 模型",
            )

            temp_slider = gr.Slider(
                minimum=0.0,
                maximum=2.0,
                value=0.7,
                step=0.1,
                label="🌡️ 温度",
                info="越低越严谨，越高越有创造力",
            )
            max_tokens_slider = gr.Slider(
                minimum=256,
                maximum=8192,
                value=2048,
                step=256,
                label="📝 最大回复长度",
                info="数值越大回复越详细",
            )

            gr.HTML(
                f"""
                <div class="status-card">
                    <p>📋 <b>NVIDIA API 状态</b>：{"✅ 已配置" if NVIDIA_API_KEY else "❌ 未配置（请在环境变量中设置 NVIDIA_API_KEY）"}</p>
                    <p>📋 <b>OpenAI API 状态</b>：{"✅ 已配置" if OPENAI_API_KEY else "❌ 未配置（请在环境变量中设置 OPENAI_API_KEY）"}</p>
                    <p>🆕 <b>GPT-5.6 Luna</b>：需配置 OpenAI API Key，推荐使用</p>
                    <p>🎁 <b>免费额度</b>：1000~5000 credits（NIM）</p>
                    <p>🔗 <b>API 来源</b>：<a href="https://build.nvidia.com" target="_blank">Nvidia NIM</a> · <a href="https://platform.openai.com" target="_blank">OpenAI</a></p>
                </div>
                <div class="footer">
                    Powered by Nvidia NIM & OpenAI & Hugging Face Spaces<br>
                    光免费AI平台 v1.1 © 2025
                </div>
                """
            )

    # 事件绑定
    send_event = send_btn.click(
        fn=chat_stream,
        inputs=[msg_input, chatbot, model_dropdown, temp_slider, max_tokens_slider],
        outputs=chatbot,
    ).then(
        fn=lambda: "",
        outputs=msg_input,
    )

    # 回车发送
    msg_input.submit(
        fn=chat_stream,
        inputs=[msg_input, chatbot, model_dropdown, temp_slider, max_tokens_slider],
        outputs=chatbot,
    ).then(
        fn=lambda: "",
        outputs=msg_input,
    )

    clear_btn.click(
        fn=lambda: (None, ""),
        outputs=[chatbot, msg_input],
    )

    stop_btn.click(
        fn=None,
        inputs=None,
        outputs=None,
        cancels=[send_event],
    )

# ============================================================
# 启动应用
# ============================================================

if __name__ == "__main__":
    # Replit 默认端口 5000，Render 用 PORT 环境变量
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=True,
        favicon_path=None,
        show_error=True,
    )

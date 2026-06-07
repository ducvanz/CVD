"""
LLM Client — wrapper cho OpenAI / Groq APIs.
Mặc định sẽ dùng OpenAI nếu OPENAI_API_KEY được set;
ngược lại sẽ fallback về Groq khi GROQ_API_KEY/GROQ_API_KEYS hoặc GROK_API_KEY/GROK_API_KEYS có sẵn.

Nếu bạn muốn chuyển hoàn toàn sang `qwen3:8b`, hãy dùng model ID
`qwen3:8b` và set `OPENAI_API_KEY` cùng `OPENAI_API_BASE` nếu chạy trên
OpenAI-compatible local server.
"""
import logging
import os
import re
import time

logger = logging.getLogger(__name__)

_groq_client = None
_groq_client_api_key = None
_groq_api_keys: list[str] = []
_groq_key_index = 0
_openai_client_initialized = False

# Model mặc định
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def _get_groq_api_keys() -> list[str]:
    """Load Groq/Grok API keys from environment.

    Supports either GROQ_API_KEYS / GROK_API_KEYS (comma/semicolon/space-separated list)
    or a single GROQ_API_KEY / GROK_API_KEY.
    """
    keys_raw = os.getenv("GROQ_API_KEYS") or os.getenv("GROK_API_KEYS")
    if keys_raw:
        keys = [k.strip() for k in re.split(r"[;,\s]+", keys_raw) if k.strip()]
        if keys:
            return keys

    single_key = os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY")
    return [single_key] if single_key else []


def _select_api_key() -> str:
    """Select the next API key in round-robin order."""
    global _groq_api_keys, _groq_key_index
    if not _groq_api_keys:
        _groq_api_keys = _get_groq_api_keys()

    if not _groq_api_keys:
        raise ValueError(
            "GROQ_API_KEY hoặc GROQ_API_KEYS chưa được set.\n"
            "Lấy API key tại: https://console.groq.com/keys\n"
            "Sau đó: export GROQ_API_KEY=gsk_... hoặc GROQ_API_KEYS=key1,key2"
        )

    api_key = _groq_api_keys[_groq_key_index % len(_groq_api_keys)]
    key_idx = _groq_key_index % len(_groq_api_keys)
    _groq_key_index = (_groq_key_index + 1) % len(_groq_api_keys)
    logger.info(f"Using Groq API key #{key_idx+1}/{len(_groq_api_keys)}: {api_key[:20]}...")
    return api_key


def _get_client():
    """Lazy initialization of Groq client for the selected API key."""
    global _groq_client, _groq_client_api_key
    try:
        from groq import Groq
    except ImportError:
        raise ImportError(
            "groq package chưa được cài. Chạy: pip install groq"
        )

    api_key = _select_api_key()
    if _groq_client is None or _groq_client_api_key != api_key:
        logger.info(f"Initializing Groq client with key: {api_key[:20]}...")
        _groq_client = Groq(api_key=api_key)
        _groq_client_api_key = api_key
        logger.info("✓ Groq client initialized successfully")
    return _groq_client


def _get_openai_client():
    """Initialize OpenAI client using environment variables."""
    global _openai_client_initialized
    if _openai_client_initialized:
        import openai
        return openai

    try:
        import openai
    except ImportError:
        raise ImportError(
            "openai package chưa được cài. Chạy: pip install openai"
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY chưa được set.\n"
            "Nếu muốn dùng qwen3:8b, hãy set OPENAI_API_KEY và optional OPENAI_API_BASE."
        )

    openai.api_key = api_key
    api_base = os.getenv("OPENAI_API_BASE")
    if api_base:
        openai.api_base = api_base.rstrip("/")
        logger.info(f"OpenAI API base set to: {openai.api_base}")

    _openai_client_initialized = True
    logger.info("✓ OpenAI client initialized successfully")
    return openai


def _get_provider() -> str:
    """Choose LLM provider based on configured environment variables."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider:
        if provider in {"openai", "groq"}:
            return provider
        raise ValueError("LLM_PROVIDER phải là 'openai' hoặc 'groq'.")

    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "groq"


def _call_openai_chat(
    prompt: str,
    model: str,
    max_tokens: int,
    temperature: float,
    system_prompt: str,
) -> str:
    openai = _get_openai_client()
    for attempt in range(3):
        try:
            logger.debug(f"Calling OpenAI-compatible API (attempt {attempt+1}/3)...")
            response = openai.ChatCompletion.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message["content"].strip()
        except Exception as e:
            if attempt < 2:
                logger.warning(f"OpenAI API lỗi (lần {attempt + 1}/3): {e}")
                time.sleep(2 * (attempt + 1))
            else:
                logger.error(f"OpenAI API thất bại sau 3 lần thử: {e}")
                raise


def _call_groq_chat(
    model: str,
    max_tokens: int,
    temperature: float,
    messages: list[dict],
    retries: int,
    retry_delay: float,
) -> str:
    last_exception = None
    for attempt in range(retries):
        client = _get_client()
        try:
            logger.debug(f"Calling Groq API (attempt {attempt + 1}/{retries})...")
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,
            )
            return response.choices[0].message.content
        except Exception as e:
            last_exception = e
            if attempt < retries - 1:
                logger.warning(f"Groq API lỗi (lần {attempt + 1}/{retries}): {e}")
                logger.info(f"Chuyển sang key tiếp theo và đợi {retry_delay}s trước khi thử lại...")
                time.sleep(retry_delay)
            else:
                logger.error(f"Groq API thất bại sau {retries} lần thử: {e}")
                raise
    assert last_exception is not None
    raise last_exception


def call_llm(
    prompt: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    system_prompt: str = "You are a helpful assistant.",
    retries: int = 3,
    retry_delay: float = 3.0,
) -> str:
    """
    Gọi LLM qua OpenAI-compatible API hoặc Groq.

    Args:
        prompt: Nội dung prompt của user
        model: LLM model ID
        max_tokens: Số token tối đa trong response
        temperature: Độ ngẫu nhiên (0.0 = deterministic)
        system_prompt: System message
        retries: Số lần thử lại khi lỗi
        retry_delay: Giây chờ giữa các lần retry

    Returns:
        Chuỗi response text
    """
    provider = _get_provider()
    if provider == "openai":
        result = _call_openai_chat(
            prompt=prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
        )
    else:
        result = _call_groq_chat(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            retries=retries,
            retry_delay=retry_delay,
        )
        time.sleep(3)
    return result


def call_llm_with_history(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    system_prompt: str = "You are a helpful assistant.",
) -> str:
    """
    Gọi LLM với lịch sử hội thoại.

    Args:
        messages: List các dict {role, content}
        model: LLM model ID
        max_tokens: Số token tối đa
        temperature: Độ ngẫu nhiên
        system_prompt: System message

    Returns:
        Chuỗi response text
    """
    provider = _get_provider()
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    if provider == "openai":
        openai = _get_openai_client()
        response = openai.ChatCompletion.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=full_messages,
        )
        result = response.choices[0].message["content"].strip()
    else:
        result = _call_groq_chat(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=full_messages,
            retries=3,
            retry_delay=3.0,
        )
        time.sleep(3)

    return result

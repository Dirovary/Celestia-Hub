# Название: AI Assistant
# Автор: Celestia
# Версия: 1.0.0
# Описание: ИИ-помощник на провайдере gemini, groq.
# Команды: .ai
# Теги: ии, помощник, ассистент

from __future__ import annotations

import asyncio
import os
import secrets
from collections import OrderedDict

import aiohttp
from pyrogram import Client, enums
from pyrogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from core.loader import ModuleAPI
from core.logs import log_event
from core.ui import StatusIndicator, esc, ui

__module_name__ = "ai_assistant"
__version__ = "1.0.0"

SYSTEM_PROMPT = (
    "Отвечай максимально кратко, чётко и строго по сути заданного вопроса, "
    "без приветствий, воды и лишних вступлений"
)
MAX_TOKENS = 600
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=45)
CACHE_SIZE = 100
ANSWER_CLIP = 3800  # запас до лимита Telegram 4096 с учётом оформления

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

# Mutable-состояние на уровне модуля: переживает вызовы, чистится в teardown.
_state: dict = {"cache": OrderedDict(), "session": None}


class ProviderLimit(Exception):
    """429 / quota — провайдер упёрся в лимит."""


class ProviderUnavailable(Exception):
    """Таймаут, сеть, 5xx, невалидный ключ — молча переключаемся."""


def _cache_put(req_id: str, entry: dict) -> None:
    """Кольцевой кэш: последние CACHE_SIZE запросов, старые вытесняются."""
    cache: OrderedDict = _state["cache"]
    cache[req_id] = entry
    while len(cache) > CACHE_SIZE:
        cache.popitem(last=False)


def _render_answer(answer: str, provider: str) -> str:
    text = answer.strip()
    if len(text) > ANSWER_CLIP:
        text = text[:ANSWER_CLIP] + "…"
    return (
        f"<blockquote>{esc(text)}</blockquote>\n"
        f"<code>✦ {esc(provider)}</code>"
    )


def _regen_kb(req_id: str) -> InlineKeyboardMarkup:
    # "airegen:" + 8 hex = 16 байт — с запасом под лимит 64.
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("🔄 Перегенерировать", callback_data=f"airegen:{req_id}")
    ]])


async def _call_provider(
    session: aiohttp.ClientSession,
    url: str, key: str, model: str, prompt: str,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status == 429:
                raise ProviderLimit("429")
            if resp.status in (401, 403):
                raise ProviderUnavailable(f"auth {resp.status}")
            if resp.status >= 500:
                raise ProviderUnavailable(f"http {resp.status}")
            if resp.status != 200:
                body = (await resp.text())[:200].lower()
                if "rate" in body or "quota" in body or "resource_exhausted" in body:
                    raise ProviderLimit(body)
                raise ProviderUnavailable(f"http {resp.status}")
            data = await resp.json(content_type=None)
    except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
        raise ProviderUnavailable(type(exc).__name__) from exc

    try:
        answer = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        err = str(data.get("error", "")).lower() if isinstance(data, dict) else ""
        if "rate" in err or "quota" in err or "resource_exhausted" in err:
            raise ProviderLimit(err)
        raise ProviderUnavailable("bad response shape") from exc
    if not answer or not answer.strip():
        raise ProviderUnavailable("empty answer")
    return answer.strip()


async def ask_ai(prompt: str) -> tuple[str, str]:
    """Цепочка Groq -> Gemini. Возвращает (ответ, имя_провайдера).

    Оба на лимите -> ProviderLimit; остальные комбинации отказов ->
    ProviderUnavailable. Ключи читаются на каждый вызов — можно менять
    .env и делать .reload без сюрпризов.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash").strip()

    providers: list[tuple[str, str, str, str]] = []
    if groq_key:
        providers.append(("Groq", GROQ_URL, groq_key, groq_model))
    if gemini_key:
        providers.append(("Gemini", GEMINI_URL, gemini_key, gemini_model))
    if not providers:
        raise ProviderUnavailable("no keys")

    limits = 0
    session: aiohttp.ClientSession = _state["session"]
    for name, url, key, model in providers:
        try:
            answer = await _call_provider(session, url, key, model, prompt)
            return answer, name
        except ProviderLimit:
            limits += 1
            log_event("WARNING", f"[ai_assistant] {name}: лимит, переключаюсь")
        except ProviderUnavailable as exc:
            log_event("WARNING", f"[ai_assistant] {name}: {exc}, переключаюсь")
    if limits == len(providers):
        raise ProviderLimit("all providers exhausted")
    raise ProviderUnavailable("all providers failed")


def _collect_prompt(message: Message) -> str | None:
    args = message.command[1:] if message.command else []
    question = " ".join(args).strip()
    replied = ""
    if message.reply_to_message:
        replied = (message.reply_to_message.text
                   or message.reply_to_message.caption or "").strip()
    if question and replied:
        return f"{question}\n\n---\n{replied}"
    return question or replied or None


async def setup(api: ModuleAPI) -> None:
    _state["session"] = aiohttp.ClientSession(timeout=HTTP_TIMEOUT)
    owner_id = int(await api.db.get_setting("owner_id", "0") or "0")
    helper = getattr(api.client, "celestia_helper", None)

    # ---------- хуки инлайн-бота ----------

    async def inline_article(query_text: str):
        """InlineBot вызовет при inline query 'ai:<req_id>'."""
        req_id = query_text.split(":", 1)[1] if ":" in query_text else ""
        entry = _state["cache"].get(req_id)
        if not isinstance(entry, dict) or "answer" not in entry:
            return None
        return (
            "✦ Celestia AI · Ответ",
            entry["prompt"][:60],
            _render_answer(entry["answer"], entry["provider"]),
            _regen_kb(req_id),
        )

    async def regen_callback(client: Client, query) -> None:
        """Кнопка 🔄: только владелец, повторная цепочка, правка того же сообщения."""
        if query.from_user is None or query.from_user.id != owner_id:
            await query.answer("Доступно только владельцу", show_alert=True)
            return
        req_id = (query.data or "").split(":", 1)[1]
        entry = _state["cache"].get(req_id)
        if entry is None:
            await query.answer("Запрос устарел (кэш перезаписан)", show_alert=True)
            return
        await query.answer("✦ Перегенерирую...")
        try:
            answer, provider = await ask_ai(entry["prompt"])
        except ProviderLimit:
            await query.answer("Лимит исчерпан: квота Groq и Gemini закончилась", show_alert=True)
            return
        except ProviderUnavailable:
            await query.answer("Провайдеры недоступны, попробуй позже", show_alert=True)
            return
        entry.update(answer=answer, provider=provider)
        text = _render_answer(answer, provider)
        kb = _regen_kb(req_id)
        try:
            if query.inline_message_id:
                await client.edit_inline_text(
                    query.inline_message_id, text=text,
                    parse_mode=enums.ParseMode.HTML, reply_markup=kb,
                )
            elif query.message:
                await query.message.edit_text(
                    text, parse_mode=enums.ParseMode.HTML, reply_markup=kb)
        except Exception as exc:
            name = type(exc).__name__
            raw = str(exc)
            if name == "MessageNotModified" or "MESSAGE_NOT_MODIFIED" in raw:
                return
            if name in ("MessageIdInvalid", "MessageDelete") or "MESSAGE_ID_INVALID" in raw:
                return
            raise

    if helper is not None:
        helper.inline_handlers["ai"] = inline_article
        helper.callback_handlers["airegen"] = regen_callback

    # ---------- команда .ai ----------

    @api.on_command("ai", help_text="Спросить ИИ: .ai <вопрос> или ответом на сообщение")
    async def ai_cmd(client: Client, message: Message) -> None:
        prompt = _collect_prompt(message)
        if not prompt:
            await ui.reply(message, ui.error(
                "Пустой запрос", "Используй: .ai <вопрос> или ответь на сообщение"))
            return

        async with StatusIndicator(message, "Celestia думает...") as status:
            try:
                answer, provider = await ask_ai(prompt)
            except ProviderLimit:
                await status.finish(ui.error(
                    "Лимит исчерпан",
                    "Дневная или минутная квота Groq и Gemini временно закончилась.",
                ))
                return
            except ProviderUnavailable:
                await status.finish(ui.error(
                    "ИИ недоступен",
                    "Проверь GROQ_API_KEY / GEMINI_API_KEY в .env и сеть.",
                ))
                return

            req_id = secrets.token_hex(4)
            _cache_put(req_id, {"prompt": prompt, "answer": answer, "provider": provider})
            text = _render_answer(answer, provider)

            sent_via_inline = False
            if helper is not None and helper.username:
                try:
                    results = await client.get_inline_bot_results(helper.username, f"ai:{req_id}")
                    if results.results:
                        await client.send_inline_bot_result(
                            message.chat.id,
                            query_id=results.query_id,
                            result_id=results.results[0].id,
                        )
                        sent_via_inline = True
                except Exception as exc:
                    log_event("WARNING",
                              f"[ai_assistant] inline fallback: {type(exc).__name__}")

            if sent_via_inline:
                # убираем статус и исходную команду — остаётся карточка с кнопкой
                if status._status_msg is not None:
                    try:
                        await status._status_msg.delete()
                    except Exception:
                        pass
                try:
                    await message.delete()
                except Exception:
                    pass
            else:
                # фолбэк: обычное сообщение юзербота (без кнопки — бота нет)
                await status.finish(text)


async def teardown() -> None:
    session = _state.get("session")
    if session is not None:
        await session.close()
        _state["session"] = None
    _state["cache"].clear()
    log_event("INFO", "[ai_assistant] выгружен, HTTP-сессия закрыта")
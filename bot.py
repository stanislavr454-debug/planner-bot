"""
PLANNER BOT — Умный планировщик с памятью на год
- Напоминания через естественный язык
- Поиск дат сериалов/событий через интернет
- Напоминает за 24 часа и за 2 часа
- Хранит всё в SQLite (PostgreSQL на Railway)
"""

import os
import re
import logging
import asyncio
import sqlite3
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    CallbackQueryHandler, filters, ContextTypes,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

PLANNER_TOKEN  = os.getenv("PLANNER_BOT_TOKEN", "").strip()
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "").strip()
GROQ_API_KEY_2 = os.getenv("GROQ_API_KEY_2", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

# ── Выбор модели Groq ──────────────────────────────────────────────────────
# Groq периодически снимает модели с обслуживания (так умерла llama-3.3-70b-versatile).
# Берём первую живую из списка; переменная окружения GROQ_MODEL перекрывает выбор.
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]


def _resolve_groq_model() -> str:
    forced = os.getenv("GROQ_MODEL", "").strip()
    if forced:
        return forced
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                         timeout=10)
        if r.status_code == 200:
            available = {m["id"] for m in r.json().get("data", [])}
            for name in GROQ_MODELS:
                if name in available:
                    return name
    except Exception:
        pass
    return GROQ_MODELS[0]


GROQ_MODEL = _resolve_groq_model()
logger.info(f"Модель Groq: {GROQ_MODEL}")

# Часовой пояс (Москва)
TZ = ZoneInfo("Europe/Moscow")
DB_PATH = "planner.db"


# ═══════════════════════════════════════════════════════
#  БАЗА ДАННЫХ
# ═══════════════════════════════════════════════════════
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS reminders (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            title       TEXT NOT NULL,
            remind_at   TEXT NOT NULL,
            notified_24 INTEGER DEFAULT 0,
            notified_2  INTEGER DEFAULT 0,
            notified    INTEGER DEFAULT 0,
            series_name TEXT,
            created_at  TEXT DEFAULT (datetime('now')),
            expires_at  TEXT
        )
    """)
    conn.commit()
    conn.close()


def db():
    return sqlite3.connect(DB_PATH)


def add_reminder(user_id: int, title: str, remind_at: datetime,
                 series_name: str = None) -> int:
    expires_at = remind_at + timedelta(days=365)
    with db() as conn:
        c = conn.cursor()
        c.execute("""
            INSERT INTO reminders (user_id, title, remind_at, series_name, expires_at)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, title, remind_at.isoformat(), series_name,
              expires_at.isoformat()))
        return c.lastrowid


def get_user_reminders(user_id: int) -> list:
    with db() as conn:
        c = conn.cursor()
        c.execute("""
            SELECT id, title, remind_at, series_name
            FROM reminders
            WHERE user_id = ? AND notified = 0
            ORDER BY remind_at
        """, (user_id,))
        return c.fetchall()


def delete_reminder(reminder_id: int, user_id: int):
    with db() as conn:
        conn.execute("DELETE FROM reminders WHERE id = ? AND user_id = ?",
                     (reminder_id, user_id))


def get_pending_reminders() -> list:
    """Все активные напоминания для проверки."""
    with db() as conn:
        c = conn.cursor()
        c.execute("""
            SELECT id, user_id, title, remind_at, notified_24, notified_2, notified
            FROM reminders
            WHERE notified = 0
        """)
        return c.fetchall()


def mark_notified(reminder_id: int, field: str):
    with db() as conn:
        conn.execute(f"UPDATE reminders SET {field} = 1 WHERE id = ?",
                     (reminder_id,))
        # Если это финальное уведомление — удаляем запись
        if field == "notified":
            conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))


def cleanup_old_reminders():
    """Удаляем напоминания старше года и уже выполненные."""
    with db() as conn:
        conn.execute("""
            DELETE FROM reminders
            WHERE notified = 1
               OR (expires_at IS NOT NULL AND expires_at < datetime('now'))
        """)
        deleted = conn.execute("SELECT changes()").fetchone()[0]
        if deleted:
            logger.info(f"Cleanup: удалено {deleted} старых напоминаний")


# ═══════════════════════════════════════════════════════
#  LLM
# ═══════════════════════════════════════════════════════
def llm_call(system: str, user: str, temperature: float = 0.2) -> str:
    def _call(key):
        return ChatGroq(
            model=GROQ_MODEL,
            temperature=temperature,
            api_key=key,
        ).invoke([SystemMessage(content=system), HumanMessage(content=user)]).content

    try:
        return _call(GROQ_API_KEY)
    except Exception as e:
        if ("rate_limit" in str(e) or "429" in str(e)) and GROQ_API_KEY_2:
            return _call(GROQ_API_KEY_2)
        raise


# ═══════════════════════════════════════════════════════
#  ПОИСК ДАТ СЕРИАЛОВ/СОБЫТИЙ
# ═══════════════════════════════════════════════════════
def search_dates(query: str) -> str:
    if not TAVILY_API_KEY:
        return ""
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": TAVILY_API_KEY, "query": query,
                  "search_depth": "advanced", "max_results": 5},
            timeout=15,
        )
        if r.status_code == 200:
            results = r.json().get("results", [])
            parts = []
            for item in results[:4]:
                title   = item.get("title", "")
                content = item.get("content", "")[:500]
                if content:
                    parts.append(f"[{title}]\n{content}")
            return "\n\n".join(parts)
    except Exception as e:
        logger.error(f"Search error: {e}")
    return ""


# ═══════════════════════════════════════════════════════
#  ПАРСИНГ ЗАПРОСА ЧЕРЕЗ LLM
# ═══════════════════════════════════════════════════════
def parse_reminder_request(text: str) -> dict:
    """
    Разбираем запрос пользователя и возвращаем структуру:
    {
      "type": "single" | "series",
      "title": "...",
      "datetime": "YYYY-MM-DD HH:MM" или null,
      "search_query": "..." (для сериалов),
      "series_name": "..."
    }
    """
    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")

    result = llm_call(
        system=f"""Ты парсер напоминаний. Сейчас: {now} (МСК).

ВАЖНО: Если в сообщении несколько событий — ВСЕГДА возвращай МАССИВ.
Ищи слова-разделители: "и", "а также", "плюс", "ещё", "+".

ВСЕГДА возвращай массив (даже для одного события):
[
  {{"type": "single", "title": "название события", "datetime": "YYYY-MM-DD HH:MM"}},
  {{"type": "single", "title": "название события 2", "datetime": "YYYY-MM-DD HH:MM"}}
]

Специальные типы (тоже оборачивай в массив):
- Для поиска сериала: {{"type": "series", "title": "...", "series_name": "...", "search_query": "..."}}
- Для списка: {{"type": "list"}}
- Для удаления: {{"type": "delete", "id": число}}

Правила для дат:
- "через 15 минут" → {now} + 15 минут
- "через 2 часа" → {now} + 2 часа
- "завтра в 11:00" → следующий день 11:00
- "16 мая в 16:00" → ближайшее 16 мая 16:00
- "в пятницу" → ближайшая пятница
- Если год не указан — текущий год, если дата прошла — следующий год

Пример запроса "напомни через 15 минут поесть и завтра в 11 теннис":
[
  {{"type": "single", "title": "поесть", "datetime": "YYYY-MM-DD HH:MM"}},
  {{"type": "single", "title": "теннис", "datetime": "YYYY-MM-DD 11:00"}}
]

Верни ТОЛЬКО JSON массив без markdown.""",
        user=text,
        temperature=0.0,
    )

    try:
        import json
        clean = result.strip().strip("```json").strip("```").strip()
        parsed = json.loads(clean)
        # Всегда возвращаем список
        if isinstance(parsed, dict):
            parsed = [parsed]
        return parsed if isinstance(parsed, list) else [{"type": "unknown"}]
    except Exception as e:
        logger.error(f"Parse error: {e}, result: {result}")
        return [{"type": "unknown"}]


def extract_dates_from_search(series_name: str, search_results: str) -> list[dict]:
    """Извлекаем даты выхода серий из результатов поиска."""
    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")

    result = llm_call(
        system=f"""Извлеки даты выхода серий из текста. Сейчас: {now}.
Верни JSON массив (только будущие даты):
[
  {{"episode": "S03E01 или Серия 1", "title": "название если есть", "date": "YYYY-MM-DD", "time": "HH:MM или 00:00"}},
  ...
]
Если дат нет — верни пустой массив [].
Только JSON, без пояснений.""",
        user=f"Сериал: {series_name}\n\nРезультаты поиска:\n{search_results}",
        temperature=0.1,
    )

    try:
        import json
        clean = result.strip().strip("```json").strip("```").strip()
        dates = json.loads(clean)
        return dates if isinstance(dates, list) else []
    except Exception as e:
        logger.error(f"Date extract error: {e}")
        return []


# ═══════════════════════════════════════════════════════
#  ПЛАНИРОВЩИК НАПОМИНАНИЙ
# ═══════════════════════════════════════════════════════
scheduler = AsyncIOScheduler(timezone=TZ)
bot_app = None  # глобальная ссылка на приложение


async def check_reminders():
    """Проверяем все напоминания и отправляем уведомления."""
    if not bot_app:
        return

    now = datetime.now(TZ)
    reminders = get_pending_reminders()

    for rem_id, user_id, title, remind_at_str, n24, n2, notified in reminders:
        try:
            remind_at = datetime.fromisoformat(remind_at_str)
            if remind_at.tzinfo is None:
                remind_at = remind_at.replace(tzinfo=TZ)

            diff = (remind_at - now).total_seconds()

            # За 24 часа
            if not n24 and 0 < diff - 86400 < 3600:
                await bot_app.bot.send_message(
                    chat_id=user_id,
                    text=f"⏰ Напоминание через 24 часа!\n\n📌 {title}\n🕐 {remind_at.strftime('%d.%m.%Y в %H:%M')} МСК"
                )
                mark_notified(rem_id, "notified_24")
                logger.info(f"Sent 24h reminder {rem_id} to {user_id}")

            # За 2 часа
            elif not n2 and 0 < diff - 7200 < 3600:
                await bot_app.bot.send_message(
                    chat_id=user_id,
                    text=f"⏰ Напоминание через 2 часа!\n\n📌 {title}\n🕐 {remind_at.strftime('%d.%m.%Y в %H:%M')} МСК"
                )
                mark_notified(rem_id, "notified_2")
                logger.info(f"Sent 2h reminder {rem_id} to {user_id}")

            # В момент события
            elif not notified and -300 < diff < 300:
                await bot_app.bot.send_message(
                    chat_id=user_id,
                    text=f"🔔 СЕЙЧАС!\n\n📌 {title}\n\nВремя пришло!"
                )
                mark_notified(rem_id, "notified")
                logger.info(f"Sent main reminder {rem_id} to {user_id}")

        except Exception as e:
            logger.error(f"Reminder check error {rem_id}: {e}")


# ═══════════════════════════════════════════════════════
#  TELEGRAM HANDLERS
# ═══════════════════════════════════════════════════════
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🗓 Привет! Я твой умный планировщик!\n\n"
        "Что я умею:\n"
        "⏰ Напоминать о событиях за 24ч и за 2ч\n"
        "🔍 Находить даты выхода сериалов и напоминать\n"
        "🧠 Помнить всё до года\n\n"
        "Примеры:\n"
        "• Напомни 16 мая в 16:00 — стрижка\n"
        "• Найди даты выхода Игры в кальмара сезон 3 и напоминай\n"
        "• Напомни через 2 часа позвонить маме\n"
        "• Покажи мои напоминания\n\n"
        "Просто пиши в свободной форме!"
    )


async def cmd_list(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    reminders = get_user_reminders(uid)

    if not reminders:
        await update.message.reply_text("У тебя нет активных напоминаний.")
        return

    text = "📋 Твои напоминания:\n\n"
    keyboard = []

    for rem_id, title, remind_at_str, series_name in reminders:
        remind_at = datetime.fromisoformat(remind_at_str)
        date_str  = remind_at.strftime("%d.%m.%Y в %H:%M")
        icon = "📺" if series_name else "📌"
        text += f"{icon} {title}\n🕐 {date_str}\n\n"
        keyboard.append([InlineKeyboardButton(
            f"❌ {title[:30]}...", callback_data=f"del_{rem_id}"
        )])

    await update.message.reply_text(
        text,
        reply_markup=InlineKeyboardMarkup(keyboard) if keyboard else None
    )


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    uid = query.from_user.id

    if query.data.startswith("del_"):
        rem_id = int(query.data[4:])
        delete_reminder(rem_id, uid)
        await query.edit_message_text("✅ Напоминание удалено.")


async def process_single_reminder(uid: int, parsed: dict, update: Update) -> str:
    """Обрабатываем одно напоминание и возвращаем текст результата."""
    rtype = parsed.get("type", "unknown")
    if rtype != "single":
        return ""
    title  = parsed.get("title", "событие")
    dt_str = parsed.get("datetime")
    if not dt_str:
        return f"Не понял дату для: {title}"
    try:
        remind_at = datetime.fromisoformat(dt_str).replace(tzinfo=TZ)
        now = datetime.now(TZ)
        if remind_at < now:
            return f"Дата уже прошла: {title}"
        add_reminder(uid, title, remind_at)
        diff = remind_at - now
        if diff.total_seconds() > 86400:
            notify = "напомню за 24ч и за 2ч"
        elif diff.total_seconds() > 7200:
            notify = "напомню за 2ч"
        else:
            notify = "напомню вовремя"
        return f"✅ {title} — {remind_at.strftime('%d.%m в %H:%M')} ({notify})"
    except Exception as e:
        return f"Ошибка: {e}"


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid  = update.effective_user.id
    text = update.message.text.strip()

    msg = await update.message.reply_text("🤔 Обрабатываю запрос...")

    try:
        parsed = parse_reminder_request(text)
        # parsed всегда список
        # Проверяем специальные типы (list, delete, series)
        special = None
        singles = []
        for item in parsed:
            t = item.get("type", "unknown")
            if t == "list":
                special = ("list", item)
                break
            elif t == "delete":
                special = ("delete", item)
                break
            elif t == "series":
                special = ("series", item)
                break
            elif t == "single":
                singles.append(item)

        if special:
            rtype = special[0]
            parsed_item = special[1]
        elif singles:
            # Несколько обычных напоминаний
            results_text = f"✅ Добавлено напоминаний: {len(singles)}\n\n"
            for item in singles:
                r = await process_single_reminder(uid, item, update)
                results_text += r + "\n"
            await msg.edit_text(results_text.strip())
            return
        else:
            await msg.edit_text("Не понял запрос. Попробуй ещё раз.")
            return

        if rtype == "list":
            await msg.delete()
            await cmd_list(update, context)
            return

        elif rtype == "delete":
            rem_id = parsed_item.get("id")
            if rem_id:
                delete_reminder(int(rem_id), uid)
                await msg.edit_text("✅ Напоминание удалено.")
            else:
                await msg.edit_text("Укажи номер напоминания для удаления.")
            return

        elif rtype == "series":
            series_name  = parsed_item.get("series_name", "")
            search_query = parsed_item.get("search_query", series_name)
            title_base   = parsed_item.get("title", series_name)

            await msg.edit_text(f"🔍 Ищу даты выхода {series_name}...")

            results = search_dates(search_query)

            if not results:
                await msg.edit_text(
                    f"Не нашёл информации о датах выхода {series_name}.\n"
                    "Попробуй уточнить название."
                )
                return

            await msg.edit_text(f"📅 Нашёл информацию, извлекаю даты...")

            dates = extract_dates_from_search(series_name, results)

            if not dates:
                await msg.edit_text(
                    f"Нашёл информацию о {series_name}, но конкретных дат выхода нет.\n"
                    "Возможно даты ещё не объявлены.\n\n"
                    f"Результаты поиска:\n{results[:500]}"
                )
                return

            now = datetime.now(TZ)
            added = 0
            response = f"📺 {series_name}\n\nДобавляю напоминания:\n\n"

            for ep in dates:
                try:
                    date_str = ep.get("date", "")
                    time_str = ep.get("time", "00:00")
                    episode  = ep.get("episode", "")
                    ep_title = ep.get("title", "")

                    if not date_str:
                        continue

                    remind_at = datetime.fromisoformat(
                        f"{date_str} {time_str}"
                    ).replace(tzinfo=TZ)

                    if remind_at < now:
                        continue

                    ep_label = f"{episode} {ep_title}".strip()
                    full_title = f"{series_name} — {ep_label}"

                    add_reminder(uid, full_title, remind_at, series_name)
                    response += f"✅ {ep_label}: {remind_at.strftime('%d.%m.%Y в %H:%M')}\n"
                    added += 1

                except Exception as e:
                    logger.error(f"Date add error: {e}")

            if added == 0:
                response += "Все найденные даты уже прошли."
            else:
                response += f"\n🔔 Буду напоминать за 24ч и за 2ч до каждой серии!"

            await msg.edit_text(response)

        else:
            # Неизвестный запрос — отвечаем через LLM как обычный ассистент
            answer = llm_call(
                system="Ты умный помощник-планировщик. Отвечай кратко и полезно на русском.",
                user=text,
                temperature=0.7,
            )
            await msg.edit_text(answer)

    except Exception as e:
        logger.error(f"Handle message error: {e}")
        await msg.edit_text(f"Ошибка: {e}")


# ═══════════════════════════════════════════════════════
#  ЗАПУСК
# ═══════════════════════════════════════════════════════
async def post_init(application):
    global bot_app
    bot_app = application
    scheduler.add_job(check_reminders, "interval", minutes=5)
    # Чистка раз в день в 3:00
    scheduler.add_job(cleanup_old_reminders, "cron", hour=3, minute=0)
    scheduler.start()
    logger.info("Планировщик запущен — проверка каждые 5 минут")


def main():
    if not PLANNER_TOKEN:
        raise ValueError("PLANNER_BOT_TOKEN не найден")

    init_db()
    logger.info("Planner Bot запускается...")

    app = Application.builder().token(PLANNER_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("list",  cmd_list))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Бот запущен!")
    app.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()

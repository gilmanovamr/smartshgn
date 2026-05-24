"""
Минимальный Telegram-бот: кнопка запуска мини-аппа «СмартШГН».

Перед запуском в @BotFather:
  1. /newbot — создать бота, получить токен;
  2. /setmenubutton или /newapp — привязать URL мини-аппа.

Переменные окружения:
  BOT_TOKEN   — токен бота
  WEBAPP_URL  — https-адрес, где развёрнут backend+webapp

Запуск:  python -m bot.bot
"""

import os
import asyncio
from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import (Message, WebAppInfo,
                           InlineKeyboardMarkup, InlineKeyboardButton)

BOT_TOKEN = os.environ["BOT_TOKEN"]
WEBAPP_URL = os.environ.get("WEBAPP_URL", "https://example.com")

dp = Dispatcher()


@dp.message(CommandStart())
async def start(message: Message):
    kb = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(
            text="📈 Открыть СмартШГН",
            web_app=WebAppInfo(url=WEBAPP_URL),
        )
    ]])
    await message.answer(
        "СмартШГН — построение виртуальной динамограммы по токограмме ШГН.\n\n"
        "Нажмите кнопку, загрузите CSV/Excel с током I(t), укажите параметры "
        "станка-качалки — получите динамограмму и предварительный диагноз.",
        reply_markup=kb,
    )


async def main():
    bot = Bot(BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

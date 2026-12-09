# Запуск на власному сервері (Docker)

```bash
git clone https://github.com/bolshakovnestor/metaphor-shorts.git && cd metaphor-shorts
echo 'OPENAI_API_KEY=sk-...' > .env
docker compose up -d --build
```

Перевірка YouTube із сервера (має показати назву відео, а не 403 / "Sign in to confirm"):
```bash
docker compose exec app yt-dlp --simulate --print title https://www.youtube.com/shorts/xrHUyeYdz9E
```

Адреса: `http://IP_СЕРВЕРА:8501`, пароль `24092026`. Порт 8501 має бути відкритий у фаєрволі.

Оновлення: `git pull && docker compose up -d --build`. Логи: `docker compose logs -f app`.

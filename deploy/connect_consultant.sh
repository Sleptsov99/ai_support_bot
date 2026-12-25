#!/usr/bin/env bash
# Connect the live bot to Consultant. Run on the server as root:
#   bash /opt/ai_support_bot/deploy/connect_consultant.sh
# Asks for the API address, the token and the webhook secret, writes them to .env, starts the service "live" next to
# the demo, opens /webhook/ in nginx and checks both directions. Safe to run again: Enter keeps the saved value.
set -euo pipefail
DOMAIN=${DOMAIN:-ai.avalink.co}
SITE=${SITE:-/etc/nginx/sites-enabled/$DOMAIN}
SNIPPETS=/etc/nginx/snippets
cd "$(dirname "$0")/.."

die() { echo; echo "ОШИБКА: $*" >&2; exit 1; }
[ "$(id -u)" = 0 ] || die "запустите от root"
[ -f .env ] || die "нет файла .env в $(pwd), см. DEPLOY.md, шаг 3"
[ -e "$SITE" ] || die "нет конфига nginx $SITE"

get() { sed -n "s/^$1=//p" .env | tail -n 1 | tr -d '\r'; }
put() {  # put KEY VALUE: replace the line in place, or add it at the end
    local tmp; tmp=$(mktemp)
    KEY="$1" VALUE="$2" awk '
        index($0, ENVIRON["KEY"] "=") == 1 { if (!done) print ENVIRON["KEY"] "=" ENVIRON["VALUE"]; done = 1; next }
        { print }
        END { if (!done) print ENVIRON["KEY"] "=" ENVIRON["VALUE"] }' .env > "$tmp"
    cat "$tmp" > .env; rm -f "$tmp"
}

# ---------------------------------------------------------------- settings
api=$(get CONSULTANT_API_URL); token=$(get CONSULTANT_BOT_TOKEN); secret=$(get WEBHOOK_SECRET)

echo "1/4. Настройки (Enter = оставить как есть)"
read -rp "Адрес API от поддержки, вместе с {token} [${api:-не задан}]: " x; api=${x:-$api}
read -rsp "Токен бота, при вводе не виден [$([ -n "$token" ] && echo сохранён || echo не задан)]: " x; echo; token=${x:-$token}
read -rp "Секрет вебхука [$([ -n "$secret" ] && echo сохранён || echo придумать новый)]: " x; secret=${x:-$secret}
read -rp "Тестовый виджет: передавать оператору и игроков без ID? [Y/n]: " guests

api=$(echo "$api" | tr -d '[:space:]'); token=$(echo "$token" | tr -d '[:space:]'); secret=$(echo "$secret" | tr -d '[:space:]')
[[ "$api" =~ ^https?://.*\{token\} ]] || die "в адресе API должно быть {token} буквально, например https://host/chatbot/{token}/messages"
[ -n "$token" ] || die "токен не задан"
[ -n "$secret" ] || secret=$(openssl rand -hex 16)
[[ "$secret" =~ ^[A-Za-z0-9_-]{16,}$ ]] || die "секрет: от 16 символов, только латинские буквы, цифры, - и _"

cp -p .env .env.bak
put CONSULTANT_API_URL "$api"
put CONSULTANT_BOT_TOKEN "$token"
put WEBHOOK_SECRET "$secret"
put L1_ONLY_AUTHORIZED "$([[ "$guests" =~ ^[NnНн] ]] && echo 1 || echo 0)"
put COMPOSE_PROFILES live
chmod 600 .env

# ---------------------------------------------------------------- containers
echo; echo "2/4. Сборка и запуск"
docker compose up -d --build
ok=
for _ in $(seq 60); do
    if curl -fsS -m 3 -o /dev/null http://127.0.0.1:8001/health 2>/dev/null; then ok=1; break; fi
    sleep 2
done
[ -n "$ok" ] || { docker compose logs --tail 15 live; die "боевой бот не запустился, причина в строках выше"; }

# ---------------------------------------------------------------- nginx
echo; echo "3/4. nginx"
conf=$(readlink -f "$SITE")
[ -f "$SNIPPETS/ai-bot-proxy.conf" ] || cp deploy/ai-bot-proxy.conf "$SNIPPETS/"
cp deploy/ai-bot-webhook.conf "$SNIPPETS/"
backup=$(mktemp); cp "$conf" "$backup"
if ! grep -Eq '^[[:space:]]*include[[:space:]]+[^;]*ai-bot-webhook\.conf;' "$conf"; then
    # certbot has edited this file, so only one line is added, before "location / {"
    awk '!done && /^[[:space:]]*location[[:space:]]+\/[[:space:]]*\{/ {
             print "    include /etc/nginx/snippets/ai-bot-webhook.conf;"; print ""; done = 1 }
         { print }' "$backup" > "$conf"
fi
if ! grep -q 'ai-bot-webhook\.conf' "$conf" || ! nginx -t; then
    cat "$backup" > "$conf"
    die "конфиг nginx не подошёл, вернул прежний ($conf), демо работает как раньше"
fi
rm -f "$backup"
nginx -s reload
sleep 1

# ---------------------------------------------------------------- checks
echo; echo "4/4. Проверка"
url="https://$DOMAIN/webhook/$secret"
code=$(curl -sS -m 15 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
       -d '{"$type":"SelfCheck"}' "${CHECK_URL:-https://$DOMAIN}/webhook/$secret" || true)
failed=
if [ "$code" = 200 ]; then echo "OK: вебхук открывается из интернета"
else echo "ОШИБКА: вебхук ответил $code вместо 200"; failed=1; fi
docker compose exec -T live python scripts/check_consultant.py || failed=1

echo; echo "Адрес вебхука для карточки бота в Консультанте:"; echo "  $url"
[ -z "$failed" ] || die "бот запущен, но проверка не прошла, см. выше"
echo; echo "Готово. Напишите в тестовый виджет и смотрите: docker compose logs -f live"

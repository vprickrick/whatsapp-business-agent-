#!/usr/bin/env bash
# Expose the local FastAPI webhook server via ngrok.
# Optionally set NGROK_DOMAIN in .env or the environment to use a static domain.

set -euo pipefail

if [ -f .env ]; then
  # shellcheck disable=SC1091
  set -a && source .env && set +a
fi

if [ -n "${NGROK_DOMAIN:-}" ]; then
  echo "Starting ngrok tunnel on https://${NGROK_DOMAIN}"
  echo "Meta webhook URL: https://${NGROK_DOMAIN}/webhook/whatsapp"
  exec ngrok http 8000 --url="${NGROK_DOMAIN}"
else
  echo "Starting ephemeral ngrok tunnel on port 8000 (set NGROK_DOMAIN for a static URL)"
  exec ngrok http 8000
fi

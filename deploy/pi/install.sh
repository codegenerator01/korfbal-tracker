#!/usr/bin/env bash
# Installeert de korfbal-server op de Raspberry Pi. Draai vanuit de map korfbal-tracker:
#   bash deploy/pi/install.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[pi]"

if [ ! -f /etc/korfbal.env ]; then
  sudo cp deploy/pi/korfbal.env.voorbeeld /etc/korfbal.env
  sudo sed -i "s/^KORFBAL_WORKER_TOKEN=$/KORFBAL_WORKER_TOKEN=$(openssl rand -hex 32)/" /etc/korfbal.env
  sudo chmod 600 /etc/korfbal.env
  echo ">> /etc/korfbal.env aangemaakt. Vul KORFBAL_GPU_MAC in en controleer KORFBAL_DATA_MAP."
fi

# yt-dlp heeft voor YouTube een JavaScript-runtime nodig (deno of node).
if ! command -v deno >/dev/null && ! command -v node >/dev/null; then
  echo ">> Let op: geen deno of node gevonden. Als YouTube-downloads mislukken: curl -fsSL https://deno.land/install.sh | sh"
fi

sudo cp deploy/pi/korfbal-server.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now korfbal-server
echo ">> Klaar. Open http://$(hostname -I | awk '{print $1}'):8010"
echo ">> Het worker-token staat in /etc/korfbal.env (sudo cat /etc/korfbal.env); dat heb je nodig op de GPU-pc."

#!/usr/bin/env bash
# Installeert de korfbal-server op de Raspberry Pi. Draai vanuit de map korfbal-tracker:
#   bash deploy/pi/install.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# FFmpeg: voor YouTube-downloads en om de analysevideo met correcties opnieuw te maken.
command -v ffmpeg >/dev/null || sudo apt-get install -y -qq ffmpeg

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[pi]"

if [ ! -f /etc/korfbal.env ]; then
  sudo cp deploy/pi/korfbal.env.voorbeeld /etc/korfbal.env
  sudo sed -i "s/^KORFBAL_WORKER_TOKEN=$/KORFBAL_WORKER_TOKEN=$(openssl rand -hex 32)/" /etc/korfbal.env
  sudo chmod 600 /etc/korfbal.env
  echo ">> /etc/korfbal.env aangemaakt. Vul KORFBAL_GPU_MAC in en controleer KORFBAL_DATA_MAP."
fi

# yt-dlp moet bijblijven met YouTube: elke maandag om 04:00 bijwerken en de server herstarten.
sudo tee /etc/cron.d/korfbal-yt-dlp >/dev/null <<CRON
0 4 * * 1 root runuser -u $(whoami) -- $(pwd)/.venv/bin/pip install -q -U "yt-dlp[default,deno]" && systemctl restart korfbal-server
CRON

sudo cp deploy/pi/korfbal-server.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable korfbal-server
sudo systemctl restart korfbal-server   # ook bij een update
echo ">> Klaar. Open http://$(hostname -I | awk '{print $1}'):8010"
echo ">> Het worker-token staat in /etc/korfbal.env (sudo cat /etc/korfbal.env); dat heb je nodig op de GPU-pc."

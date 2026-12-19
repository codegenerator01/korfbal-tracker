#!/usr/bin/env bash
# Installeert de korfbal-worker op de Ubuntu GPU-pc (naast de bestaande buddy-worker).
# Draai vanuit de map korfbal-tracker:  sudo bash deploy/gpu/install.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd)"

apt-get update -qq
apt-get install -y -qq ffmpeg python3-venv rsync

id korfbal-worker >/dev/null 2>&1 || useradd --system --home /var/lib/korfbal-worker --shell /usr/sbin/nologin korfbal-worker
install -d -o korfbal-worker -g korfbal-worker /var/lib/korfbal-worker

# Eigen kopie van de code, zodat de service niet afhangt van iemands home-map.
install -d /opt/korfbal-worker
rsync -a --delete --exclude .venv --exclude .git "$REPO/" /opt/korfbal-worker/src/
python3 -m venv /opt/korfbal-worker/venv
/opt/korfbal-worker/venv/bin/pip install --upgrade pip
# PyTorch met CUDA (zelfde aanpak als buddy-worker: eerst cu128, anders standaard).
/opt/korfbal-worker/venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
  || /opt/korfbal-worker/venv/bin/pip install torch torchvision
# --force-reinstall --no-deps: zonder dit ziet pip "al geïnstalleerd" en blijft de oude code staan.
/opt/korfbal-worker/venv/bin/pip install "/opt/korfbal-worker/src[gpu,train]"
# EasyOCR en rfdetr kunnen het gewone opencv-python meetrekken; dat botst met de headless-versie.
/opt/korfbal-worker/venv/bin/pip uninstall -y opencv-python || true
/opt/korfbal-worker/venv/bin/pip install --force-reinstall --no-deps opencv-python-headless
/opt/korfbal-worker/venv/bin/pip install --force-reinstall --no-deps "/opt/korfbal-worker/src"

if [ ! -f /etc/korfbal-worker.env ]; then
  cp deploy/gpu/korfbal-worker.env.voorbeeld /etc/korfbal-worker.env
  chmod 600 /etc/korfbal-worker.env
  echo ">> Vul KORFBAL_WORKER_TOKEN in /etc/korfbal-worker.env in (zelfde als op de Pi)."
fi

# Autosuspend: de pc wakker houden zolang /var/lib/korfbal-worker/busy bestaat.
# We dupliceren de bestaande regel voor /var/lib/buddy-worker/busy met ons pad (met back-up).
AS=/usr/local/bin/autosuspend.sh
if [ -f "$AS" ] && ! grep -q "korfbal-worker/busy" "$AS"; then
  if grep -q "buddy-worker/busy" "$AS"; then
    cp "$AS" "$AS.voor-korfbal"
    sed -i '/buddy-worker\/busy/{p;s/buddy-worker\/busy/korfbal-worker\/busy/}' "$AS"
    echo ">> autosuspend.sh aangepast (back-up: $AS.voor-korfbal). Wijziging:"
    diff "$AS.voor-korfbal" "$AS" || true
  else
    echo "!! Geen regel voor buddy-worker/busy gevonden in $AS. Voeg zelf een check toe op /var/lib/korfbal-worker/busy."
  fi
fi

cp deploy/gpu/korfbal-worker.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable korfbal-worker
systemctl restart korfbal-worker   # ook bij een update: anders draait de oude code door
echo ">> Klaar. Geïnstalleerde versie: $(/opt/korfbal-worker/venv/bin/python -c 'import korfbal_tracker; print(korfbal_tracker.__version__)')"
echo ">> Logs bekijken: journalctl -u korfbal-worker -f"

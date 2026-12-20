# Korfbal tracker

Korfbalwedstrijden analyseren op basis van video. Het einddoel: per speler zien wie scoort, wie de assist gaf, en vanaf welke afstand. Het technische ontwerp staat in het [ontwerpdocument](https://claude.ai/artifact/DAgbKycX8SxC94BLibsXDX).

**Stand: fase 0.** Het programma herkent spelers en de bal met een standaardmodel, volgt spelers over de tijd, deelt ze in twee teams op shirtkleur en schrijft een video met kaders plus een CSV met alle posities. Rugnummers, goals en assists komen in de volgende fases.

## Thuis-opzet: Pi als host, GPU-pc op afroep

De Raspberry Pi 5 staat altijd aan en draait de webapp, de database, de wachtrij en de video-opslag op de SSD. De Ubuntu-pc met de RTX 4060 slaapt en wordt alleen gewekt als er een analyse klaarstaat. Dit volgt hetzelfde patroon als de gpu-worker van werkmaat-buddy, en draait daar naast.

```
Browser ──► Pi :8010  (webapp, SQLite, video's op SSD, wachtrij)
              │  wake-on-LAN als er werk ligt en de worker slaapt
              ▼
            GPU-pc (korfbal-worker)
              vraagt elke 3 s om werk ─► haalt video op ─► analyseert ─► stuurt zip met resultaat terug
              zolang hij bezig is staat /var/lib/korfbal-worker/busy, zodat autosuspend wacht
```

**Op de Pi** (in `/home/pi/korfbal-tracker`):

```bash
git clone https://github.com/codegenerator01/korfbal-tracker.git
cd korfbal-tracker
bash deploy/pi/install.sh
sudo nano /etc/korfbal.env        # KORFBAL_GPU_MAC invullen (zelfde als GPU_MAC van werkmaat-buddy)
sudo systemctl restart korfbal-server
```

Open daarna `http://192.168.1.158:8010`. Poort 8000 blijft van werkmaat-buddy. Het token voor de worker staat in `/etc/korfbal.env`.

**Op de GPU-pc** (Ubuntu):

```bash
git clone https://github.com/codegenerator01/korfbal-tracker.git
cd korfbal-tracker
sudo bash deploy/gpu/install.sh
sudo nano /etc/korfbal-worker.env # KORFBAL_WORKER_TOKEN invullen (zelfde als op de Pi)
sudo systemctl restart korfbal-worker
journalctl -u korfbal-worker -f   # moet "Worker ... gestart (GPU: NVIDIA GeForce RTX 4060 ...)" tonen
```

Het installatiescript voegt in `/usr/local/bin/autosuspend.sh` een regel toe naast die voor `buddy-worker/busy`, zodat de pc wakker blijft zolang een analyse loopt. Er wordt eerst een back-up gemaakt.

**Gebruik:** plak in de webapp een YouTube-link of upload een video, klik bij de video op *Analyseren*, kies eventueel een fragment, en kijk het resultaat (video met kaders, cijfers en CSV) terug in de webapp.

**Veld kalibreren, veldlijnen en bovenaanzicht:** klik bij een klaar resultaat op *Veld kalibreren*. Kies rechts een veldpunt (hoek, middenlijn, voet van een korfpaal, strafworpstip, cirkel) en klik in het beeld waar dat punt op de vloer ligt. Minstens 4 punten die niet op één lijn liggen; je mag ze over verschillende beelden verspreiden (bijvoorbeeld de linkerhelft in het ene beeld en de rechterhelft in het andere). Klik daarna op *Opslaan en veld volgen*. De Pi volgt dan eenmalig de camera door de hele video (de camera draait alleen, dus elk beeld is een draaiing van één vaste camera; spelers en vaste tekst zoals het scorebord tellen niet mee). Dat duurt op de Pi naar schatting een paar minuten per 10 minuten video. Daarna:

- zie je in elk beeld de veldlijnen (wit), en onder de kalibratie de video met veldlijnen en een bovenaanzicht van het veld met alle spelers;
- vallen spelers die minder dan de helft van de tijd binnen het veld (plus 1 m marge) staan vanzelf weg: publiek, bank, coach. Zet je zelf het team van zo iemand, dan wint jouw keuze;
- tekent *Video opnieuw maken* de veldlijnen mee;
- staat elke speler per beeld in meters op het veld in `veldposities.csv` (met afstand tot de dichtstbijzijnde korf: de basis voor schotafstand).

Kloppen de lijnen in een stuk van de video niet, zet dan in dat beeld nog een paar punten en klik opnieuw op *Opslaan en veld volgen* (de camera hoeft dan niet opnieuw gevolgd te worden, dat gaat in een paar seconden). Wisselt een uitzending tussen camera's, dan herkent de app elke camera apart; kalibreer dan ook een beeld van elke camera.

**Bijwerken naar een nieuwe versie:**

```bash
# Op de Pi
cd ~/korfbal-tracker && git pull && bash deploy/pi/install.sh

# Op de GPU-pc
cd ~/korfbal-tracker && git pull && sudo bash deploy/gpu/install.sh
```

Beide scripts herstarten de service. Bovenaan de webapp zie je daarna bij "GPU-pc online" welke workerversie draait.

**YouTube-download geeft "HTTP Error 403: Forbidden"?** YouTube verandert regelmatig iets en yt-dlp moet dan bijgewerkt worden. Het installatiescript doet dat elke maandag automatisch. Direct bijwerken op de Pi:

```bash
cd ~/korfbal-tracker
.venv/bin/pip install -U "yt-dlp[default,deno]"
sudo systemctl restart korfbal-server
```

De webapp heeft geen inlog. Laat poort 8010 dus alleen op je thuisnetwerk bereikbaar, niet via Cloudflare. De worker-endpoints weigeren verkeer via Cloudflare sowieso.

## Lokaal draaien op één pc (Windows, NVIDIA-videokaart)

Zonder Pi kun je de analyse ook direct op één pc draaien, via de opdrachtregel.

1. Installeer **Python 3.12** via [python.org](https://www.python.org/downloads/). Vink bij de installatie "Add python.exe to PATH" aan.
2. Installeer **Git** via [git-scm.com](https://git-scm.com/download/win) en haal de code op:
   ```powershell
   git clone https://github.com/codegenerator01/korfbal-tracker.git
   cd korfbal-tracker
   ```
3. Maak een virtuele omgeving en activeer hem:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Installeer PyTorch **met GPU-ondersteuning**. Kies op [pytorch.org/get-started](https://pytorch.org/get-started/locally/) Windows, Pip, Python en de nieuwste CUDA-versie, en voer de opdracht uit die daar staat. Die ziet er ongeveer zo uit:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
5. Installeer dit project:
   ```powershell
   pip install -e .[gpu]
   ```
6. Controleer of de videokaart gebruikt wordt. Dit moet `True` en de naam van je kaart tonen:
   ```powershell
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

Zorg dat je NVIDIA-driver up-to-date is (via de NVIDIA App of [nvidia.com/drivers](https://www.nvidia.com/drivers)).

## Gebruik

Elke keer dat je een nieuw PowerShell-venster opent: `cd korfbal-tracker` en `.venv\Scripts\activate`.

### 1. Video downloaden

```powershell
korfbal download "https://www.youtube.com/watch?v=..."
```

De video komt in `data/videos/`, in maximaal 1080p en zonder geluid (dat is voor de analyse niet nodig). Gebruik dit alleen voor video's die je mag downloaden, zoals opnames van je eigen club of met toestemming van de eigenaar.

### 2. Analyseren

Begin met een kort stuk, zodat je snel ziet of het werkt:

```powershell
korfbal analyseer "data/videos/mijn wedstrijd.mp4" --start 5:00 --eind 6:00
```

In `output/<videonaam>/` vind je:

| Bestand | Inhoud |
| --- | --- |
| `analyse.mp4` | De video met een kader per speler (kleur = team, `#12 A` = track 12 in team A) en een geel driehoekje boven de bal. |
| `detecties.csv` | Per beeld elke speler en de bal: tijd, track-ID, team, positie en zekerheid. Opent in Excel. |
| `samenvatting.json` | Hoeveel beelden, in hoeveel daarvan de bal gezien is, en hoeveel tracks per team. |

Handige opties:

| Optie | Wat het doet |
| --- | --- |
| `--model nano/small/medium/large` | Kleiner is sneller, groter is nauwkeuriger. Standaard `medium`. |
| `--stap 2` | Analyseer elk tweede beeld: twee keer zo snel. |
| `--drempel-bal 0.15` | Lagere drempel: de bal vaker gevonden, maar ook vaker iets dat geen bal is. |
| `--geen-video` | Alleen CSV en samenvatting, sneller. |

Het model wordt de eerste keer automatisch gedownload (een paar honderd MB).

### 3. Beelden exporteren om te labelen (voorbereiding fase 1)

```powershell
korfbal beelden "data/videos/mijn wedstrijd.mp4" --aantal 300
```

Zie [docs/labelen.md](docs/labelen.md) voor hoe je die beelden labelt.

## Wat je in fase 0 kunt verwachten

Het standaardmodel is getraind op alledaagse foto's, niet op korfbal. Daarom:

- **Publiek, wissels en scheidsrechter** worden ook als persoon gezien. Wie qua kleur niet bij een team past, krijgt een grijs kader met `?`.
- **De bal** wordt waarschijnlijk maar in een deel van de beelden gevonden, zeker als hij klein of in beweging is. Dit getal (in `samenvatting.json`) vertelt ons hoeveel training nodig is.
- **Track-nummers** veranderen als spelers elkaar kruisen of uit beeld gaan. Dat lossen we later op met rugnummers.
- **Meedraaiende camera**: werkt, maar posities in de CSV zijn in pixels van het beeld, nog niet in meters op het veld.

## Tests

```bash
pip install -e .[dev]
pytest
```

De tests draaien zonder modelgewichten en zonder netwerk: een kunstmatige video voor de analyse, en een nep-analyse om Pi-server en worker samen te testen.

## Projectstructuur

```
src/korfbal_tracker/
  cli.py        opdrachten: download, analyseer, beelden
  download.py   video's ophalen met yt-dlp
  detect.py     spelers en bal herkennen met RF-DETR
  teams.py      teamindeling op shirtkleur en stemmen per track
  pipeline.py   alles aan elkaar: detecteren, volgen, indelen, wegschrijven
  veld.py       veldmodel, camera volgen (draaiing per beeld), kalibratie, spelers op het veld
  frames.py     losse beelden exporteren om te labelen
  server/       Pi: webapp (FastAPI + static/index.html, veld.html), database, wachtrij, wake-on-LAN
  worker/       GPU-pc: haalt analyses op bij de Pi en voert ze uit
deploy/
  pi/           installatiescript en systemd-service voor de Pi
  gpu/          installatiescript en systemd-service voor de GPU-pc
data/
  selectie.voorbeeld.csv   voorbeeld van een spelerslijst (team, rugnummer, naam)
```

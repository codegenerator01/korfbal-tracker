# Korfbal tracker

Korfbalwedstrijden analyseren op basis van video. Het einddoel: per speler zien wie scoort, wie de assist gaf, en vanaf welke afstand. Het technische ontwerp staat in het [ontwerpdocument](https://claude.ai/artifact/DAgbKycX8SxC94BLibsXDX).

**Stand: fase 0.** Het programma herkent spelers en de bal met een standaardmodel, volgt spelers over de tijd, deelt ze in twee teams op shirtkleur en schrijft een video met kaders plus een CSV met alle posities. Rugnummers, goals en assists komen in de volgende fases.

## Installatie (Windows, NVIDIA-videokaart)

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
   pip install -e .[dev]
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

```powershell
pytest
```

De tests draaien zonder modelgewichten, op een kunstmatige video.

## Projectstructuur

```
src/korfbal_tracker/
  cli.py        opdrachten: download, analyseer, beelden
  download.py   video's ophalen met yt-dlp
  detect.py     spelers en bal herkennen met RF-DETR
  teams.py      teamindeling op shirtkleur en stemmen per track
  pipeline.py   alles aan elkaar: detecteren, volgen, indelen, wegschrijven
  frames.py     losse beelden exporteren om te labelen
data/
  selectie.voorbeeld.csv   voorbeeld van een spelerslijst (team, rugnummer, naam)
```

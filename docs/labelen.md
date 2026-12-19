# Beelden labelen voor fase 1

In fase 1 trainen we een eigen model dat korfbal kent. Daarvoor heeft het voorbeelden nodig: beelden waarop jij hebt aangegeven waar de spelers, de bal, de korven en de rugnummers zijn. Ongeveer 300 beelden is genoeg voor een eerste versie.

## 1. Beelden kiezen

```powershell
korfbal beelden "data/videos/wedstrijd1.mp4" --aantal 150
korfbal beelden "data/videos/wedstrijd2.mp4" --aantal 150
```

Gebruik liefst beelden uit twee of meer wedstrijden, met verschillende shirtkleuren en zalen. Dan leert het model korfbal herkennen en niet één zaal.

## 2. Labelprogramma

Gebruik [Roboflow](https://roboflow.com) (gratis account, werkt in de browser) of [CVAT](https://www.cvat.ai). Maak een project van het type **Object Detection** en upload de map `data/te_labelen`.

## 3. Klassen

Gebruik precies deze namen:

| Klasse | Wat je omkadert |
| --- | --- |
| `speler` | Elke speler op het veld, van hoofd tot voeten. Niet het publiek en niet de wissels op de bank. |
| `scheidsrechter` | De scheidsrechter. |
| `bal` | De bal, ook als hij half verstopt is achter een hand. Strak om de bal heen. |
| `korf` | De korf zelf (het mandje), niet de paal. |
| `rugnummer` | Het nummer op de rug, alleen als je het zelf kunt lezen. |

## 4. Tips

- Label **alles** van een klasse in een beeld. Een vergeten speler leert het model dat dat geen speler is.
- De bal is het belangrijkst en het moeilijkst. Neem ook beelden waar de bal in de lucht is of net door de korf gaat.
- Twijfel je of iets een rugnummer is dat je kunt lezen? Dan niet labelen.
- Reken op ongeveer 1 tot 2 minuten per beeld. 300 beelden is dus een paar avonden.

## 5. Exporteren

Exporteer de dataset in **COCO**-formaat en zet hem in `data/dataset/`. Het trainen zelf bouwen we in fase 1.

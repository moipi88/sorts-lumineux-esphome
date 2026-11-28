# Sorts lumineux 🪄

Allume et éteins une lumière de **Home Assistant** en prononçant des sorts, **sans « Ok Google »**, sans cloud et sans serveur puissant : la reconnaissance tourne entièrement sur un **ESP32-S3 à quelques euros**.

| Sort | Effet |
|---|---|
| « lumos » | allume à 16 % |
| « lumos maxima » | allume à 100 % |
| « nox » | éteint |

Les modèles sont entraînés en **français**, avec ta propre voix et les bruits de ta maison, grâce à [microWakeWord](https://github.com/kahrendt/microWakeWord) et un notebook prêt à l'emploi pour **Kaggle** (GPU gratuit).

> Projet personnel inspiré de l'univers des sorciers, sans lien avec les ayants droit.

## Matériel (≈ 20 €)

- ESP32-S3 DevKitC **N16R8** (16 Mo de flash, 8 Mo de PSRAM)
- Micro I2S **INMP441**
- Quelques fils Dupont

| INMP441 | ESP32-S3 |
|---|---|
| VDD | 3V3 |
| GND | GND |
| L/R | GND |
| SCK | GPIO4 |
| WS | GPIO5 |
| SD | GPIO6 |

## Modèles fournis

Le dossier `esphome/models/` contient des modèles **prêts à l'emploi** pour tester tout de suite.

⚠️ Ils ont été entraînés surtout sur **une seule voix d'homme** et sur les bruits d'**une seule maison** (complétés par des voix de synthèse). Chez toi, ils marcheront, mais sans doute moins bien : plus d'oublis ou de déclenchements fantômes. Pour un résultat vraiment fiable, réentraîne-les avec ta voix (voir plus bas).

| Modèle | Seuil réglé |
|---|---|
| lumos | 0,76 |
| maxima | 0,70 |
| nox | 0,75 |

## Installation

1. Garde les modèles fournis dans `esphome/models/`, ou remplace-les par les tiens (voir « Entraîner les modèles avec ta voix »).
2. Copie tout le dossier `esphome/` dans le dossier de configuration de ton ESPHome.
3. Copie `esphome/secrets.example.yaml` en `secrets.yaml` et mets-y ton Wi-Fi.
4. Dans `esphome/sorts.yaml`, adapte les `substitutions` (entité de ta lumière, luminosités).
5. Installe avec ESPHome, puis ajoute l'appareil dans Home Assistant.
6. Dans Home Assistant, ouvre les options de l'appareil ESPHome et coche **« Autoriser l'appareil à effectuer des actions Home Assistant »**, sinon la lumière ne réagira pas.

## Entraîner les modèles avec ta voix

### 1. Enregistre-toi
Avec ton téléphone, enregistre un fichier par catégorie, en laissant environ 1 seconde de silence entre chaque répétition :

| Fichier | Contenu |
|---|---|
| `nox.wav` | « nox » répété 30 à 40 fois |
| `lumos.wav` | « lumos » répété 30 à 40 fois |
| `lumos_maxima.wav` | « lumos maxima » répété 30 fois |
| `pieges.wav` | des mots proches à **rejeter** : non, note, nos, lumière, maximum… |

Varie le ton, la distance et le volume. Fais-en dire quelques-uns par les autres personnes de la maison.

### 2. Découpe
Convertis en WAV mono 16 kHz, place les fichiers dans un dossier `wav/`, puis :

```bash
python3 outils/decoupe.py
```

Tu obtiens un dossier `clips/` avec un fichier par mot prononcé. Écoute quelques extraits pour vérifier.

### 3. Bruits de la maison (fortement conseillé)
Enregistre 30 minutes à 1 heure de vie normale (TV, enfants, chien, vaisselle…) **sans dire de sort**, découpe-la en extraits de 2 secondes dans `clips/ambiance/`. C'est ce qui réduit le plus les déclenchements fantômes.

### 4. Entraîne sur Kaggle
1. Zippe le dossier `clips/` en `mes_enregistrements.zip`.
2. Sur [kaggle.com](https://www.kaggle.com), importe `entrainement/entrainement_sorts_kaggle.ipynb`.
3. Ajoute ton zip en Input (**Add Input → Upload → New Dataset**).
4. Réglages : **Accelerator GPU T4 x2**, **Internet on**.
5. **Save Version → Save & Run All (Commit)**. Compte 1 h 30 à 2 h 30.
6. Récupère `modeles.zip` dans l'onglet **Output**.

Les mots, variantes et contre-exemples se règlent dans la cellule 1. Les voix de synthèse françaises [Piper](https://github.com/rhasspy/piper) sont téléchargées pendant l'entraînement pour compléter tes enregistrements.

## Régler la sensibilité

Chaque `.json` contient un `probability_cutoff` :

- trop de **déclenchements fantômes** → monte-le (par exemple de 0,70 à 0,76) ;
- **sorts pas reconnus** → descends-le.

Les journaux ESPHome affichent le score de chaque détection (`sliding average probability is 0.78`), ce qui aide à choisir. Le filtre `vad:` de la config bloque déjà la plupart des bruits qui ne sont pas des voix (chaise, papier…).

## Bon à savoir

- **Ne publie jamais tes enregistrements** : le `.gitignore` exclut `*.wav`, `*.m4a`, `*.zip` et `clips/`.
- Les modèles entraînés sur ta voix marchent mieux pour toi et ta famille que pour d'autres personnes.
- Contournement inclus pour le bug ESPHome #17538 : avec plusieurs modèles, ils sont activés explicitement au démarrage.

## Crédits

- [microWakeWord](https://github.com/kahrendt/microWakeWord) de Kevin Ahrendt
- [ESPHome](https://esphome.io) et [Home Assistant](https://www.home-assistant.io)
- Voix [Piper](https://github.com/rhasspy/piper)

## Licence

MIT : voir [LICENSE](LICENSE).

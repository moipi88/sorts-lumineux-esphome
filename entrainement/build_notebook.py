import os
import json

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src})

md("""# Sorts Harry Potter : entraînement microWakeWord sur Kaggle

Entraîne **nox**, **lumos** et **maxima** d'affilée, avec des contre-exemples français
(non, nos, note, lumière…), et produit pour chacun `<mot>.tflite` + `<mot>.json` prêts pour ESPHome.

**Ta voix :** ajoute `mes_enregistrements.zip` en Input (panneau de droite → Add Input → Upload → New Dataset).
Le notebook trouve tout seul les dossiers `nox/`, `lumos/`, `maxima/`, `lumos_maxima/`, `pieges/`.

**Avant de lancer (panneau de droite, « Session options » / « Settings ») :**
1. **Accelerator : GPU T4 x2** (pas P100).
2. **Internet : On** (nécessite un compte vérifié par téléphone).

**Pour lancer sans garder le PC allumé :** bouton **Save Version** → **Save & Run All (Commit)**.
À la fin, les fichiers sont dans l'onglet **Output** de la version (dossier `modeles/` et `modeles.zip`).

Durée totale estimée : 1 h 30 à 2 h 30.
""")

code("""# Cellule 1 : CONFIGURATION
# Chaque mot : variantes de prononciation (orthographes lues par la voix de synthèse),
# contre-exemples (mots proches qu'il doit REJETER), seuil de départ pour ESPHome.
import os

AUTEUR = 'moi'  # ton nom ou pseudo, écrit dans les fichiers .json des modèles

MOTS = [
    {
        'nom': 'nox',
        'perso_pos': ['nox'],
        'perso_neg': ['pieges', 'lumos', 'maxima', 'lumos_maxima', 'ambiance', 'ambiance2', 'ambiance3', 'ambiance4'],
        'variantes': ['nox', 'noxe', 'nokss'],
        'negatifs': ['non', 'non non', 'oh non', 'nos', 'note', 'noce', 'nord', 'noix',
                     'nuque', 'nous', 'noir', 'nocturne', 'Noël', 'boxe', 'roc',
                     'lumos', 'maxima', 'bonne nuit'],
        'clip_ms': 1500,
        'poids_negatifs': 30,
        'etapes': 20000,
        'seuil': 0.75,
    },
    {
        'nom': 'lumos',
        'perso_pos': ['lumos'],
        'perso_neg': ['pieges', 'nox', 'maxima', 'ambiance', 'ambiance2', 'ambiance3', 'ambiance4'],
        'variantes': ['lumos', 'lumosse', 'lu-mosse', 'lumoss'],
        'negatifs': ['lumière', 'lune', 'lumineux', 'allume', 'les mots', 'plus beau',
                     'humus', 'Lucas', 'musique', 'nox', 'maxima', 'nos'],
        'clip_ms': 1500,
        'poids_negatifs': 20,
        'etapes': 20000,
        'seuil': 0.70,
    },
    {
        'nom': 'maxima',
        'perso_pos': ['maxima', 'lumos_maxima'],
        'perso_neg': ['pieges', 'nox', 'lumos', 'ambiance', 'ambiance2', 'ambiance3', 'ambiance4'],
        'variantes': ['maxima', 'maksima', 'maxi-ma'],
        'negatifs': ['maximum', 'Maxime', 'maxi', 'taxi', 'massif', 'ma mie',
                     'animal', 'lumos', 'nox', 'machine'],
        'clip_ms': 1500,
        'poids_negatifs': 20,
        'etapes': 15000,
        'seuil': 0.70,
    },
]

LANGUE = 'fr_FR'
QUALITE = 'medium'
VOIX_EXCLUES = ['mls']        # la voix mls produit du charabia
EXEMPLES_PAR_VOIX = 300       # exemples positifs par variante et par voix
NEGATIFS_PAR_VOIX = 40        # exemples par contre-exemple et par voix
ECOUTE_TEST = False           # True pour écouter 1 exemple de chaque variante
REPET_PERSO_POS = 20          # chaque enregistrement de ta voix est réutilisé 20 fois (augmenté différemment)
REPET_PERSO_NEG = 8           # idem pour tes contre-exemples
REPET_SPECIAL = {'ambiance': 3, 'ambiance2': 2, 'ambiance3': 2, 'ambiance4': 1}  # bruits de la maison (TV, bébé, chienne) : déjà nombreux

import glob as _g
_cand = [os.path.dirname(p) for p in _g.glob('/kaggle/input/**/nox', recursive=True) if os.path.isdir(p)]
VOIX_PERSO = _cand[0] if _cand else None
print('Enregistrements de ta voix :', VOIX_PERSO or 'AUCUN (ajoute mes_enregistrements.zip en Input)')
if VOIX_PERSO:
    for d in sorted(os.listdir(VOIX_PERSO)):
        if os.path.isdir(os.path.join(VOIX_PERSO, d)):
            print('  ', d, len(_g.glob(os.path.join(VOIX_PERSO, d, '*.wav'))), 'fichiers')

import os
WORK = '/kaggle/temp/mww' if os.path.isdir('/kaggle/temp') else '/tmp/mww'
OUT = '/kaggle/working/modeles'
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
print('Dossier de travail :', WORK)
print('Sortie :', OUT)
print('Mots :', [m['nom'] for m in MOTS])
""")

code("""# Cellule 2 : installation
# datasets==2.21.0 est installé EN DERNIER pour qu'aucune autre installation ne le remplace.
import os, subprocess
os.chdir(WORK)

def sh(cmd, quiet=True):
    r = subprocess.run(cmd, shell=True, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not quiet:
        print('\\n'.join(r.stdout.splitlines()[-25:]))
    if r.returncode != 0:
        raise RuntimeError(f'Échec : {cmd}')
    return r.stdout

sh('which ffmpeg || (apt-get -qq update && apt-get -qq install -y ffmpeg)')
sh(f'test -d {WORK}/microWakeWord || git clone -q https://github.com/kahrendt/microWakeWord {WORK}/microWakeWord')
sh(f'test -d {WORK}/piper-sample-generator || git clone -q https://github.com/rhasspy/piper-sample-generator {WORK}/piper-sample-generator')
sh("pip install -q 'git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f'")
sh(f'pip install -q -e {WORK}/microWakeWord')
sh('pip install -q piper-tts soundfile pydub pyyaml')
sh("pip install -q 'datasets==2.21.0'")

import importlib, site, sys
importlib.invalidate_caches()
site.main()
if f'{WORK}/microWakeWord' not in sys.path:
    sys.path.insert(0, f'{WORK}/microWakeWord')

import datasets
print('datasets', datasets.__version__)
assert datasets.__version__ == '2.21.0', 'Mauvaise version de datasets : Run > Restart & clear outputs, puis relancer tout.'
import microwakeword
print('microwakeword OK')
""")

code("""# Cellule 3 : correctif microWakeWord (assertion stride) + vérification GPU
import re, py_compile
path = f'{WORK}/microWakeWord/microwakeword/utils.py'
code_src = open(path).read()
motif = re.compile(r'^([ \\t]*)assert spectrogram\\.shape\\[0\\] % stride == 0[ \\t]*$', re.M)
m = motif.search(code_src)
if m:
    ind = m.group(1)
    nouveau = (f'{ind}remainder = spectrogram.shape[0] % stride\\n'
               f'{ind}if remainder != 0:\\n'
               f'{ind}    spectrogram = spectrogram[:spectrogram.shape[0] - remainder]')
    code_src = code_src[:m.start()] + nouveau + code_src[m.end():]
    open(path, 'w').write(code_src)
    print('Correctif appliqué (indentation conservée)')
else:
    print('Assertion absente : rien à corriger')
py_compile.compile(path, doraise=True)
print('utils.py valide')

print(sh('nvidia-smi --query-gpu=name,memory.total --format=csv', quiet=True))
""")

code("""# Cellule 4 : téléchargement des voix Piper françaises (sans mls)
import json, urllib.request
voices_json = f'{WORK}/voices.json'
if not os.path.exists(voices_json):
    urllib.request.urlretrieve('https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json', voices_json)
all_voices = json.load(open(voices_json))

lang_short = LANGUE.split('_')[0]
VOIX = []
for key, info in all_voices.items():
    if not key.startswith(LANGUE) or info.get('quality') != QUALITE:
        continue
    if any(x in key for x in VOIX_EXCLUES):
        continue
    speaker = key.replace(f'{LANGUE}-', '').rsplit('-', 1)[0]
    url = f'https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang_short}/{LANGUE}/{speaker}/{QUALITE}/{key}.onnx'
    onnx = f'{WORK}/{key}.onnx'
    if not os.path.exists(onnx):
        urllib.request.urlretrieve(url, onnx)
        urllib.request.urlretrieve(url + '.json', onnx + '.json')
    VOIX.append(onnx)
print('Voix utilisées :', [os.path.basename(v) for v in VOIX])
assert VOIX, 'Aucune voix trouvée'
""")

code("""# Cellule 5 : fonctions de génération (synthèse vocale + préparation des données)
import shutil, glob

def generer(textes, dossier, n_par_voix):
    \"\"\"Fait prononcer chaque texte par chaque voix, n_par_voix fois, dans un dossier à plat.\"\"\"
    shutil.rmtree(dossier, ignore_errors=True)
    os.makedirs(dossier)
    idx = 0
    for texte in textes:
        for voix in VOIX:
            tmp = f'{WORK}/tmp_gen'
            shutil.rmtree(tmp, ignore_errors=True)
            sh(f'cd {WORK}/piper-sample-generator && python -m piper_sample_generator '
               f'"{texte}" --model {voix} --max-samples {n_par_voix} --batch-size 50 '
               f'--output-dir {tmp}')
            for f in sorted(os.listdir(tmp)):
                if f.endswith('.wav'):
                    shutil.move(f'{tmp}/{f}', f'{dossier}/{idx}.wav')
                    idx += 1
    print(f'  {idx} fichiers dans {dossier}')
    return idx

def ajouter_perso(dossier, sous_dossiers, repet):
    # Copie tes enregistrements (répétés) dans le dossier d'exemples
    if not VOIX_PERSO:
        return 0
    n = 0
    for sd in sous_dossiers:
        rep = REPET_SPECIAL.get(sd, repet)
        for f in sorted(glob.glob(os.path.join(VOIX_PERSO, sd, '*.wav'))):
            for r in range(rep):
                shutil.copy(f, f'{dossier}/perso_{sd}_{n}_{r}.wav')
            n += 1
    print(f'  + {n} enregistrements perso x{repet} dans {dossier}')
    return n

if ECOUTE_TEST:
    from IPython.display import Audio, display, HTML
    for mot in MOTS:
        for v in mot['variantes']:
            d = f'{WORK}/ecoute_{mot["nom"]}_{v.replace(" ", "_")}'
            shutil.rmtree(d, ignore_errors=True)
            sh(f'cd {WORK}/piper-sample-generator && python -m piper_sample_generator '
               f'"{v}" --model {VOIX[0]} --max-samples 1 --output-dir {d}')
            display(HTML(f'<b>{mot["nom"]} : {v}</b>'))
            display(Audio(f'{d}/0.wav'))
""")

code("""# Cellule 6 : données d'augmentation (échos de pièces, bruits, musique) — une seule fois
import soundfile as sf, scipy.io.wavfile, numpy as np
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, Audio as DsAudio
os.chdir(WORK)

def to16k(data, sr):
    if len(data.shape) > 1:
        data = data[:, 0]
    if sr != 16000:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    return data

if not os.path.isdir('mit_rirs') or not os.listdir('mit_rirs'):
    os.makedirs('mit_rirs', exist_ok=True)
    ds = load_dataset('davidscripka/MIT_environmental_impulse_responses', split='train')
    ds = ds.cast_column('audio', DsAudio(decode=False))
    for i, row in enumerate(tqdm(ds)):
        p = row['audio']['path']
        if p and os.path.exists(p):
            data, sr = sf.read(p)
            scipy.io.wavfile.write(f'mit_rirs/rir_{i}.wav', 16000, (to16k(data, sr) * 32767).astype(np.int16))

def vide(d):
    return not os.path.isdir(d) or not os.listdir(d)

# AudioSet (bruits variés) : facultatif, on continue sans si le téléchargement échoue
if vide('audioset_16k'):
    os.makedirs('audioset_16k', exist_ok=True)
    try:
        os.makedirs('audioset', exist_ok=True)
        sh('wget -q --tries=3 -O audioset/bal_train09.tar https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train09.tar')
        sh('cd audioset && tar -xf bal_train09.tar')
        for flac in tqdm(list(Path('audioset/audio').glob('**/*.flac'))):
            try:
                data, sr = sf.read(str(flac))
                scipy.io.wavfile.write(f'audioset_16k/{flac.stem}.wav', 16000, (to16k(data, sr) * 32767).astype(np.int16))
            except Exception:
                pass
    except Exception as e:
        print('AudioSet indisponible, on continue sans :', e)

# FMA (musique) : facultatif aussi
if vide('fma_16k'):
    os.makedirs('fma_16k', exist_ok=True)
    try:
        os.makedirs('fma', exist_ok=True)
        sh('wget -q --tries=3 -O fma/fma_xs.zip https://huggingface.co/datasets/mchl914/fma_xsmall/resolve/main/fma_xs.zip')
        sh('cd fma && unzip -q -o fma_xs.zip')
        from pydub import AudioSegment
        for mp3 in tqdm(list(Path('fma').glob('**/*.mp3'))):
            try:
                a = AudioSegment.from_mp3(str(mp3)).set_frame_rate(16000).set_channels(1)
                scipy.io.wavfile.write(f'fma_16k/{mp3.stem}.wav', 16000, np.array(a.get_array_of_samples(), dtype=np.int16))
            except Exception:
                pass
    except Exception as e:
        print('FMA indisponible, on continue sans :', e)

# Bruits de secours générés localement (blanc, rose, brun, ronronnement), toujours présents
if vide('bruit_16k'):
    os.makedirs('bruit_16k', exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(60):
        n = 16000 * 10
        w = rng.standard_normal(n)
        kind = i % 4
        if kind == 1:
            f = np.fft.rfft(w); f /= np.sqrt(np.arange(1, len(f) + 1)); w = np.fft.irfft(f, n)
        elif kind == 2:
            w = np.cumsum(w); w -= np.linspace(w[0], w[-1], n)
        elif kind == 3:
            t = np.arange(n) / 16000
            w = np.sin(2 * np.pi * (50 + 10 * i % 200) * t) + 0.3 * w
        w = w / (np.max(np.abs(w)) + 1e-9) * rng.uniform(0.1, 0.6)
        scipy.io.wavfile.write(f'bruit_16k/bruit_{i}.wav', 16000, (w * 32767).astype(np.int16))

FONDS = [f'{WORK}/{d}' for d in ['fma_16k', 'audioset_16k', 'bruit_16k'] if not vide(d)]
print('RIR :', len(os.listdir('mit_rirs')), '| AudioSet :', len(os.listdir('audioset_16k')),
      '| FMA :', len(os.listdir('fma_16k')), '| bruits :', len(os.listdir('bruit_16k')))
print('Fonds sonores utilisés :', FONDS)
""")

code("""# Cellule 7 : exemples négatifs anglais pré-calculés (parole, fête, silence) — une seule fois
os.chdir(WORK)
os.makedirs('negative_datasets', exist_ok=True)
for fname in ['speech', 'dinner_party', 'no_speech']:
    if not os.path.isdir(f'negative_datasets/{fname}'):
        sh(f'wget -q -O negative_datasets/{fname}.zip https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/{fname}.zip')
        sh(f'unzip -q -o negative_datasets/{fname}.zip -d negative_datasets')
        os.remove(f'negative_datasets/{fname}.zip')
print(os.listdir('negative_datasets'))
""")

code("""# Cellule 8 : préparation des spectrogrammes (avec augmentation)
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.clips import Clips
from microwakeword.audio.spectrograms import SpectrogramGeneration
from mmap_ninja.ragged import RaggedMmap

def preparer(dossier_wav, dossier_features, nom_mmap):
    shutil.rmtree(dossier_features, ignore_errors=True)
    clips = Clips(input_directory=dossier_wav, file_pattern='*.wav',
                  max_clip_duration_s=None, remove_silence=False,
                  random_split_seed=10, split_count=0.1)
    augmenter = Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            'SevenBandParametricEQ': 0.1, 'TanhDistortion': 0.1, 'PitchShift': 0.1,
            'BandStopFilter': 0.1, 'AddColorNoise': 0.1, 'AddBackgroundNoise': 0.75,
            'Gain': 1.0, 'RIR': 0.5,
        },
        impulse_paths=[f'{WORK}/mit_rirs'],
        background_paths=FONDS,
        background_min_snr_db=-5, background_max_snr_db=10,
        min_jitter_s=0.195, max_jitter_s=0.205,
    )
    for split in ['training', 'validation', 'testing']:
        out_dir = os.path.join(dossier_features, split)
        os.makedirs(out_dir, exist_ok=True)
        split_name = {'training': 'train', 'validation': 'validation', 'testing': 'test'}[split]
        spectros = SpectrogramGeneration(clips=clips, augmenter=augmenter,
                                         slide_frames=1 if split == 'testing' else 10,
                                         step_ms=10)
        RaggedMmap.from_generator(
            out_dir=os.path.join(out_dir, nom_mmap),
            sample_generator=spectros.spectrogram_generator(split=split_name,
                                                            repeat=2 if split == 'training' else 1),
            batch_size=100, verbose=False)
    print(f'  spectrogrammes prêts : {dossier_features}')
""")

code("""# Cellule 9 : BOUCLE PRINCIPALE — génère, prépare et entraîne chaque mot
import yaml, time
os.chdir(WORK)

def config_entrainement(mot, feat_pos, feat_neg):
    c = {
        'window_step_ms': 10,
        'train_dir': f"trained_models/{mot['nom']}",
        'features': [
            {'features_dir': feat_pos, 'sampling_weight': 2.0, 'penalty_weight': 1.0,
             'truth': True, 'truncation_strategy': 'truncate_start', 'type': 'mmap'},
            {'features_dir': feat_neg, 'sampling_weight': 5.0, 'penalty_weight': 1.0,
             'truth': False, 'truncation_strategy': 'truncate_start', 'type': 'mmap'},
            {'features_dir': 'negative_datasets/speech', 'sampling_weight': 10.0, 'penalty_weight': 1.0,
             'truth': False, 'truncation_strategy': 'random', 'type': 'mmap'},
            {'features_dir': 'negative_datasets/dinner_party', 'sampling_weight': 10.0, 'penalty_weight': 1.0,
             'truth': False, 'truncation_strategy': 'random', 'type': 'mmap'},
            {'features_dir': 'negative_datasets/no_speech', 'sampling_weight': 5.0, 'penalty_weight': 1.0,
             'truth': False, 'truncation_strategy': 'random', 'type': 'mmap'},
        ],
        'training_steps': [mot['etapes']],
        'positive_class_weight': [1],
        'negative_class_weight': [mot['poids_negatifs']],
        'learning_rates': [0.001],
        'batch_size': 128,
        'time_mask_max_size': [0], 'time_mask_count': [0],
        'freq_mask_max_size': [0], 'freq_mask_count': [0],
        'eval_step_interval': 2000,
        'clip_duration_ms': mot['clip_ms'],
        'target_minimization': 0.9,
        'minimization_metric': None,
        'maximization_metric': 'average_viable_recall',
    }
    fichier = f"training_{mot['nom']}.yaml"
    yaml.dump(c, open(fichier, 'w'))
    return fichier

TRAIN_CMD = ('python -m microwakeword.model_train_eval --training_config={cfg} '
             '--train 1 --restore_checkpoint 1 --test_tf_nonstreaming 0 '
             '--test_tflite_nonstreaming 0 --test_tflite_nonstreaming_quantized 0 '
             '--test_tflite_streaming 0 --test_tflite_streaming_quantized 1 '
             '--use_weights "best_weights" mixednet '
             '--pointwise_filters "64,64,64,64" --repeat_in_block "1, 1, 1, 1" '
             "--mixconv_kernel_sizes '[5], [7,11], [9,15], [23]' "
             '--residual_connection "0,0,0,0" --first_conv_filters 32 '
             '--first_conv_kernel_size 5 --stride 3')

resultats = {}
for mot in MOTS:
    nom = mot['nom']
    t0 = time.time()
    print(f'\\n========== {nom.upper()} ==========')
    try:
        print('1/4 exemples positifs')
        generer(mot['variantes'], f'{WORK}/pos_{nom}', EXEMPLES_PAR_VOIX)
        ajouter_perso(f'{WORK}/pos_{nom}', mot['perso_pos'], REPET_PERSO_POS)
        print('2/4 contre-exemples')
        generer(mot['negatifs'], f'{WORK}/neg_{nom}', NEGATIFS_PAR_VOIX)
        ajouter_perso(f'{WORK}/neg_{nom}', mot['perso_neg'], REPET_PERSO_NEG)
        print('3/4 spectrogrammes')
        preparer(f'{WORK}/pos_{nom}', f'{WORK}/feat_pos_{nom}', 'wakeword_mmap')
        preparer(f'{WORK}/neg_{nom}', f'{WORK}/feat_neg_{nom}', 'negatifs_mmap')
        print(f"4/4 entraînement ({mot['etapes']} étapes)")
        shutil.rmtree(f'trained_models/{nom}', ignore_errors=True)
        cfg = config_entrainement(mot, f'feat_pos_{nom}', f'feat_neg_{nom}')
        log = sh(TRAIN_CMD.format(cfg=cfg), quiet=True)
        open(f'{OUT}/entrainement_{nom}.log', 'w').write(log)
        print('\\n'.join(l for l in log.splitlines() if 'accuracy' in l.lower() or 'recall' in l.lower() or 'false' in l.lower())[-3000:])

        src = f'trained_models/{nom}/tflite_stream_state_internal_quant/stream_state_internal_quant.tflite'
        assert os.path.exists(src), f'modèle introuvable : {src}'
        shutil.copy(src, f'{OUT}/{nom}.tflite')
        manifest = {
            'type': 'micro',
            'wake_word': nom.capitalize(),
            'author': AUTEUR,
            'website': 'https://github.com/kahrendt/microWakeWord',
            'model': f'{nom}.tflite',
            'trained_languages': ['fr'],
            'version': 2,
            'micro': {
                'probability_cutoff': mot['seuil'],
                'sliding_window_size': 5,
                'feature_step_size': 10,
                'tensor_arena_size': 45000,
                'minimum_esphome_version': '2024.7.0',
            },
        }
        json.dump(manifest, open(f'{OUT}/{nom}.json', 'w'), indent=2)
        resultats[nom] = f'OK en {int((time.time() - t0) / 60)} min'
    except Exception as e:
        resultats[nom] = f'ÉCHEC : {e}'
        print(resultats[nom])
    finally:
        for d in [f'pos_{nom}', f'neg_{nom}', f'feat_pos_{nom}', f'feat_neg_{nom}']:
            shutil.rmtree(f'{WORK}/{d}', ignore_errors=True)

print('\\n===== RÉSUMÉ =====')
for k, v in resultats.items():
    print(f'{k} : {v}')
""")

code("""# Cellule 10 : fichiers produits (à télécharger depuis l'onglet Output)
shutil.make_archive('/kaggle/working/modeles', 'zip', OUT)
for f in sorted(os.listdir(OUT)):
    print(f'{f:30s} {os.path.getsize(os.path.join(OUT, f)):>10,d} octets')
print('\\nArchive : /kaggle/working/modeles.zip')
""")

nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                   "language": "python", "isGpuEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
for c in cells:
    src = c["source"]
    lines = src.splitlines(keepends=True)
    c["source"] = lines
    nb["cells"].append(c)

json.dump(nb, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'entrainement_sorts_kaggle.ipynb'), 'w'), ensure_ascii=False, indent=1)
print('écrit', len(cells), 'cellules')

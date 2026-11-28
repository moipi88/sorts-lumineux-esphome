import numpy as np, scipy.io.wavfile as w, os, sys, shutil

FR = 0.01  # 10 ms


def energie_db(x, sr):
    n = int(FR * sr)
    k = len(x) // n
    e = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(e)


def segments(db, seuil, fusion_s, min_s):
    actif = db > seuil
    segs, i = [], 0
    while i < len(actif):
        if actif[i]:
            j = i
            while j < len(actif) and actif[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    fus = []
    for s in segs:
        if fus and (s[0] - fus[-1][1]) * FR < fusion_s:
            fus[-1][1] = s[1]
        else:
            fus.append(s)
    return [s for s in fus if (s[1] - s[0]) * FR >= min_s]


def ecrire(x, sr, a, b, chemin, marge=0.15):
    i = max(0, int((a * FR - marge) * sr))
    j = min(len(x), int((b * FR + marge) * sr))
    y = x[i:j]
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.7
    w.write(chemin, sr, (y * 32767).astype(np.int16))
    return (j - i) / sr


def traiter(nom, seuil, fusion_s, min_s, sortie):
    sr, x = w.read(f'wav/{nom}.wav')
    x = x.astype(np.float32) / 32768
    db = energie_db(x, sr)
    segs = segments(db, seuil, fusion_s, min_s)
    os.makedirs(sortie, exist_ok=True)
    durees = []
    for k, (a, b) in enumerate(segs):
        durees.append(ecrire(x, sr, a, b, f'{sortie}/{nom}_{k:03d}.wav'))
    print(f'{nom}: {len(segs)} morceaux, durée moyenne {np.mean(durees):.2f}s '
          f'(min {min(durees):.2f}, max {max(durees):.2f})')
    return x, sr, db, segs


def maxima_depuis_phrase(x, sr, db, segs, sortie, seuil):
    """Dans chaque 'lumos maxima', coupe au silence le plus marqué au milieu et garde la fin."""
    os.makedirs(sortie, exist_ok=True)
    n = 0
    for k, (a, b) in enumerate(segs):
        zone = db[a:b]
        L = len(zone)
        lo, hi = int(L * 0.3), int(L * 0.7)
        if hi - lo < 3:
            continue
        # creux d'énergie lissé dans la partie centrale
        lisse = np.convolve(zone, np.ones(5) / 5, mode='same')
        c = lo + int(np.argmin(lisse[lo:hi]))
        ecrire(x, sr, a + c, b, f'{sortie}/maxima_{k:03d}.wav', marge=0.1)
        n += 1
    print(f'maxima extraits de lumos_maxima : {n}')


if __name__ == '__main__':
    out = 'clips'
    shutil.rmtree(out, ignore_errors=True)
    seuil = -45
    traiter('nox', seuil, 0.25, 0.15, f'{out}/nox')
    traiter('lumos', seuil, 0.30, 0.20, f'{out}/lumos')
    x, sr, db, segs = traiter('lumos_maxima', seuil, 0.45, 0.40, f'{out}/lumos_maxima')
    maxima_depuis_phrase(x, sr, db, segs, f'{out}/maxima', seuil)
    traiter('pieges', seuil, 0.25, 0.15, f'{out}/pieges')

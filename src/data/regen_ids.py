"""Regenerate id_map.csv + heldout_ids.csv without re-running the notebook.

Needs: soup_v2_cast5_tags0_plot1.csv in this folder (has tconst + imdbId).
Downloads ml-32m.zip once (~230MB), extracts only links.csv + ratings.csv.
heldout sampling is seeded (SEED=42) on identical inputs, so the 100 movies
match what Cell 19 would have written.
"""
import os
import urllib.request
import zipfile
import pandas as pd

SOUP = os.path.join('data', 'processed', 'soup_v2_cast5_tags0_plot1.csv')
MANIFEST_DIR = os.path.join('data', 'manifests')
ID_MAP_OUT = os.path.join(MANIFEST_DIR, 'id_map.csv')
HELDOUT_OUT = os.path.join(MANIFEST_DIR, 'heldout_ids.csv')
ML_ZIP = 'ml-32m.zip'
ML_URL = 'https://files.grouplens.org/datasets/movielens/ml-32m.zip'
LINKS = os.path.join('ml-32m', 'links.csv')
RATINGS = os.path.join('ml-32m', 'ratings.csv')
ZIP_LINKS = 'ml-32m/links.csv'      # zip members always use forward slashes
ZIP_RATINGS = 'ml-32m/ratings.csv'
CHUNK = 1_000_000
SEED = 42
HELDOUT_N = 100
HELDOUT_MIN_RATINGS = 50

# ---- 1. download (skip if present) ----
def _download(url, dest):
    import ssl
    try_requests = []
    try:
        import certifi  # proper CA bundle, if installed
        try_requests.append(ssl.create_default_context(cafile=certifi.where()))
    except ImportError:
        pass
    try_requests.append(ssl.create_default_context())  # system store
    last = None
    for ctx in try_requests:
        try:
            with urllib.request.urlopen(url, context=ctx) as r, open(dest, 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            return
        except Exception as e:
            last = e
    raise RuntimeError(
        f'download failed ({last}). Fix: download {url} in your browser '
        f'(browsers carry their own certs), save as {dest} next to this script, re-run.')

if not os.path.exists(ML_ZIP) and not (os.path.exists(LINKS) and os.path.exists(RATINGS)):
    print('downloading ml-32m.zip (~230MB) ...')
    _download(ML_URL, ML_ZIP)
    print('download done.')
else:
    print('archive (or extracted files) already present, skipping download.')

# ---- 2. extract only what we need ----
for member, dest in [(ZIP_LINKS, LINKS), (ZIP_RATINGS, RATINGS)]:
    if not os.path.exists(dest):
        print('extracting', member, '...')
        with zipfile.ZipFile(ML_ZIP) as z:
            z.extract(member, '.')
print('links + ratings ready.')

# ---- 3. id_map.csv: soup tconst/imdbId x links ----
soup_ids = pd.read_csv(SOUP, usecols=['tconst', 'imdbId'])
links = pd.read_csv(LINKS, usecols=['movieId', 'imdbId', 'tmdbId'])
ml = soup_ids.merge(links, on='imdbId', how='inner')
os.makedirs(MANIFEST_DIR, exist_ok=True)
ml[['tconst', 'movieId', 'tmdbId']].to_csv(ID_MAP_OUT, index=False)
print(f'{ID_MAP_OUT}: {len(ml):,} matched (tconst unique: {ml["tconst"].is_unique})')

# ---- 4. heldout_ids.csv: count ratings per movie, seeded sample ----
counts = {}
for chunk in pd.read_csv(RATINGS, usecols=['movieId'],
                         dtype={'movieId': 'int32'}, chunksize=CHUNK):
    vc = chunk['movieId'].value_counts()
    for m, n in zip(vc.index, vc.values):
        counts[m] = counts.get(m, 0) + int(n)
    del chunk, vc
cnt = pd.DataFrame({'movieId': list(counts.keys()), 'n': list(counts.values())})
del counts

eligible = (ml[['movieId', 'tconst']].drop_duplicates()
            .merge(cnt[cnt['n'] >= HELDOUT_MIN_RATINGS][['movieId']], on='movieId', how='inner'))
del cnt
print(f'eligible movies (>= {HELDOUT_MIN_RATINGS} ratings): {len(eligible):,}')

heldout = eligible.sample(n=min(HELDOUT_N, len(eligible)), random_state=SEED).sort_values('movieId')
heldout.to_csv(HELDOUT_OUT, index=False)
print(f'{HELDOUT_OUT}: {len(heldout)} movies')
print(heldout.head(10).to_string(index=False))

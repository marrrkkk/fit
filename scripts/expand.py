"""Build additional supervised targets using the original JPEG grid."""
import json
from pathlib import Path
from multiprocessing import Pool
from PIL import Image
from data import render
from labels import RATES, evaluate


def prepare(manifest):
    for row in manifest:
        for page, im in render(row):
            im.thumbnail((960,960), Image.Resampling.LANCZOS)
            key = f"{row['id']}-{page}"
            im.save(f'.cache/images/{key}.png', compress_level=1)
            yield key


if __name__ == '__main__':
    for name in ('holdout','extra'):
        keys = list(prepare(json.loads(Path(f'data/{name}.json').read_text())))
        jobs = [(k,v,r) for k in keys for v in range(3) for r in RATES]
        with Pool(6) as pool, open(f'.cache/{name}.jsonl','w') as f:
            for row in pool.imap(evaluate,jobs):
                print(json.dumps(row),file=f,flush=True)

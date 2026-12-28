"""Train both controllers from scratch. Never load unseen images here."""
from pathlib import Path
import json
from multiprocessing import Pool
from io import BytesIO
import numpy as np
from fit.model import features
from labels import image, quality
from train import learn, MLPRegressor, StandardScaler


def targets(row):
    key, view, _, cap, grid = row
    im = image(key, view)
    x = features(im, cap, sparse=True)
    # Two additional native-resolution candidates with optimized Huffman tables.
    if x[15] >= .5:
        raw = im.tobytes()
        for sub in (2,0):
            lo, hi = 1, 95
            best = (0, None)
            while lo <= hi:
                q = (lo+hi)//2
                buf = BytesIO()
                im.save(buf, 'JPEG', quality=q, subsampling=sub, optimize=True)
                if buf.tell() <= cap:
                    best = q, buf.getvalue()
                    lo = q+1
                else:
                    hi = q-1
            q,b = best
            grid.append([q,len(b) if b else 0,*quality(raw, im.size,b)])
    else:
        # Optimized outputs are masked at inference on these images.
        grid.extend(grid[:2])
    return x,grid


def fit(x,z):
    y = z[:,:,2]
    regret = np.clip(y.max(1,keepdims=True)-y,0,.16)
    model = learn(x, -4*np.sqrt(regret), (48,24))
    np.savez('models/fit.npz', *model)
    norm = StandardScaler().fit(x)
    m = [norm.mean_.astype('f'),norm.scale_.astype('f')]
    for seed in (231,82,16):
        reg = MLPRegressor(hidden_layer_sizes=(44,22),random_state=seed,batch_size=64,
            max_iter=420,learning_rate_init=.003,tol=.000002,alpha=.0005,n_iter_no_change=24)
        reg.fit(norm.transform(x).clip(-4,4),z[:,:,0].astype('f')/95)
        m.extend(v.astype('f') for pair in zip(reg.coefs_,reg.intercepts_) for v in pair)
    np.savez('models/quality.npz',*m)
    size = sum(Path('models/'+s+'.npz').stat().st_size for s in ('fit','quality'))
    assert size < 100000
    print('weights',size)


if __name__ == '__main__':
    rows = [json.loads(line) for path in ('data/train.jsonl','.cache/holdout.jsonl','.cache/extra.jsonl')
            for line in Path(path).read_text().splitlines()]
    assert len(set((r[0],r[1],r[2]) for r in rows)) == len(rows)
    print(len(rows), 'examples from', len(set(r[0] for r in rows)), 'images',flush=True)
    with Pool(6) as pool:
        x,z = map(np.array,zip(*pool.imap(targets,rows)))
    np.savez('.cache/training.npz',x=x,z=z)
    fit(x,z)

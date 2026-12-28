"""Learn a JPEG quality starting point on the training data only."""
from train import read, np, StandardScaler, MLPRegressor, os

_,x,z=read('train')
y=z[:,:,0].astype('f')/95.
norm=StandardScaler().fit(x)
m=[norm.mean_.astype('f'),norm.scale_.astype('f')]
for seed in (231,82,16):
    reg=MLPRegressor(hidden_layer_sizes=(40,20),random_state=seed,batch_size=48,
        max_iter=400,learning_rate_init=.003,tol=.000002,alpha=.0005,n_iter_no_change=24)
    reg.fit(norm.transform(x).clip(-4,4),y)
    m.extend(v.astype('f') for pair in zip(reg.coefs_,reg.intercepts_) for v in pair)
np.savez('models/quality.npz',*m)
size=sum(os.path.getsize(f'models/{name}.npz') for name in ('fit','quality'))
assert size<100000
print(size)

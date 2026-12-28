from train import data, StandardScaler, MLPRegressor, ranking, os, np
from inspect_fit import select

_,_,q,y=data(0,2400)
x=np.load('measured.npy')
assert np.array_equal(q,x[:,:,81])
valid=q>0
tr=valid.copy()
tr[2000:]=False
norm=StandardScaler().fit(x[tr])
X=norm.transform(x[tr]).clip(-5,5)
best=-1
for hidden in [(24,12),(48,24)]:
    for target in ['relative','absolute','root']:
        loss=(y.max(1,keepdims=True)-y)/15
        Y={'relative':-loss,'absolute':y/15,'root':-np.sqrt(loss)}[target]
        m=[norm.mean_.astype('f'),norm.scale_.astype('f')]
        for seed in (38,77,95):
            net=MLPRegressor(hidden_layer_sizes=hidden,random_state=seed,batch_size=128,
                max_iter=110,learning_rate_init=.002,n_iter_no_change=10,
                tol=2e-5,alpha=.005).fit(X,Y[tr].astype('f'))
            m.extend(j.astype('f') for pair in zip(net.coefs_,net.intercepts_) for j in pair)
        k=select(x[2000:],m)
        val=ranking(y[2000:],k)
        print(hidden,target,val,flush=True)
        if val>best:
            best=val
            np.savez('inspect.npz',*m)
            assert os.path.getsize('inspect.npz')<100000
print('selected',best,os.path.getsize('inspect.npz'))

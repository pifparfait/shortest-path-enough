import numpy as np, e8_lib as L
rng=np.random.default_rng(0); nc=40
Cs=[rng.uniform(0.2,5,(nc,nc))*s for s in (1,.5,.2)]
n=600; tr=dict(o=rng.integers(0,nc,n),d=rng.integers(0,nc,n),m=rng.integers(0,3,n),s=rng.integers(0,3,n))
for var in ("M1","M2"):
    M=L.Model(Cs,tr,3,var,nc)
    x=M.pack(np.full((3,3),.7),rng.normal(0,.3,(3,3)))
    A=rng.uniform(.5,2,M.D.shape)
    f,g=M.ll_grad(x,A); gn=np.zeros_like(g)
    for i in range(len(x)):
        e=np.zeros_like(x); e[i]=1e-6; gn[i]=(M.ll_grad(x+e,A)[0]-M.ll_grad(x-e,A)[0])/2e-6
    print(var,np.abs(g-gn).max(),np.abs(g).max())
    r=M.fit(np.full((3,3),.7),outer=30,log=lambda *a:None); print(r['converged'],r['outer'],r['ll_train'],r['beta'].round(2)); 

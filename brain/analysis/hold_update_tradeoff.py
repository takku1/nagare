import numpy as np
# Scalar memory x_{t+1} = lam*x_t + (1-lam)*u_t. Store value v, then D distractor steps (u ~ N(0,1)),
# then require updating to new value w within T steps. Measure hold error and update error.
rng=np.random.default_rng(0)
def run(lam_fn,D,T,n=4000):
    v=rng.choice([-1,1],n); w=-v; x=v.astype(float)
    for t in range(D): x=lam_fn('hold')*x+(1-lam_fn('hold'))*rng.normal(0,1,n)
    hold=np.mean(np.sign(x)==v)
    for t in range(T): x=lam_fn('upd')*x+(1-lam_fn('upd'))*w
    upd=np.mean(np.abs(x-w)<0.5)
    return hold,upd
D,T=64,4
print("LTI lam | hold acc | update acc (D=64,T=4)")
for lam in [0.5,0.9,0.97,0.99,0.999]:
    h,u=run(lambda m,l=lam:l,D,T); print(f"{lam:6} | {h:.3f} | {u:.3f}")
h,u=run(lambda m:1.0 if m=='hold' else 0.0,D,T); print(f"gated (1 hold / 0 update) | {h:.3f} | {u:.3f}")
# analytic bound: hold needs lam^D >= ~1-eps-ish signal; update needs lam^T <= eps
eps=0.1
print("min T for LTI with lam^D>=1-eps and lam^T<=eps:", int(np.ceil(D*np.log(eps)/np.log(1-eps))))

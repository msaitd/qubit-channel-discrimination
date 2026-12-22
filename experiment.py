"""Exchange-cost experiment. Only NumPy, Python standard library and Matplotlib (plots)."""
import os
for _var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_var]='1'
from pathlib import Path
import numpy as np
import csv, sys, json, platform
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from contextlib import nullcontext

OUT=Path(__file__).resolve().parent/'results'
SEEDS=(11721,92883)
REPS=200
TEST=1024
SINE,COS,ETA=.5,np.sqrt(.75),.65
SIZES=(12,32,64)
SHOTS=(16,128)
NOISE=('clean','flip','dephase')
LAWS=('uniform','polar')
MODELS=('skew','full','ridge','split','select','rotation')
GRID=np.array([0.,.001,.01,.1,1.,10.,100.])
# First nine basis coefficients: 3 skew, 3 diagonal, 3 symmetric off-diagonals.
U=np.eye(3)
def crossmat(x):
    return np.cross(x,U).T
BASIS=np.stack([crossmat(e)/np.sqrt(2) for e in U]+
               [np.outer(e,e) for e in U]+
               [(np.outer(a,b)+np.outer(b,a))/np.sqrt(2) for a,b in zip(U,np.roll(U,-1,axis=0))])

def axes(rng,n,law=0):
    a=rng.standard_normal((n,3))
    if law: a[:,2]*=3
    return a/np.linalg.norm(a,axis=1,keepdims=True)
def features(a,b):
    return (b[:,:,None]*a[:,None,:]).reshape(-1,9)@BASIS.reshape(9,9).T
def coeffs(m):
    return m.reshape(-1,9)@BASIS.reshape(9,9).T
def conditions(law,noise):
    return np.arange(31) if law==noise==0 else np.array([0,5,10,20,30])

def matrices(u,law,noise):
    h=conditions(law,noise)[:,None,None]/100
    even=COS*np.eye(3)+(1-COS)*np.outer(u,u)
    odd=SINE*crossmat(u)
    d=(np.eye(3),np.eye(3)*.84**2,np.diag([.6,.6,1.]))[noise]
    return (ETA+h)*(d@(even+odd)),(ETA-h)*(d@(even-odd))
def design(seed,rep,law):
    rng=np.random.default_rng([seed,rep,1])
    u=axes(rng,1)[0]
    rng=np.random.default_rng([seed,rep,2,law])
    return u,*[axes(rng,n,law) for n in (64,64,TEST,TEST)]

def smoothers(x):
    # All split and ordinary ridge models, plus the pure skew fit.
    regs=np.array([(a,)*3+(b,)*6 for a,b in product(GRID,repeat=2)])
    diag=np.arange(len(GRID))*(len(GRID)+1)
    A=np.linalg.solve((x.T@x)[None]+regs[:,:,None]*np.eye(9),np.broadcast_to(x.T,(len(regs),9,len(x))))
    pure=np.zeros((9,len(x)))
    pure[:3]=np.linalg.pinv(x[:,:3])
    A=np.concatenate((A,pure[None]))
    leverage=(A*x.T).sum(axis=1)
    if not np.isfinite(leverage).all() or np.any(1-leverage<=1.e-9): raise ValueError('ill-conditioned design')
    return A,1-leverage,diag

def fit(x,y,cache):
    # y is cases x pairs. For every candidate compute exact LOO at fixed lambda.
    a,den,diag=cache
    w=y@a.transpose(0,2,1)
    err=(((w@x.T-y[None])/den[:,None,:])**2).mean(axis=-1)
    j=np.arange(len(y))
    r=diag[err[diag].argmin(axis=0)]
    s=err[:-1].argmin(axis=0)
    use=err[-1]<=err[r,j]
    odd=w[-1]
    sel=np.where(use[:,None],odd,w[r,j])
    # Infer a common axis from the skew coefficients; regress a symmetric
    # amplitude on residuals. The angle alone is provided; amplitude is signed.
    u=odd[:,:3]/np.maximum(np.linalg.norm(odd[:,:3],axis=1,keepdims=True),1.e-30)
    f=coeffs(COS*np.eye(3)+(1-COS)*u[:,:,None]*u[:,None,:])
    f[:,:3]=0.
    z=f@x.T
    beta=((y-odd@x.T)*z).sum(1)/np.maximum((z*z).sum(1),1.e-30)
    rot=odd+beta[:,None]*f
    pars=np.array([GRID[r//len(GRID)],GRID[s//len(GRID)],GRID[s%len(GRID)],use.astype(int)]).T
    return np.stack((odd,w[0],w[r,j],w[s,j],sel,rot),axis=1),pars

KEYS=['seed','rep','law','noise','h100','pairs','shots']
METRICS=['bayes','bestodd','cost','estimation','gap','mse_floor','dominate','cosine',
         'ridge_lambda','lambda_skew','lambda_sym','use_skew',*MODELS,
         *['rmse_'+m for m in MODELS],'skew_ridge','split_ridge','rotation_ridge','split_skew','skew_full','rotation_split']
def evaluate(t,truth,w,params):
    # Reversal transposes M, hence changes only its skew coefficients.
    odd=truth[:,:3]@t[:,:3].T
    even=truth[:,3:]@t[:,3:].T
    ka,kb=even+odd,even-odd
    p=w.reshape(-1,9)
    po=(p[:,:3]@t[:,:3].T).reshape(len(w),len(MODELS),-1)
    pe=(p[:,3:]@t[:,3:].T).reshape(po.shape)
    acc=.5+.25*(np.einsum('ij,ikj->ik',ka,np.sign(pe+po))+
                 np.einsum('ij,ikj->ik',kb,np.sign(pe-po)))/len(t)
    rmse=np.sqrt(((po-odd[:,None])**2+(pe-even[:,None])**2).mean(axis=-1))
    bayes=.5+.25*(abs(ka)+abs(kb)).mean(1)
    best=.5+.5*abs(odd).mean(1)
    cost=.5*np.maximum(0,abs(even)-abs(odd)).mean(1)
    cos=np.sum(truth[:,:3]*w[:,0,:3],axis=1)/np.maximum(
        np.linalg.norm(truth[:,:3],axis=1)*np.linalg.norm(w[:,0,:3],axis=1),1.e-30)
    assert np.max(abs(bayes-best-cost))<2.e-14 and np.all(acc<=bayes[:,None]+2.e-14)
    assert np.all(acc[:,0]<=best+2.e-14)
    sk,fl,ri,sp,se,ro=acc.T
    return np.column_stack((bayes,best,cost,best-sk,bayes-sk,(even**2).mean(1),
        (abs(even)>abs(odd)).mean(1),cos,params,acc,rmse,sk-ri,sp-ri,ro-ri,sp-sk,sk-fl,ro-sp))

def simulate(arg):
    seed,rep=arg
    raw={}
    for law in range(2):
        u,a,b,c,d=design(seed,rep,law)
        raw.update({f'u':u,f'a{law}':a,f'b{law}':b,f'c{law}':c,f'd{law}':d})
        x=features(a,b)
        for noise in range(3):
            mp,mm=matrices(u,law,noise)
            prob=np.stack([.5+.5*coeffs(m)@x.T for m in (mp,mm)],axis=-1)
            assert np.all((0<=prob)&(prob<=1))
            for shots in SHOTS:
                rng=np.random.default_rng([seed,rep,3,law,noise,shots])
                counts=rng.binomial(shots,prob)
                raw[f'N{law}_{noise}_{shots}']=counts.astype('uint8')
    return raw

def single(arg):
    seed,rep,raw=arg
    data=[]
    for law in range(2):
        a,b,c,d=(raw[f'{name}{law}'] for name in 'abcd')
        x,t=features(a,b),features(c,d)
        targets=[]; truths=[]; keys=[]
        for noise in range(3):
            hs=conditions(law,noise)
            mp,mm=matrices(raw['u'],law,noise)  # scoring only
            for shots in SHOTS:
                counts=raw[f'N{law}_{noise}_{shots}'].astype(np.int64)
                targets.append((counts[:,:,0]-counts[:,:,1])/shots)
                truths.append(coeffs((mp-mm)/2))
                keys.extend([(seed,rep,LAWS[law],NOISE[noise],int(h),shots) for h in hs])
        truth,y=np.vstack(truths),np.vstack(targets)
        for n in SIZES:
            w,params=fit(x[:n],y[:,:n],smoothers(x[:n]))
            metrics=evaluate(t,truth,w,params)
            data.extend([(*k[:-1],n,k[-1],*m) for k,m in zip(keys,metrics)])
    return data

def write(file,header,rows):
    with (OUT/file).open('w',newline='',encoding='utf-8') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(header)
        out.writerows(rows)

def run(workers=4):
    OUT.mkdir(exist_ok=True)
    env=dict(numpy=np.__version__,python=platform.python_version(),seeds=SEEDS,repeats=REPS,ntest=TEST)
    (OUT/'run.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    if workers<1: raise ValueError('workers must be positive')
    executor=nullcontext(None) if workers==1 else ProcessPoolExecutor(workers)
    with executor as pool:
        dispatch=map if pool is None else pool.map
        # Freeze the complete design and counts before fitting any model.
        chunks=[]
        for seed in SEEDS:
            for j in range(0,REPS,20):
                saved=list(dispatch(simulate,[(seed,i) for i in range(j,min(j+20,REPS))]))
                path=OUT/f'design_{seed}_{j:03}.npz'
                np.savez_compressed(path,**{k:np.stack([r[k] for r in saved]) for k in saved[0]})
                chunks.append((seed,j,path))
        print('frozen design blocks:',len(chunks),flush=True)
        fit_blocks(chunks,dispatch)

def fit_blocks(chunks,dispatch):
    with (OUT/'replicates.csv').open('w',newline='',encoding='utf-8') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(KEYS+METRICS)
        for seed,j,path in chunks:
            with np.load(path,allow_pickle=False) as archive:
                blocks=dict(archive)
            size=len(blocks['u'])
            args=((seed,j+i,{k:a[i] for k,a in blocks.items()}) for i in range(size))
            for data in dispatch(single,args):
                out.writerows(data)
            print('done',seed,j+size,flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 1)

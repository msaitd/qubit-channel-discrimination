"""Audit every fit in a different coordinate system. No simulation imports.

Vectorise the physical 3 x 3 matrix in row-major order. Project onto its
skew and symmetric parts with the commutation matrix. Use an augmented
least-squares SVD, compute leave-one-out scores and reselect all penalties.
Read saved results only *after* fitting on the raw calibration data.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
from pathlib import Path
import csv
from itertools import product

OUT=Path(__file__).resolve().parent/'results'
GRID=np.array(list(product([0,.001,.01,.1,1,10,100],repeat=2)))
I=np.eye(9)
T=I.reshape(9,3,3).transpose(0,2,1).reshape(9,9)
O,S=(I-T)/2,(I+T)/2
PEN=np.sqrt(GRID[:,0,None,None])*O+np.sqrt(GRID[:,1,None,None])*S
EQ=np.flatnonzero(GRID[:,0]==GRID[:,1])
C=np.sqrt(3)/2
names=['skew','full','ridge','split','select','rotation']

def row(a,b):
    return np.einsum('ni,nj->nij',b,a).reshape(-1,9)

def fit(a,b,y):
    # y: number of training pairs by number of conditions
    n,m=y.shape
    x=row(a,b)
    Q=np.concatenate([np.broadcast_to(x,(len(GRID),n,9)),PEN],axis=1)
    left=np.linalg.pinv(Q)[:,:,:n]
    hat=x@left
    den=1.-hat.diagonal(axis1=1,axis2=2)
    assert den.min()>1e-9
    errors=(((y-hat@y)/den[:,:,None])**2).sum(axis=1)
    coef=(left@y).transpose(0,2,1)
    rid=EQ[errors[EQ].argmin(axis=0)]
    spl=errors.argmin(axis=0)
    ind=np.arange(m)
    ridge=coef[rid,ind]
    split=coef[spl,ind]
    X=np.cross(a,b)
    w=np.linalg.lstsq(X,y,rcond=None)[0].T
    q,_=np.linalg.qr(X)
    skew_error=(((y-X@w.T)/(1.-(q*q).sum(1))[:,None])**2).sum(axis=0)
    select=skew_error<=errors[rid,ind]
    skew=np.cross(w[:,None,:],np.eye(3)).transpose(0,2,1).reshape(-1,9)
    u=w/np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1e-30)
    F=C*np.eye(3).reshape(1,9)+(1-C)*row(u,u)
    g=x@F.T
    h=(g*(y-X@w.T)).sum(0)/np.maximum((g*g).sum(0),1e-30)
    rot=skew+h[:,None]*F
    chosen=np.where(select[:,None],skew,ridge)
    return (np.stack([skew,coef[0],ridge,split,chosen,rot],axis=1),
            np.column_stack([GRID[rid,0],GRID[spl],select]))

def responses(z,j,law,n):
    tag=[]; y=[]
    for no,noise in enumerate(['clean','flip','dephase']):
        hs=range(31) if not (law or no) else (0,5,10,20,30)
        for k in (16,128):
            counts=z[f'N{law}_{no}_{k}'][j,:,:n,:].astype(float)
            y.extend((counts[...,0]-counts[...,1])/k)
            tag.extend((noise,h,k) for h in hs)
    return tag,np.asarray(y).T

def truths(u,tag):
    # Rotate each Cartesian basis vector with Rodrigues' formula.
    B=np.eye(3)
    parallel=np.outer(u,u)
    odd=.325*np.cross(u,B).T
    even=parallel+C*(B-parallel)
    factors={'clean':[1.,1.,1.],'flip':[.84**2]*3,'dephase':[.6,.6,1.]}
    return np.stack([(odd+h/100*even)*np.array(factors[noise])[:,None]
                     for noise,h,k in tag]).reshape(-1,9)

def audit():
    worst=np.zeros(2); total=0; mismatches=0
    with (OUT/'replicates.csv').open() as f:
        rows=csv.DictReader(f)
        for file in sorted(OUT.glob('design_*.npz')):
            _,seed,start=file.stem.split('_')
            with np.load(file,allow_pickle=False) as archive:
                z=dict(archive)
            if not all(np.isfinite(v).all() for v in z.values()):
                raise ValueError(f'Non-finite design: {file.name}')
            for j,u in enumerate(z['u']):
                for l,law in enumerate(('uniform','polar')):
                    a,b,c,d=[z[k+str(l)][j] for k in 'abcd']
                    Tst=np.vstack([row(c,d),row(d,c)]).T.copy()
                    for n in (12,32,64):
                        tag,y=responses(z,j,l,n)
                        m,params=fit(a[:n],b[:n],y)
                        target=truths(u,tag)@Tst
                        predicted=m@Tst
                        acc=.5+.5*(np.sign(predicted)*target[:,None,:]).mean(axis=2)
                        rms=np.sqrt(((predicted-target[:,None,:])**2).mean(axis=2))
                        observed=[]
                        for noise,h,k in tag:
                            line=next(rows)
                            assert list(line.values())[:7]==list(map(str,[seed,int(start)+j,law,noise,h,n,k]))
                            observed.append(line)
                        def get(cols):
                            return np.array([[r[col] for col in cols] for r in observed],float)
                        stored=get(['ridge_lambda','lambda_skew','lambda_sym','use_skew'])
                        if not all(np.isfinite(v).all() for v in
                                   (params,acc,rms,get(list(observed[0])[7:]))):
                            raise ValueError(f'Non-finite model check: {file.name}, row {j}')
                        mismatches+=np.sum((stored!=params).any(axis=1))
                        worst=np.maximum(worst,[np.abs(acc-get(names)).max(),
                                              np.abs(rms-get(['rmse_'+i for i in names])).max()])
                        total+=len(tag)
            print(file.stem,total,'differences in tuning',mismatches,'max abs',worst,flush=True)
        assert next(rows,None) is None
    print('Rows:',total,'model evaluations:',total*len(names),'parameter differences:',mismatches,
          'max errors (accuracy, RMSE):',worst)
    assert total==134400 and mismatches==0 and np.isfinite(worst).all() and max(worst)<2e-8

if __name__=='__main__': audit()

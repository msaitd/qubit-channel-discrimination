"""Independent mathematics audit. No imports from the simulation.
Run python crosscheck.py with the synthetic data in the sibling results/
folder. Requires NumPy and the optional SciPy and mpmath dependencies.
"""
from pathlib import Path
import math, csv
import numpy as np
from scipy.special import ellipe
from scipy.integrate import quad
import mpmath as mp
P=Path(__file__).resolve().parent/'results'
def read(filename):
    with (P/(filename+'.csv')).open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    for line,row in enumerate(rows,2):
        for key,value in row.items():
            if key not in ('direction','law','noise') and not math.isfinite(float(value)):
                raise ValueError(f'Non-finite {filename}:{line} column {key}')
    return rows

# Lemma 1: enumerate all deterministic binary rules on a two-element orbit,
# including choices which do not switch on disagreement.
from itertools import product
p=np.array(list(product(np.arange(11)/10,repeat=4)))
k1=p[:,0]-p[:,1];k2=p[:,2]-p[:,3]
odd=(k1-k2)/2;even=(k1+k2)/2
v=np.stack([k1,-k1,k2,-k2],axis=1)
acts=np.array(list(product([-1,1],repeat=4)))
scores=.5+v@acts.T/8
restricted=(acts[:,0]==-acts[:,2])&(acts[:,1]==-acts[:,3])
diff=scores.max(axis=1)-scores[:,restricted].max(axis=1)
assert np.max(abs(diff-.5*np.maximum(0,abs(even)-abs(odd))))<5e-16
print('Orbit probability quadruples:',len(p),'decision tables:',len(acts))
# Alternative constructive test of (11) in the signed diagonal frame:
# solve for the difference between two probability vectors over Pauli channels.
V=np.array([[1.,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
def construct(M):
    a,s,b=np.linalg.svd(M)
    l=np.sign(np.linalg.det(a))
    h=np.sign(np.linalg.det(b))
    a[:,:,2]*=l[:,None]
    b[:,2,:]*=h[:,None]
    d=s.copy()
    d[:,2]*=l*h
    w=d@V.T/2
    tau=np.maximum(w,0).sum(axis=1)
    assert np.max(abs(tau-np.maximum(s[:,0],s.sum(1)/2)))<3e-15
    rest=(1-tau[:,None])/4
    plus=np.maximum(w,0)+rest
    minus=np.maximum(-w,0)+rest
    assert min(plus.min(),minus.min())>=-1e-14
    assert np.max(abs(plus.sum(1)-1))<2e-15 and np.max(abs(minus.sum(1)-1))<2e-15
    pair=(a*((plus@V)[:,None,:]))@b-(a*((minus@V)[:,None,:]))@b
    return np.max(abs(pair/2-M)),np.sum(s.sum(1)>1+1e-12)
def zskew(r):
    return np.array([[0.,-r,0],[r,0,0],[0,0,0]])
errs=[]
rows=read('envelopes')
rng=np.random.default_rng(34981)
far=0
for row in rows:
    r,t=map(float,(row['r'],row['t']))
    E=2*r*r+t*t
    x,y=(r+t/np.sqrt(2),r-t/np.sqrt(2)) if t<=np.sqrt(2)*r else (np.sqrt(E),0)
    lo=(x*ellipe(1-(y/x)**2)/2-np.pi*r/4)/4
    m=max(r,np.sqrt(E/3)); z=min(t,m)
    hi=(quad(lambda u:math.hypot(m*math.sqrt(1-u*u),z*u),0,1,
             epsabs=1e-14,epsrel=2e-14)[0]-np.pi*r/4)/4
    B=rng.standard_normal((1000,3,3))
    B=B+B.transpose(0,2,1)
    M=zskew(r)+t*B/np.linalg.norm(B,axis=(1,2),keepdims=True)
    err,num=construct(M);far+=int(num)
    assert int(row['physical'])==len(M) and int(row['pm_failed'])==num
    assert abs(float(row['energy'])-E)<1e-14
    s=np.linalg.svd(M,compute_uv=False)
    assert np.max(s[:,0]-x)<1.e-13 and np.min(s[:,0]-m)>-1.e-13
    assert np.max(s[:,2]-z)<1.e-13
    errs.append([E, abs(lo-float(row['minimum'])),abs(hi-float(row['maximum'])),
                 abs((1-x-y)/4-float(row['choi_lower'])),abs((1-2*m-z)/4-float(row['choi_upper'])),err])
print('max(E), max errors (lower, upper, Choi low, Choi high, physical reconstruction):',np.max(errs,axis=0))
print('Of',len(rows)*1000,'realizable contrasts, number for which +/-M alone fails:',far)
assert len(errs)==94 and np.max(np.array(errs)[:,1:])<1e-12
assert far==13960 and sum(float(row['choi_upper'])<0 for row in rows)==25
print('negative Choi upper',sum(float(row['choi_upper'])<0 for row in rows))
# A counterexample using attenuated z-rotations. Verify the pair,
# its allowed singular values and the violations by both matrix endpoints.
r,t=.8,.5
m=np.hypot(r,t/np.sqrt(2))
F=zskew(r)+np.diag([t/np.sqrt(2),t/np.sqrt(2),0])
plus=F+np.diag([0,0,m]);minus=-F+np.diag([0,0,m])
for A in (plus,minus):
    assert np.linalg.norm(A@A.T-m*m*np.eye(3))<1e-14 and np.linalg.det(A)>0 and m<=1
print('Example: two contractions of rotations',np.linalg.svd((plus-minus)/2,compute_uv=False),
      'sL,1',r+t/np.sqrt(2),'sum(sU)',2*r+t)
# Compare deterministic costs against a rationalised integral. For independent
# uniform axes use z=cos(theta), which eliminates the polar singularity.
mp.mp.dps=55
r=mp.mpf('.325')
C=mp.sqrt(3)/2
def cost(h):
    def f(th):
        rho=mp.sin(th)
        a=mp.cos(th)**2+C*C*rho*rho
        return h*h*rho*a/(mp.sqrt((r*rho)**2+h*h*a)+r*rho)/4
    if not h:return mp.mpf('0')
    return mp.quad(f,[0,mp.pi/2])
diffs=[]
for rec in read('oracle'):
    h=mp.mpf(rec['h100'])/100
    v=cost(h)
    diffs.append(abs(v-mp.mpf(rec['exact_gap'])))
    if h: assert 0<v<mp.pi*(1+C*C)*h*h/(32*r)
print('Exact gap max error across 31 h:',mp.nstr(max(diffs),8),'L(.30)',mp.nstr(v,17))
small_gap=cost(mp.mpf('1e-8'))
print('L(1e-8) rationalised:',mp.nstr(small_gap,17))
assert abs(small_gap/mp.mpf('5.286333713202747e-17')-1)<mp.mpf('1e-14')
assert len(diffs)==31
assert max(diffs)<mp.mpf('1e-15')
# Directional coefficients: independent exact 1D calculations
# rank-2 => complete elliptic integral of second kind; axial => atan.
err=[]; small=[]
for rec in read('curvature'):
    name=rec['direction']
    t=mp.mpf(rec['t'])
    if name=='axial':
        a=mp.sqrt(r*r-t*t)
        w=(t+r*r*mp.atan(a/t)/a)/2
        scale=1
    elif name=='transverse':
        x,y=r+t/mp.sqrt(2),r-t/mp.sqrt(2)
        w=x*mp.ellipe(1-(y/x)**2)/2
        scale=mp.mpf('.25')
    else:
        w=mp.pi*mp.sqrt(r*r+t*t/2)/4
        scale=mp.mpf('.5')
    val=(w-mp.pi*r/4)/4
    err.append(abs(val-mp.mpf(rec['loss'])))
    if t==mp.mpf('.0005'):
        small.append((name,mp.nstr(val/(mp.pi/(32*r)*t*t*scale),14)))
print('Curvature max discrepancy:',mp.nstr(max(err),8),'ratios:',small)
assert len(err)==32 and max(err)<mp.mpf('1e-13')
# Re-evaluate clean unif. highest budget for all replicates via signed
# ± rotations of each vector, not the fitted basis in experiment.py.
def evaluate_streams():
    a=.65; h=.30
    group=[]
    for f in sorted(P.glob('design_*.npz')):
        with np.load(f,allow_pickle=False) as Z:
            if not all(np.isfinite(Z[k]).all() for k in Z.files):
                raise ValueError(f'Non-finite inputs: {f.name}')
            for idx,axis in enumerate(Z['u']):
                def rotated(v,sgn):
                    P=np.outer(v@axis,axis)
                    return P+np.sqrt(.75)*(v-P)+sgn*.5*np.cross(axis,v)
                def k(v,w):
                    return np.sum(w*((a+h)*rotated(v,1)-(a-h)*rotated(v,-1)),axis=1)/2
                c,d=Z['c0'][idx],Z['d0'][idx]
                ab,ba=k(c,d),k(d,c)
                z=Z['N0_0_128'][idx,-1].astype(float)
                y=(z[:,0]-z[:,1])/128
                X=np.cross(Z['a0'][idx],Z['b0'][idx])
                wt=np.linalg.lstsq(X,y,rcond=None)[0]
                ang=(axis@wt)/np.linalg.norm(wt) if np.linalg.norm(wt)>0 else 0
                paired=.5+.25*np.mean(np.abs(ab)+np.abs(ba))
                restricted=.5+.25*np.mean(np.abs(ab-ba))
                learnt=.5+.25*np.mean((ab-ba)*np.sign(np.cross(c,d)@wt))
                group.append([paired,restricted,learnt,.5+np.pi*.325*ang/16])
    assert len(group)==400
    b,o,s,g=np.array(group).T
    frac=(b-o).mean()/(b-s).mean()
    err=((b-o)-frac*(b-s)).std(ddof=1)/20/(b-s).mean()
    print('Independent re-score h=.3, n=64 m=128, 400 repetitions')
    print('Bayes / odd / fitted / angle predictions:',np.mean(group,axis=0))
    print('Fraction / delta-method SE (%):',100*frac,100*err)
    assert round(100*frac,1)==97.4
    [rec]=[row for row in read('summary') if tuple(row[k] for k in ('law','noise','h100','pairs','shots','stream'))==('uniform','clean','30','64','128','0')]
    for col,val in zip(('bayes','bestodd','skew','structural_share','se_structural_share'),(b.mean(),o.mean(),s.mean(),frac,err)):
        assert abs(float(rec[col])-val)<1e-13,col
evaluate_streams()

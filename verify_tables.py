"""Read-only validation of the S1 designs and S2 results. No calls to the simulation or analysis code."""
from pathlib import Path
import ast
import csv
import json
from itertools import product
import math
import numpy as np

ROOT = Path(__file__).resolve().parent / 'results'
SEEDS = (11721, 92883)
SIZES = (12, 32, 64)
SHOTS = (16, 128)
MODELS = 'skew full ridge split select rotation'.split()
DIFFS = 'skew_ridge split_ridge rotation_ridge split_skew skew_full rotation_split'.split()
METRICS = ('bayes bestodd cost estimation gap mse_floor dominate cosine ridge_lambda '
           'lambda_skew lambda_sym use_skew').split() + MODELS + ['rmse_'+m for m in MODELS] + DIFFS
KEY = 'law noise h100 pairs shots'.split()
MCOLS = {v: i for i,v in enumerate(METRICS)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def finite(v, label):
    if not np.isfinite(v).all():
        raise ValueError(f'Non-finite value in {label}')


def compare(actual, target, label, atol=2e-12):
    finite(actual, label)
    finite(target, label)
    if not np.allclose(actual, target, rtol=2e-12, atol=atol):
        raise ValueError(f'{label}: maximum absolute difference {np.max(np.abs(actual-target)):.3g}')


def rows(root, name, columns):
    with (root/(name+'.csv')).open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f, strict=True)
        require(next(reader, None)==columns, f'{name}: incorrect header')
        for line, row in enumerate(reader, 2):
            require(len(row)==len(columns), f'{name}:{line}: wrong column count')
            yield row


def grid():
    for law, noise in product(('uniform','polar'), ('clean','flip','dephase')):
        hs = range(31) if (law,noise)==('uniform','clean') else (0,5,10,20,30)
        for h,n,m in product(hs,SIZES,SHOTS):
            yield law,noise,str(h),str(n),str(m)


def validate_designs(root):
    meta = json.loads((root/'run.json').read_text(encoding='utf-8'))
    require(meta['seeds']==list(SEEDS) and meta['repeats']==200 and meta['ntest']==1024,
            'run.json: unexpected design')
    require(all(isinstance(meta[s],str) and meta[s] for s in ('python','numpy')), 'run.json: missing versions')
    names = {f'design_{s}_{i:03}.npz' for s in SEEDS for i in range(0,200,20)}
    require({p.name for p in root.glob('*.npz')}==names, 'S1: missing or unexpected design archive')
    shapes = {'u':(20,3)}
    for l in range(2):
        for v in 'abcd':
            shapes[v+str(l)] = (20,64 if v in 'ab' else 1024,3)
        for q,m in product(range(3),SHOTS):
            shapes[f'N{l}_{q}_{m}'] = (20,31 if l==q==0 else 5,64,2)
    for name in sorted(names):
        with np.load(root/name, allow_pickle=False) as z:
            require(sorted(z.files)==sorted(shapes), name+': wrong keys')
            for k, shape in shapes.items():
                a = z[k]
                label = name+':'+k
                require(a.shape==shape, label+': shape')
                finite(a,label)
                if k.startswith('N'):
                    require(a.dtype.kind in 'iu' and a.min()>=0 and a.max()<=int(k.split('_')[-1]),
                            label+': invalid count')
                else:
                    compare(np.linalg.norm(a,axis=-1),1.,label+': non-unit axis')


def aggregate(a):
    # Rows are the independent simulation units, not individual trials or reversals.
    n = len(a)
    c = a[:,MCOLS['bayes']]-a[:,MCOLS['bestodd']]
    g = a[:,MCOLS['bayes']]-a[:,MCOLS['skew']]
    require(g.mean()>0, 'Nonpositive denominator in ratio of means')
    share = c.mean()/g.mean()
    # Independent covariance form of the paired delta-method standard error.
    v = np.array([1.,-share])
    var = v @ np.cov(c,g,ddof=1) @ v / (n*g.mean()**2)
    require(var>=-1e-14, 'Negative variance')
    x = a.T.copy()
    return np.r_[n, x.mean(axis=1), x.std(axis=1,ddof=1)/math.sqrt(n), share, math.sqrt(max(var,0.))]


def read_replicates(root):
    data = {k:np.full((400,len(METRICS)),np.nan) for k in grid()}
    for row in rows(root,'replicates',['seed','rep']+KEY+METRICS):
        k = tuple(row[2:7])
        rep = int(row[1])
        require(0<=rep<200 and k in data, f'Invalid replicate key {row[:7]}')
        pos = SEEDS.index(int(row[0]))*200+rep
        a = data[k][pos]
        require(np.isnan(a[0]), f'Duplicate replicate {row[:7]}')
        a[:] = row[7:]
        if not math.isfinite(a[0]):
            raise ValueError(f'Invalid score {row[:7]}')
    for k,a in data.items():
        finite(a, f'replicates {k}: missing row or invalid value')
        def delta(name,left,right):
            compare(a[:,MCOLS[name]],a[:,MCOLS[left]]-a[:,MCOLS[right]],f'{k}: {name}')
        delta('cost','bayes','bestodd')
        delta('estimation','bestodd','skew')
        delta('gap','bayes','skew')
        for name in DIFFS:
            delta(name,*name.split('_'))
        require(np.max(np.abs(a[:,MCOLS['cosine']]))<=1+1e-12, f'{k}: invalid cosine')
    return data

def validate_summaries(root, data):
    groups = {'0':slice(None),str(SEEDS[0]):slice(0,200),str(SEEDS[1]):slice(200,400)}
    pending = set(product(data,groups))
    deltas = {}
    cols = KEY+['stream','n']+METRICS+['se_'+v for v in METRICS]+['structural_share','se_structural_share']
    for row in rows(root,'summary',cols):
        k,stream = tuple(row[:5]),row[5]
        require((k,stream) in pending, f'Duplicate or unexpected summary {row[:6]}')
        pending.remove((k,stream))
        expected = aggregate(data[k][groups[stream]])
        actual = np.asarray(row[6:],float)
        require(int(row[6])==expected[0], f'{k}: wrong sample size')
        compare(actual,expected,f'summary {k} stream {stream}')
        deltas[k,stream] = expected[1+MCOLS['skew_ridge']]
    require(not pending, f'Missing {len(pending)} summaries')
    pending = set(product(SIZES,SHOTS,groups))
    for n,m,stream,changes,pairs in rows(root,'crossings','pairs shots stream changes brackets_h100'.split()):
        key = int(n),int(m),stream
        require(key in pending, f'Duplicate or unexpected crossing {key}')
        pending.remove(key)
        d = [deltas[('uniform','clean',str(h),n,m),stream] for h in range(31)]
        intervals = [(h,h+1) for h in range(30) if (d[h]>0)!=(d[h+1]>0)]
        require(int(changes)==len(intervals) and ast.literal_eval(pairs)==intervals,f'crossings {key}')
    require(not pending, 'Missing crossings')


def validate_analytics(root, data):
    # Independent one-dimensional quadratures. Transform the polar variable
    # to an angle to remove the square-root singularity at the endpoints.
    nodes, weights = np.polynomial.legendre.leggauss(256)
    x = (nodes+1)*np.pi/4
    weights *= np.pi/4
    s,c = np.sin(x),np.cos(x)
    def planar(a,b):
        return weights @ np.hypot(a*s,b*c)/2
    def axial(a,b):
        return (weights*s) @ np.hypot(a*s,b*c)
    r = .325
    odd = .5+np.pi*r/16
    pending = set(range(31))
    cols = 'h100 exact_bayes exact_skew exact_gap sample_gap se_gap angle_prediction sample_minus_angle se_residual'
    for row in rows(root,'oracle',cols.split()):
        h = int(row[0])
        require(h in pending, 'Duplicate or unexpected oracle row')
        pending.remove(h)
        a = data['uniform','clean',str(h),'64','128']
        gap = (axial(math.hypot(r,math.sqrt(.75)*h/100),h/100)-np.pi*r/4)/4
        cost = a[:,MCOLS['bayes']]-a[:,MCOLS['bestodd']]
        pred = .5+(odd-.5)*a[:,MCOLS['cosine']]
        residual = a[:,MCOLS['skew']]-pred
        compare(np.array(row[1:],float),np.array([odd+gap,odd,gap,cost.mean(),cost.std(ddof=1)/20,
                pred.mean(),residual.mean(),residual.std(ddof=1)/20]),f'oracle {h}')
    require(not pending, 'Missing oracle rows')

    factors = {'axial':1.,'planar':.5,'mixed':.5,'transverse':.25}
    pending = set(product(factors,(.1,.05,.02,.01,.005,.002,.001,.0005)))
    cols = 'direction t min_choi mse loss coefficient loss_t2 ratio'
    for row in rows(root,'curvature',cols.split()):
        label,t = row[0],float(row[1])
        require((label,t) in pending,'Duplicate or unexpected curvature row')
        pending.remove((label,t))
        coeff = factors[label]*np.pi/(32*r)
        if label=='axial':
            width, nuclear = axial(r,t),2*r+t
        elif label=='transverse':
            width, nuclear = planar(r+t/math.sqrt(2),r-t/math.sqrt(2)),2*r
        else:
            m = math.sqrt(r*r+t*t/2)
            width, nuclear = np.pi*m/4,2*m
        loss = (width-np.pi*r/4)/4
        cp,mse,observed,C,scaled,ratio = map(float,row[2:])
        compare(np.array([cp,mse,observed,C,scaled,ratio]),
                np.array([(1-nuclear)/4,t*t/9,loss,coeff,observed/t**2,observed/t**2/coeff]),
                f'curvature {label} {t}')
    require(not pending, 'Missing curvature rows')

    ratios = sorted([i/20 for i in range(46)]+[math.sqrt(2)])
    pending = set(product((.2,.325),ratios))
    cols = 'r relative_t t minimum maximum choi_lower choi_upper draws energy physical pm_failed'
    rng = np.random.default_rng(34981)
    samples = {}
    for r,frac in sorted(pending):
        b = rng.standard_normal((1000,3,3))
        b = b+b.transpose(0,2,1)
        m = (r*frac)*b/np.linalg.norm(b,axis=(1,2),keepdims=True)
        m[:,1,0] += r
        m[:,0,1] -= r
        singular = np.linalg.svd(m,compute_uv=False)
        finite(singular,'spectra')
        nuclear = singular.sum(axis=1)
        samples[r,frac] = [len(m),np.sum((singular[:,0]<=1+1e-12)&(nuclear<=2+1e-12)),
                           np.sum(nuclear>1+1e-12)]
    for row in rows(root,'envelopes',cols.split()):
        r,frac = map(float,row[:2])
        require((r,frac) in pending,'Duplicate or unexpected envelope row')
        pending.remove((r,frac))
        t = r*frac
        energy = 2*r**2+t**2
        a,b = (r+t/math.sqrt(2),r-t/math.sqrt(2)) if frac<math.sqrt(2) else (math.sqrt(energy),0)
        q = max(r,math.sqrt(energy/3))
        z = min(q,t)
        n,phys,failed = samples[r,frac]
        compare(np.array(row[2:],float),np.array([t,(planar(a,b)-np.pi*r/4)/4,
                (axial(q,z)-np.pi*r/4)/4,(1-a-b)/4,(1-2*q-z)/4,n,energy,phys,failed]),
                f'envelopes {r} {frac}')
    require(not pending,'Missing envelope rows')


def validate(root=ROOT):
    validate_designs(root)
    data = read_replicates(root)
    validate_summaries(root,data)
    validate_analytics(root,data)
    print('Checked designs, replicate identities, pooled and stream summaries, crossings, '
          'oracle, curvature and envelope tables.')


if __name__=='__main__':
    validate()

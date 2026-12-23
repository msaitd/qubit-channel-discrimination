"""Independent checks: direct physical probabilities, LOO refits, population identities and saved raw trials."""
from analyse import *
import unittest, hashlib
from numpy.testing import assert_allclose as close

def score(a,b,T):
    return np.einsum('ij,jk,ik->i',b,T,a)
def loss(x,y,l1,l2):
    # Explicit row removal, not a second call to the PRESS code.
    res=[]
    for j in range(len(y)):
        keep=np.arange(len(y))!=j
        z=x[keep]
        beta=np.linalg.solve(z.T@z+np.diag([l1]*3+[l2]*6),z.T@y[keep])
        res.append((x[j]@beta-y[j])**2)
    return np.mean(res)

class Checks(unittest.TestCase):
    def test_table_guard(self):
        from verify_tables import compare
        x=np.array([.5,.75])
        compare(x.copy(),x,'reference')
        for bad in (np.nan,np.inf,-np.inf,.751):
            with self.assertRaises(ValueError):
                compare(np.array([.5,bad]),x,'modified entry')
            with self.assertRaises(ValueError):
                compare(x,np.array([.5,bad]),'modified reference')

    def test_paired_aggregate(self):
        from verify_tables import aggregate,MCOLS
        a=np.zeros((4,len(MCOLS)))
        a[:,MCOLS['bayes']]=.75
        a[:,MCOLS['bestodd']]=[.7,.6,.7,.5]
        a[:,MCOLS['skew']]=[.6,.5,.5,.4]
        c=.75-a[:,MCOLS['bestodd']]
        g=.75-a[:,MCOLS['skew']]
        ratio=c.mean()/g.mean()
        expected_se=(c-ratio*g).std(ddof=1)/(2*g.mean())
        close(aggregate(a)[-2:],[ratio,expected_se],rtol=1.e-13,atol=1.e-15)

    def test_feature_reversal(self):
        u,a,b,c,d=design(777,0,0)
        close(features(a,b)[:,:3]*np.sqrt(2),np.cross(a,b),atol=2e-15)
        close(features(a,b)*np.array([-1]*3+[1]*6),features(b,a),atol=2e-15)
        close(BASIS.reshape(9,9)@BASIS.reshape(9,9).T,np.eye(9),atol=2e-15)

    def test_LOO(self):
        for law in (0,1):
            u,a,b,c,d=design(177,77,law)
            x=features(a,b)[:12]
            y=np.arange(12)%5/10
            a,den,diag=smoothers(x)
            pred=((a@y)@x.T-y)/den
            scores=[loss(x,y,i,j) for i,j in product(GRID,repeat=2)]
            close((pred[:-1]**2).mean(1),scores,atol=2e-10,rtol=1e-8)
            _,p=fit(x,y[None],(a,den,diag))
            close(p[0,1:3],list(product(GRID,repeat=2))[np.argmin(scores)])
    def test_optimum(self):
        r=np.random.default_rng(591)
        for ki,kj in [(-.1,.1),(.2,.2),(-.1,.8),(0.,0.),*r.uniform(-1,1,(200,2))]:
            free=max(.5+.25*(a*ki+b*kj) for a,b in product((-1,1),repeat=2))
            odd=max(.5+.25*a*(ki-kj) for a in (-1,1))
            close(free-odd,.25*max(abs(ki+kj)-abs(ki-kj),0),atol=1e-14)

    def test_qubit_and_readout(self):
        pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
        I=np.eye(2)
        op=lambda x:np.einsum('i,ijk->jk',x,pauli)
        for rep in range(3):
            u,a,b,*_=design(882,rep,0)
            for noise in range(3):
                for sign,ms in zip((1,-1),matrices(u,0,noise)):
                    rot=np.cos(np.pi/12)*I-1j*sign*np.sin(np.pi/12)*op(u)
                    for h,T in zip(conditions(0,noise),ms):
                        assert np.linalg.eigvalsh(choi(T)).min()>-1e-12
                        dep=ETA+sign*h/100
                        v=0
                        for q in (1,-1):
                            v1=rot@((I+q*op(a[0]))/2)@rot.conj().T
                            v2=dep*v1+(1-dep)*I/2
                            if noise==2: v2=.8*v2+.2*pauli[2]@v2@pauli[2]
                            v+=np.trace((I+q*op(b[0]))@v2).real/4
                        if noise==1: v=(.92**2+.08**2)*v+2*.92*.08*(1-v)
                        close(v,(1+b[0]@T@a[0])/2,atol=1e-14)
    def test_strict_scope(self):
        from envelopes import realise,feasibility,endpoints
        for r,t in ((0,0),(0,1),(.2,0),(.2,.2),(.2,np.sqrt(2)*.2),(.8,.5),(1,0)):
            K=r*crossmat(U[2])
            E=2*r*r+t*t
            mats=endpoints(r,t)
            spectra=np.linalg.svd(np.stack(mats),compute_uv=False)
            compatible,possible,strong=feasibility(spectra,r)
            assert compatible.all()
            if r==.8:
                assert not possible.any()
            if E<=1: assert possible.all()
            a=np.sqrt(E/2)
            X=realise((a,a,0),r)
            close((X-X.T)/2,K,atol=1.e-14)
            close(np.linalg.norm((X+X.T)/2),t,atol=4.e-8)
            assert feasibility([a,a,0],r)[1]
        with self.assertRaises(ValueError): realise((.2,.1,.1),.3)
        with self.assertRaises(ValueError): smoothers(np.eye(9))

    def test_endpoint_roundtrip(self):
        from envelopes import endpoints,feasibility,realise
        count=0
        for r in (.2,.325):
            for h in sorted(set(np.arange(46)/20)|{np.sqrt(2)}):
                for M in endpoints(r,r*h):
                    s=np.linalg.svd(M,compute_uv=False)
                    self.assertTrue(feasibility(s,r)[0])
                    X=realise(s,r)
                    close(np.linalg.svd(X,compute_uv=False),s,rtol=0,atol=2e-15)
                    close((X-X.T)/2,r*crossmat(U[2]),rtol=0,atol=2e-15)
                    count+=1
        self.assertEqual(count,188)

    def test_construction_tolerance(self):
        from envelopes import feasibility,realise,SPECTRAL_TOL
        for delta in (0.,np.spacing(.4),SPECTRAL_TOL/2):
            s=[.4-delta,0.,0.]
            X=realise(s,.2)
            self.assertTrue(np.isfinite(X).all())
            close(np.linalg.svd(X,compute_uv=False),s,atol=1e-15,rtol=0)
            close((X-X.T)/2,.2*crossmat(U[2]),atol=SPECTRAL_TOL/2,rtol=0)
        close(realise([0.,0.,0.],0.),np.zeros((3,3)),atol=0,rtol=0)
        for s,r,tol in [([.4-2*SPECTRAL_TOL,0,0],.2,SPECTRAL_TOL),
                        ([np.nextafter(.4,0.),0,0],.2,0.),([0,0,0],.2,SPECTRAL_TOL)]:
            self.assertFalse(feasibility(s,r,tol)[0])
            with self.assertRaises(ValueError):realise(s,r,tol)
        for s,r in [([.4,0,0],-.2),([.4,0,-.01],.2),([.4,0,.1],.2),
                    ([.4,0,float('nan')],.2),([.4,0,0],np.inf)]:
            with self.assertRaises(ValueError):realise(s,r)

    def test_order_and_information(self):
        for p,a,b in product([0,.1,.5,.75,1],[-1,0,.2,1],[-1,0,.2,1]):
            S,A=(a+b)/2,(a-b)/2
            # Two distinct inputs; a,b are the two scalar contrasts.
            opt=max(f*(p*a-(1-p)*b)/2 for f in [-1,1])
            close(opt,abs(A+(2*p-1)*S)/2,atol=1e-15)
        # One fixed input: a complementary rule on the same input must be fair.
        close(np.sign(0.),0.)
        x=axes(np.random.default_rng(42),10)
        close(np.cross(x,x),0.)
        # Conditioning on w alone averages over the two opposite true axes.
        r=.325
        w=U[2]*r/2
        close(np.mean([.5+np.pi*r*(u@w)/np.linalg.norm(w)/16 for u in (U[2],-U[2])]),.5)
        close(np.linalg.norm(w-r*U[2]),np.linalg.norm(3*w-r*U[2]))
        close(np.sign(x@w),np.sign(x@(3*w)))

    def test_quadratic_bound(self):
        close(exact(0)[2],0,rtol=0,atol=0)
        close(exact(1e-8)[2],5.286333713202747e-17,rtol=1e-14,atol=0)
        for C in (0.,COS,-.7,1.):
            for r in (.001,.325,.8):
                d=r*np.array([1.e-8,1.e-6,.01,.1,.2499,.25,.2501,.7,1.])
                g=np.array([exact(v,r,C)[2] for v in d])
                assert (np.diff(g)>0).all() and (np.diff(g/d**2)<0).all()
                assert np.all(g<np.pi*(1+C*C)*d*d/(32*r))
                close(g,[exact(-v,r,C)[2] for v in d],atol=0,rtol=0)
        close(exact(.2,0,0)[2],.025)
        for t in (0.,.04,.5,.9):
            K=.325*crossmat(U[2])
            planar=np.diag([1.,1.,0.])/np.sqrt(2)
            mixed=(np.outer(U[0],U[2])+np.outer(U[2],U[0]))/np.sqrt(2)
            for B in (planar,mixed):
                y=np.hypot(.325,t/np.sqrt(2))
                close(np.linalg.svd(K+t*B,compute_uv=False),[y,y,0],atol=1e-14)

    def test_width(self):
        for h in (0.,.03,.3):
            M=ETA*SINE*crossmat(U[2])+h*np.diag([COS,COS,1.])
            close(exact(h)[0],.5+widths(M,160)/4,atol=1e-12,rtol=0)
        close(average(0,1),.5)
        close(average(1,1),1)
        close(average(.5,1),widths(np.diag([.5,.5,1.]),160),atol=1e-11)

    def test_curvature(self):
        rng=np.random.default_rng(216)
        for i in range(10):
            H=rng.standard_normal((3,3))
            H+=H.T.copy()
            H/=np.linalg.norm(H)
            t=.0006
            r=.325
            Q=curvature(H,r)
            assert .25<=Q*32*r/np.pi<=1.
            close((widths(r*crossmat(U[2])+t*H,192)-r*np.pi/4)/(4*t*t),Q,rtol=.004)

def saved():
    # Independently reconstruct the test experiment from retained directions.
    rows=0;worst=0.;manual=0;kept=0
    probe_designs=set()
    calibration_cases=set()
    with (OUT/'replicates.csv').open() as f:
        reader=csv.reader(f)
        assert next(reader)==KEYS+METRICS
        for seed in SEEDS:
            for j in range(0,REPS,20):
                with np.load(OUT/f'design_{seed}_{j:03}.npz') as raw:
                    arrays={k:raw[k] for k in raw.files}
                if not all(np.isfinite(v).all() for v in arrays.values()):
                    raise ValueError(f'Non-finite design: seed={seed}, start={j}')
                for i in range(20):
                    z={k:v[i] for k,v in arrays.items()}
                    u=z['u']
                    for l in range(2):
                        a,b,c,d=[z[k+str(l)] for k in 'abcd']
                        X=np.cross(a,b)
                        Xt=np.cross(c,d)
                        F=(b[:,:,None]*a[:,None,:]).reshape(-1,9)
                        for n in SIZES:
                            for no in range(3):
                                D=[np.eye(3),np.eye(3)*.84**2,np.diag([.6,.6,1])][no]
                                T=D@crossmat(u)*.325
                                G=D@(COS*np.eye(3)+(1-COS)*np.outer(u,u))
                                t1,t2,g1,g2=[score(x,y,t) for t in (T,G) for x,y in ((c,d),(d,c))]
                                for m in SHOTS:
                                    cnt=z[f'N{l}_{no}_{m}'].astype(float)
                                    assert np.max(cnt)<=m and np.min(cnt)>=0
                                    y=(cnt[:,:n,0]-cnt[:,:n,1])/m

                                    hh=conditions(l,no)
                                    record=[next(reader) for h in hh]
                                    for h,line in zip(hh,record):
                                        assert line[:7]==list(map(str,[seed,j+i,LAWS[l],NOISE[no],h,n,m]))
                                    Y=np.array([r[7:] for r in record],float)
                                    if not np.isfinite(Y).all():
                                        raise ValueError(f'Non-finite scores: seed={seed}, replicate={j+i}')
                                    coef=np.linalg.lstsq(X[:n],y.T,rcond=None)[0].T
                                    k=t1+hh[:,None]*g1/100
                                    v=t2+hh[:,None]*g2/100
                                    # Explicit maximisation over the two decision signs per orbit
                                    ob=.5+.25*np.maximum(k-v,v-k).mean(1)
                                    fb=.5+.25*(np.maximum(k,-k)+np.maximum(v,-v)).mean(1)
                                    sc=.5+.25*(np.sign(coef@Xt.T)*(k-v)).mean(1)
                                    for key,vec in [('skew',sc),('bayes',fb),('bestodd',ob),('cost',fb-ob),('estimation',ob-sc)]:
                                        if not np.isfinite(vec).all(): raise ValueError(f'Non-finite {key}')
                                        worst=max(worst,np.max(abs(Y[:,METRICS.index(key)]-vec)))
                                    rows+=len(Y)
                                    if (j+i)%40==0:
                                        # Refit remaining rules using directly vectorised matrices.
                                        for q in (0,len(Y)-1):
                                            r=dict(zip(METRICS,Y[q]))
                                            A=F[:n]
                                            L=np.eye(9).reshape(9,3,3).transpose(0,2,1).reshape(9,9)
                                            def bilinear(la,lb):
                                                reg=(la+lb)*np.eye(9)/2+(lb-la)*L/2
                                                return np.linalg.solve(A.T@A+reg,A.T@y[q]).reshape(3,3)
                                            ridge=bilinear(r['ridge_lambda'],r['ridge_lambda'])
                                            split=bilinear(r['lambda_skew'],r['lambda_sym'])
                                            w=coef[q]
                                            V=crossmat(w)
                                            U0=w/max(np.linalg.norm(w),1.e-30)
                                            G0=COS*np.eye(3)+(1-COS)*np.outer(U0,U0)

                                            zz=score(a[:n],b[:n],G0)
                                            rotation=V+G0*((y[q]-X[:n]@w)@zz)/(zz@zz)
                                            for key,B in zip(MODELS,(V,bilinear(0,0),ridge,split,V if r['use_skew'] else ridge,rotation)):
                                                ka=score(c,d,B); kb=score(d,c,B)
                                                acc=.5+.25*np.mean(k[q]*np.sign(ka)+v[q]*np.sign(kb))
                                                rms=np.sqrt(np.mean(((ka-k[q])**2+(kb-v[q])**2)/2))
                                                if not np.isfinite([acc,rms]).all(): raise ValueError(f'Non-finite {key} refit')
                                                worst=max(worst,abs(acc-r[key]),abs(rms-r['rmse_'+key]))
                                                manual+=1
                                    if j+i==0 and n==12 and m==16:
                                        for q in (0,len(Y)-1):
                                            # Compare recorded split penalties with direct deletion.
                                            A=features(a,b)[:n]
                                            design_key=(a[:n].tobytes(),b[:n].tobytes())
                                            probe_designs.add(design_key)
                                            calibration_cases.add((design_key,y[q].tobytes()))
                                            vals=[loss(A,y[q],l1,l2) for l1,l2 in product(GRID,repeat=2)]
                                            params=list(product(GRID,repeat=2))[np.argmin(vals)]
                                            close(Y[q,9:11],params)
                                            kept+=1
        assert next(reader,None) is None
    print('All-row checks:',rows,'six-rule refits (model x condition):',manual,
          'direct split selections:',kept,'max discrepancy:',worst)
    print('Direct deletion: calibration cases',len(calibration_cases),'distinct probe designs',len(probe_designs))
    assert (rows,manual,kept)==(134400,4320,24) and worst<2.e-8
    assert len(calibration_cases)==kept and len(probe_designs)==4

if __name__=='__main__':
    tests=unittest.main(exit=False)
    if not tests.result.wasSuccessful(): raise SystemExit(1)
    saved()

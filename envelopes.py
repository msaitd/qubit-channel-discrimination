"""Independent deterministic and random checks for the sharp envelopes."""
from analyse import *

def endpoints(r,t):
    E=2*r*r+t*t
    K=r*crossmat(U[2])
    if t<np.sqrt(2)*r:
        lo=K+np.diag([t,-t,0])/np.sqrt(2)
    else:
        lo=np.outer([np.sqrt(max(0,E-4*r*r)),2*r,0],U[0])
    if t<=r: hi=K+np.diag([0,0,t])
    else:
        q=np.sqrt(E/3)
        p=np.sqrt(max(0,q*q-r*r))
        hi=K+np.diag([p,p,q])
    return lo,hi

SPECTRAL_TOL=1.e-12

def feasibility(s,r,tol=SPECTRAL_TOL):
    """s=descending nonnegative singular values, last dimension 3.
    Output: skew compatibility, general channel half-difference,
    and the stronger test for choosing the channels to be +/-M.
    """
    s=np.asarray(s,dtype=float)
    if (s.ndim==0 or s.shape[-1]!=3 or not np.isfinite(s).all()
            or np.any(s[...,2]<0) or np.any(s[...,0]<s[...,1]) or np.any(s[...,1]<s[...,2])
            or not np.isfinite(r) or r<0 or not np.isfinite(tol) or tol<0):
        raise ValueError('expected a descending nonnegative spectrum, r and tolerance')
    nuclear=s.sum(axis=-1)
    return (s[...,0]+s[...,1]>=2*r-tol,
            (s[...,0]<=1+tol)&(nuclear<=2+tol),
            nuclear<=1+tol)

def realise(s,r,tol=SPECTRAL_TOL):
    """Construct M in the e3 frame; allow round-off on x+y >= 2r only.

    At a tolerated deficit, preserve the spectrum and use the largest
    attainable skew entry (x+y)/2. This does not test channel feasibility.
    """
    s=np.asarray(s,dtype=float)
    if s.shape!=(3,) or not feasibility(s,r,tol)[0]:
        raise ValueError('incompatible spectrum')
    x,y,_=s
    if x==0:
        return np.zeros((3,3))
    b=min(1.,2*r/(x+y))
    a=np.sqrt(max(0.,(1-b)*(1+b)))
    return np.array([[a,-b,0],[b,a,0],[0,0,1.]])@np.diag(s)

def planar(M):
    # For rank <= 2 integrate only in the first quadrant; avoid a cusp
    # at a rank-one limit in a periodic rule sampled directly at its zeros.
    a,b,c=np.linalg.svd(M,compute_uv=False)
    assert c<1.e-12
    x,w=np.polynomial.legendre.leggauss(128)
    psi=(x+1)*np.pi/4
    return np.pi/8*(w@np.hypot(a*np.cos(psi),b*np.sin(psi)))

def count(r,t):
    lo,hi=endpoints(r,t)
    vals=[]
    for M in (lo,hi):
        np.testing.assert_allclose((M-M.T)/2,r*crossmat(U[2]),atol=1.e-12)
        np.testing.assert_allclose(np.linalg.norm((M+M.T)/2),t,atol=1.e-12)
        width=planar(M) if M is lo else widths(M,160)
        vals.extend([(width-r*np.pi/4)/4,
                     min(np.linalg.eigvalsh(choi(a*M))[0] for a in (1,-1))])
    return vals

def run():
    rng=np.random.default_rng(34981)
    rows=[]
    for r in (.2,.325):
        K=r*crossmat(U[2])
        for frac in sorted(set(np.arange(46)/20)|{np.sqrt(2)}):
            t=r*frac
            lo,hi=endpoints(r,t)
            ll,cl,lh,ch=count(r,t)
            if r==.2: assert min(cl,ch)>0
            Bs=rng.standard_normal((1000,3,3))
            Bs+=Bs.transpose(0,2,1).copy()
            Ms=K+t*Bs/np.linalg.norm(Bs,axis=(1,2),keepdims=True)
            L,H=[(np.linalg.svd(a,compute_uv=False)**2).cumsum() for a in (lo,hi)]
            sv=np.linalg.svd(Ms,compute_uv=False)
            s=np.square(sv).cumsum(1)
            ok,physical,strong=feasibility(sv,r)
            assert ok.all() and physical.all()
            E=2*r*r+t*t
            edge=np.linalg.svd(np.stack((lo,hi)),compute_uv=False)
            assert feasibility(edge,r)[1].all()
            np.testing.assert_allclose((1-edge.sum(1))/4,[cl,ch],rtol=0,atol=2e-14)
            # Strictly different tests: a physical contrast need not be a channel.
            assert np.max(sv.sum(1))<=edge[1].sum()+1.e-12
            assert np.max(s-L)<1.e-12 and np.max(H-s)<1.e-12
            assert np.max(abs(s[:,2]-(2*r*r+t*t)))<1.e-12
            if frac>=np.sqrt(2):
                direct=(np.sqrt(2*r*r+t*t)/2-r*np.pi/4)/4
                assert abs(direct-ll)<2e-13
                ll=direct
            if frac>=1: assert abs(lh-(np.sqrt((2*r*r+t*t)/3)-r*np.pi/4)/4)<1.e-12
            rows.append([r,frac,t,ll,lh,cl,ch,len(Bs),E,int(physical.sum()),int((~strong).sum())])
    write('envelopes.csv',['r','relative_t','t','minimum','maximum','choi_lower','choi_upper','draws','energy','physical','pm_failed'],rows)
    print('Physical contrasts:',sum(x[-2] for x in rows),'failed +/-M:',sum(x[-1] for x in rows),
          'negative upper:',sum(x[6]<-1e-12 for x in rows),'max E:',max(x[-3] for x in rows))
    print(len(rows)*1000,'matrices; minimum Choi eigenvalue at r=.2:',min(min(row[5:7]) for row in rows if row[0]==.2))

if __name__=='__main__': run()

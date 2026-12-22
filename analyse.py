"""Deterministic calculations and replicate-level analysis."""
from experiment import *
from collections import defaultdict

def average(R,z):
    # Integral from zero to one of sqrt(R^2(1-u^2)+z^2 u^2) du.
    R,z=abs(R),abs(z)
    if R==0: return z/2
    if R==z: return R
    d=np.sqrt(abs(R-z)*(R+z))
    f=np.arctan2(d,z) if R>z else np.arcsinh(d/R)
    return (z+R*R*f/d)/2

def exact(h,omega=ETA*SINE,cos=COS):
    """Oracle, best odd, and their independently evaluated nonnegative gap.

    For small d/r, rationalise R^2/D-r and use the Taylor expansion of
    phi-sin(phi)cos(phi), D^2=R^2-d^2, phi=atan2(d,D).
    The gap can be smaller than one unit in the last place of either accuracy.
    """
    r,d=abs(omega),abs(h)
    base=.5+np.pi*r/16
    if not d:
        return base,base,0.
    if r and d<=r/4 and abs(cos)<=1:
        y=d/r
        R=np.hypot(1.,y*cos)
        D=np.sqrt(1.-y*y*(1.-cos*cos))
        phi=np.arctan2(y,D)
        term=tail=2*phi**3/3
        for n in range(2,12):
            term*=-4*phi**2/((2*n)*(2*n+1))
            tail+=term
        correction=y*y*(R/(D*(R+D))+cos*cos/(R+1))
        gap=r*(np.pi*correction/16-R*R*tail/(8*D))
    else:
        gap=(average(np.hypot(r,d*cos),d)-np.pi*r/4)/4
    return base+gap,base,gap

def curvature(H,r):
    B,v,c=H[:2,:2],H[:2,2],H[2,2]
    return np.pi/(32*r)*((np.trace(B)**2+2*np.sum(B*B))/8+v@v+c*c)
def choi(M):
    P=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    return (np.eye(4)+sum(M[i,j]*np.kron(P[j].T,P[i]) for i,j in product(range(3),repeat=2)))/4

def widths(m,n=384):
    # Deterministic two-dimensional quadrature, after an SVD; put shortest
    # axis at pole. Use Gauss in polar angle, periodic azimuth.
    x,w=np.polynomial.legendre.leggauss(n)
    t=(x+1)*np.pi/4
    s0,s1,s2=np.linalg.svd(m,compute_uv=False)
    psi=2*np.pi*np.arange(160)/160
    d=(s0*np.cos(psi))**2+(s1*np.sin(psi))**2
    norms=np.sqrt(np.outer(np.sin(t)**2,d)+(s2*np.cos(t)[:,None])**2)
    return (norms.mean(1)*np.sin(t))@w*np.pi/4

def geometric():
    r=.325
    K=r*crossmat(U[2])
    mats=dict(axial=np.diag([0.,0.,1.]),transverse=np.diag([1.,-1.,0.])/np.sqrt(2),
              planar=np.diag([1.,1.,0.])/np.sqrt(2),
              mixed=(np.outer(U[0],U[2])+np.outer(U[2],U[0]))/np.sqrt(2))
    rows=[]
    for label,B in mats.items():
        C=curvature(B,r)
        for t in (.1,.05,.02,.01,.005,.002,.001,.0005):
            M=K+t*B
            cost=(widths(M)-r*np.pi/4)/4
            cp=min(np.linalg.eigvalsh(choi(a*M))[0] for a in (1,-1))
            assert cp>0
            rows.append([label,t,cp,t*t/9,cost,C,cost/t**2,cost/t**2/C])
    write('curvature.csv',['direction','t','min_choi','mse','loss','coefficient','loss_t2','ratio'],rows)

def summarise():
    groups=defaultdict(list)
    with (OUT/'replicates.csv').open() as f:
        reader=csv.reader(f)
        assert next(reader)==KEYS+METRICS
        for row in reader:
            seed,i,law,no,h,n,m=row[:7]
            groups[law,no,int(h),int(n),int(m)].append([int(seed),int(i),*map(float,row[7:])])
    assert len(groups)==336
    res=[]
    for key,v in sorted(groups.items()):
        arr=np.array(v)
        np.testing.assert_array_equal(arr[:,:2],list(product(SEEDS,range(REPS))))
        assert np.isfinite(arr).all()
        for cohort in (0,*SEEDS):
            z=arr[:,2:] if not cohort else arr[arr[:,0]==cohort,2:]
            mean=z.mean(0)
            se=z.std(0,ddof=1)/np.sqrt(len(z))
            cost,gap=z[:,METRICS.index('cost')],z[:,METRICS.index('gap')]
            if gap.mean()<=0: raise ValueError('undefined ratio of means')
            share=cost.mean()/gap.mean()
            share_se=np.std(cost-share*gap,ddof=1)/(np.sqrt(len(z))*gap.mean())
            res.append((*key,cohort,len(z),*mean,*se,share,share_se))
    write('summary.csv',['law','noise','h100','pairs','shots','stream','n',*METRICS,
                         *['se_'+m for m in METRICS],'structural_share','se_structural_share'],res)

    bounds=[]
    for n,m,stream in product(SIZES,SHOTS,(0,*SEEDS)):
        v=[r for r in res if r[:2]==('uniform','clean') and r[3:6]==(n,m,stream)]
        delta=7+METRICS.index('skew_ridge')
        sign_changes=[(a[2],b[2]) for a,b in zip(v,v[1:]) if (a[delta]>0)!=(b[delta]>0)]
        bounds.append([n,m,stream,len(sign_changes),str(sign_changes)])
    write('crossings.csv',['pairs','shots','stream','changes','brackets_h100'],bounds)
    curves=[]
    for h in range(31):
        a=np.array(groups['uniform','clean',h,64,128])[:,2:]
        b,s,c=exact(h/100)
        ci=METRICS.index('cost')
        si=METRICS.index('skew')
        vi=METRICS.index('cosine')
        conditional=.5+(s-.5)*a[:,vi]
        curves.append((h,b,s,c,a[:,ci].mean(),a[:,ci].std(ddof=1)/np.sqrt(len(a)),
                       conditional.mean(),(a[:,si]-conditional).mean(),
                       (a[:,si]-conditional).std(ddof=1)/np.sqrt(len(a))))
    write('oracle.csv',['h100','exact_bayes','exact_skew','exact_gap','sample_gap','se_gap',
                       'angle_prediction','sample_minus_angle','se_residual'],curves)
if __name__=='__main__':
    summarise()
    geometric()

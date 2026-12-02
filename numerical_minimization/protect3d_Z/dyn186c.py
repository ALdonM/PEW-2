"""part188 (dans dyn186c) : INIT=vac, WAVE=phase|amp (paquet gaussien WK, WEPS, WX0, WSIG vers +x), FINAL32=1 : test « iceberg dans la houle ».
part186c -- trempe chaude : bain de Langevin T(t) = TSTART / a^PT, expansion rad (a = sqrt(tau/TC0)), amplitude du vide RV(T) (r^2 = max(RMIN^2, 1 - T/TC)) ;
TC<=0 : amplitude fixe (témoin sans transition). V(phi) = mu^2 (rho^2 + r^4/(rho^2 + r^2 d2) - 2 r^2) : vide en rho = r, même courbure ; E2 -> r^2 E2(phi/r).
MODE=hot (bain si TSTART_H>0 ; sinon expansion seule, friction de Hubble 1.5/tau). Voir README_part186c.md.
part176 -- Protection de la charge de Hopf sur réseau (note de cadrage part175) : barrière d'admissibilité
P = EPSB * sum_{7 directions de Kuhn} B(cos theta), B = (c*-c)^2/c pour 0<c<c*, 0 sinon (BARRIER=1) ; témoin BARRIER=0.
Pas de biais (KW forcé à 0). Mesures : cos_min sur les arêtes de Kuhn, fraction d'arêtes sous c*, énergie de barrière,
minimum courant de cos entre deux mesures (contrôle du pas fini), degré exact, degré par blocs, amas.
part174 -- (v2 de part171) biais KW(t) = KW0/a pour t < T_OFF, coupé ensuite ; charge mesurée aussi par le degré EXACT (entier,
comptage des préimages, degre.py) à pleine résolution et après moyenne par blocs 2x2x2 (sépare les vrais nœuds des défauts à l'échelle de la maille).
part171 -- (dérivé de part166) Génération d'asymétrie nœuds/anti-nœuds : terme -KW * Q_H ajouté à l'énergie
(potentiel chimique de Hopf kappa*omega, Sakharov 2), chaos initial symétrique.
part166 -- Dynamique réelle d'un chaos d'ondes du modèle Z sur réseau 3D, avec expansion (ère de rayonnement)
ou friction constante, checkpoints et reprise (GitHub Actions, tranches < 6 h).
Coordonnées comobiles, a(t) = sqrt(t/t0), H = 1/(2t) (mode 'rad') ; mode 'none' : a = 1, gamma = G0.
  phi'' + 3H phi' = -(1/2) [ a^-2 dE2/dphi + a^-4 dE4/dphi + dEV/dphi ] / h^3
E2 = |grad Z|^2, E4 = Faddeev(n) (schéma anti-damier), EV = mu^2 (rho^2 + 1/(rho^2+d2) - 2)  (voir zlat.py).
Terme de Faddeev temporel omis [D]. Schéma : saut-de-mouton avec friction exacte exp(-3H dt).
usage : python dyn.py TAG   (paramètres par variables d'environnement)"""
import os, sys, json, time, numpy as np, jax, jax.numpy as jnp
from scipy import ndimage
from zlat import energy_density, random_field, make, fwd, nvec, cross

env = lambda k, d: type(d)(os.environ.get(k, d))
TAG = sys.argv[1]
N, h, mu, e0, xi0, seed = env('N', 64), env('H', 0.5), env('MU', 0.125), env('E0', 0.125), env('XI0', 4.0), env('SEED', 1)
MODE, G0, t0, dt, T_END = env('MODE', 'rad'), env('G0', 0.05), env('T0', 1.0), env('DT', 0.005), env('T_END', 200.0)
MEAS, SNAP, BUDGET = env('MEAS', 2.0), env('SNAP', 20.0), env('TIME_BUDGET', 18900.0)
INIT, WARM = env('INIT', 'chaos'), env('WARM', 0.2)
KW = 0.0
TC0, TH, PT, TSTART_H, TC, RMIN = env('TC0', 20.0), env('TH', 15.0), env('PT', 1.0), env('TSTART_H', 0.9), env('TC', 0.6), env('RMIN', 0.35)
BARRIER, EPSB, CSTAR = env('BARRIER', 0), env('EPSB', 0.5), env('CSTAR', 0.5)
KNOT_SIGN = env('KNOT_SIGN', 1)
CP = env('CP', 0.0)
KF = env('KF', 0.0)   # part200 : poids du terme de Faddeev temporel (inertie quartique) ; 0 = absent
NU = env('NU', 0.0)   # part201 : masse nu de Z2 (L1 sans jauge : L0 + 2 nu^2 |Z2|^2) ; 0 = absent
GRAD = env('GRAD', 0.0)   # part199 : pente de porteuse imposee rho_t(x)=1+GRAD*x (potentiel et eponge rappellent vers rho_t)
_xg = (np.arange(N) - N / 2 + 0.5) * h
GRADA = env('GRADA', 0.0)   # part217 : amplitude de fond a(x)=1+GRADA*x, champ Z'=Z/a (vide (1,0,0,0) partout) ; E2 et EV multiplies par a^2, E4 inchange (modele A de part216)
A0 = env('A0', 1.0)   # part240 : facteur uniforme du fond d'amplitude (test du decalage vers le rouge) : RT = A0 (1 + GRADA x) ; A0=1 : comportement inchange
RT = jnp.asarray(A0 * (1.0 + (GRAD if GRAD != 0.0 else GRADA) * _xg[:, None, None]), dtype=jnp.float32)   # (N,1,1) : axe x = axe 1 de phi
SPR0, SPRB, SPSIG = env('SPR0', 0.0), env('SPRB', 0.0), env('SPSIG', 0.3)   # part193 : éponge sphérique (rayon d'entrée SPR0, rayon de la boîte sphérique SPRB, taux max SPSIG) : amortit la vitesse et ramène phi vers le vide (kw,0,0,0)
KT = env('KT', 1.0)
NITER = int(env('NITER', 1))   # part231 : iterations du point fixe sur la vitesse dans kdk (1 = ancien schema, ordre 1 si KF != 0)
KTA = env('KTA', 0.0)   # part225 : poids cinetique local w(x)=a(x)^(-2*KTA) (horloge locale) ; 0 = absent, +1 : cinetique/a^2, -1 : cinetique*a^2
_ktf = os.environ.get('KTMAP', '')
if _ktf: KT = jnp.asarray(np.load(_ktf).astype(np.float32))   # part198 : KT(x) fixe, tabule (vitesse des ondes ralentie davantage dans le noeud)   # part195 : poids du terme cinétique ½·KT·|∂ₜφ|² (vitesse des ondes c² ∝ 1/KT)
WV = env('WV', 1.0)   # part194 : poids du potentiel V (1 = part191/192/193)
WR, WA = env('WR', 1.0), env('WA', 1.0)   # part192 : raideur radiale (porteuse) et angulaire (noeud) du terme E2, coefficients absolus (1,1 = part191)
KW0, MEANC = env('KW0', 0.0), env('MEANC', 0)   # part191 : amplitude globale de la porteuse imposée (KW0) ; MEANC=1 : amplitude moyenne rappelée à kw à chaque pas (zéro mode global)
CHECK = env('CHECK', 10)
NOEUDS = env('NOEUDS', 0)
EINJ, INIT_FILE = env('EINJ', 0.0), env('INIT_FILE', '')
NB = env('NB', N)   # part180b : réseau de base du fichier d'entrée et du tirage du bruit (NB < N : interpolation spectrale, même champ physique à h/2)
def pad_fourier(F, M):
    """F : spectre (4,n,n,n) d'un champ réel sur un réseau n^3 ; renvoie le champ réel sur le réseau M^3 (même champ continu, mode de Nyquist supprimé)."""
    n = F.shape[1]; G = np.zeros((4, M, M, M), dtype=complex)
    i = np.array([k for k in range(n) if k != n // 2]); j = np.where(i < n // 2, i, i + (M - n))
    G[:, j[:, None, None], j[None, :, None], j[None, None, :]] = F[:, i[:, None, None], i[None, :, None], i[None, None, :]]
    return np.fft.ifftn(G, axes=(1, 2, 3)).real * (M / n)**3   # part180 : énergie cinétique injectée une fois à t0+TON (spectre filtré |k|<=KC), état initial lu dans un fichier .npy (INIT=file)
KC, G0R = env('KC', 0.0), env('G0R', G0)   # KC : coupure spectrale du bruit (0 = aucun filtre) ; G0R : friction pendant la pré-relaxation (t < t0 + TON)
if KC > 0:
    _k = 2 * np.pi * np.fft.fftfreq(N, h); _kr = 2 * np.pi * np.fft.rfftfreq(N, h)
    KMASK = jnp.asarray((_k[:, None, None]**2 + _k[None, :, None]**2 + _kr[None, None, :]**2) <= KC**2)
    print('filtre du bruit : fraction de modes conservés', float(np.mean(np.asarray(KMASK))), flush=True)
TSTART, TQ, THOLD, TON = env('TSTART', 0.0), env('TQ', 0.0), env('THOLD', 5.0), env('TON', 0.0)   # bruit de Langevin (MODE lang)
def T_of(t):
    if MODE == 'hot': return TSTART_H / a_of(t)**PT
    if MODE != 'lang' or t < t0 + TON: return 0.0
    if TQ <= 0: return TSTART
    if t < t0 + TON + THOLD: return TSTART
    if env('TLAW', 'lin') == 'exp':
        T = TSTART * np.exp(-(t - t0 - TON - THOLD) / TQ)
        return T if T > 0.003 else 0.0
    return TSTART * max(0.0, 1.0 - (t - t0 - TON - THOLD) / TQ)
T_OFF = env('T_OFF', 20.0)
from degre import degree, compte_noeuds   # potentiel chimique de Hopf (kappa * omega) en unités du modèle   # INIT = chaos | knot_in_chaos ; WARM : durée à dt/5 au départ
d2, cF = 1e-3, 1.0 / (2 * e0**2)

def Qlat(phi):
    z = phi / jnp.sqrt(jnp.sum(phi**2, axis=0))
    cen = lambda f, a: (jnp.roll(f, -1, a) - jnp.roll(f, 1, a)) / (2 * h)
    M = jnp.moveaxis(jnp.stack([z] + [cen(z, a) for a in (1, 2, 3)]), (0, 1), (-2, -1))
    return h**3 * jnp.sum(jnp.linalg.det(M)) / (2 * np.pi**2)

DIRS = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]
def shift(f, d):
    for ax, s in enumerate(d):
        if s: f = jnp.roll(f, -s, 1 + ax)
    return f
def coss(phi):
    u = phi / jnp.sqrt(jnp.sum(phi**2, axis=0))
    return jnp.stack([jnp.sum(u * shift(u, d), axis=0) for d in DIRS])
def Pbar(phi):
    c = coss(phi)
    cc = jnp.clip(c, 1e-6, CSTAR)
    return EPSB * jnp.sum(jnp.where(c < CSTAR, (CSTAR - cc)**2 / cc, 0.0))
cosmin_j = jax.jit(lambda phi: jnp.min(coss(phi)))

def split_g(pp, g):
    # E2 = WR * (grad rho')^2 + WA * (reste angulaire) ; pp = phi/kw
    if WR == 1.0 and WA == 1.0: return g
    rp = jnp.sqrt(jnp.sum(pp**2, axis=0)); gr = sum(fwd(rp, ax, h)**2 for ax in (0, 1, 2))
    return WR * gr + WA * (g - gr)

def Ew(phi, w2, w4, kw):
    g, f, p = energy_density(phi / kw, h, mu, cF, d2); g = split_g(phi / kw, g)
    if GRAD != 0.0:
        r2 = jnp.sum((phi / kw)**2, axis=0) / RT**2; p = mu**2 * (r2 + 1.0 / (r2 + d2) - 2.0)   # part199 : le minimum du potentiel suit rho_t(x)
    if CP: g = g * (jnp.sum((phi / kw)**2, axis=0))**CP   # part189 : vitesse de phase locale c^2 = (rho/rho_vac)^(2 CP), E2 -> rho^(2CP) |grad Z|^2 (CP=1 : C_local = C0 rho/rho_vac)
    if GRADA != 0.0 or A0 != 1.0: g = g * RT**2; p = p * RT**2   # part217 (CP=0 et GRAD=0 requis) ; part240 : aussi pour un fond uniforme A0 != 1
    mz2 = 2.0 * NU**2 * (phi[2]**2 + phi[3]**2) if NU != 0.0 else 0.0   # part201 : masse 2 nu^2 |Z2|^2 (L1), en absolu, independante du milieu (decision de Michel du 22/11)
    return h**3 * jnp.sum(w2 * kw**2 * g + w4 * f + WV * kw**2 * p + mz2) + (Pbar(phi) if BARRIER else 0.0)
gEw = jax.grad(Ew)

if SPR0 > 0:
    _x = (np.arange(N) - N / 2 + 0.5) * h
    _r = np.sqrt(_x[:, None, None]**2 + _x[None, :, None]**2 + _x[None, None, :]**2)
    SIG = jnp.asarray(SPSIG * np.clip((_r - SPR0) / (SPRB - SPR0), 0.0, 1.0)**2 + 50.0 * (_r > SPRB), dtype=jnp.float32)   # hors de la sphère : absorption forte

def kick(v, damp, T, key, dampb):
    amp = jnp.sqrt(jnp.maximum((1.0 - dampb**2) * T, 0.0) / (2.0 * h**3))
    n = jax.random.normal(key, v.shape, dtype=v.dtype)
    if KC > 0:
        n = jnp.fft.irfftn(jnp.fft.rfftn(n, axes=(1, 2, 3)) * KMASK[None], s=n.shape[1:], axes=(1, 2, 3)).astype(v.dtype)
    return v * damp + amp * n


def _qvecs(phi):
    # F0i = n . (dn x D_i n) = q_i . v avec q_i = J^T (D_i n x n) ; moyenne avant/arriere (6 vecteurs), J = dn/dphi
    n = nvec(phi); _, vjp = jax.vjp(nvec, phi); out = []
    for ax in (1, 2, 3):
        Df = fwd(n, ax, h); Db = (n - jnp.roll(n, 1, axis=ax)) / h
        for D in (Df, Db): out.append(vjp(cross(D, n))[0])
    return out
def _MGv(phi, v): return (KF * cF / 2) * sum(q * jnp.sum(q * v, axis=0) for q in _qvecs(phi))
def _KFs(phi, v): return 0.25 * KF * cF * sum(jnp.sum(jnp.sum(q * v, axis=0)**2) for q in _qvecs(phi))
def _KFsw(phi, v):   # part231 : meme somme que _KFs mais ponderee par w(x)=RT^(-2 KTA) : grad_phi(y) de sum_x w(x) (q.v)^2 (q depend de phi aux voisins), a diviser ensuite par w(y)
    return 0.25 * KF * cF * sum(jnp.sum(RT**(-2.0 * KTA) * jnp.sum(q * v, axis=0)**2) for q in _qvecs(phi))
def _Mmat(phi):
    qs = _qvecs(phi); M = (KF * cF / 2) * sum(q[:, None] * q[None, :] for q in qs)
    return M + (KT * jnp.eye(4, dtype=M.dtype)[:, :, None, None, None])
def acc_full(phi, v, a_new, kw):
    g = gEw(phi, a_new**-2, a_new**-4, kw) / h**3
    if KTA != 0.0: g = g * RT**(2 * KTA)
    if KF == 0.0: return -0.5 * g / KT
    t1 = jax.grad(_KFs, 0)(phi, v) if (KTA == 0.0 or env('T1OLD', 0)) else jax.grad(_KFsw, 0)(phi, v) * RT**(2.0 * KTA)   # part231 : correctif t1 (audit 29/11) ; T1OLD=1 retrouve l'ancien code (faux pour KF!=0 et KTA!=0)
    t2 = jax.jvp(lambda p: _MGv(p, v), (phi,), (v,))[1]
    rhs = t1 - t2 - 0.5 * g
    M = jnp.moveaxis(_Mmat(phi), (0, 1), (-2, -1)); r = jnp.moveaxis(rhs, 0, -1)[..., None]
    return jnp.moveaxis(jnp.linalg.solve(M, r)[..., 0], -1, 0)
def hcons(phi, v, a, kw):   # part231 : hamiltonien conserve h^3 sum w(x) vMv + E_w (E2,EV ponderes a^2, E4, masse Z2), w=RT^(-2 KTA) ; hors eponge/bain ; E_w avec les poids a^-2, a^-4 du mode
    w = RT**(-2.0 * KTA) if KTA != 0.0 else 1.0
    kin = jnp.sum(w * KT * v**2) + (2.0 * _KFsw(phi, v) if KF != 0.0 else 0.0)
    return kin * h**3 + Ew(phi, a**-2, a**-4, kw)
def kin_total(phi, v):   # vT M v (convention |phidot|^2 - E)
    return jnp.sum(KT * v**2) + 2 * _KFs(phi, v) if KF != 0.0 else jnp.sum(KT * v**2)

@jax.jit
def kdk(phi, v, acc, a_new, damp, dt, kw, T, key, dampb):
    # saut-de-mouton (une seule évaluation du gradient par pas) avec friction exacte exp(-3H dt/2) de part et d'autre
    k1, k2 = jax.random.split(key)
    v = kick(v, damp, T, k1, dampb) + 0.5 * dt * acc
    phi = phi + dt * v
    vh = v   # part231 : vitesse de demi-pas ; NITER>1 : point fixe v_new = vh + dt/2 acc(phi, v_new) (restaure l'ordre 2 quand KF != 0)
    acc = acc_full(phi, v, a_new, kw)
    for _ in range(NITER - 1): acc = acc_full(phi, vh + 0.5 * dt * acc, a_new, kw)
    v = kick(v + 0.5 * dt * acc, damp, T, k2, dampb)
    return phi, v, acc

acc_of = jax.jit(lambda phi, a, kw: acc_full(phi, jnp.zeros_like(phi), a, kw))

_, _, parts, qd = make(h, mu, cF, d2)
TREL, TCOMP, TBACK, AMIN, G0C = env('TREL', 30.0), env('TCOMP', 40.0), env('TBACK', 3.0), env('AMIN', 0.5), env('G0C', 0.02)
def _sm(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def tau_of(t): return TC0 + max(0.0, t - TH)
def a_of(t):
    if MODE == 'hot': return float(np.sqrt(tau_of(t) / TC0))
    if MODE == 'cycle':
        s1 = _sm((t - TREL) / TCOMP); s2 = _sm((t - TREL - TCOMP) / TBACK)
        return 1.0 - (1.0 - AMIN) * s1 + (1.0 - AMIN) * s2
    return np.sqrt(t / t0) if MODE == 'rad' else 1.0
def gam(t):
    if MODE == 'hot': return G0 + 1.5 / tau_of(t)
    if MODE == 'cycle': return G0R if t < TREL else (G0C if t < TREL + TCOMP else 0.0)
    return 1.5 / t if MODE == 'rad' else (G0R if t < t0 + TON else G0)  # 'lang' et 'none' : friction constante G0 (G0R pendant la pré-relaxation)

ck, stf, hist = f"ck_{TAG}.npz", f"{TAG}_state.json", f"{TAG}_history.jsonl"
if os.path.exists(ck):
    z = np.load(ck); phi, v, t = jnp.array(z['phi']), jnp.array(z['v']), float(z['t'])
    print("reprise à t =", t, flush=True)
    if env('SPREF', 0.0) > 0:   # part228 : PHIREF (cible de l'eponge) doit rester le champ de DEPART, pas le champ du checkpoint ; meme traitement que ci-dessous (INIT=file, NB=N, ALIGN=0 requis)
        assert INIT == 'file' and NB == N and env('ALIGN', 0.0) == 0, "reprise SPREF : seul INIT=file, NB=N, ALIGN=0 est gere"
        PHIREF = jnp.array(((np.load(INIT_FILE).astype(np.float64) * KW0) if KW0 > 0 else np.load(INIT_FILE).astype(np.float64)).astype(np.float32))
        print("PHIREF recharge depuis", INIT_FILE, flush=True)
else:
    phi = random_field(N, h, xi0, env('RMS', 1.0), seed).astype(np.float64)
    if env('NORM', 0): phi = phi / np.sqrt((phi**2).sum(0))   # part186c : amplitude du vide partout, seule la direction n est aléatoire (départ à la Kibble)
    if INIT == 'file':
        phi = np.load(INIT_FILE).astype(np.float64)
        ALIGN = env('ALIGN', 0.0)   # part223 : rotation globale U(2) alignant le champ lointain (r>ALIGN) sur le vide (1,0,0,0) ; symetrie exacte (nu=0), ne change pas l'energie
        if ALIGN > 0:
            _x = (np.arange(N) - N / 2 + 0.5) * h; _R = np.sqrt(_x[:, None, None]**2 + _x[None, :, None]**2 + _x[None, None, :]**2); _m = _R > ALIGN
            mv = np.array([phi[i][_m].mean() for i in range(4)]); m1 = mv[0] + 1j*mv[1]; m2 = mv[2] + 1j*mv[3]; nm = np.sqrt(abs(m1)**2 + abs(m2)**2)
            print('ALIGN champ lointain avant', mv, 'ecart rms au vide', float(np.sqrt(((phi - np.array([1.0, 0, 0, 0])[:, None, None, None])**2)[:, _m].mean())), flush=True)
            Z1 = phi[0] + 1j*phi[1]; Z2 = phi[2] + 1j*phi[3]
            Z1n = (np.conj(m1) * Z1 + np.conj(m2) * Z2) / nm; Z2n = (-m2 * Z1 + m1 * Z2) / nm
            phi = np.stack([Z1n.real, Z1n.imag, Z2n.real, Z2n.imag])
            print('ALIGN apres', [float(phi[i][_m].mean()) for i in range(4)], 'ecart rms au vide', float(np.sqrt(((phi - np.array([1.0, 0, 0, 0])[:, None, None, None])**2)[:, _m].mean())), flush=True)
        if NB != N: phi = pad_fourier(np.fft.fftn(phi, axes=(1, 2, 3)), N)
        if KW0 > 0: phi = phi * KW0   # part191 : champ de départ à l'amplitude de vide KW0
    if INIT == 'knot':
        from zlat import hopfion
        phi = hopfion(N, h, env('RK', 6.0)).astype(np.float64)
        if KNOT_SIGN < 0: phi = phi * np.array([1, -1, -1, -1])[:, None, None, None]
    if INIT == 'knots':
        from zlat import hopfion
        NK = env('NK', 2); RK = env('RK', 4.5); Lb = N * h; ctr = [(-Lb/4, -Lb/4, 0), (Lb/4, Lb/4, 0), (-Lb/4, Lb/4, 0), (Lb/4, -Lb/4, 0)][:NK]
        phi = None
        for c in ctr:
            b_ = hopfion(N, h, RK, c).astype(np.float64)
            if phi is None: phi = b_
            else:
                a0, a1, a2, a3 = phi; b0, b1, b2, b3 = b_
                phi = np.stack([a0*b0-a1*b1-a2*b2-a3*b3, a0*b1+a1*b0+a2*b3-a3*b2, a0*b2-a1*b3+a2*b0+a3*b1, a0*b3+a1*b2-a2*b1+a3*b0])
    if INIT == 'knot_in_chaos':   # produit de quaternions : degré du nœud (|Q| = 1) + degré du chaos
        from zlat import hopfion
        a_, b_ = hopfion(N, h, 6.0).astype(np.float64), phi
        if KNOT_SIGN < 0: a_ = a_ * np.array([1, -1, -1, -1])[:, None, None, None]
        a0, a1, a2, a3 = a_; b0, b1, b2, b3 = b_
        phi = np.stack([a0*b0-a1*b1-a2*b2-a3*b3, a0*b1+a1*b0+a2*b3-a3*b2, a0*b2-a1*b3+a2*b0+a3*b1, a0*b3+a1*b2-a2*b1+a3*b0])
    if INIT == 'vac': phi = np.zeros((4, N, N, N)); phi[0] = KW0 if KW0 > 0 else 1.0   # part188 : vide uniforme (témoin sans nœud)
    v0 = np.zeros((4, N, N, N))
    V0ROT = env('V0ROT', 0.0)   # part221 : rotation interne de phase de Z2 a la frequence V0ROT : v0 = omega * (0,0,-phi3,phi2)
    if V0ROT != 0.0: v0 = V0ROT * np.stack([0 * phi[0], 0 * phi[1], -phi[3], phi[2]])
    OMG = env('OMG', 0.0)   # part244 : rotation de phase globale du fond (Z -> e^{i chi} Z, invisible a n), vitesse de rotation Om(x) = OMG (1 + GOMG x) ; OMGS=1 : champ mis a l'amplitude d'equilibre centrifuge rho_eq(Om), KT Om^2 = mu^2 (1 - 1/(rho^2+d2)^2)  (convention L = KT|phidot|^2 - E)
    if OMG != 0.0:
        _xo = (np.arange(N) - N / 2 + 0.5) * h; Om = OMG * (1.0 + env('GOMG', 0.0) * _xo[:, None, None] * np.ones((1, N, N)) + env('OMGSIN', 0.0) * np.sin(2 * np.pi * _xo / (N * h))[:, None, None] * np.ones((1, N, N)))   # OMGSIN : houle periodique sin(2 pi x/L) (pas de couture, noeud au passage a zero)
        if env('OMGS', 0.0) > 0: phi = phi * np.sqrt(np.maximum((1.0 - env('KT', 1.0) * Om**2 / mu**2)**-0.5 - d2, 1e-6))[None]
        v0 = v0 + Om[None] * np.stack([-phi[1], phi[0], -phi[3], phi[2]])
    WAVE = env('WAVE', '')   # part188 : paquet d'ondes 'phase' (Goldstone U(1), sans masse, Z -> e^{i chi} Z) ou 'amp' (mode d'amplitude, massif) vers +x
    if WAVE:
        WK, WEPS, WX0, WSIG = env('WK', 1.0), env('WEPS', 0.1), env('WX0', -10.0), env('WSIG', 3.0)
        xs = (np.arange(N) - N / 2 + 0.5) * h; X = xs[:, None, None] * np.ones((1, N, N)); u = X - WX0
        om = env('WC', 1.0) * WK if WAVE == 'phase' else float(np.sqrt(WK**2 + 4 * mu**2)); vg = env('WC', 1.0) if WAVE == 'phase' else WK / om
        env_ = np.exp(-u**2 / (2 * WSIG**2)); dl = WEPS * env_ * np.cos(WK * u)
        dld = WEPS * (om * env_ * np.sin(WK * u) + vg * (u / WSIG**2) * env_ * np.cos(WK * u))   # d(dl)/dt pour un paquet allant vers +x
        if WAVE == 'phase':
            c_, s_ = np.cos(dl), np.sin(dl); a_, b_, c2, d_ = phi
            phi = np.stack([a_ * c_ - b_ * s_, a_ * s_ + b_ * c_, c2 * c_ - d_ * s_, c2 * s_ + d_ * c_])
            v0 = dld * np.stack([-phi[1], phi[0], -phi[3], phi[2]])
        else:
            v0 = dld * phi; phi = phi * (1 + dl)
        print('paquet', WAVE, 'k', WK, 'omega', om, 'vg', vg, 'eps', WEPS, flush=True)
    phi = jnp.array(phi.astype(np.float32)); v = jnp.array(v0.astype(np.float32)); t = t0
    PHIREF = phi   # part224 : champ de depart, cible de l'eponge si SPREF=1
    json.dump(dict(N=N, h=h, mu=mu, e0=e0, xi0=xi0, seed=seed, MODE=MODE, G0=G0, t0=t0, dt=dt, INIT=INIT, T_END=T_END, TSTART=TSTART, TQ=TQ, THOLD=THOLD, TON=TON, KC=KC, G0R=G0R, BARRIER=BARRIER, EPSB=EPSB, CSTAR=CSTAR, KNOT_SIGN=KNOT_SIGN, EINJ=EINJ, INIT_FILE=INIT_FILE, NB=NB, GRADA=GRADA, KF=KF, KT=KT, SPR0=SPR0, SPRB=SPRB, SPSIG=SPSIG, NU=NU, A0=A0, V0ROT=V0ROT, OMG=env('OMG', 0.0), GOMG=env('GOMG', 0.0), OMGS=env('OMGS', 0.0), OMGSIN=env('OMGSIN', 0.0), ALIGN=env('ALIGN', 0.0), SPREF=env('SPREF', 0.0), KTA=KTA, NITER=NITER, T1OLD=env('T1OLD', 0), MEASP=env('MEASP', 0.0), RF=env('RF', 12.0)), open(f"{TAG}_params.json", "w"))

PROJ = list(np.load(f"{TAG}_proj.npy")) if os.path.exists(f"{TAG}_proj.npy") else []   # part181 : projection de la densité d'énergie sur le plan xy à chaque mesure (float16)
def measure(phi, v, t):
    a = a_of(t); rv = kw_of(t); q = np.array(qd(phi)) * h**3
    r = np.sqrt(np.array(jnp.sum(phi**2, 0))); zz = np.array(phi) / r
    g, f, p = energy_density(phi / rv, h, mu, cF, d2); g = split_g(phi / rv, g); g, p = g * rv**2, p * rv**2 * WV
    if CP: g = g * np.array(jnp.sum((phi / rv)**2, axis=0))**CP   # part191 : l'énergie mesurée contient le poids rho^(2CP) (absent des historiques part189/190)
    f4 = np.array(f); sf = f4.sum() + 1e-30; X4 = _xg[:, None, None]; x4 = float((f4 * X4).sum() / sf); y4 = float((f4 * _xg[None, :, None]).sum() / sf); z4 = float((f4 * _xg[None, None, :]).sum() / sf)   # part199 : centre de la densite de Faddeev (nulle dans la porteuse)
    _mA = (_xg < 0)[:, None, None]; x4a = float((f4 * X4 * _mA).sum() / ((f4 * _mA).sum() + 1e-30)); x4b = float((f4 * X4 * (~_mA)).sum() / ((f4 * (~_mA)).sum() + 1e-30))   # part237 : centre de la densite de Faddeev par demi-espace x<0 / x>0 (paire de noeuds ; ajout de mesure seulement)
    E = np.array([float(jnp.sum(g)) * h**3, float(jnp.sum(f)) * h**3, float(jnp.sum(p)) * h**3])
    e = np.array(g / a**2 + f / a**4 + p) * h**3
    es = ndimage.gaussian_filter(e, 2, mode='wrap')
    PROJ.append(e.sum(2).astype(np.float16)); np.save(f"{TAG}_proj.npy", np.array(PROJ))
    lab, nl = ndimage.label(es > 5 * es.mean(), structure=np.ones((3, 3, 3)))
    El = ndimage.sum(e, lab, np.arange(1, nl + 1)) if nl else np.array([])
    Ql = ndimage.sum(q, lab, np.arange(1, nl + 1)) if nl else np.array([])
    o = np.argsort(-El)[:8] if nl else []
    com = ndimage.center_of_mass(e, lab, [int(i) + 1 for i in o]) if nl else []   # part181 : centres des amas (mailles)
    dr = r / rv - 1.0; Fk = np.abs(np.fft.fftn(dr))**2 / dr.size**2; P0 = float(Fk.flat[0]); Pk = float(Fk.sum() - P0)
    kx = np.fft.fftfreq(N, h) * 2 * np.pi; K = np.sqrt(kx[:, None, None]**2 + kx[None, :, None]**2 + kx[None, None, :]**2)
    kb = np.array([0.0, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 100.0]); spec = [float(Fk[(K > kb[i]) & (K <= kb[i+1])].sum()) for i in range(len(kb) - 1)]
    cc = coss(phi); cmin = jnp.min(cc)
    zm = zz.reshape(4, -1).mean(1); zm = zm / (np.linalg.norm(zm) + 1e-30)
    core = int((np.einsum('a...,a->...', zz, zm) < 0).sum())
    Pxt = Pxl = Fxt = Fxl = Fkin = 0.0; extra = {}
    if GRADA != 0.0 or env('MEASP', 0.0) > 0:   # part225 : impulsion de Noether Px = -h^3 sum(pi . d_x phi), pi = 2(KT v + MGv) ; force explicite du gradient = -dE/dx|_phi + w'(x) vMv
        pvac = mu**2 * (1.0 / (1.0 + d2) - 1.0)
        pi_ = 2.0 * (KT * v + _MGv(phi, v)) * (RT**(-2.0 * KTA) if KTA != 0.0 else 1.0); dxp = (jnp.roll(phi, -1, axis=1) - jnp.roll(phi, 1, axis=1)) / (2 * h)
        Pd = -np.array(jnp.sum(pi_ * dxp, axis=0), dtype=np.float64) * h**3
        RTn = np.array(RT, dtype=np.float64)
        gd = np.array(g, dtype=np.float64); pd_ = np.array(p, dtype=np.float64)   # densites NON ponderees par RT^2 dans measure
        Fd = -2.0 * RTn * GRADA * (gd + pd_ - pvac) * h**3   # E2,EV de densite RT^2 (g+p-pvac) : d/dx explicite = 2 RT GRADA (g+p-pvac)
        if KTA != 0.0:
            kd = KT * np.array(jnp.sum(v**2, axis=0), dtype=np.float64) + 0.5 * KF * cF * np.array(sum(jnp.sum(q * v, axis=0)**2 for q in _qvecs(phi)), dtype=np.float64)
            Fk_ = (-2.0 * KTA * GRADA * RTn**(-2.0 * KTA - 1.0)) * kd * h**3; Fkin = float(Fk_.sum()); Fd = Fd + Fk_
        _X, _Y, _Z = np.meshgrid(np.array(_xg) - x4, np.array(_xg) - y4, np.array(_xg) - z4, indexing='ij'); _loc = (_X**2 + _Y**2 + _Z**2) < env('RF', 12.0)**2
        Pxt, Pxl, Fxt, Fxl = float(Pd.sum()), float(Pd[_loc].sum()), float(Fd.sum()), float(Fd[_loc].sum())
        # part231 : impulsion de Noether selon y et z (total et local r<RF), centre de la densite d'energie locale (E2,EV ponderes RT^2 + E4, vide retire) dans r<RF autour de x4, et hamiltonien conserve
        for _nm, _ax in (('y', 2), ('z', 3)):
            _dp = (jnp.roll(phi, -1, axis=_ax) - jnp.roll(phi, 1, axis=_ax)) / (2 * h)
            _P = -np.array(jnp.sum(pi_ * _dp, axis=0), dtype=np.float64) * h**3
            extra['P' + _nm + '_tot'], extra['P' + _nm + '_loc'] = float(_P.sum()), float(_P[_loc].sum())
        _xx = np.array(_xg)[:, None, None]; _yy = np.array(_xg)[None, :, None]; _zz = np.array(_xg)[None, None, :]
        _ed = (RTn**2 * (gd + pd_ - pvac) + np.array(f, dtype=np.float64)) * h**3 * _loc; _se = float(_ed.sum()) + 1e-30
        extra['xe'], extra['ye'], extra['ze'], extra['E_loc'] = float((_ed * _xx).sum() / _se), float((_ed * _yy).sum() / _se), float((_ed * _zz).sum() / _se), _se
        extra['Hcons'] = float(hcons(phi, v, a, rv))
        # part232 : tenseur d'inertie (moments d'ordre 2, normalises) de la densite d'energie locale _ed autour de son centre (xe,ye,ze), dans r<RF : [xx,yy,zz,xy,xz,yz]
        _dX, _dY, _dZ = _xx - extra['xe'], _yy - extra['ye'], _zz - extra['ze']
        extra['Iner'] = [float((_ed * _dX * _dX).sum() / _se), float((_ed * _dY * _dY).sum() / _se), float((_ed * _dZ * _dZ).sum() / _se),
                         float((_ed * _dX * _dY).sum() / _se), float((_ed * _dX * _dZ).sum() / _se), float((_ed * _dY * _dZ).sum() / _se)]
    return dict(**extra, Fx_kin=Fkin, Px_tot=Pxt, Px_loc=Pxl, Fx_tot=Fxt, Fx_loc=Fxl, P0=P0, Pk=Pk, spec=spec, rho_mean=round(float(r.mean()) / rv, 4), rv=round(rv, 4), tau=round(tau_of(t), 2), t=round(t, 3), a=round(a, 4), Ek=round(float(jnp.sum(v**2)) * h**3, 2), Ekm=round(float(kin_total(phi, v)) * h**3, 2),
                E2=round(E[0] / a**2, 2), E4=round(E[1] / a**4, 2), EV=round(E[2], 2),
                Q=round(float(q.sum()), 3), Qabs=round(float(np.abs(q).sum()), 3),
                rho_min=round(float(r.min()) / rv, 3), rho_med=round(float(np.median(r)) / rv, 3),
                order=round(float(np.linalg.norm(zz.reshape(4, -1).mean(1))), 4),
                clusters=[[round(float(El[i]), 1), round(float(Ql[i]), 2)] for i in o],
                x4=round(x4, 4), y4=round(y4, 4), z4=round(z4, 4), x4a=round(x4a, 4), x4b=round(x4b, 4),
                centres=[[round(float(c) * h, 2) for c in cm] for cm in com],
                deg=degree(np.array(phi, dtype=np.float64)),
                deg_bloc=degree(np.array(phi, dtype=np.float64).reshape(4, N//2, 2, N//2, 2, N//2, 2).mean((2, 4, 6))),
                noeuds=compte_noeuds(np.array(phi, dtype=np.float64)) if NOEUDS else None,
                T=round(T_of(t), 4), core=core, cos_min=round(float(cmin), 4), frac_below=round(float(jnp.mean(cc < CSTAR)), 5),
                cos_min_run=round(float(RUNMIN[0]), 4),
                Ebar=round(float(Pbar(phi)), 3), EN=round(float(2 * NU**2 * jnp.sum(phi[2]**2 + phi[3]**2)) * h**3, 3),   # part201 : energie de masse 2 nu^2 |Z2|^2 (incluse dans Etot ; 0 si NU=0)
                Etot=round(float(jnp.sum(v**2)) * h**3 + E[0]/a**2 + E[1]/a**4 + E[2] + float(2 * NU**2 * jnp.sum(phi[2]**2 + phi[3]**2)) * h**3 + float(Pbar(phi) if BARRIER else 0.0), 3))

def kw_of(t):
    if KW0 > 0: return KW0
    if MODE != 'hot' or TC <= 0: return 1.0
    return float(np.sqrt(max(RMIN**2, 1.0 - T_of(t) / TC)))
RUNMIN = [2.0]
nstep_g = [int(round((t - t0) / dt * 1.0))]   # reproductible à la reprise (approximatif : la graine du bruit en dépend)
acc = acc_of(phi, a_of(t), kw_of(t))
injected = (EINJ <= 0) or (t > t0 + TON + 1e-6)
w0 = time.time(); next_meas = t; next_snap = (np.floor(t / SNAP) + 1) * SNAP; finished = False
with open(hist, "a") as H_:
    while True:
        if t >= next_meas - 1e-9:
            m = measure(phi, v, t); m['wall'] = round(time.time() - w0)
            H_.write(json.dumps(m, default=float) + "\n"); H_.flush(); print(json.dumps(m, default=float), flush=True)
            RUNMIN[0] = 2.0
            if not np.isfinite(m['E2']): print("DIVERGENCE"); break
            next_meas += MEAS
        if t >= next_snap - 1e-9:
            np.save(f"snap_{TAG}_t{int(round(t)):04d}.npy", np.array(phi, dtype=np.float16)); next_snap += SNAP
        if t >= T_END: finished = True; break
        if time.time() - w0 > BUDGET: break
        if not injected and t >= t0 + TON - 1e-9:
            if NB != N:
                hb = h * N / NB
                nb = np.asarray(jax.random.normal(jax.random.PRNGKey(20_000 + seed), (4, NB, NB, NB), dtype=jnp.float32), dtype=np.float64)
                kb = 2 * np.pi * np.fft.fftfreq(NB, hb)
                Fb = np.fft.fftn(nb, axes=(1, 2, 3))
                if KC > 0: Fb = Fb * ((kb[:, None, None]**2 + kb[None, :, None]**2 + kb[None, None, :]**2) <= KC**2)[None]
                nb = np.fft.ifftn(Fb, axes=(1, 2, 3)).real
                nb *= np.sqrt(EINJ / (np.sum(nb**2) * hb**3))
                nj = jnp.asarray(pad_fourier(np.fft.fftn(nb, axes=(1, 2, 3)), N).astype(np.float32))
            else:
                nj = jax.random.normal(jax.random.PRNGKey(20_000 + seed), v.shape, dtype=v.dtype)
                if KC > 0:
                    nj = jnp.fft.irfftn(jnp.fft.rfftn(nj, axes=(1, 2, 3)) * KMASK[None], s=nj.shape[1:], axes=(1, 2, 3)).astype(v.dtype)
                nj = nj * jnp.sqrt(EINJ / (jnp.sum(nj**2) * h**3))
            v = v + nj; injected = True
            print('injection : Ek ajoutée =', float(jnp.sum(nj**2)) * h**3, ' à t =', t, flush=True)
        dte = dt / 5 if t < t0 + WARM else dt
        tm = t + dte / 2
        key = jax.random.fold_in(jax.random.PRNGKey(10_000 + seed), nstep_g[0]); nstep_g[0] += 1
        phi, v, acc = kdk(phi, v, acc, a_of(t + dte), float(np.exp(-gam(tm) * dte / 2)), dte, kw_of(t + dte), T_of(tm), key, float(np.exp(-G0 * dte / 2)))
        if MEANC: phi = phi * (kw_of(t + dte) / jnp.mean(jnp.sqrt(jnp.sum(phi**2, axis=0))))   # part191 : rappel global de l'amplitude moyenne
        if SPR0 > 0:
            fs = jnp.exp(-SIG * dte); vac = jnp.array([kw_of(t + dte), 0, 0, 0], dtype=phi.dtype)[:, None, None, None] * (RT[None] if GRAD != 0.0 else 1.0)
            if env('SPREF', 0.0) > 0: vac = PHIREF   # part224 : l'eponge ramene vers le champ de depart (queue figee) et non vers le vide uniforme
            v = v * fs[None]; phi = vac + (phi - vac) * fs[None]
        t += dte; nstep = locals().get('nstep', 0) + 1
        if nstep % CHECK == 0: RUNMIN[0] = min(RUNMIN[0], float(cosmin_j(phi)))
        if nstep % 2000 == 0:
            np.savez(ck, phi=np.array(phi), v=np.array(v), t=t)
np.savez(ck, phi=np.array(phi), v=np.array(v), t=t)
np.save(f"{TAG}_champ_final.npy", np.array(phi, dtype=np.float32 if env('FINAL32', 0) else np.float16))
json.dump(dict(finished=finished, t=t), open(stf, "w")); print("FIN", finished, t)

"""part233 : analyse par script (Pa1..Pd2). Usage : python -I analyse_part233.py   (ignore les jobs absents)"""
import json, os, glob
import numpy as np
RR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'resultats')
def load(part, tag, d=None):
    p = os.path.join(RR, part, d or tag, tag + '_history.jsonl')
    if not os.path.exists(p): return None
    rows = {}
    for l in open(p):
        l = l.strip()
        if not l: continue
        try: r = json.loads(l)
        except Exception: continue
        if 't' in r: rows[round(r['t'], 6)] = r
    ts = sorted(rows); h = {'n': len(ts), 'rows': rows, 'ts': ts}
    for k in ['t','x4','y4','z4','Px_tot','Fx_tot','Etot','Hcons']:
        h[k] = np.array([rows[t].get(k) if rows[t].get(k) is not None else np.nan for t in ts], float)
    h['Iner'] = np.array([rows[t].get('Iner') or [np.nan]*6 for t in ts], float)
    st = os.path.join(RR, part, d or tag, tag + '_state.json')
    h['finished'] = json.load(open(st)).get('finished') if os.path.exists(st) else None
    return h
def at(h, k, t): return np.interp(t, h['t'], h[k])
def ratio(h, t1=2, t2=8):
    m = (h['t'] >= t1 - 1e-9) & (h['t'] <= t2 + 1e-9)
    IF = np.trapezoid(h['Fx_tot'][m], h['t'][m]); return (h['Px_tot'][m][-1] - h['Px_tot'][m][0]) / IF, IF
print('=== (c) saut de Hcons / Etot dans 0->0,25 (MEAS=0,05) ; reference p231 kp : dH=-2.00 dE=-1.45 ===')
for k in ['sp_none', 'sp_ref', 'sp_vac', 'sp_weak']:
    h = load('part233', 'p233_' + k)
    if h is None: print(k, 'absent'); continue
    H0, E0 = h['Hcons'][0], h['Etot'][0]
    prof = ' '.join('%.2f:%+.3f' % (t, at(h, 'Hcons', t) - H0) for t in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0))
    print('%-8s t_end=%.2f fin=%s H0=%.3f dH(0.25)=%+.3f dE(0.25)=%+.3f | dH(t): %s' % (k, h['t'][-1], h['finished'], H0, at(h, 'Hcons', 0.25) - H0, at(h, 'Etot', 0.25) - E0, prof))
print('\n=== (d) identite R=(P(8)-P(2))/int Fx_tot ; refs p231 : kp 0.9974  km 1.0143 ; k0 1.0054(p229) 1.0051(n2) ===')
refs = [('part231', 'p231_id_kf1_kp_fix'), ('part231', 'p231_id_kf1_km_fix'), ('part231', 'p231_id_kf1_k0_n2'), ('part229', 'p229_id_kf1_k0')]
for part, tag in refs + [('part233', 'p233_id_dt50_k0'), ('part233', 'p233_id_dt25_k0'), ('part233', 'p233_id_dt25_kp'), ('part233', 'p233_id_dt25_km'),
                         ('part233', 'p233_id_h04_k0'), ('part233', 'p233_id_h04_kp'), ('part233', 'p233_id_h04_km')]:
    h = load(part, tag)
    if h is None: print('%-22s absent' % tag); continue
    r, IF = ratio(h); print('%-22s t_end=%.2f fin=%s R=%.4f  R-1=%+.4f  IF=%.3f' % (tag, h['t'][-1], h['finished'], r, r - 1, IF))
print('\n=== (b) rf_scan : Iner(t=0) a RF=6,9,16 ; comparaison a la derive (y,z)(0->12) des runs p232 (RF=12) ===')
def M(I): return np.array([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]])
for ori in ('ref', 'ry'):
    for sg in ('gp', 'gm'):
        h232 = load('part232', 'p232_aniso_Q3_%s_%s' % (ori, sg))
        dy = at(h232, 'y4', 12) - h232['y4'][0]; dz = at(h232, 'z4', 12) - h232['z4'][0]; a1 = np.degrees(np.arctan2(dz, dy))
        out = []
        for rf in (6, 9, 12, 16):
            if rf == 12: I = h232['Iner'][0]
            else:
                hh = load('part233', 'p233_rf%d_%s_%s' % (rf, ori, sg), d='p233_rf_scan')
                if hh is None: out.append('RF%d absent' % rf); continue
                I = hh['Iner'][0]
            w = np.linalg.eigvalsh(M(I)); a2 = np.degrees(np.arctan2(I[4], I[3]))
            out.append('RF%d eig=%s max/min=%.2f ang=%.1f ecart=%.1f' % (rf, np.round(w, 2), w[2] / w[0], a2, (a1 - a2 + 90) % 180 - 90))
        print('%s_%s drift ang=%.1f | ' % (ori, sg, a1) + ' | '.join(out))
print('\n=== (b) aniso_nr (etat relaxe de part232) vs p232 (etat part214) : x_odd, derive transverse, alignement ===')
for ori in ('ref', 'ry'):
    res = {}
    for part, pre in (('part232', 'p232_aniso_Q3_'), ('part233', 'p233_aniso_nr_')):
        hp, hm = load(part, '%s%s_gp' % (pre, ori)), load(part, '%s%s_gm' % (pre, ori))
        if hp is None or hm is None: print(ori, part, 'incomplet'); continue
        xo = [(at(hp, 'x4', t) - at(hm, 'x4', t)) / 2 for t in (4, 8, 12)]
        d = []
        for h in (hp, hm):
            dy = at(h, 'y4', 12) - h['y4'][0]; dz = at(h, 'z4', 12) - h['z4'][0]; I = h['Iner'][0]
            d.append((dy, dz, (np.degrees(np.arctan2(dz, dy)) - np.degrees(np.arctan2(I[4], I[3])) + 90) % 180 - 90, np.hypot(dy, dz)))
        res[part] = xo
        print('%s %s fin=%s/%s x_odd(4,8,12)=%s | gp (dy,dz)=(%.3f,%.3f) ecart=%.1f |d|=%.3f | gm (dy,dz)=(%.3f,%.3f) ecart=%.1f |d|=%.3f' % (ori, part, hp['finished'], hm['finished'], np.round(xo, 4), *d[0][:3], d[0][3], *d[1][:3], d[1][3]))
    if len(res) == 2: print('   ecart relatif x_odd(12) nr vs p232 : %+.2f %%' % (100 * (res['part233'][2] / res['part232'][2] - 1)))
print('\n=== (a) Q2 L64 (p233 A/B) et relax L64 ===')
for d in ('p233_t0L64_Q2_s1', 'p233_t0L64_Q2_s2'):
    h = load('part233', 'p233_t0L64_Q2', d=d)
    if h is None: print(d, 'absent'); continue
    X = np.array([h['x4'], h['y4'], h['z4']]).T
    print(d, 't_end=%.2f fin=%s x4(0)=%s max|x-x0|=%s dEtot=%.4f%%' % (h['t'][-1], h['finished'], X[0].round(4), np.abs(X - X[0]).max(0).round(5), 100 * (h['Etot'][-1] / h['Etot'][0] - 1)))
f = os.path.join(RR, 'part233', 'p233_relax_Q3L64_suite', 'halo_Q3_nu0_L64_suite.json')
if os.path.exists(f):
    b = json.load(open(f)); a = json.load(open(os.path.join(RR, 'part215', 'halo_Q3_nu0_L64.json')))
    print('relax L64 : E %.4f -> %.4f (%.4f %%)' % (a['totaux_bruts']['Etot_brut'], b['totaux_bruts']['Etot_brut'], 100 * (b['totaux_bruts']['Etot_brut'] / a['totaux_bruts']['Etot_brut'] - 1)),
          'inertie', np.round(a['inertie_energie']['valeurs_propres'], 3), '->', np.round(b['inertie_energie']['valeurs_propres'], 3))
else: print('relax L64 absent')

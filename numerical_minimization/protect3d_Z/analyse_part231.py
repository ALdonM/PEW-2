"""part231 : correctif t1 (poids w), NITER, mesures Hcons/Py,Pz/xe.. Analyse par script.
(a) identite dP/dt = F_tot (rapport (P(t)-P(t1))/int_t1^t Fx_tot dt, t1=2, t=8 ; aussi depuis t=0.005) pour id_* et comparaison p229_id_* (ancien code) ;
(b) derive relative de Hcons (et Etot) ;
(c) dt_Q1 : x4(t) pour p231_dt_Q1_n2_gp/gm, p231_dt_Q1_n1_d25_gp vs p224_gp020/gm020 (NITER=1, dt=0.005), x_odd(t=4,8,12).
Usage : python -I analyse_part231.py
"""
import json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'resultats')

def load(part, tag):
    p = os.path.join(R, part, tag, tag + '_history.jsonl')
    if not os.path.exists(p):
        return None
    rows = []
    for l in open(p):
        l = l.strip()
        if l:
            try: rows.append(json.loads(l))
            except Exception: pass
    # dedoublonnage sur t (reprise) : garder la derniere occurrence
    d = {}
    for r in rows:
        if 't' in r: d[round(r['t'], 6)] = r
    ts = sorted(d)
    return {k: np.array([d[t].get(k, np.nan) if d[t].get(k) is not None else np.nan for t in ts], float) for k in
            ['t', 'x4', 'y4', 'z4', 'Px_tot', 'Fx_tot', 'Fx_loc', 'Px_loc', 'Etot', 'Hcons', 'Fx_kin', 'xe']} | {'n': len(ts)}

def ratio(h, t1, t2):
    t, P, F = h['t'], h['Px_tot'], h['Fx_tot']
    m = (t >= t1 - 1e-9) & (t <= t2 + 1e-9)
    tt, FF = t[m], F[m]
    if len(tt) < 3: return np.nan, np.nan
    IF = np.trapezoid(FF, tt)
    return (P[m][-1] - P[m][0]) / IF, IF

def at(h, key, tq):
    return np.interp(tq, h['t'], h[key])

print('=== (a) identite dP/dt = F_tot : (P(t2)-P(t1))/int F dt ===')
print('%-22s %9s %9s %9s %9s' % ('run', 't1=2', 't1=0', 'IF(2-8)', 'dHcons%'))
for part, tag in [('part231', 'p231_id_kf1_kp_fix'), ('part231', 'p231_id_kf1_km_fix'), ('part231', 'p231_id_kf1_k0_n2'),
                  ('part231', 'p231_id_kf1_kp_n2'), ('part229', 'p229_id_kf1_k0'), ('part229', 'p229_id_kf1_kp'),
                  ('part229', 'p229_id_kf0_k0'), ('part229', 'p229_id_kf0_kp'), ('part229', 'p229_id_kf0_km')]:
    h = load(part, tag)
    if h is None:
        print('%-22s absent' % tag); continue
    r2, IF = ratio(h, 2, 8); r0, _ = ratio(h, 0.0, 8)
    hc = h['Hcons']
    dH = (hc[-1] / hc[0] - 1) * 100 if np.isfinite(hc).all() and hc[0] > 0 else np.nan
    print('%-22s %9.4f %9.4f %9.3f %9.3f' % (tag, r2, r0, IF, dH))

print('\n=== (b) bruit de Hcons (ecart-type relatif des differences successives) ===')
for tag in ['p231_id_kf1_kp_fix', 'p231_id_kf1_k0_n2', 'p231_dt_Q1_n2_gp', 'p231_dt_Q1_n1_d25_gp']:
    h = load('part231', tag)
    if h is None: continue
    hc = h['Hcons']; d = np.diff(hc)
    print('%-24s Hcons[0]=%.3f Hcons[-1]=%.3f drift=%.3e  std(diff)/H=%.2e  n=%d' % (tag, hc[0], hc[-1], hc[-1] / hc[0] - 1, np.std(d) / hc[0], h['n']))

print('\n=== (c) dt_Q1 : x4(t), x_odd=(x4(+g)-x4(-g))/2 ===')
sets = {'p224 (NITER1 dt.005)': ('part224', 'p224_gp020', 'p224_gm020'),
        'p231 n2 dt.005': ('part231', 'p231_dt_Q1_n2_gp', 'p231_dt_Q1_n2_gm'),
        'p231 n1 dt.0025': ('part231', 'p231_dt_Q1_n1_d25_gp', None)}
res = {}
for lab, (part, gp, gm) in sets.items():
    hp = load(part, gp); hm = load(part, gm) if gm else None
    if hp is None:
        print(lab, 'gp absent'); continue
    out = []
    for tq in (4, 8, 12):
        xp = at(hp, 'x4', tq)
        xo = (xp - at(hm, 'x4', tq)) / 2 if hm is not None else np.nan
        out.append((tq, xp, xo))
    res[lab] = out
    print(lab, ' | '.join('t=%d x4(+g)=%.5f x_odd=%.5f' % o for o in out))
if 'p224 (NITER1 dt.005)' in res:
    ref = {o[0]: o for o in res['p224 (NITER1 dt.005)']}
    for lab in ('p231 n2 dt.005', 'p231 n1 dt.0025'):
        if lab not in res: continue
        for tq, xp, xo in res[lab]:
            print('%-18s t=%2d  ecart x4(+g) vs p224 = %+.3f %%   ecart x_odd = %+.3f %%' % (
                lab, tq, 100 * (xp / ref[tq][1] - 1), 100 * (xo / ref[tq][2] - 1) if np.isfinite(xo) else np.nan))
    print('x_odd(12) attendu (prediction iii) = -0.8137')

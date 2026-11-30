"""analyse_fond1 : masse inerte par P/v et transitoire de x4 (lecture des historiques existants, g=+-0,02, partie impaire).
Predictions : claude/claude_PREDICTIONS_20261130_fond1_masse_inerte_avant_resultats.md. Usage : python3 -I analyse_fond1.py"""
import json, glob, os
R = '../../resultats'
def H(dirs):
    rows = {}
    for d in dirs:
        for f in sorted(glob.glob(f'{R}/{d}/*_history.jsonl')):
            for l in open(f):
                r = json.loads(l); rows[round(r['t'], 3)] = r
    return [rows[t] for t in sorted(rows)]
SETS = {  # nom : (dirs gp, dirs gm, g)
 'Q1 L48 p229 sans eponge (T16)': (['part229/p229_nosp_gp'], ['part229/p229_nosp_gm']),
 'Q2 L48 p227': (['part227/p227_Q2_gp'], ['part227/p227_Q2_gm']),
 'Q3 L48 p227': (['part227/p227_Q3_gp'], ['part227/p227_Q3_gm']),
 'Q1 L64 p228': (['part228/p228_Q1_gp_s1', 'part228/p228_Q1_gp_s2'], ['part228/p228_Q1_gm_s1', 'part228/p228_Q1_gm_s2']),
 'Q2 L64 p226': (['part226/p226_Q2_gp'], ['part226/p226_Q2_gm']),
 'Q3 L64 p226': (['part226/p226_Q3_gp'], ['part226/p226_Q3_gm']),
}
G = 0.02
def odd(gp, gm, k):
    d = {}
    for r in gp: d.setdefault(round(r['t'], 3), {})['p'] = r.get(k)
    for r in gm: d.setdefault(round(r['t'], 3), {})['m'] = r.get(k)
    return {t: (v['p'] - v['m']) / 2 for t, v in sorted(d.items()) if v.get('p') is not None and v.get('m') is not None}
def integ(s):  # integrale trapeze d'une serie {t: valeur}
    ts = sorted(s); out = {ts[0]: 0.0}
    for a, b in zip(ts, ts[1:]): out[b] = out[a] + (b - a) * (s[a] + s[b]) / 2
    return out
def cross(ts, vals, thr):
    for (t0, v0), (t1, v1) in zip(zip(ts, vals), zip(ts[1:], vals[1:])):
        if v0 < thr <= v1: return t0 + (thr - v0) / (v1 - v0) * (t1 - t0)
    return None
for name, (a, b) in SETS.items():
    gp, gm = H(a), H(b)
    if not gp or not gm: print(name, 'absent'); continue
    E0 = gp[0]['Etot']; x4 = odd(gp, gm, 'x4'); P = odd(gp, gm, 'Px_tot'); Pl = odd(gp, gm, 'Px_loc'); Fl = integ(odd(gp, gm, 'Fx_loc')) if odd(gp, gm, 'Fx_loc') else {}
    print(f'--- {name} E0={E0:.0f} tmax={max(x4):.1f}')
    rows = []; rat = {'P': [], 'Pl': [], 'Fl': []}; tt = []
    for t in sorted(x4):
        if t < 3.9 or abs(t - round(t)) > 1e-6 or int(round(t)) % 2: continue
        t0, t1 = round(t - 1, 3), round(t + 1, 3)
        if t0 in x4 and t1 in x4 and t in P:
            v4 = (x4[t1] - x4[t0]) / 2
            r_P = v4 / (P[t] / E0); r_Pl = v4 / (Pl[t] / E0) if t in Pl else float('nan'); r_Fl = v4 / (Fl[t] / E0) if t in Fl else float('nan')
            a4 = (x4[t1] - 2 * x4[t] + x4[t0]) / 1.0
            tt.append(t); rat['P'].append(r_P); rat['Pl'].append(r_Pl); rat['Fl'].append(r_Fl)
            rows.append((int(t), round(r_P, 3), round(r_Pl, 3), round(r_Fl, 3), round(P[t] / (E0 * G * t), 3)))
    print(' (t, v4/(P_tot/E), v4/(P_loc/E), v4/(IntFx_loc/E), P_tot/(E g t)) :'); print('  ', rows)
    for k in ('P', 'Pl', 'Fl'):
        v = [x for x in rat[k]]
        if v and v[0] == v[0]:
            m = max(v); tm = tt[v.index(m)]
            print(f'  {k}: max={m:.3f} a t={tm:g} ; franchit 0,9 a t={cross(tt, v, 0.9)} ; dernier={v[-1]:.3f} (t={tt[-1]:g})')

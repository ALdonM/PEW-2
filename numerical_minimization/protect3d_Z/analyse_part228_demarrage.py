"""part228 (diagnostic du demarrage de Q1) : x_odd=(x4(+g)-x4(-g))/2, Px_odd, Fx_odd, inertie effective v*M/P, decalage temporel et ecart de position Q1-Qj,
partie paire (respiration interne). Lit resultats/part224 (Q1 L48), part226 (L64), part227 (Q2,Q3 L48), part228 (Q1 L64 apres relance, dedoublonne a la reprise).
usage : python analyse_part228_demarrage.py [racine_resultats]   (defaut ../../resultats). Les chiffres produits sont [C] tant qu'aucun audit isole n'est fait."""
import json, os, sys, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else '../../resultats'
KEYS = ['t','x4','Px_tot','Px_loc','Fx_tot','Fx_loc','Etot','E2','E4','EV','rho_min']
def load(paths):
    L = []
    for p in paths:
        if os.path.exists(p): L += [json.loads(l) for l in open(p)]
    d = {}
    for l in L: d[round(l['t'], 3)] = l            # dedoublonnage (mesure rejouee au debut de la tranche B)
    L = [d[k] for k in sorted(d)]
    return {k: np.array([x.get(k, np.nan) for x in L]) for k in KEYS}
def run(s):
    return lambda sg: [f'{R}/{s.format(sg=sg)}']
RUNS = {'Q1_L64_old': ('part226/p226_Q1_{sg}/p226_Q1_{sg}_history.jsonl',), 'Q2_L64': ('part226/p226_Q2_{sg}/p226_Q2_{sg}_history.jsonl',), 'Q3_L64': ('part226/p226_Q3_{sg}/p226_Q3_{sg}_history.jsonl',),
        'Q1_L64_new': ('part228/p228_Q1_{sg}_s1/p228_Q1_{sg}_history.jsonl', 'part228/p228_Q1_{sg}_s2/p228_Q1_{sg}_history.jsonl'),
        'Q1_L48': ('part224/p224_{sg}020/p224_{sg}020_history.jsonl',), 'Q2_L48': ('part227/p227_Q2_{sg}/p227_Q2_{sg}_history.jsonl',), 'Q3_L48': ('part227/p227_Q3_{sg}/p227_Q3_{sg}_history.jsonl',)}
D = {}
for k, pats in RUNS.items():
    fp = [f'{R}/' + p.format(sg='gp') for p in pats]; fm = [f'{R}/' + p.format(sg='gm') for p in pats]
    if k == 'Q1_L48': fm = [f'{R}/part224/p224_gm020/p224_gm020_history.jsonl']; fp = [f'{R}/part224/p224_gp020/p224_gp020_history.jsonl']
    A, B = load(fp), load(fm); n = min(len(A['t']), len(B['t']))
    if n > 1: D[k] = (A, B, n); print(k, 'n=', n, 'tmax=', A['t'][n-1])
M = {'Q1': 866.09, 'Q2': 1553.0, 'Q3': 2116.06}        # E-vide des notes part214 (L48), repere seulement
def odd(k, key): A, B, n = D[k]; return A['t'][:n], (A[key][:n] - B[key][:n]) / 2
TS = [2, 4, 6, 8, 10, 12, 16, 20, 24]
print('\nx_odd(t)'); 
for k in D:
    t, x = odd(k, 'x4'); print('%-11s' % k, ' '.join('%8.3f' % np.interp(tt, t, x) if tt <= t[-1] + 1e-9 else '    -   ' for tt in TS))
print('\nF_odd, P_odd, v*M/P_tot (inertie effective)')
for k in D:
    if k.startswith('Q1_L48'): continue
    q = k[:2]; t, x = odd(k, 'x4'); _, P = odd(k, 'Px_tot'); _, F = odd(k, 'Fx_tot'); v = np.gradient(x, t)
    print(k, 'F(0)=%.2f F/M=%.5f' % (F[0], F[0] / M[q]))
    for tt in [1, 2, 4, 6, 8, 10, 12, 16, 20]:
        if tt <= t[-1] + 1e-9:
            i = np.argmin(abs(t - tt)); print('   t=%4.1f x=%8.3f v=%8.4f vM/P=%6.3f' % (t[i], x[i], v[i], v[i] * M[q] / P[i]))
print('\necart Q1-Qj (position, vitesse) ; Q1 = _L48 puis _L64_new si dispo')
for suf, q1 in (('L48', 'Q1_L48'), ('L64', 'Q1_L64_new' if 'Q1_L64_new' in D else 'Q1_L64_old')):
    if q1 not in D: continue
    t1, x1 = odd(q1, 'x4'); v1 = np.gradient(x1, t1)
    for j in ('Q2', 'Q3'):
        if f'{j}_{suf}' not in D: continue
        tj, xj = odd(f'{j}_{suf}', 'x4'); vj = np.gradient(xj, tj)
        print(' ', q1, 'vs', j, ' '.join('t=%d:dx=%+.3f,dv=%+.4f' % (tt, np.interp(tt, t1, x1) - np.interp(tt, tj, xj), np.interp(tt, t1, v1) - np.interp(tt, tj, vj)) for tt in (4, 8, 12, 16, 20) if tt <= min(t1[-1], tj[-1]) + 1e-9))
print('\npartie paire (Etot, E4) relative a t=0 :')
for k in D:
    A, B, n = D[k]
    for key in ('Etot', 'E4'):
        m = (A[key][:n] + B[key][:n]) / 2; print(' %-11s %-5s' % (k, key), ' '.join('t=%d:%+.2f%%' % (tt, 100 * (np.interp(tt, A['t'][:n], m) / m[0] - 1)) for tt in (4, 8, 12, 20) if tt <= A['t'][n-1] + 1e-9))

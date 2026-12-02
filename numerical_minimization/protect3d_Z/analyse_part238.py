"""part238 : paire de Q1 relaxee (coeurs figes puis relachee), L64. Usage : python analyse_part238.py ../../resultats/part238
dd(t)=D(t)-D(0), D=x4b-x4a (dd>0 repulsion) ; v0 = vitesse moyenne de dd sur [0,2] ; ajustement quadratique dd=c0+v t+a t^2/2 sur t in [4,12] (a_rel) ; pair/impair sur a_rel."""
import sys, json, glob, os, numpy as np
R = sys.argv[1]
def load(k):
    rows = [json.loads(l) for l in open(glob.glob(f'{R}/{k}/p238_{k}_history.jsonl')[0])]; st = json.load(open(glob.glob(f'{R}/{k}/p238_{k}_state.json')[0])); pj = json.load(open(f'{R}/{k}/paire_{k}.json'))
    return rows, st, pj
res = {}
print('%-9s fin  D0     v0(0-2)  dd(4) dd(8) dd(12)   a_rel(4-12)  v(4-12) c0     Q0->Q12      Qabs12/0  dHcons  dEtot%%  E_int    rho_min0' % 'job')
for d in (12, 16, 20, 28):
    for ch in ('same', 'opp'):
        k = f'd{d}_{ch}'
        if not os.path.isdir(f'{R}/{k}') or not glob.glob(f'{R}/{k}/p238_{k}_history.jsonl'): print(k, 'ABSENT'); continue
        rows, st, pj = load(k); t = np.array([r['t'] for r in rows]); D = np.array([r['x4b'] - r['x4a'] for r in rows]); dd = D - D[0]
        m0 = t <= 2.0 + 1e-9; v0 = np.polyfit(t[m0], dd[m0], 1)[0]; m = (t >= 4) & (t <= 12); c2, c1, c0 = np.polyfit(t[m], dd[m], 2); a = 2 * c2
        fit_res = np.std(dd[m] - np.polyval([c2, c1, c0], t[m]))
        g = lambda tt: float(np.interp(tt, t, dd))
        res[k] = dict(a=a, v0=v0, dd12=g(12.0), fin=st.get('finished'), E_int=pj['E_int'], c1=c1, fitres=fit_res)
        print('%-9s %-5s %6.3f %+8.4f %+6.3f %+6.3f %+6.3f  %+10.2e %+8.4f %+7.3f  %+.2f->%+.2f %6.3f %+8.3f %+6.2f %+8.2f %.3f' % (k, st.get('finished'), D[0], v0, g(4.0), g(8.0), g(12.0), a, c1, c0, rows[0]['Q'], rows[-1]['Q'],
              rows[-1]['Qabs'] / max(rows[0]['Qabs'], 1e-9), rows[-1]['Hcons'] - rows[0]['Hcons'], 100 * (rows[-1]['Etot'] / rows[0]['Etot'] - 1), pj['E_int'], pj['seul']['rho_min'] if False else pj['paire']['rho_min']))
print('\nPair/impair sur a_rel')
ev, od = {}, {}
for d in (12, 16, 20):
    if f'd{d}_same' in res and f'd{d}_opp' in res:
        s, o = res[f'd{d}_same']['a'], res[f'd{d}_opp']['a']; ev[d], od[d] = (s + o) / 2, (s - o) / 2
        print('d=%d a_same %+.2e a_opp %+.2e  even %+.2e  odd %+.2e   (Pm3 cible pair : {12:-1.0e-2,16:-2.2e-3,20:-6.8e-4}[d])  E_int: same %+.2f opp %+.2f' % (d, s, o, ev[d], od[d], res[f'd{d}_same']['E_int'], res[f'd{d}_opp']['E_int']))
if 12 in od and 20 in od: print('exposant effectif odd 12->20 : %.2f' % (np.log(abs(od[12] / od[20])) / np.log(20 / 12)))
if 16 in od and 20 in od: print('exposant effectif odd 16->20 : %.2f ; even 16->20 : %.2f' % (np.log(abs(od[16] / od[20])) / np.log(20 / 16), np.log(abs(ev[16] / ev[20])) / np.log(20 / 16)))
print('\nStatique : E_int(d), force = -dE_int/dd (differences finies) et m_eff=a*E_seul')
Es = {}
for ch in ('same', 'opp'):
    for d in (12, 16, 20, 28):
        k = f'd{d}_{ch}'
        if os.path.isdir(f'{R}/{k}'): Es[(ch, d)] = json.load(open(f'{R}/{k}/paire_{k}.json'))['E_int']
print({k: round(v, 2) for k, v in Es.items()})
print('\nVerdicts')
print('Pm1 v0 same d16/20/28 (<0.03) :', {d: round(res[f'd{d}_same']['v0'], 4) for d in (16, 20, 28) if f'd{d}_same' in res})
if 'd28_same' in res: print('Pm2 d28 same |dd(12)|=%.3f (<0.05) |a|=%.1e (<5e-4)' % (abs(res['d28_same']['dd12']), abs(res['d28_same']['a'])))
print('Pm4 a_same>a_opp :', {d: (res[f'd{d}_same']['a'] > res[f'd{d}_opp']['a']) for d in (12, 16, 20) if f'd{d}_same' in res and f'd{d}_opp' in res})

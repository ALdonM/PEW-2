"""part243 : deux corps same a cœurs gros (d16 rc7,5 ; d20 rc8) ; compare d20 a part238 sur fenetres fixes. Usage : python3 -I analyse_part242.py ../../resultats/part242 ../../resultats/part238
a_rel = 2*c2 d'un ajustement quadratique dd=c0+c1 t+c2 t^2 sur [t0,12] pour t0=4,6,8 ; dd=D-D(0), D=x4b-x4a (dd>0 repulsion)."""
import sys, json, glob, numpy as np
R2, R8 = sys.argv[1], sys.argv[2]
def load(R, tag, k):
    f = glob.glob(f'{R}/{k}/{tag}_{k}_history.jsonl')
    if not f: return None
    rows = [json.loads(l) for l in open(f[0])]; st = json.load(open(glob.glob(f'{R}/{k}/{tag}_{k}_state.json')[0])); pj = json.load(open(f'{R}/{k}/paire_{k}.json'))
    return rows, st, pj
def fit(rows, t0):
    t = np.array([r['t'] for r in rows]); dd = np.array([r['x4b'] - r['x4a'] for r in rows]); dd = dd - dd[0]
    m = (t >= t0) & (t <= 12); c2, c1, c0 = np.polyfit(t[m], dd[m], 2); return 2 * c2, float(np.interp(12.0, t, dd))
for k, k8 in (('d16_same_rc7p5', None), ('d20_same_rc8', 'd20_same')):
    for R, tag, lab in ((R2, 'p243', 'part243'), (R8, 'p238', 'part238')):
        kk = k if tag == 'p243' else k8
        if kk is None: continue
        L = load(R, tag, kk)
        if L is None: print(k, lab, 'ABSENT'); continue
        rows, st, pj = L
        print('%-15s %s fin=%s t=%.2f E_int=%+.2f Q %+.2f->%+.2f Qabs12/0=%.3f dHcons=%+.4f rho_min0=%.3f' % (k, lab, st.get('finished'), rows[-1]['t'], pj['E_int'], rows[0]['Q'], rows[-1]['Q'], rows[-1]['Qabs'] / max(rows[0]['Qabs'], 1e-9), rows[-1]['Hcons'] - rows[0]['Hcons'], pj['paire']['rho_min']),
              ' a_rel[4,12]=%+.2e [6,12]=%+.2e [8,12]=%+.2e dd(12)=%+.3f' % (fit(rows, 4)[0], fit(rows, 6)[0], fit(rows, 8)[0], fit(rows, 4)[1]))

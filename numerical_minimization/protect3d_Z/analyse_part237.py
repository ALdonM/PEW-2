"""analyse_part237 : verdicts Pk1-Pk8 (paire de Q1, L64). Usage : python3 -I analyse_part237.py"""
import json
R = '../../resultats/part237'
def load(k):
    d = f'{R}/{k}'; return [json.loads(l) for l in open(f'{d}/p237_{k}_history.jsonl')], json.load(open(f'{d}/p237_{k}_state.json'))
def dd(rows, t):
    r0 = rows[0]; D0 = r0['x4b'] - r0['x4a']
    for r in rows:
        if abs(r['t'] - t) < 1e-6: return r['x4b'] - r['x4a'] - D0, r['x4a'] - r0['x4a'], r['x4b'] - r0['x4b']
S = {}
print("=== D(0) mesure, dd(t)=D(t)-D(0) (dd>0 repulsion), dxa, dxb, Q, Qabs, dHcons, dEtot% ===")
for d in (12, 16, 20):
    for ch in ('same', 'opp'):
        k = f'd{d}_{ch}'; rows, st = load(k); S[k] = rows
        print(k, 'fin', st.get('finished'), ' '.join('t=%g dd=%+.3f' % (t, dd(rows, t)[0]) for t in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)),
              'dxa=%+.3f dxb=%+.3f Q=%.3f Qabs0=%.3f Qabs12=%.3f dH=%+.3f dEtot=%+.2f%%' % (*dd(rows, 12.0)[1:], rows[-1]['Q'], rows[0]['Qabs'], rows[-1]['Qabs'], rows[-1]['Hcons'] - rows[0]['Hcons'], 100 * (rows[-1]['Etot'] / rows[0]['Etot'] - 1)))
rows, st = load('d28_same'); S['d28_same'] = rows
print('d28_same fin', st.get('finished'), ' '.join('t=%g dd=%+.3f' % (t, dd(rows, t)[0]) for t in (4.0, 8.0, 12.0)), 'centre drift %.3f' % ((rows[-1]['x4a'] + rows[-1]['x4b']) / 2 - (rows[0]['x4a'] + rows[0]['x4b']) / 2))
print("=== verdicts ===")
d28 = dd(S['d28_same'], 12.0)[0]; print('Pk1 : |dd(d28)|=%.3f (<0.05 ?)  -> %s' % (abs(d28), 'tenue' if abs(d28) < 0.05 else 'ECHOUE'))
ev, od = {}, {}
for d in (12, 16, 20):
    s, o = dd(S[f'd{d}_same'], 12.0)[0], dd(S[f'd{d}_opp'], 12.0)[0]; ev[d], od[d] = (s + o) / 2, (s - o) / 2
    print(f'd={d}: dd_same={s:+.3f} dd_opp={o:+.3f}  even={ev[d]:+.3f} (Pk2 cible {{12:-0.40,16:-0.09,20:-0.027}}[d])  odd={od[d]:+.3f}')
print('Pk2 rapport even(12)/even(16) =', ev[12] / ev[16] if ev[16] else None)
print('Pk3 dd_same > dd_opp :', all(dd(S[f"d{d}_same"], 12.0)[0] > dd(S[f"d{d}_opp"], 12.0)[0] for d in (12, 16, 20)))
print('Pk4 |odd|>|even| a d=12 :', abs(od[12]) > abs(ev[12]))
import math
print('Pk5 exposants effectifs 12->20 : n_odd=%.2f n_even=%s' % (math.log(abs(od[12] / od[20])) / math.log(20 / 12), ('%.2f' % (math.log(abs(ev[12] / ev[20])) / math.log(20 / 12))) if ev[20] else None))
print('Pk6 Q same stable (<0.1) :', [round(S[f"d{d}_same"][-1]["Q"] - S[f"d{d}_same"][0]["Q"], 3) for d in (12, 16, 20)], ' opp Qabs12/Qabs0 :', [round(S[f"d{d}_opp"][-1]["Qabs"] / S[f"d{d}_opp"][0]["Qabs"], 3) for d in (12, 16, 20)])
bal = [(k, abs(dd(r, 12.0)[1] + dd(r, 12.0)[2]) / max(abs(dd(r, 12.0)[0]), 1e-9)) for k, r in S.items()]
print('Pk7 |dxa+dxb|/|dd| :', ' '.join('%s=%.2f' % b for b in bal), ' ->', sum(b[1] < 0.3 for b in bal), '/7 sous 0.3')
print('Pk8 |dEtot|<2 % (d16,d20) :', [round(100 * (S[k][-1]['Etot'] / S[k][0]['Etot'] - 1), 2) for k in ('d16_same', 'd16_opp', 'd20_same', 'd20_opp')])

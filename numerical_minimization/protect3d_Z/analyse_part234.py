"""analyse_part234 : eponge SPRB 24/40/aucune a g=+-0,02 (V0ROT=0,12, T=12). Usage : python3 -I analyse_part234.py"""
import json, os
R = '../../resultats/part234'
def load(k):
    d = f'{R}/p234_{k}'
    try:
        rows = [json.loads(l) for l in open(f'{d}/p234_{k}_history.jsonl')]
        st = json.load(open(f'{d}/p234_{k}_state.json'))
    except Exception: return None, None
    return rows, st
def at(rows, t, key):
    for r in rows:
        if abs(r['t'] - t) < 1e-6 and key in r: return r[key]
    return None
res = {}
print("=== Pe1 saut Hcons 0->0,25 ; Pe3 derive 0,25->12 ; Pe4 Etot(12)/Etot(0,25)-1 ===")
for c in ('none', '24', '40'):
    for s in ('gp', 'gm'):
        rows, st = load(f'ep_{c}_{s}')
        if rows is None: print(f'ep_{c}_{s} absent'); continue
        res[(c, s)] = rows
        h0, h25, hf = rows[0]['Hcons'], at(rows, 0.25, 'Hcons'), rows[-1]['Hcons']
        e25, ef = at(rows, 0.25, 'Etot'), rows[-1]['Etot']
        print(f"ep_{c}_{s} t_end={rows[-1]['t']:.2f} fin={st.get('finished')} H0={h0:.3f} dH(0.25)={h25-h0:+.3f} dH(0.25->end)={hf-h25:+.3f} dEtot(0.25->end)={100*(ef/e25-1):+.3f}%")
print("=== Pe2 x_odd=(x4(gp)-x4(gm))/2 ; Pe5 partie paire (x4(gp)+x4(gm))/2 ===")
ref = {}
for c in ('none', '24', '40'):
    if (c, 'gp') in res and (c, 'gm') in res:
        out = []
        for t in (4.0, 8.0, 12.0):
            a, b = at(res[(c, 'gp')], t, 'x4'), at(res[(c, 'gm')], t, 'x4')
            out.append((t, (a - b) / 2 if a is not None and b is not None else None, (a + b) / 2 if a is not None and b is not None else None))
        ref[c] = out
        print(f"ep_{c}: " + " ".join(f"t={t:g} x_odd={xo:+.4f} pair={pa:+.4f}" for t, xo, pa in out if xo is not None))
if 'none' in ref:
    for c in ('24', '40'):
        if c in ref:
            for (t, xo, _), (_, x0, _) in zip(ref[c], ref['none']):
                if xo is not None and x0: print(f"  x_odd({t:g}) ep_{c} vs none : {100*(xo/x0-1):+.2f} %")
print("ref V0ROT=0 : p229 nosp x_odd(12) = -0.8170 ; p226 (SPR0=24,SPRB=32) -0.823")

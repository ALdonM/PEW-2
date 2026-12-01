"""analyse_part235 : verdicts Pf1-Pf7. Usage : python3 -I analyse_part235.py"""
import json, os
R = '../../resultats/part235'; R4 = '../../resultats/part234'
def hist(path):
    try: return [json.loads(l) for l in open(path)]
    except Exception: return None
def at(rows, t, key):
    for r in rows or []:
        if abs(r['t'] - t) < 1e-6 and key in r: return r[key]
def st(path):
    try: return json.load(open(path)).get('finished')
    except Exception: return None
def h235(job, tag): return hist(f'{R}/{job}/p235_{tag}_history.jsonl'), st(f'{R}/{job}/p235_{tag}_state.json')
print("=== Pf1 reproduction part234 par reg_gp (x4 aux t=4,8,12) ===")
for tag, ref in (('reg_none_gp', 'p234_ep_none_gp'), ('reg_40_gp', 'p234_ep_40_gp')):
    a, f = h235('reg_gp', tag); b = hist(f'{R4}/{ref}/{ref}_history.jsonl')
    if a is None or b is None: print(tag, 'absent'); continue
    print(tag, 'finished', f, ' '.join(f"t={t:g}: dx4={at(a,t,'x4')-at(b,t,'x4'):+.2e}" for t in (4.0, 8.0, 12.0) if at(a, t, 'x4') is not None and at(b, t, 'x4') is not None), f"dHcons(12)={a[-1]['Hcons']-b[-1]['Hcons']:+.2e}")
print("=== Pf2/Pf3 coquilles (edges r<12,12-18,18-24,24-40,>40) ===")
try:
    S = json.load(open(f'{R}/reg_gp/shell_stats.json'))
    print('npts', S['npts'])
    for t, D, RA, RB in zip(S['t'], S['D'], S['RA'], S['RB']):
        print(f"t={t:>4g} D=" + ' '.join(f'{x:.1e}' for x in D) + "  RA=" + ' '.join(f'{x:.1e}' for x in RA))
    D12 = S['D'][-1]; print('D(12) 24-40 / max(D r<18) =', D12[3] / max(D12[0], D12[1], 1e-30), ' max D r<12 over t =', max(d[0] for d in S['D']))
    ra = {t: RA[3] for t, RA in zip(S['t'], S['RA'])}; print('RA(24-40): ', ' '.join(f't={t:g}:{v:.1e}' for t, v in ra.items()))
except Exception as e: print('shell_stats absent', e)
print("=== x_odd = (x4(gp)-x4(gm))/2 ; partie paire (gp+gm)/2 ===")
def xodd(job_gp, job_gm, tag_gp, tag_gm):
    a, fa = h235(job_gp, tag_gp); b, fb = h235(job_gm, tag_gm)
    if a is None or b is None: return None
    out = {}
    for t in (4.0, 8.0, 12.0):
        x, y = at(a, t, 'x4'), at(b, t, 'x4')
        if x is not None and y is not None: out[t] = ((x - y) / 2, (x + y) / 2)
    return out, fa, fb
res = {}
for lab, jg, jm, tg, tm in (('Q1 V0ROT=0 none', 'v0_gp', 'v0_gm', 'v0_none_gp', 'v0_none_gm'), ('Q1 V0ROT=0 40', 'v0_gp', 'v0_gm', 'v0_40_gp', 'v0_40_gm'),
                            ('Q2 L48 none', 'q2_gp', 'q2_gm', 'q2_none_gp', 'q2_none_gm'), ('Q2 L48 40', 'q2_gp', 'q2_gm', 'q2_40_gp', 'q2_40_gm'),
                            ('Q3 L48 none', 'q3_gp', 'q3_gm', 'q3_none_gp', 'q3_none_gm'), ('Q3 L48 40', 'q3_gp', 'q3_gm', 'q3_40_gp', 'q3_40_gm'),
                            ('Q2 L64 none', 'q2L64_none_gp', 'q2L64_none_gm', 'q2L64_none_gp', 'q2L64_none_gm')):
    r = xodd(jg, jm, tg, tm)
    if r is None: print(lab, ': absent'); continue
    o, fa, fb = r; res[lab] = o
    print(f"{lab:18s} finished={fa},{fb} " + ' '.join(f"t={t:g} x_odd={v[0]:+.4f} pair={v[1]:+.4f}" for t, v in o.items()))
def x12(l): return res.get(l, {}).get(12.0, (None,))[0]
print("=== verdicts ===")
def cmp(a, b, lab):
    if a is None or b is None: print(lab, ': non evaluable'); return
    print(f"{lab} : {a:+.4f} vs {b:+.4f}  ecart {100*(a/b-1):+.2f} %")
cmp(x12('Q1 V0ROT=0 none'), -0.8834, 'Pf4 v0_none vs part234 V0ROT=0,12 none (-0.8834)'); cmp(x12('Q1 V0ROT=0 40'), x12('Q1 V0ROT=0 none'), 'Pf4 v0_40 vs v0_none')
cmp(x12('Q2 L48 none'), x12('Q2 L48 40'), 'Pf5 Q2 none vs 40'); cmp(x12('Q3 L48 none'), x12('Q3 L48 40'), 'Pf5 Q3 none vs 40')
cmp(x12('Q2 L48 40'), -0.671, 'Pf5 Q2 40 vs p227 (-0.671)'); cmp(x12('Q3 L48 40'), -0.677, 'Pf5 Q3 40 vs p227 (-0.677)')
cmp(x12('Q2 L48 none'), x12('Q3 L48 none'), 'Pf5 Q2 vs Q3 none'); cmp(x12('Q2 L48 40'), x12('Q3 L48 40'), 'Pf5 Q2 vs Q3 40')
cmp(x12('Q2 L64 none'), -0.665, 'Pf6 Q2 L64 vs p226 (-0.665)'); cmp(x12('Q2 L64 none'), x12('Q2 L48 none'), 'Pf6 Q2 L64 vs Q2 L48 none')
print("Pf7 jobs non finis :", [f"{j}" for j in os.listdir(R) for f in os.listdir(f'{R}/{j}') if f.endswith('_state.json') and not st(f'{R}/{j}/{f}')])

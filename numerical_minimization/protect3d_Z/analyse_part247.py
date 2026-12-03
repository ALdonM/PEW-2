"""part247 : suites de part246. E_int = E_phys(paire) - 2*E_phys(solo MEME x0, MEME kappa, MEME boite). Usage: python3 analyse_part247.py
Le champ json 'E_seul' (noeud libre) et 'E_int' des jobs solo NE SONT PAS utilises."""
import json, glob, os, re
R7 = '../../resultats/part247'; R6 = '../../resultats/part246'
def L(R, k):
    p = f'{R}/{k}/paire_{k}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def fin(R, k):
    lg = glob.glob(f'{R}/{k}/relaxe_*.log')
    if not lg: return 'pas de log (r16: json reconstruit depuis le log du job)'
    t = open(lg[0]).read().strip().splitlines()
    ok = [l for l in t if l.startswith('FIN')]; last = [l for l in t if l.startswith('it ')][-1]
    g = re.search(r'\|g\|rms=([0-9.e+-]+)', last); it = re.search(r'it\s+(\d+)', last)
    typ = 'CONV' if ok and 'CONVERGENCE' in ok[-1] else ('LIMITE_IT' if ok and 'LIMIT' in ok[-1] else 'BUDGET_tmax')
    return f'{typ} g={float(g.group(1)):.1e} it={int(it.group(1))}'
EF = 862.1340224896225
rows = [  # (nom, R, cle paire, R, cle solo)
 ('r16 (x0=8,k.01)', R7, 'r16', R6, 'd16_solo_trap'),
 ('r20 (x0=10,k.01)', R7, 'r20', R6, 'd20_solo_trap'),
 ('d24 (x0=12,k.01)', R7, 'd24', R7, 'd24solo'),
 ('d28 (part246)', R6, 'd28_same_trap', R6, 'd28_solo_trap'),
 ('d20 k003 (part246)', R6, 'd20_same_trap_k003', R7, 's003'),
 ('L48 d20 (x0=10)', R7, 'l48d20', R7, 'l48solo'),
]
print('%-20s %8s %8s %8s %7s %7s %8s %8s %6s %7s %5s %s' % ('job','E_pair','E_solo','E_int','E_trap','D','F_B','F_Bc','|FA-FB|','f_mid','Q','fin'))
out = {}
for nm, Ra, ka, Rb, kb in rows:
    p = L(Ra, ka); s = L(Rb, kb)
    if not p or not s: print(nm, 'manque'); continue
    Ei = p['E_phys'] - 2 * s['E_phys']; out[nm] = (Ei, p)
    print('%-20s %8.2f %8.2f %8.2f %7.2f %7.2f %8.3f %8.3f %6.3f %7.2f %5.2f %s' % (nm, p['E_phys'], s['E_phys'], Ei, p['E_trap'], p['D'], p['F_int_B'], p['F_int_B_centree'], p['diag_FA_FB'], p['f_mid'], p['Q'], fin(Ra, ka)))
print('solo: ', {k: (round(L(R7,k)['E_phys'],3), round(L(R7,k)['Q'],3), fin(R7,k)) for k in ('s003','d24solo','l48solo')})
for k in ('f12', 'f16'):
    p = L(R7, k)
    print('%-5s libre: E_pair=%.3f  E_int=E_pair-2*%.2f=%.2f  D=%.2f XA=%.2f XB=%.2f Q=%.3f rho_min=%.3f f_mid=%.1f  E_pair/E_solo=%.4f (2^(3/4)=%.4f)  %s' % (k, p['E_phys'], EF, p['E_phys']-2*EF, p['D'], p['XA'], p['XB'], p['Q'], p['rho_min'], p['f_mid'], p['E_phys']/EF, 2**0.75, fin(R7, k)))
a, b = L(R7,'f12'), L(R7,'f16'); print('f12 vs f16: |dE|/E = %.2e' % (abs(a['E_phys']-b['E_phys'])/a['E_phys']))
# coherence dE/dD = -F
print('\n-dE/dD vs F moyen (E_int sous piege, x0 differents: indicatif)')
pts = [(out[k][1]['D'], out[k][0], out[k][1]['F_int_B_centree']) for k in ('r16 (x0=8,k.01)','r20 (x0=10,k.01)','d24 (x0=12,k.01)','d28 (part246)') if k in out]
for (D1,E1,F1),(D2,E2,F2) in zip(pts, pts[1:]):
    print('D %.2f->%.2f  dE/dD=%.3f   -Fmoy=%.3f' % (D1, D2, (E2-E1)/(D2-D1), -(F1+F2)/2))
if 'd24 (x0=12,k.01)' in out and 'd28 (part246)' in out:
    F24 = out['d24 (x0=12,k.01)'][1]['F_int_B']; F28 = out['d28 (part246)'][1]['F_int_B']
    import math; print('F24/F28=%.2f  exposant local n (F~D^-n) = %.2f' % (F24/F28, math.log(F24/F28)/math.log(out['d28 (part246)'][1]['D']/out['d24 (x0=12,k.01)'][1]['D'])))

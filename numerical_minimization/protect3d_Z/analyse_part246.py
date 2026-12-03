"""part246 : deux corps sous piege. E_int = E_phys(paire) - 2 E_phys(solo meme x0, meme kappa). Usage : python3 analyse_part246.py"""
import json, glob, os, re
R = '../../resultats/part246'
def L(k):
    p = f'{R}/{k}/paire_{k}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def fin(k):
    lg = glob.glob(f'{R}/{k}/relaxe_*.log')
    if not lg: return None
    t = open(lg[0]).read().strip().splitlines()
    ok = [l for l in t if l.startswith('FIN')]; last = [l for l in t if l.startswith('it ')][-1]
    g = re.search(r'\|g\|rms=([0-9.e+-]+)', last); it = re.search(r'it\s+(\d+)', last)
    return (ok[-1][:40] if ok else 'PAS DE FIN (budget)'), float(g.group(1)), int(it.group(1))
print('%-22s %8s %8s %8s %8s %7s %7s %8s %8s %8s %6s %6s %6s %s' % ('job', 'E_phys', 'Eseul_s', 'E_int', 'E_trap', 'D', 'XA', 'F_B', 'F_Bc', '|FA-FB|', 'Q', 'rmin', 'f_mid', 'fin'))
for d in (12, 16, 20, 28):
    so = L(f'd{d}_solo_trap'); Es = so['E_phys'] if so else None
    for k in (f'd{d}_same_trap', f'd{d}_same_trap_k003', f'd{d}_opp_trap'):
        r = L(k)
        if not r or (k.endswith('k003') and d != 20) or (k.endswith('opp_trap') and d != 20): continue
        Ei = r['E_phys'] - 2 * Es if Es is not None else float('nan')
        print('%-22s %8.2f %8.2f %8.2f %8.2f %7.2f %7.2f %8.3f %8.3f %8.3f %6.3f %6.3f %6.2f %s' % (k, r['E_phys'], Es if Es else float('nan'), Ei, r['E_trap'], r['D'], r['XA'], r['F_int_B'], r['F_int_B_centree'], r['diag_FA_FB'], r['Q'] if r['Q'] is not None else float('nan'), r['rho_min'], r['f_mid'], fin(k)))
    if so: print('   solo d%d : E_phys=%.2f Q=%s rho_min=%.3f f_mid=%.2f fin=%s' % (d, so['E_phys'], so['Q'], so['rho_min'], so['f_mid'], fin(f'd{d}_solo_trap')))

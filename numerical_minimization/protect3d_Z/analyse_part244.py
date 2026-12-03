"""part244 : nœud Q1 dans un fond en rotation de phase avec houle Om(x). x_odd=(sp-sm)/2, partie paire=(sp+sm)/2, temoin s0. Usage : python3 analyse_part244.py"""
import json
R = '../../resultats/part244'
H = {k: [json.loads(l) for l in open(f'{R}/{k}/p244_{k}_history.jsonl')] for k in ('sp', 'sm', 's0')}
print('finished', {k: json.load(open(f'{R}/{k}/p244_{k}_state.json')).get('finished') for k in H})
n = min(len(v) for v in H.values())
print('t   | x4 sp, sm, s0 | x_odd, x_even | y4 sp,sm,s0 | z4 sp,sm,s0 | Qabs sp,sm,s0 | rho_min sp,sm,s0 | Hcons rel sp,sm,s0')
for i in range(0, n, 4):
    g = lambda k, f: H[k][i][f]
    t = g('sp', 't'); x = [g(k, 'x4') for k in ('sp', 'sm', 's0')]
    print('%4.1f | %7.3f %7.3f %7.3f | %7.3f %7.3f | %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f | %5.3f %5.3f %5.3f | %5.3f %5.3f %5.3f | %.1e %.1e %.1e' % (
        (t,) + tuple(x) + ((x[0] - x[1]) / 2, (x[0] + x[1]) / 2) + tuple(g(k, 'y4') for k in ('sp', 'sm', 's0')) + tuple(g(k, 'z4') for k in ('sp', 'sm', 's0')) +
        tuple(g(k, 'Qabs') for k in ('sp', 'sm', 's0')) + tuple(g(k, 'rho_min') for k in ('sp', 'sm', 's0')) +
        tuple(abs(H[k][i]['Hcons'] / H[k][0]['Hcons'] - 1) if 'Hcons' in H[k][i] else float('nan') for k in ('sp', 'sm', 's0'))))

"""part235 : statistiques par coquilles r des champs de deux runs (snapshots float16 phi, 4 composantes) ; sortie JSON.
usage : python3 -I shell_stats_part235.py TAG_A TAG_B N H TMAX OUT.json  (A = reference sans eponge, B = avec eponge)
D(t,coquille) = moyenne de |phi_B - phi_A|^2 ; RA/RB = moyenne de |phi(t) - phi(0)|^2 (phi(0)=init.npy) ; coquilles r<12, 12-18, 18-24, 24-40, >40 (origine = centre de la grille, comme SIG de dyn186c)."""
import sys, json, numpy as np
ta, tb, N, h, tmax, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
x = (np.arange(N) - N / 2 + 0.5) * h
r = np.sqrt(x[:, None, None]**2 + x[None, :, None]**2 + x[None, None, :]**2)
edges = [0, 12, 18, 24, 40, 1e9]; masks = [(r >= a) & (r < b) for a, b in zip(edges[:-1], edges[1:])]
phi0 = np.load('init.npy').astype(np.float64)
res = dict(edges=edges, npts=[int(m.sum()) for m in masks], t=[], D=[], RA=[], RB=[])
for t in range(1, tmax + 1):
    try:
        A = np.load(f'snap_{ta}_t{t:04d}.npy').astype(np.float64); B = np.load(f'snap_{tb}_t{t:04d}.npy').astype(np.float64)
    except FileNotFoundError: continue
    dAB = ((B - A)**2).sum(0); rA = ((A - phi0)**2).sum(0); rB = ((B - phi0)**2).sum(0)
    res['t'].append(t); res['D'].append([float(dAB[m].mean()) for m in masks]); res['RA'].append([float(rA[m].mean()) for m in masks]); res['RB'].append([float(rB[m].mean()) for m in masks])
json.dump(res, open(out, 'w'))
print(json.dumps(res)[:400])

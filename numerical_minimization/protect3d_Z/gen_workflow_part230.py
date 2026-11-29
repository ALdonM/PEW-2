"""part230 : test d'ORIENTATION de Q3 (derive transverse impaire en g, part229 analyses). Le champ de depart relaxe de Q3 (L48, run 45843848874) est tourne de 90 deg
autour de x (axes y,z) ou autour de y (axes x,z) -- rotation exacte sur le reseau, les composantes du champ sont des scalaires d'espace -- puis lache dans la pente +-g (SPREF, T=12).
 rx : si la derive (y,z) tourne avec le noeud (z -> y), c'est un effet d'orientation ; si elle reste, autre cause.
 ry : x_odd change-t-il (>2 %) quand l'axe du noeud change par rapport a la force ? alors l'equivalence depend de l'orientation."""
import gen_workflow_part229 as G
Q3 = G.Q3
G.JOBS.clear()
for rot in ('rx', 'ry'):
    for s, g in (('gp', '0.02'), ('gm', '-0.02')):
        G.JOBS[f'Q3_{rot}_{s}'] = (Q3, dict(GRADA=g, T_END='12'))
HEAD = G.HEAD.replace('part229 relances courtes L48 apres audit (sans eponge, identite KF KTA, temoins g0)', 'part230 test orientation de Q3 par rotation de 90 degres du champ de depart')
def job(key):
    t = G.job(key).replace(f'p229_{key}', f'p230_{key}').replace('part229', 'part230')
    ax = '(2, 3)' if '_rx_' in key else '(1, 3)'
    old = "np.save('init.npy', np.load('depart/relaxe_Q3_nu0.npy').astype(np.float32))"
    assert old in t
    return t.replace(old, f"np.save('init.npy', np.ascontiguousarray(np.rot90(np.load('depart/relaxe_Q3_nu0.npy').astype(np.float32), k=1, axes={ax})))")
if __name__ == '__main__':
    open('../../.github/workflows/pew-part230-orientation-Q3.yml', 'w').write(HEAD + ''.join(job(k) for k in G.JOBS))

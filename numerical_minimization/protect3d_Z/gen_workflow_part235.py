"""part235 : fin du dossier eponge. (R) reg_gp : Q1 L48 g=+0,02 V0ROT=0,12, sans eponge puis SPRB=40, snapshots t=1..12 + statistiques par coquilles ;
(V) v0_gp/v0_gm : Q1 L48 V0ROT=0, sans eponge puis SPRB=40 (attribution du +8 % de x_odd a V0ROT) ; (Q) q2_/q3_ {gp,gm} : Q2/Q3 L48 V0ROT=0, sans eponge puis SPRB=40 (ref p227 : SPR0=18,SPRB=24) ;
(L) q2L64_none_{gp,gm} : Q2 L64 sans eponge (ref p226 : SPR0=24,SPRB=32). Reutilise gen_workflow_part233. Predictions : claude/claude_PREDICTIONS_20261130_part235_avant_resultats.md"""
import gen_workflow_part233 as G
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines, Q1, Q3OLD, Q2L64
Q2 = ('champ_relaxe_Q2_nu0', 45795701519, 'relaxe_Q2_nu0.npy')
HEAD5 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part235 eponge fin (regions, V0ROT, Q2 Q3, L64)")
NONE = dict(SPR0='0', SPRB='0'); E40 = dict(SPR0='18', SPRB='40')
def multi(key, src, runs, post=None):
    """runs = [(tag, over)] executes sequentiellement dans un job ; post = commande apres les runs (statistiques)"""
    L = [f"  {key}:", f"    name: part235 {key}"] + PRE + dl(src[0], src[1]) + ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/{src[2]}').astype(np.float32))\""]
    tags = []
    for tag, over in runs:
        L += [f"      - name: Chute {tag}"] + envlines(dict(BASE, **over)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log"]; tags.append(tag)
    if post: L += ["      - name: Statistiques par coquilles", "        if: always()", f"        run: {post}"]
    files = " ".join(f"{t}_history.jsonl {t}_params.json {t}_state.json run_{t}.log" for t in tags) + (" shell_stats.json" if post else "")
    L += ["      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part235/{key}; cp {files} ../../resultats/part235/{key}/ 2>/dev/null || true",
          "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
          f"          git add resultats/part235/{key}; git commit -q -m 'part235 {key}' || exit 0",
          "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
C1 = dict(KTA='0', NITER='1', KF='1', T_END='12', MEAS='0.25', MEASP='1')
if __name__ == '__main__':
    J = []
    J.append(multi('reg_gp', Q1, [('p235_reg_none_gp', dict(C1, V0ROT='0.12', GRADA='0.02', SNAP='1', **NONE)), ('p235_reg_40_gp', dict(C1, V0ROT='0.12', GRADA='0.02', SNAP='1', **E40))],
                   post="python3 -I shell_stats_part235.py p235_reg_none_gp p235_reg_40_gp 96 0.5 12 shell_stats.json"))
    for s, g in (('gp', '0.02'), ('gm', '-0.02')):
        J.append(multi(f'v0_{s}', Q1, [(f'p235_v0_none_{s}', dict(C1, V0ROT='0.0', GRADA=g, **NONE)), (f'p235_v0_40_{s}', dict(C1, V0ROT='0.0', GRADA=g, **E40))]))
        J.append(multi(f'q2_{s}', Q2, [(f'p235_q2_none_{s}', dict(C1, V0ROT='0.0', GRADA=g, **NONE)), (f'p235_q2_40_{s}', dict(C1, V0ROT='0.0', GRADA=g, **E40))]))
        J.append(multi(f'q3_{s}', Q3OLD, [(f'p235_q3_none_{s}', dict(C1, V0ROT='0.0', GRADA=g, **NONE)), (f'p235_q3_40_{s}', dict(C1, V0ROT='0.0', GRADA=g, **E40))]))
        J.append(multi(f'q2L64_none_{s}', Q2L64, [(f'p235_q2L64_none_{s}', dict(C1, N='128', NB='128', MEAS='0.5', V0ROT='0.0', GRADA=g, **NONE))]))
    open('../../.github/workflows/pew-part235-eponge-fin.yml', 'w').write(HEAD5 + "".join(J))

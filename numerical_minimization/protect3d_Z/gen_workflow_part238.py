"""part238 : paire de Q1 (L64, N=128, h=0.5, nu=0) a coeurs figes (rc=5) RELAXEE statiquement (halo_relax --free, comme part187f mais nu=0), puis RELACHEE en dynamique (dyn186c, GRADA=0, V0ROT=0, sans eponge, T=12).
d = 12, 16, 20, 28 ; charges same/opp ; direction x. Job A (relaxation + energie d'interaction) -> artefact -> job B (dynamique, needs A). Predictions : claude/claude_PREDICTIONS_20261201_part238_avant_resultats.md"""
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines
Q1L64 = ('champ_relaxe_Q1_nu0_L64', 45895033007, 'relaxe_Q1_nu0_L64.npy')
HEAD8 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part238 paire relaxee a coeurs figes puis relachee (L64)")
C = dict(KTA='0', NITER='1', KF='1', T_END='12', MEAS='0.5', MEASP='1', N='128', NB='128', V0ROT='0.0', GRADA='0.0', SPR0='0', SPRB='0', NU='0')
GIT = ["          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../.."]
def push(key, extra=""):
    return GIT + [f"          git add resultats/part238/{key}; git commit -q -m 'part238 {key}{extra}' || exit 0",
                  "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
def jobA(d, ch):
    k = f"d{d}_{ch}"
    L = [f"  A_{k}:", f"    name: part238 relax {k}"] + PRE + dl(Q1L64[0], Q1L64[1]) + [
        "      - name: Depart de la paire (coeurs figes)", f"        run: python paire_depart.py depart/{Q1L64[2]} --h 0.5 --dir x --s {d} --charge {ch} --rc 5 --tag {k}",
        "      - name: Relaxation statique (nu=0)", f"        run: python halo_relax.py --in depart_{k}.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --free libre_{k}.npy --maxit 3000 --save 200 --tmax 17500 --no-degree --out relaxe_{k}.npy | tee relaxe_{k}.log",
        "      - name: Artefact", "        uses: actions/upload-artifact@v4", "        with:", f"          name: pair238_{k}", f"          path: numerical_minimization/protect3d_Z/relaxe_{k}.npy", "          if-no-files-found: error", "          retention-days: 30",
        "      - name: Energie d'interaction", "        if: always()", f"        run: python paire_mesure.py relaxe_{k}.npy --seul depart/{Q1L64[2]} --nu 0 --h 0.5 --tag {k} --out paire_{k}.json | tee paire_{k}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part238/{k}; cp relaxe_{k}.log paire_{k}.json paire_{k}.log ../../resultats/part238/{k}/ 2>/dev/null || true"] + push(k, " relax")
    return "\n".join(L) + "\n"
def jobB(d, ch):
    k = f"d{d}_{ch}"; tag = f"p238_{k}"
    L = [f"  B_{k}:", f"    name: part238 chute {k}", f"    needs: A_{k}"] + PRE + [
        "      - name: Paire relaxee", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair238_{k}", "          path: numerical_minimization/protect3d_Z/depart",
        "      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/relaxe_{k}.npy').astype(np.float32))\"",
        "      - name: Chute"] + envlines(dict(BASE, **C)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part238/{k}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part238/{k}/ 2>/dev/null || true"] + push(k, " chute")
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    K = [(d, ch) for d in (12, 16, 20, 28) for ch in ('same', 'opp')]
    open('../../.github/workflows/pew-part238-paire-relaxee.yml', 'w').write(HEAD8 + "".join(jobA(*k) for k in K) + "".join(jobB(*k) for k in K))

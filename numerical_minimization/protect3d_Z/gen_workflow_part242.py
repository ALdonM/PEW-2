"""part242 : reprise des deux corps part238 non converges (d20_opp, d12_same) : relaxation reprise depuis l'artefact part238 (run 46647914085), puis dynamique (memes parametres que part238, T=12).
Predictions Pw1-Pw5 : claude/claude_PREDICTIONS_20261202_part242_part241b_avant_resultats.md"""
import gen_workflow_part238 as G
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part242 deux corps repris")
Q1 = G.Q1L64; RUN238 = 46647914085
def push(key, extra=""):
    return G.GIT + [f"          git add resultats/part242/{key}; git commit -q -m 'part242 {key}{extra}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
def jobA(d, ch):
    k = f"d{d}_{ch}"
    L = [f"  A_{k}:", f"    name: part242 relax {k}"] + PRE + dl(Q1[0], Q1[1]) + dl(f"pair238_{k}", RUN238) + [
        "      - name: Masque libre (paire_depart, deterministe)", f"        run: python paire_depart.py depart/{Q1[2]} --h 0.5 --dir x --s {d} --charge {ch} --rc 5 --tag {k}",
        "      - name: Reprise de la relaxation (nu=0)", f"        run: python halo_relax.py --in depart/relaxe_{k}.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --free libre_{k}.npy --maxit 3000 --save 200 --tmax 17500 --no-degree --out relaxe2_{k}.npy | tee relaxe2_{k}.log",
        "      - name: Artefact", "        uses: actions/upload-artifact@v4", "        with:", f"          name: pair242_{k}", f"          path: numerical_minimization/protect3d_Z/relaxe2_{k}.npy", "          if-no-files-found: error", "          retention-days: 30",
        "      - name: Energie d'interaction", "        if: always()", f"        run: python paire_mesure.py relaxe2_{k}.npy --seul depart/{Q1[2]} --nu 0 --h 0.5 --tag {k} --out paire_{k}.json | tee paire_{k}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part242/{k}; cp relaxe2_{k}.log paire_{k}.json paire_{k}.log ../../resultats/part242/{k}/ 2>/dev/null || true"] + push(k, " relax")
    return "\n".join(L) + "\n"
def jobB(d, ch):
    k = f"d{d}_{ch}"; tag = f"p242_{k}"
    L = [f"  B_{k}:", f"    name: part242 chute {k}", f"    needs: A_{k}"] + PRE + [
        "      - name: Paire relaxee", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair242_{k}", "          path: numerical_minimization/protect3d_Z/depart",
        "      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/relaxe2_{k}.npy').astype(np.float32))\"",
        "      - name: Chute"] + envlines(dict(BASE, **G.C)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part242/{k}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part242/{k}/ 2>/dev/null || true"] + push(k, " chute")
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    K = [(12, 'same'), (20, 'opp')]
    open('../../.github/workflows/pew-part242-deux-corps.yml', 'w').write(H + "".join(jobA(*k) for k in K) + "".join(jobB(*k) for k in K))

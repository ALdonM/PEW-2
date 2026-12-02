"""part243 : deux corps same, coeurs figes plus gros (rc=7.5 a d=16 ; rc=8 a d=20 temoin). Chaine part238 (paire_depart -> halo_relax -> paire_mesure -> dyn186c). Predictions Pv1-Pv5 : claude/claude_PREDICTIONS_20261202_part243_avant_resultats.md"""
import gen_workflow_part238 as G
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part243 deux corps same coeurs plus gros")
Q1 = G.Q1L64
def push(key, extra=""):
    return G.GIT + [f"          git add resultats/part243/{key}; git commit -q -m 'part243 {key}{extra}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
def jobA(d, ch, rc):
    k = f"d{d}_{ch}_rc{str(rc).replace('.', 'p')}"
    L = [f"  A_{k}:", f"    name: part243 relax {k}"] + PRE + dl(Q1[0], Q1[1]) + [
        "      - name: Depart de la paire (coeurs figes)", f"        run: python paire_depart.py depart/{Q1[2]} --h 0.5 --dir x --s {d} --charge {ch} --rc {rc} --tag {k}",
        "      - name: Relaxation statique (nu=0)", f"        run: python halo_relax.py --in depart_{k}.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --free libre_{k}.npy --maxit 3000 --save 200 --tmax 17500 --no-degree --out relaxe_{k}.npy | tee relaxe_{k}.log",
        "      - name: Artefact", "        uses: actions/upload-artifact@v4", "        with:", f"          name: pair243_{k}", f"          path: numerical_minimization/protect3d_Z/relaxe_{k}.npy", "          if-no-files-found: error", "          retention-days: 30",
        "      - name: Energie d'interaction", "        if: always()", f"        run: python paire_mesure.py relaxe_{k}.npy --seul depart/{Q1[2]} --nu 0 --h 0.5 --tag {k} --out paire_{k}.json | tee paire_{k}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part243/{k}; cp relaxe_{k}.log paire_{k}.json paire_{k}.log ../../resultats/part243/{k}/ 2>/dev/null || true"] + push(k, " relax")
    return k, "\n".join(L) + "\n"
def jobB(k):
    tag = f"p243_{k}"
    L = [f"  B_{k}:", f"    name: part243 chute {k}", f"    needs: A_{k}"] + PRE + [
        "      - name: Paire relaxee", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair243_{k}", "          path: numerical_minimization/protect3d_Z/depart",
        "      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/relaxe_{k}.npy').astype(np.float32))\"",
        "      - name: Chute"] + envlines(dict(BASE, **G.C)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part243/{k}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part243/{k}/ 2>/dev/null || true"] + push(k, " chute")
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    A = [jobA(16, 'same', 7.5), jobA(20, 'same', 8)]
    open('../../.github/workflows/pew-part243-same-coeurs-gros.yml', 'w').write(H + "".join(a[1] for a in A) + "".join(jobB(a[0]) for a in A))

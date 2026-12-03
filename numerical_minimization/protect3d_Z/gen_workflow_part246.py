"""part246 : deux corps relaxes SOUS PIEGE (tous les sites libres) : piege harmonique sur la densite de Faddeev f' = f (1 + kappa (|x|-x0)^2), x0=d/2, kappa=0,01 (halo_relax_pen.py --trap). A l'equilibre, force du piege = force d'interaction (paire_pen_mesure.py).
Jobs : d12/16/20/28 same, d20 opp, d20 same kappa=0,003 (sensibilite), + noeud seul sous piege aux 4 x0 (reference E_seul(piege)). Depart : paire_depart.py --rc 0.1 (aucun site fige). Predictions : claude/claude_PREDICTIONS_20261203_part246_avant_resultats.md"""
import gen_workflow_part238 as G
from gen_workflow_part233 import PRE, HEAD, dl
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part246 deux corps relaxes sous piege")
Q1 = G.Q1L64; KAP = 0.01   # 0,05 refuse par l'audit (detruit la charge) ; 0,01 conserve Q a N=64
def job(d, ch, KAP=KAP, solo=False):
    k = (f"d{d}_solo_trap" if solo else f"d{d}_{ch}_trap" + ('' if KAP == 0.01 else f"_k{KAP:g}")); x0 = d / 2
    L = [f"  {k}:", f"    name: part246 {k}"] + PRE + dl(Q1[0], Q1[1]) + [
        "      - name: Depart de la paire (aucun site fige)", (f"        run: python solo_depart.py depart/{Q1[2]} --s {d} --tag {k}" if solo else f"        run: python paire_depart.py depart/{Q1[2]} --h 0.5 --dir x --s {d} --charge {ch} --rc 0.1 --tag {k}"),
        "      - name: Relaxation sous piege (nu=0)", f"        run: python halo_relax_pen.py --in depart_{k}.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap {x0:g},{KAP} --maxit 3000 --save 200 --tmax 17500 --no-degree --out relaxe_{k}.npy | tee relaxe_{k}.log",
        "      - name: Artefact", "        uses: actions/upload-artifact@v4", "        with:", f"          name: pair246_{k}", f"          path: numerical_minimization/protect3d_Z/relaxe_{k}.npy", "          if-no-files-found: error", "          retention-days: 30",
        "      - name: Mesure (energie physique, centroides, force du piege)", "        if: always()", f"        run: python paire_pen_mesure.py relaxe_{k}.npy --seul depart/{Q1[2]} --x0 {x0:g} --kappa {KAP} --nu 0 --h 0.5 --tag {k} --out paire_{k}.json | tee paire_{k}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part246/{k}; cp relaxe_{k}.log paire_{k}.json paire_{k}.log ../../resultats/part246/{k}/ 2>/dev/null || true"] + G.GIT + [
        f"          git add resultats/part246/{k}; git commit -q -m 'part246 {k}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
JOBS = [(12, 'same', KAP, False), (16, 'same', KAP, False), (20, 'same', KAP, False), (28, 'same', KAP, False), (20, 'opp', KAP, False), (20, 'same', 0.003, False)] + [(d, 'same', KAP, True) for d in (12, 16, 20, 28)]
if __name__ == '__main__':
    open('../../.github/workflows/pew-part246-deux-corps-piege.yml', 'w').write(H + "".join(job(d, c, kp, so) for d, c, kp, so in JOBS))

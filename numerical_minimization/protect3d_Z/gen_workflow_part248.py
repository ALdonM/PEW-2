"""part248 : barriere entre D=14 et 24 (d18, d22 + solos x0=9, 11) et reprises r20b, f12b, f16b depuis part247 (run 47104745061).
Predictions : claude/claude_PREDICTIONS_20261203_part248_avant_resultats.md"""
import gen_workflow_part238 as G
from gen_workflow_part233 import PRE, HEAD, dl
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part248 barriere deux corps et reprises")
Q1 = G.Q1L64; RUN247 = 47104745061
RELAX = "python halo_relax_pen.py --in {inp} --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 {trap} --maxit 3000 --save 200 --tmax 17500 --no-degree --out relaxe_{k}.npy | tee relaxe_{k}.log"
def job(k, start, trap, x0, kap, pre=None):
    L = [f"  {k}:", f"    name: part248 {k}"] + PRE + dl(Q1[0], Q1[1]) + (dl(f"pair247_{pre}", RUN247) if pre else []) + [
        "      - name: Depart", f"        run: {start}",
        "      - name: Relaxation", f"        run: {RELAX.format(inp='depart_' + k + '.npy' if not pre else 'depart/relaxe_' + pre + '.npy', trap=trap, k=k)}",
        "      - name: Artefact", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: pair248_{k}", f"          path: numerical_minimization/protect3d_Z/relaxe_{k}.npy", "          if-no-files-found: ignore", "          retention-days: 30",
        "      - name: Mesure", "        if: always()", f"        run: python paire_pen_mesure.py relaxe_{k}.npy --seul depart/{Q1[2]} --x0 {x0:g} --kappa {kap:g} --nu 0 --h 0.5 --tag {k} --out paire_{k}.json | tee paire_{k}.log",
        "      - name: Resultats en artefact", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: res248_{k}", f"          path: |\n            numerical_minimization/protect3d_Z/relaxe_{k}.log\n            numerical_minimization/protect3d_Z/paire_{k}.json\n            numerical_minimization/protect3d_Z/paire_{k}.log", "          if-no-files-found: ignore", "          retention-days: 30",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part248/{k}; cp relaxe_{k}.log paire_{k}.json paire_{k}.log ../../resultats/part248/{k}/ 2>/dev/null || true"] + G.GIT + [
        f"          git add resultats/part248/{k}; git commit -q -m 'part248 {k}' || exit 0",
        "          ok=0; for i in $(seq 1 60); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 240 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
S = f"depart/{Q1[2]}"
pair = lambda k, d: f"python paire_depart.py {S} --h 0.5 --dir x --s {d} --charge same --rc 0.1 --tag {k}"
solo = lambda k, d: f"python solo_depart.py {S} --s {d} --tag {k}"
J = [
 job('d18', pair('d18', 18), '--trap 9,0.01', 9, 0.01),
 job('d22', pair('d22', 22), '--trap 11,0.01', 11, 0.01),
 job('d18solo', solo('d18solo', 18), '--trap 9,0.01', 9, 0.01),
 job('d22solo', solo('d22solo', 22), '--trap 11,0.01', 11, 0.01),
 job('r20b', 'true', '--trap 10,0.01', 10, 0.01, 'r20'),
 job('f12b', 'true', '', 0, 0, 'f12'),
 job('f16b', 'true', '', 0, 0, 'f16'),
]
if __name__ == '__main__':
    open('../../.github/workflows/pew-part248-barriere-reprises.yml', 'w').write(H + "".join(J))

"""part247 : suites de part246 (Q1 L64 N=128 h=0,5 nu=0). Jobs : reprises r16/r20 (piege kappa=0,01), solo kappa=0,003, d24 same + solo, boite L48 (N=96) d20 same + solo, relaxations LIBRES f12/f16 depuis les champs finaux de part246.
Predictions : claude/claude_PREDICTIONS_20261203_part247_avant_resultats.md"""
import gen_workflow_part238 as G
from gen_workflow_part233 import PRE, HEAD, dl
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part247 suites deux corps sous piege")
Q1 = G.Q1L64; RUN246 = 47051275598
RELAX = "python halo_relax_pen.py --in {inp} --N {N} --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 {trap} --maxit 3000 --save 200 --tmax 17500 --no-degree --out relaxe_{k}.npy | tee relaxe_{k}.log"
def job(k, start, N, trap, x0, kap, seul, pre246=None):
    L = [f"  {k}:", f"    name: part247 {k}"] + PRE + dl(Q1[0], Q1[1]) + (dl(f"pair246_{pre246}", RUN246) if pre246 else []) + [
        "      - name: Depart", f"        run: {start}",
        "      - name: Relaxation", f"        run: {RELAX.format(inp='depart_' + k + '.npy' if not pre246 else 'depart/relaxe_' + pre246 + '.npy', N=N, trap=trap, k=k)}",
        "      - name: Artefact", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: pair247_{k}", f"          path: numerical_minimization/protect3d_Z/relaxe_{k}.npy", "          if-no-files-found: ignore", "          retention-days: 30",
        "      - name: Mesure", "        if: always()", f"        run: python paire_pen_mesure.py relaxe_{k}.npy --seul {seul} --x0 {x0:g} --kappa {kap:g} --nu 0 --h 0.5 --tag {k} --out paire_{k}.json | tee paire_{k}.log",
        "      - name: Resultats en artefact", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: res247_{k}", f"          path: |\n            numerical_minimization/protect3d_Z/relaxe_{k}.log\n            numerical_minimization/protect3d_Z/paire_{k}.json\n            numerical_minimization/protect3d_Z/paire_{k}.log", "          if-no-files-found: ignore", "          retention-days: 30",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part247/{k}; cp relaxe_{k}.log paire_{k}.json paire_{k}.log ../../resultats/part247/{k}/ 2>/dev/null || true"] + G.GIT + [
        f"          git add resultats/part247/{k}; git commit -q -m 'part247 {k}' || exit 0",
        "          ok=0; for i in $(seq 1 40); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 120 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
S = f"depart/{Q1[2]}"
pair = lambda k, d: f"python paire_depart.py {S} --h 0.5 --dir x --s {d} --charge same --rc 0.1 --tag {k}"
solo = lambda k, d: f"python solo_depart.py {S} --s {d} --tag {k}"
J = [
 job('r16', 'true', 128, '--trap 8,0.01', 8, 0.01, S, 'd16_same_trap'),
 job('r20', 'true', 128, '--trap 10,0.01', 10, 0.01, S, 'd20_same_trap'),
 job('s003', solo('s003', 20), 128, '--trap 10,0.003', 10, 0.003, S),
 job('d24', pair('d24', 24), 128, '--trap 12,0.01', 12, 0.01, S),
 job('d24solo', solo('d24solo', 24), 128, '--trap 12,0.01', 12, 0.01, S),
 job('l48d20', f"python crop_noeud.py {S} node48.npy && python paire_depart.py node48.npy --h 0.5 --dir x --s 20 --charge same --rc 0.1 --tag l48d20", 96, '--trap 10,0.01', 10, 0.01, 'node48.npy'),
 job('l48solo', f"python crop_noeud.py {S} node48.npy && python solo_depart.py node48.npy --s 20 --tag l48solo", 96, '--trap 10,0.01', 10, 0.01, 'node48.npy'),
 job('f12', 'true', 128, '', 0, 0, S, 'd12_same_trap'),
 job('f16', 'true', 128, '', 0, 0, S, 'd16_same_trap'),
]
if __name__ == '__main__':
    open('../../.github/workflows/pew-part247-suites-deux-corps.yml', 'w').write(H + "".join(J))

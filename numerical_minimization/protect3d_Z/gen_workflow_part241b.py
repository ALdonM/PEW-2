"""part241b : Poisson hors ligne, kappa = 1/alpha_EM (137.036), alpha_EM (0.0072974) et 10, memes noeuds Q1-Q3 L64. Predictions Pa1-Pa3 : claude/claude_PREDICTIONS_20261202_part242_part241b_avant_resultats.md"""
from gen_workflow_part233 import PRE, HEAD, dl
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part241b Poisson kappa 1 sur alpha")
def job(q):
    L = [f"  poisson_{q}:", f"    name: part241b poisson_{q}"] + PRE + dl(f'champ_relaxe_{q}_nu0_L64', 45895033007) + [
        "      - name: Poisson", f"        run: python3 poisson_A241.py depart/relaxe_{q}_nu0_L64.npy ../../resultats/part215/comp_{q}_nu0_L64.json poisson_{q}_alpha.json --kappas 0.0072974,10,137.036 2>&1 | tee poisson_{q}_alpha.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part241b; cp poisson_{q}_alpha.json poisson_{q}_alpha.log ../../resultats/part241b/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part241b; git commit -q -m 'part241b poisson_{q}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    open('../../.github/workflows/pew-part241b-poisson-alpha.yml', 'w').write(H + "".join(job(q) for q in ('Q1', 'Q2', 'Q3')))

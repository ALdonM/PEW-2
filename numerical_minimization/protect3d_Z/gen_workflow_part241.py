"""part241 : calcul hors ligne de la porteuse A sans masse (Poisson) autour des noeuds relaxes L64 Q1, Q2, Q3. Cadrage et predictions Pq1-Pq5 : claude/claude_CADRAGE_20261202_lagrangien_noeud_porteuse.md"""
from gen_workflow_part233 import PRE, HEAD, dl
HEAD41 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part241 porteuse sans masse Poisson hors ligne")
def job(q):
    L = [f"  poisson_{q}:", f"    name: part241 poisson_{q}"] + PRE + dl(f'champ_relaxe_{q}_nu0_L64', 45895033007) + [
        "      - name: Poisson", f"        run: python3 poisson_A241.py depart/relaxe_{q}_nu0_L64.npy ../../resultats/part215/comp_{q}_nu0_L64.json poisson_{q}.json --kappas 2,100,300,1000 2>&1 | tee poisson_{q}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part241; cp poisson_{q}.json poisson_{q}.log ../../resultats/part241/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part241; git commit -q -m 'part241 poisson_{q}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    open('../../.github/workflows/pew-part241-poisson.yml', 'w').write(HEAD41 + "".join(job(q) for q in ('Q1', 'Q2', 'Q3')))

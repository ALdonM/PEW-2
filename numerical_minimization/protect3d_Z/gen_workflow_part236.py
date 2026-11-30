"""part236 : profil delta(r)=<1-rho> des champs relaxes L64 (Q1, Q2, Q3), analyse seule. Predictions : claude/claude_PREDICTIONS_20261130_part236_source_gravite_avant_resultats.md"""
from gen_workflow_part233 import PRE, HEAD, dl
HEAD6 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part236 profil d amplitude autour des noeuds relaxes L64")
CF = {'Q1': 0.834, 'Q2': 0.853, 'Q3': 0.845}
def job(q):
    L = [f"  prof_{q}:", f"    name: part236 prof_{q}"] + PRE + dl(f'champ_relaxe_{q}_nu0_L64', 45895033007) + [
        "      - name: Profil", f"        run: python3 -I profil_rho236.py depart/relaxe_{q}_nu0_L64.npy ../../resultats/part215/comp_{q}_nu0_L64.json {CF[q]} profil_{q}.json | tee profil_{q}.log",
        "      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part236; cp profil_{q}.json profil_{q}.log ../../resultats/part236/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part236; git commit -q -m 'part236 prof_{q}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    open('../../.github/workflows/pew-part236-profil-rho.yml', 'w').write(HEAD6 + "".join(job(q) for q in ('Q1', 'Q2', 'Q3')))

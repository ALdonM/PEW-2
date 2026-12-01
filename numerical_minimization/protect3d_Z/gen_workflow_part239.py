"""part239 : plateau de la masse inerte a h=0,5 et h=0,4 (Q1 L48, g=+-0,02, V0ROT=0, sans eponge, KTA=0, T=20). Code INCHANGE (dyn186c.py), parametres seulement.
h=0,5 : champ relaxe Q1 L48 N=96 (run 44312113969) ; h=0,4 : champ relaxe_Q1_h04 N=120 (run 46383492015, part233). Predictions : claude/claude_PREDICTIONS_20261201_part239_avant_resultats.md"""
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines, Q1, H04E
Q1H04 = ('champ_relaxe_Q1_h04', 46383492015, 'relaxe_Q1_h04.npy')
HEAD9 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part239 masse inerte plateau h05 et h04")
C = dict(KTA='0', NITER='1', KF='1', T_END='20', MEAS='0.5', MEASP='1', V0ROT='0.0', SPR0='0', SPRB='0')
def job(hk, src, over, s, g):
    key = f"{hk}_{s}"; tag = f"p239_{key}"
    L = [f"  {key}:", f"    name: part239 {key}"] + PRE + dl(src[0], src[1]) + ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/{src[2]}').astype(np.float32))\"", "      - name: Chute"] + \
        envlines(dict(BASE, **C, **over, GRADA=g)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log", "      - name: Archive", "        if: always()", "        run: |",
        f"          mkdir -p ../../resultats/part239/{key}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part239/{key}/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part239/{key}; git commit -q -m 'part239 {key}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    J = [job('h05', Q1, {}, s, g) for s, g in (('gp', '0.02'), ('gm', '-0.02'))] + [job('h04', Q1H04, H04E, s, g) for s, g in (('gp', '0.02'), ('gm', '-0.02'))]
    open('../../.github/workflows/pew-part239-masse-plateau.yml', 'w').write(HEAD9 + "".join(J))

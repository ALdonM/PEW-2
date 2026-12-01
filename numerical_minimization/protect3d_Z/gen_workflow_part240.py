"""part240 : horloge interne (frequence d'oscillation du noeud apres le coup de V0ROT) dans un fond d'amplitude UNIFORME a0 = 0,95 / 1,00 / 1,05 (option A0 de dyn186c), Q1, boite L32 (N=64, cube central du champ relaxe L48 a a0),
V0ROT = 0,12 et 0,06, T=60, sans eponge, sans gradient. Test du decalage vers le rouge : exposant p_horloge = dln(omega)/dln(a0) a comparer a p_chute = 0,83. Predictions : claude/claude_PREDICTIONS_20261201_part240_avant_resultats.md"""
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines
RUN = 45967545962
HEAD0 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part240 horloge interne fond uniforme")
C = dict(N='64', NB='64', KTA='0', NITER='1', KF='1', T_END='60', MEAS='0.25', MEASP='1', GRADA='0.0', SPR0='0', SPRB='0')
def job(a, tag_a, v):
    key = f"a{tag_a}_v{v.replace('.', 'p')}"; tag = f"p240_{key}"; art = f"champ_relaxe_Q1_a{tag_a}"; f = f"relaxe_Q1_a{tag_a}.npy"
    L = [f"  {key}:", f"    name: part240 {key}"] + PRE + dl(art, RUN) + ["      - name: Cube central N=64", f"        run: python crop_init240.py depart/{f} init.npy", "      - name: Chute"] + \
        envlines(dict(BASE, **C, A0=a, V0ROT=v)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log", "      - name: Archive", "        if: always()", "        run: |",
        f"          mkdir -p ../../resultats/part240/{key}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part240/{key}/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part240/{key}; git commit -q -m 'part240 {key}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    J = [job(a, ta, v) for a, ta in (('0.95', '0p95'), ('1.0', '1p0'), ('1.05', '1p05')) for v in ('0.12', '0.06')]
    open('../../.github/workflows/pew-part240-horloge.yml', 'w').write(HEAD0 + "".join(J))

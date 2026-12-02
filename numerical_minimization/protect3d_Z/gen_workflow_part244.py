"""part244 : noeud Q1 (L48, N=96, h=0,5) dans un fond en rotation de phase avec houle Ω(x)=OMG(1+OMGSIN sin(2 pi x/L)), OMG=0,2, OMGS=1 (amplitude d'equilibre centrifuge), sans eponge, GRADA=0, KF=1, T=16.
Trois jobs : OMGSIN=+0,3 / -0,3 / 0 (temoin rotation uniforme). Option OMG* de dyn186c.py (patch_part244_OMG.diff : conditions initiales seulement). Lancement demande par Michel le 02/12 22 h 48 malgre la lecture ambigue (fond non stationnaire, cf. note part244 de vide).
Predictions : claude/claude_PREDICTIONS_20261202_part244_avant_resultats.md"""
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines, Q1
HEAD4 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part244 noeud dans houle de rotation du fond")
C = dict(KTA='0', NITER='1', KF='1', T_END='16', MEAS='0.5', MEASP='1', V0ROT='0.0', SPR0='0', SPRB='0', GRADA='0.0', OMG='0.2', OMGS='1')
def job(s, e):
    key = s; tag = f"p244_{key}"
    L = [f"  {key}:", f"    name: part244 {key}"] + PRE + dl(Q1[0], Q1[1]) + ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/{Q1[2]}').astype(np.float32))\"", "      - name: Chute"] + \
        envlines(dict(BASE, **C, OMGSIN=e)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log", "      - name: Archive", "        if: always()", "        run: |",
        f"          mkdir -p ../../resultats/part244/{key}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part244/{key}/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part244/{key}; git commit -q -m 'part244 {key}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    J = [job(s, e) for s, e in (('sp', '0.3'), ('sm', '-0.3'), ('s0', '0.0'))]
    open('../../.github/workflows/pew-part244-noeud-houle-rotation.yml', 'w').write(HEAD4 + "".join(J))

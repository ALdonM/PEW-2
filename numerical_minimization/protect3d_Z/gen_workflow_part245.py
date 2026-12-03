"""part245 : controles de part244 (Q1 L48 N=96, T=16, sans eponge, KF=1, option OMG* de dyn186c.py INCHANGEE). Jobs : e15, e60 (eps=+0,15 / +0,6), ph (eps=+0,3, OMGS=0 : phase seule), ng0 (OMG=-0,2, eps=0), ngp (OMG=-0,2, eps=+0,3).
Predictions : claude/claude_PREDICTIONS_20261203_part245_controles_part244_avant_resultats.md"""
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines, Q1
HEAD5 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part245 controles de part244")
C = dict(KTA='0', NITER='1', KF='1', T_END='16', MEAS='0.5', MEASP='1', V0ROT='0.0', SPR0='0', SPRB='0', GRADA='0.0')
def job(key, over):
    tag = f"p245_{key}"
    L = [f"  {key}:", f"    name: part245 {key}"] + PRE + dl(Q1[0], Q1[1]) + ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/{Q1[2]}').astype(np.float32))\"", "      - name: Chute"] + \
        envlines(dict(BASE, **C, **over)) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log", "      - name: Archive", "        if: always()", "        run: |",
        f"          mkdir -p ../../resultats/part245/{key}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part245/{key}/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part245/{key}; git commit -q -m 'part245 {key}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
JOBS = [('e15', dict(OMG='0.2', OMGS='1', OMGSIN='0.15')), ('e60', dict(OMG='0.2', OMGS='1', OMGSIN='0.6')), ('ph', dict(OMG='0.2', OMGS='0', OMGSIN='0.3')),
        ('ng0', dict(OMG='-0.2', OMGS='1', OMGSIN='0.0')), ('ngp', dict(OMG='-0.2', OMGS='1', OMGSIN='0.3'))]
if __name__ == '__main__':
    open('../../.github/workflows/pew-part245-controles-part244.yml', 'w').write(HEAD5 + "".join(job(k, o) for k, o in JOBS))

"""part237 : test a deux corps en boite L64 (N=128). Paire de Q1 relaxes (champ part215), separation d = 12, 16, 20 (+ temoin 28), charges same / opp, sans gradient imposé (GRADA=0), V0ROT=0, sans eponge.
Mesure : x4a, x4b (centre de Faddeev par demi-espace) -> separation d(t). Reutilise gen_workflow_part233. Predictions : claude/claude_PREDICTIONS_20261130_part237_avant_resultats.md"""
import gen_workflow_part233 as G
from gen_workflow_part233 import BASE, PRE, HEAD, dl, envlines
Q1L64 = ('champ_relaxe_Q1_nu0_L64', 45895033007, 'relaxe_Q1_nu0_L64.npy')
HEAD7 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part237 deux corps L64 (Q1 sonde / Q1 source)")
C = dict(KTA='0', NITER='1', KF='1', T_END='12', MEAS='0.5', MEASP='1', N='128', NB='128', V0ROT='0.0', GRADA='0.0', SPR0='0', SPRB='0', NU='0')
def job(d, ch):
    key = f"d{d}_{ch}"; tag = f"p237_{key}"; s = int(round(d / 1.0))   # s mailles = d/(2h) = d (h=0,5)
    L = [f"  {key}:", f"    name: part237 {key}"] + PRE + dl(Q1L64[0], Q1L64[1]) + [
        "      - name: Depart paire", f"        run: python make_pair237.py depart/{Q1L64[2]} init.npy {s} {ch}", "      - name: Chute"] + envlines(dict(BASE, **C)) + [
        f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log", "      - name: Archive", "        if: always()", "        run: |",
        f"          mkdir -p ../../resultats/part237/{key}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part237/{key}/ 2>/dev/null || true",
        "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
        f"          git add resultats/part237/{key}; git commit -q -m 'part237 {key}' || exit 0",
        "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done", "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    J = [job(d, ch) for d in (12, 16, 20) for ch in ('same', 'opp')] + [job(28, 'same')]
    open('../../.github/workflows/pew-part237-deux-corps.yml', 'w').write(HEAD7 + "".join(J))

"""part228 : Q1 boite 64 (N=128) eponge propre SPREF, +g et -g, jusqu'a t=20, en 2 tranches enchainees (A : 0->10, B : reprise 10->20).
Raison : Q1 avance a ~1700 s par unite de temps en CI (2x plus lent que Q2/Q3), donc t=20 depasse la limite de 358 min d'un job.
Les parametres sont ceux de part226 ; seule la reprise (checkpoint ck_TAG.npz passe par artefact) est nouvelle (PHIREF recharge, voir dyn186c.py)."""
ENV = dict(N='128', NB='128', H='0.5', E0='0.25', DT='0.005', T0='0', MODE='hot', TC0='1000000', TH='0', TC='0', TSTART_H='0', G0='0', WARM='0',
           MU='0.375', MEAS='0.5', SNAP='1000', TIME_BUDGET='20500', JAX_PLATFORM_NAME='cpu', OMP_NUM_THREADS='4', BARRIER='0', NOEUDS='0', KC='0',
           SEED='1', FINAL32='1', CP='0', MEANC='0', SPSIG='0.3', KW0='1', WA='1', WR='1', WV='1', KT='1', KF='1', NU='0', GRAD='0', INIT='file',
           INIT_FILE='init.npy', SPR0='24', SPRB='32', SPREF='1', RF='12', KTA='0')
HEAD = """name: PEW part228 chute de Q1 en boite 64 avec eponge propre SPREF jusqu a t=20 en deux tranches

on:
  workflow_dispatch:

permissions:
  contents: write
  actions: read

jobs:
"""
def job(sign, sl):
    tag = f"p228_Q1_{sign}"; g = '0.02' if sign == 'gp' else '-0.02'
    tend = '10' if sl == 'A' else '20'; name = f"Q1_{sign}_{sl}"
    env = dict(ENV, T_END=tend, GRADA=g)
    L = [f"  {name}:", f"    name: part228 {name}"]
    if sl == 'B': L.append(f"    needs: Q1_{sign}_A")
    L += ["    runs-on: ubuntu-24.04", "    timeout-minutes: 358", "    defaults:", "      run:", "        working-directory: numerical_minimization/protect3d_Z", "    steps:",
          "      - uses: actions/checkout@v4", "        with:", "          ref: main", "      - uses: actions/setup-python@v5", "        with:", "          python-version: '3.12'", "          cache: pip",
          "          cache-dependency-path: numerical_minimization/protect3d_Z/requirements.txt", "      - name: Install dependencies", '        run: python -m pip install -r requirements.txt "scipy>=1.15"',
          "      - name: Noeud relaxe en boite 64 (part215)", "        uses: actions/download-artifact@v4", "        with:", "          name: champ_relaxe_Q1_nu0_L64", "          run-id: 45895033007",
          "          github-token: ${{ secrets.GITHUB_TOKEN }}", "          repository: ${{ github.repository }}", "          path: numerical_minimization/protect3d_Z/depart",
          "      - name: Depart en float32", "        run: python -c \"import glob,numpy as np; np.save('init.npy', np.load('depart/relaxe_Q1_nu0_L64.npy').astype(np.float32))\""]
    if sl == 'B':
        L += ["      - name: Checkpoint de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: ck_{tag}", "          path: numerical_minimization/protect3d_Z",
              "      - name: Controle checkpoint", f"        run: ls -la ck_{tag}.npz && python -c \"import numpy as np; z=np.load('ck_{tag}.npz'); print('checkpoint t =', float(z['t']))\""]
    L += ["      - name: Chute", "        env:"] + [f"          {k}: '{v}'" for k, v in env.items()]
    L.append(f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}_{sl}.log")
    if sl == 'A':
        L += ["      - name: Checkpoint pour la tranche B", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: ck_{tag}",
              f"          path: numerical_minimization/protect3d_Z/ck_{tag}.npz", "          retention-days: 7", "          if-no-files-found: error"]
    d = f"p228_Q1_{sign}_s{1 if sl == 'A' else 2}"
    L += ["      - name: Archive", "        if: always()", "        shell: bash", "        run: |",
          f"          mkdir -p ../../resultats/part228/{d}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}_{sl}.log ../../resultats/part228/{d}/ 2>/dev/null || true",
          "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
          f"          git add resultats/part228/{d}; git commit -q -m 'part228 {name}' || exit 0",
          "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done",
          "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    open('../../.github/workflows/pew-part228-Q1-L64-tranches.yml', 'w').write(HEAD + "".join(job(s, sl) for s in ('gp', 'gm') for sl in ('A', 'B')))

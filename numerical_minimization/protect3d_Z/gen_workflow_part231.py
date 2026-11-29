"""part231 : apres l'audit du 29/11 (note claude_AUDIT_NOTE_session_20261129_part228_230...) : correctif t1 (EOM KF x KTA) + test en dt (NITER) + nouvelles mesures (Hcons, Py/Pz, xe/ye/ze, E_loc).
 id_kf1_kp_fix / id_kf1_km_fix : identite dP/dt = F avec rotation imposee V0ROT=0,12, KF=1, KTA=+-1, schema inchange (NITER=1) : attendu 1,008 +- 0,01 (ligne de base KTA=0 de part229)
 id_kf1_k0_n2 / id_kf1_kp_n2 : meme avec NITER=2 (ordre 2 en dt)
 dt_Q1_n2_gp/gm : Q1 L48 NU=0 SPREF +-g T=12 en NITER=2 vs p224 (NITER=1) ; dt_Q1_n1_d25_gp : NITER=1 dt=0,0025 (+g seul) : mesure l'erreur d'ordre 1 sur x4."""
BASE = dict(N='96', NB='96', H='0.5', E0='0.25', DT='0.005', T0='0', MODE='hot', TC0='1000000', TH='0', TC='0', TSTART_H='0', G0='0', WARM='0', MU='0.375',
            MEAS='0.25', SNAP='1000', TIME_BUDGET='20500', JAX_PLATFORM_NAME='cpu', OMP_NUM_THREADS='4', BARRIER='0', NOEUDS='0', KC='0', SEED='1', FINAL32='1',
            CP='0', MEANC='0', SPSIG='0.3', KW0='1', WA='1', WR='1', WV='1', KT='1', KF='1', NU='0', GRAD='0', INIT='file', INIT_FILE='init.npy', ALIGN='0',
            SPREF='1', SPR0='18', SPRB='24', RF='12', KTA='0', V0ROT='0.0', GRADA='0.02', T_END='16')
Q1 = ('champ_relaxe_L48_N96', 44312113969, 'relaxe_L48_N96.npy')
Q2 = ('champ_relaxe_Q2_nu0', 45795701519, 'relaxe_Q2_nu0.npy')
Q3 = ('champ_relaxe_Q3_nu0', 45843848874, 'relaxe_Q3_nu0.npy')
ROT = ('rot_Q1', 46076401826, 'rot_Q1_w150.npy')
JOBS = {
 'id_kf1_kp_fix': (Q1, dict(V0ROT='0.12', KF='1', KTA='1', T_END='8')),
 'id_kf1_km_fix': (Q1, dict(V0ROT='0.12', KF='1', KTA='-1', T_END='8')),
 'id_kf1_k0_n2': (Q1, dict(V0ROT='0.12', KF='1', KTA='0', T_END='8', NITER='2')),
 'id_kf1_kp_n2': (Q1, dict(V0ROT='0.12', KF='1', KTA='1', T_END='8', NITER='2')),
 'dt_Q1_n2_gp': (Q1, dict(GRADA='0.02', T_END='12', NITER='2')), 'dt_Q1_n2_gm': (Q1, dict(GRADA='-0.02', T_END='12', NITER='2')),
 'dt_Q1_n1_d25_gp': (Q1, dict(GRADA='0.02', T_END='12', DT='0.0025')),
}
HEAD = "name: PEW part231 correctif t1 et test en dt\n\non:\n  workflow_dispatch:\n\npermissions:\n  contents: write\n  actions: read\n\njobs:\n"
def job(key):
    (art, rid, fn), over = JOBS[key]; tag = f"p231_{key}"; env = dict(BASE, **over)
    L = [f"  {key}:", f"    name: part231 {key}", "    runs-on: ubuntu-24.04", "    timeout-minutes: 358", "    defaults:", "      run:", "        working-directory: numerical_minimization/protect3d_Z", "    steps:",
         "      - uses: actions/checkout@v4", "        with:", "          ref: main", "      - uses: actions/setup-python@v5", "        with:", "          python-version: '3.12'", "          cache: pip",
         "          cache-dependency-path: numerical_minimization/protect3d_Z/requirements.txt", "      - name: Install dependencies", '        run: python -m pip install -r requirements.txt "scipy>=1.15"',
         "      - name: Champ de depart", "        uses: actions/download-artifact@v4", "        with:", f"          name: {art}", f"          run-id: {rid}",
         "          github-token: ${{ secrets.GITHUB_TOKEN }}", "          repository: ${{ github.repository }}", "          path: numerical_minimization/protect3d_Z/depart",
         "      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/{fn}').astype(np.float32))\"",
         "      - name: Chute", "        env:"] + [f"          {k}: '{v}'" for k, v in env.items()] + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log",
         "      - name: Archive", "        if: always()", "        shell: bash", "        run: |",
         f"          mkdir -p ../../resultats/part231/{tag}; cp {tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log ../../resultats/part231/{tag}/ 2>/dev/null || true",
         "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
         f"          git add resultats/part231/{tag}; git commit -q -m 'part231 {key}' || exit 0",
         "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done",
         "          test $ok = 1"]
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    open('../../.github/workflows/pew-part231-correctif-t1-dt.yml', 'w').write(HEAD + "".join(job(k) for k in JOBS))

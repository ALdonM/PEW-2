"""part232 : campagne post-audit part231 (29/11/2026 soir). 13 jobs, workflow pew-part232-campagne.yml.
 relax_Q3_suite : re-relaxation de Q3 L48 (part214 : arret a la limite de 6000 iterations, |g|rms=2e-4) -> champ_relaxe_Q3_nu0_suite
 t1old_kp / t1old_km : id_* (rotation imposee V0ROT=0,12, KF=1, KTA=+-1, NITER=1) avec T1OLD=1 (ancien t1 non pondere) sur le NOUVEAU code : isole l'effet du correctif t1
 cons_g0_n1 / cons_g_n1 / cons_g_n2 : conservation de Hcons SANS eponge (SPR0=0), v != 0 (V0ROT=0,12), KF=1 ; g=0 ou g=+0,02 avec KTA=+1 ; NITER=1 ou 2
 aniso_Q3_ref_gp/gm, aniso_Q3_ry_gp/gm : Q3 L48 +-g (SPREF, T=12) avec tenseur d'inertie 'Iner' journalise (nouveau) ; ry = champ de depart tourne de 90 deg autour de y (axes x,z)
 t0L64_Q1/Q2/Q3 : temoins g=0 en boite 64 (N=128, SPREF, SPR0=24, SPRB=32), Q1 T=10, Q2/Q3 T=20
Code : dyn186c.py (part232 : params.json enregistre NITER/T1OLD/MEASP/RF ; mesure Iner)."""
BASE = dict(N='96', NB='96', H='0.5', E0='0.25', DT='0.005', T0='0', MODE='hot', TC0='1000000', TH='0', TC='0', TSTART_H='0', G0='0', WARM='0', MU='0.375',
            MEAS='0.25', SNAP='1000', TIME_BUDGET='20500', JAX_PLATFORM_NAME='cpu', OMP_NUM_THREADS='4', BARRIER='0', NOEUDS='0', KC='0', SEED='1', FINAL32='1',
            CP='0', MEANC='0', SPSIG='0.3', KW0='1', WA='1', WR='1', WV='1', KT='1', KF='1', NU='0', GRAD='0', INIT='file', INIT_FILE='init.npy', ALIGN='0',
            SPREF='1', SPR0='18', SPRB='24', RF='12', KTA='0', V0ROT='0.0', GRADA='0.02', T_END='16', MEASP='1', NITER='1')
Q1 = ('champ_relaxe_L48_N96', 44312113969, 'relaxe_L48_N96.npy')
Q3 = ('champ_relaxe_Q3_nu0', 45843848874, 'relaxe_Q3_nu0.npy')
L64 = {q: (f'champ_relaxe_{q}_nu0_L64', 45895033007, f'relaxe_{q}_nu0_L64.npy') for q in ('Q1', 'Q2', 'Q3')}
ID = dict(V0ROT='0.12', KF='1', T_END='8')
NOSP = dict(SPR0='0', SPRB='0', SPREF='0', V0ROT='0.12', KF='1', T_END='8')
L64E = dict(N='128', NB='128', MEAS='0.5', SPR0='24', SPRB='32', GRADA='0')
JOBS = {
 't1old_kp': (Q1, None, dict(ID, KTA='1', T1OLD='1')), 't1old_km': (Q1, None, dict(ID, KTA='-1', T1OLD='1')),
 'cons_g0_n1': (Q1, None, dict(NOSP, GRADA='0', KTA='0', NITER='1')),
 'cons_g_n1': (Q1, None, dict(NOSP, GRADA='0.02', KTA='1', NITER='1')), 'cons_g_n2': (Q1, None, dict(NOSP, GRADA='0.02', KTA='1', NITER='2')),
 'aniso_Q3_ref_gp': (Q3, None, dict(GRADA='0.02', T_END='12')), 'aniso_Q3_ref_gm': (Q3, None, dict(GRADA='-0.02', T_END='12')),
 'aniso_Q3_ry_gp': (Q3, '(1, 3)', dict(GRADA='0.02', T_END='12')), 'aniso_Q3_ry_gm': (Q3, '(1, 3)', dict(GRADA='-0.02', T_END='12')),
 't0L64_Q1': (L64['Q1'], None, dict(L64E, T_END='10')), 't0L64_Q2': (L64['Q2'], None, dict(L64E, T_END='20')), 't0L64_Q3': (L64['Q3'], None, dict(L64E, T_END='20')),
}
HEAD = "name: PEW part232 campagne post audit part231\n\non:\n  workflow_dispatch:\n\npermissions:\n  contents: write\n  actions: read\n\njobs:\n"
PRE = ["    runs-on: ubuntu-24.04", "    timeout-minutes: 358", "    defaults:", "      run:", "        working-directory: numerical_minimization/protect3d_Z", "    steps:",
       "      - uses: actions/checkout@v4", "        with:", "          ref: main", "      - uses: actions/setup-python@v5", "        with:", "          python-version: '3.12'", "          cache: pip",
       "          cache-dependency-path: numerical_minimization/protect3d_Z/requirements.txt", "      - name: Install dependencies", '        run: python -m pip install -r requirements.txt "scipy>=1.15"']
def dl(art, rid):
    return ["      - name: Champ de depart", "        uses: actions/download-artifact@v4", "        with:", f"          name: {art}", f"          run-id: {rid}",
            "          github-token: ${{ secrets.GITHUB_TOKEN }}", "          repository: ${{ github.repository }}", "          path: numerical_minimization/protect3d_Z/depart"]
def commit(tag, files, key):
    return ["      - name: Archive", "        if: always()", "        shell: bash", "        run: |",
            f"          mkdir -p ../../resultats/part232/{tag}; cp {files} ../../resultats/part232/{tag}/ 2>/dev/null || true",
            "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
            f"          git add resultats/part232/{tag}; git commit -q -m 'part232 {key}' || exit 0",
            "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done",
            "          test $ok = 1"]
def job(key):
    (art, rid, fn), ax, over = JOBS[key]; tag = f"p232_{key}"; env = dict(BASE, **over)
    load = f"np.load('depart/{fn}').astype(np.float32)"
    if ax: load = f"np.ascontiguousarray(np.rot90({load}, k=1, axes={ax}))"
    L = [f"  {key}:", f"    name: part232 {key}"] + PRE + dl(art, rid) + ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', {load})\"",
         "      - name: Chute", "        env:"] + [f"          {k}: '{v}'" for k, v in env.items()] + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log"] + \
        commit(tag, f"{tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log", key)
    return "\n".join(L) + "\n"
def relax_job():
    key, tag = 'relax_Q3_suite', 'Q3_nu0_suite'
    L = [f"  {key}:", f"    name: part232 {key}"] + PRE + dl(*Q3[:2]) + [
         "      - name: Relaxation suite (float64, L-BFGS-B) depuis le champ relaxe de part214", "        run: |",
         f"          python halo_relax.py --in depart/{Q3[2]} --N 96 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0.0 \\",
         f"            --maxit 12000 --save 250 --tmax 18000 --out relaxe_{tag}.npy | tee relaxe_{tag}.log",
         "      - name: Mesure du halo et ventilation par composante", "        if: always()", "        run: |",
         f"          python halo_mesure.py relaxe_{tag}.npy --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0.0 --tag {tag} --out halo_{tag}.json | tee halo_{tag}.log",
         f"          python halo_composantes.py relaxe_{tag}.npy --h 0.5 --e0 0.25 --nu 0.0 --tag {tag} --out comp_{tag}.json | tee comp_{tag}.log",
         "      - name: Champ relaxe en artefact", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: champ_relaxe_{tag}",
         f"          path: numerical_minimization/protect3d_Z/relaxe_{tag}.npy", "          retention-days: 30"] + \
        commit(tag, f"relaxe_{tag}.log halo_{tag}.json halo_{tag}.log comp_{tag}.json comp_{tag}.log", key)
    return "\n".join(L) + "\n"
if __name__ == '__main__':
    open('../../.github/workflows/pew-part232-campagne.yml', 'w').write(HEAD + relax_job() + "".join(job(k) for k in JOBS))

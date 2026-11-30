"""part233 : suites de part232 (30/11/2026), 4 pistes demandees par Michel. Code de calcul inchange (dyn186c.py, commit 01b3877).
 (a) t0L64_Q2_A/B : temoin g=0 Q2 en boite 64 jusqu'a t=20 en 2 tranches (part232 s'etait arrete a t=14,2 au budget) ; relax_Q3L64_suite : reprise de la relaxation de Q3 L64
 (b) aniso_nr_{ref,ry}_{gp,gm} : Q3 L48 +-g depuis l'etat relaxe de part232 ; rf_scan : Iner(t=0) a RF=6,9,16 (12 runs de T=0,25) sur l'etat de part214
 (c) sp_none/sp_ref/sp_vac/sp_weak : saut de Hcons dans 0->0,25, config de p232_cons_g_n1 avec differentes eponges (T=2, MEAS=0,05)
 (d) id_dt50_k0, id_dt25_{k0,kp,km} : identite dP/dt=F a dt=0,005 / 0,0025 ; relax_Q1_h04 (Q1 relaxe a N=120, h=0,4) puis id_h04_{k0,kp,km}
Predictions : claude/claude_PREDICTIONS_20261130_part233_avant_resultats.md (Project PEW)."""
BASE = dict(N='96', NB='96', H='0.5', E0='0.25', DT='0.005', T0='0', MODE='hot', TC0='1000000', TH='0', TC='0', TSTART_H='0', G0='0', WARM='0', MU='0.375',
            MEAS='0.25', SNAP='1000', TIME_BUDGET='20500', JAX_PLATFORM_NAME='cpu', OMP_NUM_THREADS='4', BARRIER='0', NOEUDS='0', KC='0', SEED='1', FINAL32='1',
            CP='0', MEANC='0', SPSIG='0.3', KW0='1', WA='1', WR='1', WV='1', KT='1', KF='1', NU='0', GRAD='0', INIT='file', INIT_FILE='init.npy', ALIGN='0',
            SPREF='1', SPR0='18', SPRB='24', RF='12', KTA='0', V0ROT='0.0', GRADA='0.02', T_END='16', MEASP='1', NITER='1')
Q1 = ('champ_relaxe_L48_N96', 44312113969, 'relaxe_L48_N96.npy')
Q3OLD = ('champ_relaxe_Q3_nu0', 45843848874, 'relaxe_Q3_nu0.npy')
Q3NEW = ('champ_relaxe_Q3_nu0_suite', 46303227510, 'relaxe_Q3_nu0_suite.npy')
Q2L64 = ('champ_relaxe_Q2_nu0_L64', 45895033007, 'relaxe_Q2_nu0_L64.npy')
Q3L64 = ('champ_relaxe_Q3_nu0_L64', 45895033007, 'relaxe_Q3_nu0_L64.npy')
ID = dict(V0ROT='0.12', KF='1', T_END='8', GRADA='0.02')
SP = dict(GRADA='0.02', KTA='1', NITER='1', V0ROT='0.12', KF='1', T_END='2', MEAS='0.05')
L64E = dict(N='128', NB='128', H='0.5', MEAS='0.5', SPR0='24', SPRB='32', GRADA='0')
H04E = dict(N='120', NB='120', H='0.4')
HEAD = "name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)\n\non:\n  workflow_dispatch:\n\npermissions:\n  contents: write\n  actions: read\n\njobs:\n"
PRE = ["    runs-on: ubuntu-24.04", "    timeout-minutes: 358", "    defaults:", "      run:", "        shell: bash", "        working-directory: numerical_minimization/protect3d_Z", "    steps:",
       "      - uses: actions/checkout@v4", "        with:", "          ref: main", "      - uses: actions/setup-python@v5", "        with:", "          python-version: '3.12'", "          cache: pip",
       "          cache-dependency-path: numerical_minimization/protect3d_Z/requirements.txt", "      - name: Install dependencies", '        run: python -m pip install -r requirements.txt "scipy>=1.15"']
def dl(art, rid=None):
    L = ["      - name: Champ de depart", "        uses: actions/download-artifact@v4", "        with:", f"          name: {art}"]
    if rid: L += [f"          run-id: {rid}", "          github-token: ${{ secrets.GITHUB_TOKEN }}", "          repository: ${{ github.repository }}"]
    return L + ["          path: numerical_minimization/protect3d_Z/depart"]
def commit(dirn, files, key):
    return ["      - name: Archive", "        if: always()", "        run: |",
            f"          mkdir -p ../../resultats/part233/{dirn}; cp {files} ../../resultats/part233/{dirn}/ 2>/dev/null || true",
            "          git config user.name 'github-actions[bot]'; git config user.email '41898282+github-actions[bot]@users.noreply.github.com'", "          cd ../..",
            f"          git add resultats/part233/{dirn}; git commit -q -m 'part233 {key}' || exit 0",
            "          ok=0; for i in $(seq 1 30); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null; sleep $((RANDOM % 40 + 5)); done",
            "          test $ok = 1"]
def envlines(env): return ["        env:"] + [f"          {k}: '{v}'" for k, v in env.items()]
def run_job(key, src, over, axes=None, needs=None, zoom_art=None, tag=None, art_dl=None):
    """job de chute standard ; src = tuple (artefact, run, fichier) ou None si art_dl (artefact du meme run)"""
    tag = tag or f"p233_{key}"; env = dict(BASE, **over)
    L = [f"  {key}:", f"    name: part233 {key}"] + ([f"    needs: {needs}"] if needs else []) + PRE
    if art_dl: L += dl(art_dl); fn = f"depart/{art_dl_file[art_dl]}"
    else: L += dl(src[0], src[1]); fn = f"depart/{src[2]}"
    load = f"np.load('{fn}').astype(np.float32)"
    if axes: load = f"np.ascontiguousarray(np.rot90({load}, k=1, axes={axes}))"
    L += ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', {load})\"",
          "      - name: Chute"] + envlines(env) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}.log"] + \
         commit(tag, f"{tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}.log", key)
    return "\n".join(L) + "\n"
art_dl_file = {'champ_relaxe_Q1_h04': 'relaxe_Q1_h04.npy'}
def slice_job(sl):
    tag = "p233_t0L64_Q2"; name = f"t0L64_Q2_{sl}"; env = dict(BASE, **L64E, T_END='10' if sl == 'A' else '20')
    L = [f"  {name}:", f"    name: part233 {name}"] + ([f"    needs: t0L64_Q2_A"] if sl == 'B' else []) + PRE + dl(Q2L64[0], Q2L64[1]) + \
        ["      - name: Depart en float32", f"        run: python -c \"import numpy as np; np.save('init.npy', np.load('depart/{Q2L64[2]}').astype(np.float32))\""]
    if sl == 'B':
        L += ["      - name: Checkpoint de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: ck_{tag}", "          path: numerical_minimization/protect3d_Z",
              "      - name: Controle checkpoint", f"        run: ls -la ck_{tag}.npz && python -c \"import numpy as np; z=np.load('ck_{tag}.npz'); print('checkpoint t =', float(z['t']))\""]
    L += ["      - name: Chute"] + envlines(env) + [f"        run: python -u dyn186c.py {tag} 2>&1 | tee run_{tag}_{sl}.log"]
    if sl == 'A':
        L += ["      - name: Checkpoint pour la tranche B", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: ck_{tag}",
              f"          path: numerical_minimization/protect3d_Z/ck_{tag}.npz", "          retention-days: 7", "          if-no-files-found: error"]
    L += commit(f"{tag}_s{1 if sl == 'A' else 2}", f"{tag}_history.jsonl {tag}_params.json {tag}_state.json run_{tag}_{sl}.log", name)
    return "\n".join(L) + "\n"
def relax_job(key, tag, src, N, h, maxit, tmax, pre_steps=(), needs=None):
    L = [f"  {key}:", f"    name: part233 {key}"] + PRE + dl(src[0], src[1]) + list(pre_steps) + [
         "      - name: Relaxation (float64, L-BFGS-B)", "        run: |",
         f"          python halo_relax.py --in {'init_h04.npy' if pre_steps else 'depart/' + src[2]} --N {N} --h {h} --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0.0 \\",
         f"            --maxit {maxit} --save 250 --tmax {tmax} --out relaxe_{tag}.npy | tee relaxe_{tag}.log",
         "      - name: Mesure du halo et ventilation par composante", "        if: always()", "        run: |",
         f"          python halo_mesure.py relaxe_{tag}.npy --h {h} --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0.0 --tag {tag} --out halo_{tag}.json | tee halo_{tag}.log",
         f"          python halo_composantes.py relaxe_{tag}.npy --h {h} --e0 0.25 --nu 0.0 --tag {tag} --out comp_{tag}.json | tee comp_{tag}.log",
         "      - name: Champ relaxe en artefact", "        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: champ_relaxe_{tag}",
         f"          path: numerical_minimization/protect3d_Z/relaxe_{tag}.npy", "          retention-days: 30"] + \
        commit(f"p233_{key}", f"relaxe_{tag}.log halo_{tag}.json halo_{tag}.log comp_{tag}.json comp_{tag}.log", key)
    return "\n".join(L) + "\n"
ZOOM = ["      - name: Reechantillonnage du noeud L48 (N=96, h=0.5) vers N=120 (h=0.4), meme boite 48", "        run: |",
        "          python - <<'EOF'", "          import numpy as np", "          from scipy.ndimage import zoom",
        "          a = np.load('depart/relaxe_L48_N96.npy').astype(np.float64)", "          b = np.stack([zoom(a[i], 1.25, order=3, mode='grid-wrap', grid_mode=True) for i in range(4)])",
        "          print(a.shape, b.shape, 'centre', a[:, 48, 48, 48], b[:, 60, 60, 60], 'rho2 moyen bord', (a[:, 0]**2).sum(0).mean(), (b[:, 0]**2).sum(0).mean())",
        "          assert b.shape == (4, 120, 120, 120)", "          np.save('init_h04.npy', b)", "          EOF"]
def rf_job():
    L = ["  rf_scan:", "    name: part233 rf_scan"] + PRE + dl(Q3OLD[0], Q3OLD[1]) + [
         "      - name: Departs ref et ry en float32", "        run: |", "          python -c \"import numpy as np; a=np.load('depart/%s').astype(np.float32); np.save('init_ref.npy', a); np.save('init_ry.npy', np.ascontiguousarray(np.rot90(a, k=1, axes=(1, 3))))\"" % Q3OLD[2],
         "      - name: Iner(t=0) a RF = 6, 9, 16 (12 runs courts)"] + envlines(dict(BASE, T_END='0.25')) + [
         "        run: |", "          for ori in ref ry; do cp init_$ori.npy init.npy; for sg in gp gm; do G=0.02; if [ $sg = gm ]; then G=-0.02; fi",
         "            for rf in 6 9 16; do TAG=p233_rf${rf}_${ori}_${sg}; GRADA=$G RF=$rf python -u dyn186c.py $TAG 2>&1 | tee run_$TAG.log | tail -n 2; done; done; done"] + \
        commit("p233_rf_scan", "p233_rf*_history.jsonl p233_rf*_params.json p233_rf*_state.json run_p233_rf*.log", "rf_scan")
    return "\n".join(L) + "\n"
def jobs():
    out = [slice_job('A'), slice_job('B'), relax_job('relax_Q3L64_suite', 'Q3_nu0_L64_suite', Q3L64, 128, '0.5', 12000, 18000)]
    for o, ax in (('ref', None), ('ry', '(1, 3)')):
        for sg, g in (('gp', '0.02'), ('gm', '-0.02')):
            out.append(run_job(f'aniso_nr_{o}_{sg}', Q3NEW, dict(GRADA=g, T_END='12'), axes=ax))
    out.append(rf_job())
    for k, ov in (('sp_none', dict(SPR0='0', SPRB='0', SPREF='0')), ('sp_ref', dict()), ('sp_vac', dict(SPREF='0')), ('sp_weak', dict(SPR0='21'))):
        out.append(run_job(k, Q1, dict(SP, **ov)))
    out.append(run_job('id_dt50_k0', Q1, dict(ID, KTA='0')))
    for k, kt in (('k0', '0'), ('kp', '1'), ('km', '-1')):
        out.append(run_job(f'id_dt25_{k}', Q1, dict(ID, KTA=kt, DT='0.0025')))
    out.append(relax_job('relax_Q1_h04', 'Q1_h04', Q1, 120, '0.4', 3500, 19000, pre_steps=ZOOM))
    for k, kt in (('k0', '0'), ('kp', '1'), ('km', '-1')):
        out.append(run_job(f'id_h04_{k}', None, dict(ID, KTA=kt, **H04E), needs='relax_Q1_h04', art_dl='champ_relaxe_Q1_h04'))
    return out
if __name__ == '__main__':
    open('../../.github/workflows/pew-part233-suites.yml', 'w').write(HEAD + "".join(jobs()))

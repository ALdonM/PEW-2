"""part234 : l'eponge SPRB=40 tient-elle a g!=0 (V0ROT=0,12, T=12) ? 6 jobs. Reutilise gen_workflow_part233.
Predictions : claude/claude_PREDICTIONS_20261130_part234_avant_resultats.md"""
from gen_workflow_part233 import Q1, run_job, HEAD
HEAD4 = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part234 eponge a g non nul (SPRB 24 contre 40 contre sans eponge)")
C = dict(KTA='0', NITER='1', V0ROT='0.12', KF='1', T_END='12', MEAS='0.25', MEASP='1')
CFG = {'none': dict(SPR0='0', SPRB='0'), '24': dict(SPR0='18', SPRB='24'), '40': dict(SPR0='18', SPRB='40')}
if __name__ == '__main__':
    jobs = []
    for k, e in CFG.items():
        for s, g in (('gp', '0.02'), ('gm', '-0.02')):
            jobs.append(run_job(f'ep_{k}_{s}', Q1, dict(C, GRADA=g, **e)))
    txt = HEAD4 + "".join(jobs)
    txt = txt.replace('resultats/part233', 'resultats/part234').replace("name: part233 ", "name: part234 ").replace("'part233 ", "'part234 ").replace('p233_', 'p234_')
    open('../../.github/workflows/pew-part234-eponge-g.yml', 'w').write(txt)

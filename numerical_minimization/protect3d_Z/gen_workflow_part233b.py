"""part233b : piste (c) suite : l'absorption forte dans les coins (r>SPRB) cause-t-elle le saut de Hcons ? 3 jobs courts. Reutilise gen_workflow_part233.
Predictions : claude/claude_PREDICTIONS_20261130_part233b_avant_resultats.md"""
from gen_workflow_part233 import SP, Q1, run_job, HEAD
HEADB = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part233b eponge et coins de boite (saut de Hcons)")
if __name__ == '__main__':
    jobs = [run_job('sp_far40', Q1, dict(SP, SPRB='40')), run_job('sp_far30', Q1, dict(SP, SPRB='30')), run_job('sp_ref_v0', Q1, dict(SP, V0ROT='0.0'))]
    open('../../.github/workflows/pew-part233b-eponge-coins.yml', 'w').write(HEADB + "".join(jobs))

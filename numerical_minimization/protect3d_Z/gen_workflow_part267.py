"""part267 (10/12/2026) : decomposition de la direction de sortie d (graine 5, 690 it) selon le masque des Hessiens (|x|<=28,|y|,|z|<=12 et variantes) :
RQ de d entier, de d_in, de d_out, terme croise. Hessien au col raffine (res263_ncol). Sauvegarde l'etat relaxe (artefact) pour la suite (part268).
Predictions : claude/claude_PREDICTIONS_20261210_part267_268_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head, R253
from gen_workflow_part264 import RUN263
OUT = "../../.github/workflows/"
get = dl("pair253_r0_A", R253) + dl("res263_ncol", RUN263)
cmd = ("(python perturbe.py depart/relaxe_r0.npy --mode bruit --amp 0.01 --env 24 --seed 5 --h 0.5 --out depart_x.npy && "
       "python halo_relax_pen2.py --in depart_x.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit 690 --save 100000 --tmax 9000 --no-degree --out ex_690.npy && "
       "python rq_masque.py depart/raff_ncol.npy ex_690.npy --trap 12,0.01 --out rqm_xs5.json) 2>&1 | tee xs5.log")
files = ["rqm_xs5.json", "xs5.log", "ex_690.npy"]
k = "xm5"
L = [f"  {k}:", f"    name: part267 {k}"] + PRE + get + ["      - name: Calcul", f"        run: {cmd}", "      - name: Resultats en artefact"] + P.art(f"res249_{k}", files) + P.archive(k, "rqm_xs5.json xs5.log")
open(OUT + "pew-part267-rq-masque.yml", "w").write(finish(head(267, "RQ de d selon le masque") + "\n".join(L) + "\n", 267))

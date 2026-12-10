"""part268 (10/12/2026) : LOBPCG sur la BOITE ENTIERE (dim 8 388 608), demarre sur d = ex_690 - col raffine (graine 5), Hessien au col raffine.
ex_690.npy vient de l'artefact res267_xm5 (run part267). Predictions : claude/claude_PREDICTIONS_20261210_part267_268_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head, R253
from gen_workflow_part264 import RUN263
RUN267 = 48584942925
OUT = "../../.github/workflows/"
k = "fb"
get = dl("res263_ncol", RUN263) + dl("res267_xm5", RUN267)
cmd = "(python hessien_lobpcg.py depart/raff_ncol.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 3 --maxit 60 --shift 0.005 --dir depart/ex_690.npy --tmax 14000 --out lob_fb.json) 2>&1 | tee fb.log"
L = [f"  {k}:", f"    name: part268 {k}"] + PRE + get + ["      - name: Calcul", f"        run: {cmd}", "      - name: Resultats en artefact"] + P.art(f"res249_{k}", ["lob_fb.json", "fb.log"]) + P.archive(k, "lob_fb.json fb.log")
open(OUT + "pew-part268-lobpcg-boite-entiere.yml", "w").write(finish(head(268, "LOBPCG boite entiere") + "\n".join(L) + "\n", 268))

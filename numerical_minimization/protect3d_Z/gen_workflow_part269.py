"""part269 (10/12/2026) : suites de part268 (LOBPCG boite entiere, 3 Ritz negatifs au col raffine non converges).
 cb : meme calcul au col raffine, plus long (maxit 150), sauvegarde des 3 vecteurs (float32).
 at : LOBPCG boite entiere a l'ETAT ATTRACTIF raffine (res263_nattr), depart aleatoire (k=3, maxit 120) : y a-t-il une valeur propre negative ?
Predictions : claude/claude_PREDICTIONS_20261210_parts269_270_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
from gen_workflow_part268 import RUN267
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part269 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res269_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
base = "python hessien_lobpcg.py {c} --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 3 --shift 0.005 {x} --out lob_{k}.json"
cb = job("cb", dl("res263_ncol", RUN263) + dl("res267_xm5", RUN267), base.format(c="depart/raff_ncol.npy", k="cb", x="--maxit 150 --tmax 20000 --dir depart/ex_690.npy --savevec vec_cb.npy"), ["lob_cb.json", "vec_cb.npy"])
at = job("at", dl("res263_nattr", RUN263), base.format(c="depart/raff_nattr.npy", k="at", x="--maxit 120 --tmax 20000 --savevec vec_at.npy"), ["lob_at.json", "vec_at.npy"])
open(OUT + "pew-part269-lobpcg-col-long-attractif.yml", "w").write(finish(head(269, "LOBPCG boite entiere col long et etat attractif") + cb + at, 269))

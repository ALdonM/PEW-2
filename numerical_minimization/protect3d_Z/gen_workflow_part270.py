"""part270 (10/12/2026) : suites de part269.
 anc : analyse des 3 vecteurs propres approches du col (res269_cb) : RQ/residu recalcules, localisation, cosinus avec d, projection sur les symetries.
 ana : meme analyse des 3 vecteurs ~0 de l'etat attractif (res269_at) : sont-ils des modes de symetrie (U(2) global, translations y,z) ?
 atc : LOBPCG boite entiere a l'etat attractif avec contraintes (4 modes U(2) + translations y,z), k=3 : premieres valeurs propres HORS modes de symetrie.
Predictions : claude/claude_PREDICTIONS_20261210_part270_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
from gen_workflow_part268 import RUN267
RUN269 = 48624775206
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part270 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res270_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
anc = job("anc", dl("res263_ncol", RUN263) + dl("res267_xm5", RUN267) + dl("res269_cb", RUN269),
          "python analyse_vec.py depart/raff_ncol.npy depart/vec_cb.npy --trap 12,0.01 --fin depart/ex_690.npy --out an_cb.json", ["an_cb.json"])
ana = job("ana", dl("res263_nattr", RUN263) + dl("res269_at", RUN269),
          "python analyse_vec.py depart/raff_nattr.npy depart/vec_at.npy --trap 12,0.01 --out an_at.json", ["an_at.json"])
atc = job("atc", dl("res263_nattr", RUN263),
          "python hessien_lobpcg.py depart/raff_nattr.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 3 --shift 0.005 --maxit 150 --tmax 20000 --symY --transY --savevec vec_atc.npy --out lob_atc.json", ["lob_atc.json", "vec_atc.npy"])
open(OUT + "pew-part270-analyse-vecteurs-attractif-contraint.yml", "w").write(finish(head(270, "analyse des vecteurs propres et attractif contraint") + anc + ana + atc, 270))

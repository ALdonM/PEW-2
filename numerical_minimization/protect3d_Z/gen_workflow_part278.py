"""part278 (15/12/2026) : « On lance les calculs » (Michel, 15/12 21 h 38), les 2 pistes.
 id  : nature du mode +1,86e-5 du col : recouvrement de vec_m7 col 0 (et col 1) avec Lx P, dy, dz, U(2) ; controle : cos avec vec_m6 col 0 (part276).
 h2m : Hessien a c2m relaxe (rel4_m, res277_rm) : LOBPCG k=3 aleatoire, 6 symetries contraintes, boite entiere.
Predictions : claude/claude_PREDICTIONS_20261215_part278_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN276, RUN277 = 49414558678, 49544509651
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part278 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res278_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
idj = job("id", dl("res263_ncol", RUN263) + dl("res277_m7", RUN277) + dl("res276_m6", RUN276),
          "python mode_id.py depart/raff_ncol.npy depart/vec_m7.npy --cols 0,1 --vec2 depart/vec_m6.npy --col2 0 --out id_m7.json", ["id_m7.json"])
h2m = job("h2m", dl("res277_rm", RUN277),
          "python hessien_lobpcg.py depart/rel4_m.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 3 --shift 0.005 --maxit 170 --tmax 19500 --symY --transY --seed 3 --savevec vec_h2m.npy --out lob_h2m.json", ["lob_h2m.json", "vec_h2m.npy"])
open(OUT + "pew-part278-nature-mode-hessien-c2m.yml", "w").write(finish(head(278, "nature du mode plat du col, Hessien a c2m") + idj + h2m, 278))

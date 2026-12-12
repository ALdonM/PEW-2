"""part271 (12/12/2026) : 4 pistes demandees par Michel (12/12 15 h 05) apres part270.
 m35 : nature du mode a 3,5e-6 de l'attractif (cos avec dx P, rotation autour de x, symetries ; bruit de H.v) - analyse_vec.py sur vec_atc.npy (res270_atc).
 w2  : LOBPCG attractif contraint (6 symetries), DEMARRE sur les 3 vecteurs de part270 (warm start), 200 it : convergence/certification des 2e et 3e modes.
 m4  : col : indice de Morse au-dela de 3 : LOBPCG avec deflation des 2 premiers vecteurs du col (vec_cb 0,1) + 6 symetries, demarre sur le 3e : donne 3e, 4e, 5e valeurs propres du complement.
 pr  : profil d'energie E(P+t v) le long des 3 vecteurs du col, de d et de sa projection.
 r1p, r1m : relaxation (1500 it) depuis le col + 0,3 v0 et - 0,3 v0 : ou mene le mode le plus instable.
Predictions : claude/claude_PREDICTIONS_20261212_part271_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
from gen_workflow_part268 import RUN267
RUN269, RUN270 = 48624775206, 48647993436
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part271 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res271_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
LB = "python hessien_lobpcg.py {c} --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 3 --shift 0.005 {x}"
m35 = job("m35", dl("res263_nattr", RUN263) + dl("res270_atc", RUN270),
          "python analyse_vec.py depart/raff_nattr.npy depart/vec_atc.npy --trap 12,0.01 --out an_atc.json", ["an_atc.json"])
w2 = job("w2", dl("res263_nattr", RUN263) + dl("res270_atc", RUN270),
         LB.format(c="depart/raff_nattr.npy", x="--maxit 200 --tmax 20000 --symY --transY --x0 depart/vec_atc.npy --x0cols 0,1,2 --savevec vec_w2.npy --out lob_w2.json"), ["lob_w2.json", "vec_w2.npy"])
m4 = job("m4", dl("res263_ncol", RUN263) + dl("res269_cb", RUN269),
         LB.format(c="depart/raff_ncol.npy", x="--maxit 150 --tmax 20000 --symY --transY --yvec depart/vec_cb.npy --ycols 0,1 --x0 depart/vec_cb.npy --x0cols 2 --savevec vec_m4.npy --out lob_m4.json"), ["lob_m4.json", "vec_m4.npy"])
pr = job("pr", dl("res263_ncol", RUN263) + dl("res269_cb", RUN269) + dl("res267_xm5", RUN267),
         "python profil_vec.py depart/raff_ncol.npy depart/vec_cb.npy --trap 12,0.01 --fin depart/ex_690.npy --ts=-2,2,41 --out prof_cb.json", ["prof_cb.json"])
def rel(k, sgn):
    mk = ("python -c \"import numpy as np; P=np.load('depart/raff_ncol.npy'); V=np.load('depart/vec_cb.npy', mmap_mode='r'); v=np.array(V[:,0],dtype=np.float64).reshape(P.shape); v/=np.linalg.norm(v); np.save('start_%s.npy', P+(%s0.3)*v)\"" % (k, sgn))
    return job(k, dl("res263_ncol", RUN263) + dl("res269_cb", RUN269),
               mk + f" && python halo_relax_pen2.py --in start_{k}.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit 1500 --save 100000 --tmax 15000 --no-degree --out rel_{k}.npy", [f"rel_{k}.npy"])
r1p, r1m = rel("r1p", "+"), rel("r1m", "-")
open(OUT + "pew-part271-quatre-pistes.yml", "w").write(finish(head(271, "quatre pistes mode mou attractif indice de Morse profil relaxations") + m35 + w2 + m4 + pr + r1p + r1m, 271))

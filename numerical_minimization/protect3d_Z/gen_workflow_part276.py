"""part276 (14-15/12/2026) : « Lance les 2 » (Michel, 14/12 23 h 55).
 g5  : Gram des 5 vecteurs CONVERGES du col [vec_cb 0,1 ; vec_m4 0 ; vec_m45 0,1] (certificat d'indice >= 5, avec vecteurs convergés).
 m6  : col : LOBPCG k=3 depart ALEATOIRE, 6 symetries + 5 modes deflates (defl5.npy) : cherche un 6e mode entre -2,7e-4 et 0 (ou un mode manque).
 c2p, c2m : +1500 it de relaxation depuis rel2_c1p / rel2_c1m (res273).
 pj  : projection de la difference attractif - c1p / c1m (apres alignement) sur Lx P (rotation autour de x), dy, dz, U(2) (proj_diff.py).
Predictions : claude/claude_PREDICTIONS_20261215_part276_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN269, RUN271, RUN273, RUN275 = 48624775206, 48984498258, 49006419277, 49248487545
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part276 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res276_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
D5 = ("python -c \"import numpy as np; a=np.load('depart/vec_cb.npy',mmap_mode='r'); b=np.load('depart/vec_m4.npy',mmap_mode='r'); c=np.load('depart/vec_m45.npy',mmap_mode='r'); "
      "np.save('defl5.npy',np.stack([a[:,0],a[:,1],b[:,0],c[:,0],c[:,1]],axis=1).astype(np.float32))\"")
get3 = dl("res263_ncol", RUN263) + dl("res269_cb", RUN269) + dl("res271_m4", RUN271) + dl("res275_m45", RUN275)
g5 = job("g5", get3, "python gram_cert.py depart/raff_ncol.npy --trap 12,0.01 --sel depart/vec_cb.npy:0,1 --sel depart/vec_m4.npy:0 --sel depart/vec_m45.npy:0,1 --out gram5.json", ["gram5.json"])
m6 = job("m6", get3, D5 + " && python hessien_lobpcg.py depart/raff_ncol.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 3 --shift 0.005 --maxit 150 --tmax 20000 --symY --transY --yvec defl5.npy --ycols 0,1,2,3,4 --seed 7 --savevec vec_m6.npy --out lob_m6.json", ["lob_m6.json", "vec_m6.npy"])
def relax(k, art, f):
    return job(k, dl(art, RUN273), f"python halo_relax_pen2.py --in depart/{f} --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit 1500 --save 100000 --tmax 15000 --no-degree --out rel3_{k}.npy", [f"rel3_{k}.npy"])
c2p = relax("c2p", "res273_c1p", "rel2_c1p.npy"); c2m = relax("c2m", "res273_c1m", "rel2_c1m.npy")
pj = job("pj", dl("res263_nattr", RUN263) + dl("res273_c1p", RUN273) + dl("res273_c1m", RUN273),
         "python proj_diff.py depart/raff_nattr.npy depart/rel2_c1p.npy --out proj_p.json; python proj_diff.py depart/raff_nattr.npy depart/rel2_c1m.npy --out proj_m.json", ["proj_p.json", "proj_m.json"])
open(OUT + "pew-part276-deux-pistes.yml", "w").write(finish(head(276, "gram 5 modes, sixieme mode du col, suite relaxations, projection mode mou") + g5 + m6 + c2p + c2m + pj, 276))

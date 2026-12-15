"""part277 (15/12/2026) : « Ok pour faire les 2 » (Michel, 15/12 13 h 48).
 rp, rm : (1) alignement fin de c2p / c2m (part276) sur l'attractif : rotation continue autour de x (angle + centre) + U(2) (rot_fit.py) ; (2) relaxation 1500 it depuis le champ aligne ; (3) comparaison modulo symetries de l'etat relaxe a l'attractif (compare_champs.py).
 m7 : col, 6e mode : LOBPCG k=4, depart sur d (direction de sortie, ex_690) + 3 vecteurs aleatoires (graine 11), 6 symetries + 5 modes deflates, <=180 it.
Predictions : claude/claude_PREDICTIONS_20261215_part277_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN269, RUN271, RUN275, RUN276, RUN267 = 48624775206, 48984498258, 49248487545, 49414558678, 48584942925
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part277 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res277_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
RELAX = "python halo_relax_pen2.py --in rotal_{s}.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit 1500 --save 100000 --tmax 15000 --no-degree --out rel4_{s}.npy"
def rot(s, art, f, a0):
    cmd = (f"python rot_fit.py depart/raff_nattr.npy depart/{f} --out fit_{s}.json --save rotal_{s}.npy --alpha0 {a0} --maxfev 70 && {RELAX.format(s=s)} && "
           f"python compare_champs.py depart/raff_nattr.npy rel4_{s}.npy --out cmp_{s}.json")
    return job("r" + s, dl("res263_nattr", RUN263) + dl(art, RUN276), cmd, [f"fit_{s}.json", f"cmp_{s}.json", f"rel4_{s}.npy", f"rotal_{s}.npy"])
rp = rot("p", "res276_c2p", "rel3_c2p.npy", 0.175); rm = rot("m", "res276_c2m", "rel3_c2m.npy", 0.085)
D5 = ("python -c \"import numpy as np; a=np.load('depart/vec_cb.npy',mmap_mode='r'); b=np.load('depart/vec_m4.npy',mmap_mode='r'); c=np.load('depart/vec_m45.npy',mmap_mode='r'); "
      "np.save('defl5.npy',np.stack([a[:,0],a[:,1],b[:,0],c[:,0],c[:,1]],axis=1).astype(np.float32))\"")
m7 = job("m7", dl("res263_ncol", RUN263) + dl("res269_cb", RUN269) + dl("res271_m4", RUN271) + dl("res275_m45", RUN275) + dl("res267_xm5", RUN267),
         D5 + " && python hessien_lobpcg.py depart/raff_ncol.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 4 --shift 0.005 --maxit 180 --tmax 19500 --symY --transY --yvec defl5.npy --ycols 0,1,2,3,4 --dir depart/ex_690.npy --seed 11 --savevec vec_m7.npy --out lob_m7.json", ["lob_m7.json", "vec_m7.npy"])
open(OUT + "pew-part277-rotation-fine-6e-mode.yml", "w").write(finish(head(277, "alignement fin rotation autour de x puis relaxation, sixieme mode du col cible") + rp + rm + m7, 277))

"""part275 (14/12/2026) : col, modes 4 et 5 : LOBPCG k=2, 6 symetries + deflation des 3 modes converges (vec_cb 0,1 ; vec_m4 0, regroupes dans defl.npy), demarre sur vec_m4 colonnes 1,2 (Ritz -3,2e-4 et -2,7e-4 de part271, non convergés), 200 it.
Predictions : claude/claude_PREDICTIONS_20261214_parts274_275_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN269, RUN271 = 48624775206, 48984498258
OUT = "../../.github/workflows/"
k = "m45"
cmd = "python -c \"import numpy as np; a=np.load('depart/vec_cb.npy',mmap_mode='r'); b=np.load('depart/vec_m4.npy',mmap_mode='r'); np.save('defl.npy',np.stack([a[:,0],a[:,1],b[:,0]],axis=1).astype(np.float32))\" && python hessien_lobpcg.py depart/raff_ncol.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 2 --shift 0.005 --maxit 200 --tmax 20000 --symY --transY --yvec defl.npy --ycols 0,1,2 --x0 depart/vec_m4.npy --x0cols 1,2 --savevec vec_m45.npy --out lob_m45.json"
L = [f"  {k}:", f"    name: part275 {k}"] + PRE + dl("res263_ncol", RUN263) + dl("res269_cb", RUN269) + dl("res271_m4", RUN271) + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res275_{k}", ["lob_m45.json", "vec_m45.npy", f"{k}.log"]) + P.archive(k, f"lob_m45.json {k}.log")
open(OUT + "pew-part275-col-modes-4-5.yml", "w").write(finish(head(275, "col modes 4 et 5") + "\n".join(L) + "\n", 275))

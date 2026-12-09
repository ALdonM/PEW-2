"""part264 (09/12/2026) : RQ au col RAFFINE (|g| 7,9e-8, part263) et a l'etat attractif raffine (|g| 1,8e-8) sur les directions de sortie sous bruit.
d = (etat relaxe depuis depart bruite) - (etat non raffine d'origine) ; le Hessien et le profil sont ceux de l'etat raffine (--dref).
Predictions : claude/claude_PREDICTIONS_20261209_part264_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head, R253, R254
RUN263 = 48346054230
OUT = "../../.github/workflows/"


def job(k, orig_art, orig_run, orig, raff_art, raff, seed):
    get = dl(orig_art, orig_run) + dl(raff_art, RUN263)
    rel = "python halo_relax_pen2.py --in depart_x.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit {n} --save 100000 --tmax {t} --no-degree --out ex_{n}.npy"
    cmd = (f"(python perturbe.py depart/{orig} --mode bruit --amp 0.01 --env 24 --seed {seed} --h 0.5 --out depart_x.npy && "
           + " && ".join(rel.format(n=n, t=t) for n, t in ((100, 6000), (300, 6000), (1000, 9000)))
           + f" && python rq_descente.py depart/{raff} depart_x.npy ex_100.npy ex_300.npy ex_1000.npy --dref depart/{orig} --trap 12,0.01 --ts 0,0.1,0.3,0.5,1 --out rqraf_{k}.json && python rq_descente.py depart/{raff} depart_x.npy ex_100.npy ex_300.npy ex_1000.npy --trap 12,0.01 --ts 0,0.1,0.3,0.5,1 --out rqraf2_{k}.json) 2>&1 | tee raf_{k}.log")
    files = [f"rqraf_{k}.json", f"rqraf2_{k}.json", f"raf_{k}.log"]
    L = [f"  {k}:", f"    name: part264 {k}"] + PRE + get + ["      - name: Calcul", f"        run: {cmd}", "      - name: Resultats en artefact"] + P.art(f"res249_{k}", files) + P.archive(k, " ".join(files))
    return "\n".join(L) + "\n"


J = [job("rcol5", "pair253_r0_A", R253, "relaxe_r0.npy", "res263_ncol", "raff_ncol.npy", 5),
     job("rcol6", "pair253_r0_A", R253, "relaxe_r0.npy", "res263_ncol", "raff_ncol.npy", 6),
     job("rattr5", "pair254_r0c_A", R254, "relaxe_r0c.npy", "res263_nattr", "raff_nattr.npy", 5)]
open(OUT + "pew-part264-rq-raffine.yml", "w").write(finish(head(264, "RQ sur etats raffines") + "".join(J), 264))

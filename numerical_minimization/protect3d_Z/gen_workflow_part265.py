"""part265 (10/12/2026) : refait part264 en s'arretant AVANT l'echappement du col (part264 : echappement entre 700 et 800 it pour la graine 5, entre 900 et 1000 pour la graine 6).
Relaxations 300, 600 et 690 (graine 5) / 720 (graine 6) iterations depuis le col bruite ; RQ au col RAFFINE (part263) avec dref (d = relaxe - col non raffine) et sans dref.
Predictions : claude/claude_PREDICTIONS_20261210_part265_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head, R253
from gen_workflow_part264 import RUN263
OUT = "../../.github/workflows/"


def job(k, seed, nfin):
    get = dl("pair253_r0_A", R253) + dl("res263_ncol", RUN263)
    rel = "python halo_relax_pen2.py --in depart_x.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit {n} --save 100000 --tmax 9000 --no-degree --out ex_{n}.npy"
    ns = (300, 600, nfin)
    fins = " ".join(f"ex_{n}.npy" for n in ns)
    cmd = (f"(python perturbe.py depart/relaxe_r0.npy --mode bruit --amp 0.01 --env 24 --seed {seed} --h 0.5 --out depart_x.npy && "
           + " && ".join(rel.format(n=n) for n in ns)
           + f" && python rq_descente.py depart/raff_ncol.npy {fins} --dref depart/relaxe_r0.npy --trap 12,0.01 --ts 0,0.1,0.3,0.5,1 --out rqraf_{k}.json"
           + f" && python rq_descente.py depart/raff_ncol.npy {fins} --trap 12,0.01 --ts 0,0.1,0.3,0.5,1 --out rqraf2_{k}.json) 2>&1 | tee raf_{k}.log")
    files = [f"rqraf_{k}.json", f"rqraf2_{k}.json", f"raf_{k}.log"]
    L = [f"  {k}:", f"    name: part265 {k}"] + PRE + get + ["      - name: Calcul", f"        run: {cmd}", "      - name: Resultats en artefact"] + P.art(f"res249_{k}", files) + P.archive(k, " ".join(files))
    return "\n".join(L) + "\n"


J = [job("rcol5", 5, 690), job("rcol6", 6, 720)]
open(OUT + "pew-part265-rq-avant-echappement.yml", "w").write(finish(head(265, "RQ au col raffine avant echappement") + "".join(J), 265))

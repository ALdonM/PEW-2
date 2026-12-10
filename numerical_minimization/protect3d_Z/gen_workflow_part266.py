"""part266 (10/12/2026) : valeur propre negative du col raffine par Lanczos et LOBPCG DEMARRES sur la direction de sortie d (graine 5, 690 it de relaxation depuis le col bruite ; d = relaxe - col raffine, variante rqraf2 de part265, RQ −6,2e-4).
Chaque job refait la relaxation (690 it, deterministe, ~5 700 s), sauvegarde l'etat (artefact), puis lance le solveur au col raffine (res263_ncol).
Predictions : claude/claude_PREDICTIONS_20261210_part266_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head, R253
from gen_workflow_part264 import RUN263
OUT = "../../.github/workflows/"
REL = ("(python perturbe.py depart/relaxe_r0.npy --mode bruit --amp 0.01 --env 24 --seed 5 --h 0.5 --out depart_x.npy && "
       "python halo_relax_pen2.py --in depart_x.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit 690 --save 100000 --tmax 9000 --no-degree --out ex_690.npy && ")


def job(k, solver, files):
    get = dl("pair253_r0_A", R253) + dl("res263_ncol", RUN263)
    cmd = f"{REL}{solver}) 2>&1 | tee {k}.log"
    L = [f"  {k}:", f"    name: part266 {k}"] + PRE + get + ["      - name: Calcul", f"        run: {cmd}", "      - name: Resultats en artefact"] + P.art(f"res249_{k}", files + [f"{k}.log", "ex_690.npy"]) + P.archive(k, " ".join(files + [f"{k}.log"]))
    return "\n".join(L) + "\n"


lz = "python hessien.py depart/raff_ncol.npy --h 0.5 --trap 12,0.01 --xmax 28 --ymax 12 --zmax 12 --m 450 --chk 25 --tmax 12500 --nev 12 --qdtype float32 --v0 ex_690.npy --out hess_lv0.json"
lo = "python hessien_lobpcg.py depart/raff_ncol.npy --trap 12,0.01 --xmax 28 --ymax 12 --zmax 12 --k 6 --maxit 50 --shift 0.005 --dir ex_690.npy --out lob_ov0.json"
J = [job("lv0", lz, ["hess_lv0.json"]), job("ov0", lo, ["lob_ov0.json"])]
open(OUT + "pew-part266-valeur-propre-negative.yml", "w").write(finish(head(266, "valeur propre negative du col") + "".join(J), 266))

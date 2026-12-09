"""parts 259 a 261 (09/12/2026), trois workflows (suites approuvees du Hessien) :
 part259 : courbure (quotient de Rayleigh) et profil d'energie le long de la direction col -> etat attractif (et autres fins), + solo de reference -> nouveau solo.
 part260 : Lanczos long (m=900, base en float32, masque y,z<=9) sur le col repulsif et l'etat attractif.
 part261 : LOBPCG preconditionne (FFT) sur le col repulsif (bloc contenant la direction de descente) et l'etat attractif.
Predictions : claude/claude_PREDICTIONS_20261209_parts259_261_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
R253, R254, R251, R247, R256, R257 = 47873498593, 48019290077, 47566150899, P.RUN247, 48080791728, 48080797500
OUT = "../../.github/workflows/"


def finish(text, n):
    return text.replace("part249", f"part{n}").replace("pair249_", f"pair{n}_").replace("plat249_", f"plat{n}_").replace("res249_", f"res{n}_")


def gjob(n, k, get, cmd, files):
    L = [f"  {k}:", f"    name: part{n} {k}"] + PRE + get + ["      - name: Calcul", f"        run: {cmd} | tee {k}.log", "      - name: Resultats en artefact"] + \
        P.art(f"res249_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(files + [f"{k}.log"]))
    return "\n".join(L) + "\n"


def head(n, titre):
    return P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", f"name: PEW part{n} {titre}")


# ---- part259
get_col = dl("pair253_r0_A", R253) + dl("pair254_r0c_A", R254) + dl("pair256_z90_A", R256) + dl("pair256_y90_A", R256) + dl("pair257_i180_A", R257)
J = [gjob(259, "rqcol", get_col, "python rq_descente.py depart/relaxe_r0.npy depart/relaxe_r0c.npy depart/relaxe_z90.npy depart/relaxe_y90.npy depart/relaxe_i180.npy --trap 12,0.01 --out rqcol.json", ["rqcol.json"]),
     gjob(259, "rqattr", dl("pair253_r0_A", R253) + dl("pair254_r0c_A", R254), "python rq_descente.py depart/relaxe_r0c.npy depart/relaxe_r0.npy --trap 12,0.01 --out rqattr.json", ["rqattr.json"]),
     gjob(259, "rqsolo", dl("pair247_d24solo", R247) + dl("pair251_o24n1_B", R251), "python rq_descente.py depart/relaxe_d24solo.npy depart/relaxe_o24n1.npy --trap 12,0.01 --out rqsolo.json", ["rqsolo.json"])]
open(OUT + "pew-part259-rq-descente.yml", "w").write(finish(head(259, "courbure le long de la descente") + "".join(J), 259))

# ---- part260
J = [gjob(260, "lcol", dl("pair253_r0_A", R253), "python hessien.py depart/relaxe_r0.npy --h 0.5 --trap 12,0.01 --xmax 28 --ymax 9 --zmax 9 --m 900 --chk 25 --tmax 15500 --nev 12 --qdtype float32 --out hess_lcol.json", ["hess_lcol.json"]),
     gjob(260, "lattr", dl("pair254_r0c_A", R254), "python hessien.py depart/relaxe_r0c.npy --h 0.5 --trap 12,0.01 --xmax 28 --ymax 9 --zmax 9 --m 900 --chk 25 --tmax 15500 --nev 12 --qdtype float32 --out hess_lattr.json", ["hess_lattr.json"])]
open(OUT + "pew-part260-lanczos-long.yml", "w").write(finish(head(260, "Lanczos long") + "".join(J), 260))

# ---- part261
J = [gjob(261, "ocol", dl("pair253_r0_A", R253) + dl("pair254_r0c_A", R254), "python hessien_lobpcg.py depart/relaxe_r0.npy --trap 12,0.01 --xmax 28 --ymax 12 --zmax 12 --k 6 --maxit 120 --shift 0.05 --dir depart/relaxe_r0c.npy --out lob_ocol.json", ["lob_ocol.json"]),
     gjob(261, "ocolnp", dl("pair253_r0_A", R253) + dl("pair254_r0c_A", R254), "python hessien_lobpcg.py depart/relaxe_r0.npy --trap 12,0.01 --xmax 28 --ymax 12 --zmax 12 --k 6 --maxit 120 --noprec --dir depart/relaxe_r0c.npy --out lob_ocolnp.json", ["lob_ocolnp.json"]),
     gjob(261, "oattr", dl("pair254_r0c_A", R254), "python hessien_lobpcg.py depart/relaxe_r0c.npy --trap 12,0.01 --xmax 28 --ymax 12 --zmax 12 --k 6 --maxit 120 --shift 0.05 --out lob_oattr.json", ["lob_oattr.json"])]
open(OUT + "pew-part261-lobpcg.yml", "w").write(finish(head(261, "LOBPCG preconditionne") + "".join(J), 261))

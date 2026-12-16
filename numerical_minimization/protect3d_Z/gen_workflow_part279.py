"""part279 (16/12/2026) : « Le 1, finissons proprement d'abord meme si cela est long » (Michel, 16/12 09 h 57).
Certification de l'etat attractif (raff_nattr, |g|rms 1,8e-8, 40 fois mieux que c2m) : Hessien boite entiere avec 6 symetries + Lx P + vec_atc col 0 (mode 3,48e-6, 93 % Lx) deflates,
trois jobs independants k=5 : a1 (graine 21, aleatoire), a2 (graine 22, aleatoire), a3 (graine 23, depart sur vec_atc cols 1,2 + aleatoires).
Predictions : claude/claude_PREDICTIONS_20261216_part279_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN270 = 48647993436
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part279 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res279_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res263_nattr", RUN263) + dl("res270_atc", RUN270)
BASE = ("python make_defl_att.py depart/raff_nattr.npy depart/vec_atc.npy defl_att.npy && python hessien_lobpcg.py depart/raff_nattr.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 5 --shift 0.005 "
        "--maxit 190 --tmax 19500 --symY --transY --yvec defl_att.npy --ycols 0,1 --seed {s} {x} --savevec vec_{k}.npy --out lob_{k}.json")
J = [job("a1", get, BASE.format(s=21, x="", k="a1"), ["lob_a1.json", "vec_a1.npy"]),
     job("a2", get, BASE.format(s=22, x="", k="a2"), ["lob_a2.json", "vec_a2.npy"]),
     job("a3", get, BASE.format(s=23, x="--x0 depart/vec_atc.npy --x0cols 1,2", k="a3"), ["lob_a3.json", "vec_a3.npy"])]
open(OUT + "pew-part279-certification-attractif.yml", "w").write(finish(head(279, "certification de l attractif Hessien deflate Lx trois departs") + "".join(J), 279))

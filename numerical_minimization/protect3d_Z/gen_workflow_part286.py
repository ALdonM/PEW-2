"""part286 (20/12/2026) : « Ok allons y » (Michel, 20/12 17 h 42), en reponse a ma proposition de renouveler les vecteurs de test au champ final (|g|rms 8,5e-11).
Certification de l'attractif relaxe relax285 (part285) : Hessien boite entiere avec 6 symetries + Lx P + vec_atc col 0 deflates, trois jobs independants k=5 (meme protocole que part279) :
b1 (graine 31, aleatoire), b2 (graine 32, aleatoire), b3 (graine 33, depart sur vec_a1 cols 0,1,2 de part279 + aleatoires).
Predictions : claude/claude_PREDICTIONS_20261220_part286_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
RUN270, RUN279, RUN285 = 48647993436, 49759242036, 50536593387
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part286 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res286_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res285_sj", RUN285) + dl("res270_atc", RUN270) + dl("res279_a1", RUN279)
BASE = ("python make_defl_att.py depart/relax285.npy depart/vec_atc.npy defl_att.npy && python hessien_lobpcg.py depart/relax285.npy --trap 12,0.01 --xmax 100 --ymax 100 --zmax 100 --k 5 --shift 0.005 "
        "--maxit 190 --tmax 19500 --symY --transY --yvec defl_att.npy --ycols 0,1 --seed {s} {x} --savevec vec_{k}.npy --out lob_{k}.json")
J = [job("b1", get, BASE.format(s=31, x="", k="b1"), ["lob_b1.json", "vec_b1.npy"]),
     job("b2", get, BASE.format(s=32, x="", k="b2"), ["lob_b2.json", "vec_b2.npy"]),
     job("b3", get, BASE.format(s=33, x="--x0 depart/vec_a1.npy --x0cols 0,1,2", k="b3"), ["lob_b3.json", "vec_b3.npy"])]
open(OUT + "pew-part286-certification-attractif-relaxe.yml", "w").write(finish(head(286, "certification de l attractif relaxe Hessien deflate trois departs") + "".join(J), 286))

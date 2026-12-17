"""part281 (17/12/2026) : « ok pour ton programme… point 2 » (Michel, 17/12 13 h 51). Newton-MINRES projete hors des 6 symetries depuis raff_nattr (|g|rms 1,76e-8) vers |g| < 1e-10, puis Gram 13x13 au champ raffine (memes vecteurs que part280).
Predictions : claude/claude_PREDICTIONS_20261217_part281_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN270, RUN279 = 48647993436, 49759242036
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part281 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res281_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res263_nattr", RUN263) + dl("res270_atc", RUN270) + dl("res279_a1", RUN279)
T = "--trap 12,0.01"
cmd = (f"python make_sym.py depart/raff_nattr.npy sym0.npy && python newton_raffine2.py depart/raff_nattr.npy {T} --proj sym0.npy --nstep 4 --miniter 250 --rtol 1e-8 --tmax 11000 --out raff2.npy --json raff2.json && "
       f"python make_sym.py raff2.npy sym.npy && python make_defl_att.py raff2.npy depart/vec_atc.npy defl_att.npy && "
       f"python gram_cert.py raff2.npy {T} --sel sym.npy:0,1,2,3,4,5 --sel defl_att.npy:0,1 --sel depart/vec_a1.npy:0,1,2,3,4 --out gram13b.json && python gram_post.py gram13b.json post13b.json")
open(OUT + "pew-part281-newton-proj-gram.yml", "w").write(finish(head(281, "Newton projete et Gram 13x13 au champ raffine") + job("r13", get, cmd, ["raff2.json", "raff2.npy", "gram13b.json", "post13b.json"]), 281))

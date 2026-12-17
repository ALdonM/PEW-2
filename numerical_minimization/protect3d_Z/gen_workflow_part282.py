"""part282 (17/12/2026) : « Ok pour le profil D » (Michel, 17/12 18 h 33) = profil 1D de E, g.u, |g| le long du mode mou vec0 (vec_atc col 0), d'un mode a 4,5e-4 (vec_a1 col 0, temoin) et de -g, au champ raff_nattr.
Predictions : claude/claude_PREDICTIONS_20261217_part282_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN270, RUN279 = 48647993436, 49759242036
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part282 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res282_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res263_nattr", RUN263) + dl("res270_atc", RUN270) + dl("res279_a1", RUN279)
cmd = "python profil_grad.py depart/raff_nattr.npy --trap 12,0.01 --dir depart/vec_atc.npy:0 --dir depart/vec_a1.npy:0 --ts 0.01,0.03,0.1,0.3,1,3,10,30 --out prof282.json"
open(OUT + "pew-part282-profil-mode-mou.yml", "w").write(finish(head(282, "profil 1D le long du mode mou") + job("pf", get, cmd, ["prof282.json"]), 282))

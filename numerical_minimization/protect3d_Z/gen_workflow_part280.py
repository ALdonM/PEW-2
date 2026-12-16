"""part280 (16/12/2026) : « Ok Allons-y » (Michel, 16/12 21 h 24). Matrice de Gram 13x13 de H sur [6 symetries, Lx P, vec_atc0, vec_a1 col 0-4] au champ raff_nattr (gram_cert.py : 26 Hv). Bloc 8x8 = espace deflate de part279.
Predictions : claude/claude_PREDICTIONS_20261216_part280_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN270, RUN279 = 48647993436, 49759242036
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part280 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res280_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res263_nattr", RUN263) + dl("res270_atc", RUN270) + dl("res279_a1", RUN279)
cmd = ("python make_sym.py depart/raff_nattr.npy sym.npy && python make_defl_att.py depart/raff_nattr.npy depart/vec_atc.npy defl_att.npy && "
       "python gram_cert.py depart/raff_nattr.npy --trap 12,0.01 --sel sym.npy:0,1,2,3,4,5 --sel defl_att.npy:0,1 --sel depart/vec_a1.npy:0,1,2,3,4 --out gram13.json && python gram_post.py gram13.json post13.json")
open(OUT + "pew-part280-gram-13.yml", "w").write(finish(head(280, "Gram 13x13 espace deflate plus 5 modes") + job("g13", get, cmd, ["gram13.json", "post13.json"]), 280))

"""part283 (17/12/2026) : « Oui enchaine les 2 etapes » (Michel, 17/12 19 h 39). (b) diagnostic du gradient (dtype, spectre, arrondi float32) ; (a) deplacement de t=3,37 le long de vec0, Newton projete sur le complement de [6 symetries, vec0], Gram 13x13 et profil 1D au champ relaxe.
Predictions : claude/claude_PREDICTIONS_20261217_part283_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN270, RUN279 = 48647993436, 49759242036
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part283 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res283_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res263_nattr", RUN263) + dl("res270_atc", RUN270) + dl("res279_a1", RUN279)
T = "--trap 12,0.01"
V = "depart/vec_atc.npy:0"
cmd = (f"python diag_g.py depart/raff_nattr.npy {T} --vec {V} --out diag283.json && "
       f"python make_shift.py depart/raff_nattr.npy depart/vec_atc.npy 0 3.37 shift.npy && python make_sym.py shift.npy sym.npy && python make_proj.py sym.npy depart/vec_atc.npy 0 proj.npy && "
       f"python diag_g.py shift.npy {T} --vec {V} --out diag283_shift.json && "
       f"python newton_raffine3.py shift.npy {T} --proj proj.npy --nstep 8 --miniter 150 --rtol 1e-6 --nback 6 --tmax 12000 --out relax283.npy --json relax283.json && "
       f"python diag_g.py relax283.npy {T} --vec {V} --out diag283_relax.json && "
       f"python make_sym.py relax283.npy sym2.npy && python make_defl_att.py relax283.npy depart/vec_atc.npy defl_att.npy && "
       f"python gram_cert.py relax283.npy {T} --sel sym2.npy:0,1,2,3,4,5 --sel defl_att.npy:0,1 --sel depart/vec_a1.npy:0,1,2,3,4 --out gram283.json && python gram_post.py gram283.json post283.json && "
       f"python profil_grad.py relax283.npy {T} --dir {V} --ts 0.3,1,3,10 --out prof283.json")
open(OUT + "pew-part283-deplacement-vec0-relaxation-gram.yml", "w").write(finish(head(283, "deplacement le long de vec0 puis relaxation et Gram") + job("sh", get, cmd, ["diag283.json", "diag283_shift.json", "diag283_relax.json", "relax283.json", "relax283.npy", "gram283.json", "post283.json", "prof283.json"]), 283))

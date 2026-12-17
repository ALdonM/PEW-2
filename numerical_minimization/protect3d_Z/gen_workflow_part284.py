"""part284 (17/12/2026) : suite naturelle de part283 (autorisation de Michel du 17/12 : « Oui enchaine les 2 etapes » ; objectif de part281 : |g| < 1e-10 puis Gram). 4 tours : pas le long de vec0 (t = 0,7 x (-g.u)/(u.H.u)), Newton projete hors de [6 symetries, vec0] ; puis diagnostic de g, Gram 13x13 et profil 1D au champ final.
Predictions : claude/claude_PREDICTIONS_20261217_part284_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
RUN270, RUN279, RUN283 = 48647993436, 49759242036, 50129589226
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part284 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res284_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res270_atc", RUN270) + dl("res279_a1", RUN279) + dl("res283_sh", RUN283)
T = "--trap 12,0.01"; V = "depart/vec_atc.npy"
rounds = " && ".join(
    f"python uHu.py cur.npy {V} 0 t{r}.txt {T} --fac 0.7 && python make_shift.py cur.npy {V} 0 $(cat t{r}.txt) sh{r}.npy && python make_sym.py sh{r}.npy sym{r}.npy && python make_proj.py sym{r}.npy {V} 0 proj{r}.npy && "
    f"python newton_raffine3.py sh{r}.npy {T} --proj proj{r}.npy --nstep 2 --miniter 100 --rtol 1e-6 --nback 6 --tmax 4000 --out cur{r}.npy --json nw{r}.json && cp cur{r}.npy cur.npy" for r in (1, 2, 3, 4))
cmd = (f"cp depart/relax283.npy cur.npy && {rounds} && python uHu.py cur.npy {V} 0 tfin.txt {T} --fac 0.7 && "
       f"python diag_g.py cur.npy {T} --vec {V}:0 --out diag284.json && cp cur.npy relax284.npy && "
       f"python make_sym.py cur.npy symf.npy && python make_defl_att.py cur.npy {V} defl_att.npy && "
       f"python gram_cert.py cur.npy {T} --sel symf.npy:0,1,2,3,4,5 --sel defl_att.npy:0,1 --sel depart/vec_a1.npy:0,1,2,3,4 --out gram284.json && python gram_post.py gram284.json post284.json && "
       f"python profil_grad.py cur.npy {T} --dir {V}:0 --ts 0.1,0.3,1,3 --out prof284.json")
files = ["relax284.npy", "cur.npy", "diag284.json", "gram284.json", "post284.json", "prof284.json", "tfin.txt.json"] + [f"nw{r}.json" for r in (1, 2, 3, 4)] + [f"t{r}.txt.json" for r in (1, 2, 3, 4)]
open(OUT + "pew-part284-vallee-vec0-gram.yml", "w").write(finish(head(284, "vallee le long de vec0 puis Gram au point critique") + job("vl", get, cmd, files), 284))

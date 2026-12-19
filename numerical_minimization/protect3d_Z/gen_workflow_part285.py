"""part285 (19/12/2026) : suite de part284 (Michel, 19/12 21 h 31 : « Ok allons-y »). Grand saut le long de vec0 avec pente relaxee (secante), 1 pas Newton projete par tour, 4 tours ; puis diag, Gram 13x13, profil.
Predictions : claude/claude_PREDICTIONS_20261219_part285_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
RUN270, RUN279, RUN284 = 48647993436, 49759242036, 50169808770
OUT = "../../.github/workflows/"
def job(k, get, cmd, files):
    L = [f"  {k}:", f"    name: part285 {k}"] + PRE + get + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res285_{k}", files + [f"{k}.log"]) + P.archive(k, " ".join(f for f in files if not f.endswith('.npy')) + f" {k}.log")
    return "\n".join(L) + "\n"
get = dl("res270_atc", RUN270) + dl("res279_a1", RUN279) + dl("res284_vl", RUN284)
T = "--trap 12,0.01"; V = "depart/vec_atc.npy"
def rnd(r):
    first = f"python nextt.py first m0.txt.json t{r}.txt 3.5e-6 0.7" if r == 1 else f"python nextt.py next m{r-2}.txt.json m{r-1}.txt.json $(cat t{r-1}.txt) t{r}.txt 0.8"
    if r == 2:
        first = f"python nextt.py next m0.txt.json m1.txt.json $(cat t1.txt) t2.txt 0.8"
    return (f"{first} && python make_shift.py cur.npy {V} 0 $(cat t{r}.txt) sh{r}.npy && python make_sym.py sh{r}.npy sym{r}.npy && python make_proj.py sym{r}.npy {V} 0 proj{r}.npy && "
            f"python newton_raffine3.py sh{r}.npy {T} --proj proj{r}.npy --nstep 1 --miniter 100 --rtol 1e-6 --nback 6 --tmax 4000 --out cur{r}.npy --json nw{r}.json && cp cur{r}.npy cur.npy && "
            f"python uHu.py cur.npy {V} 0 m{r}.txt {T}")
rounds = " && ".join(rnd(r) for r in (1, 2, 3, 4))
cmd = (f"cp depart/relax284.npy cur.npy && python uHu.py cur.npy {V} 0 m0.txt {T} && {rounds} && "
       f"python diag_g.py cur.npy {T} --vec {V}:0 --out diag285.json && cp cur.npy relax285.npy && "
       f"python make_sym.py cur.npy symf.npy && python make_defl_att.py cur.npy {V} defl_att.npy && "
       f"python gram_cert.py cur.npy {T} --sel symf.npy:0,1,2,3,4,5 --sel defl_att.npy:0,1 --sel depart/vec_a1.npy:0,1,2,3,4 --out gram285.json && python gram_post.py gram285.json post285.json && "
       f"python profil_grad.py cur.npy {T} --dir {V}:0 --ts 0.1,0.3,1,3 --out prof285.json")
files = ["relax285.npy", "cur.npy", "diag285.json", "gram285.json", "post285.json", "prof285.json"] + [f"nw{r}.json" for r in (1, 2, 3, 4)] + [f"t{r}.txt.json" for r in (1, 2, 3, 4)] + [f"m{r}.txt.json" for r in (0, 1, 2, 3, 4)]
open(OUT + "pew-part285-saut-vec0-secante-gram.yml", "w").write(finish(head(285, "saut le long de vec0 par secante puis Gram") + job("sj", get, cmd, files), 285))

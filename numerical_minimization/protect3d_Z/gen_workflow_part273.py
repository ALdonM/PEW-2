"""part273 (12/12/2026) : suite des relaxations part271 r1p/r1m (col +/- 0,3 v0, 1500 it : E finale 1728,17 et 1728,65, |g|rms 3,3e-4 et 1,6e-4, non convergees) : 1500 iterations de plus depuis rel_r1p.npy / rel_r1m.npy (artefacts res271_r1p / res271_r1m).
Meme commande halo_relax_pen2 que part267/271 (code deja audite), seule l'entree change. Predictions : claude/claude_PREDICTIONS_20261212_part273_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
RUN271 = 48984498258
OUT = "../../.github/workflows/"
def job(k, art, f):
    cmd = f"python halo_relax_pen2.py --in depart/{f} --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit 1500 --save 100000 --tmax 15000 --no-degree --out rel2_{k}.npy"
    L = [f"  {k}:", f"    name: part273 {k}"] + PRE + dl(art, RUN271) + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res273_{k}", [f"rel2_{k}.npy", f"{k}.log"]) + P.archive(k, f"{k}.log")
    return "\n".join(L) + "\n"
open(OUT + "pew-part273-suite-relaxations.yml", "w").write(finish(head(273, "suite des relaxations depuis le col") + job("c1p", "res271_r1p", "rel_r1p.npy") + job("c1m", "res271_r1m", "rel_r1m.npy"), 273))

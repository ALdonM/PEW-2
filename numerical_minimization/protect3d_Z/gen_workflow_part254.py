"""part254 : reprise de part253. Les tranches B r0, r30, r60 se sont arretees sur --tmax en pleine descente (+0,6 a +0,8 au-dessus de 1764,225) : on les reprend SANS bruit depuis leur champ final (run 47873498593, artefacts pair253_*_B) jusqu'a derive < 1e-3. r90_B : tenseur seulement (calcul presque nul). Tenseurs des etats de depart de reprise archives (tenseur_*.txt).
Predictions : claude/claude_PREDICTIONS_20261208_part254_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import dl
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part254 reprise des tranches B de part253")
Q = dl(P.Q1[0], P.Q1[1])
R253 = 47873498593
TENS = "python tenseur.py depart/{f} --moitiees | tee tenseur_{k}.txt; "
J = []
for deg in (0, 30, 60):
    k = f"r{deg}c"
    kw = dict(trap="--trap 12,0.01", x0=12, kap=0.01, extra=f"--trace 20 --plat plat_{k} --gplat 5e-5 --lplat 200")
    J.append(P.job(k, Q + dl(f"pair253_r{deg}_B", R253), TENS.format(f=f"relaxe_r{deg}.npy", k=k) + f"python perturbe.py depart/relaxe_r{deg}.npy --mode ctl --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", suf="_A", **kw))
k = "r90t"
J.append(P.job(k, Q + dl("pair253_r90_B", R253), TENS.format(f="relaxe_r90.npy", k=k) + "python perturbe.py depart/relaxe_r90.npy --mode ctl --h 0.5 --out depart_r90t.npy", "depart_r90t.npy",
               trap="--trap 12,0.01", x0=12, kap=0.01, extra="--trace 20", tmax=60, suf="_A"))
text = (H + "".join(J)).replace("part249", "part254").replace("pair249_", "pair254_").replace("plat249_", "plat254_").replace("res249_", "res254_")
text = text.replace("; cp relaxe_", "; cp tenseur_*.txt relaxe_")
if __name__ == "__main__":
    open("../../.github/workflows/pew-part254-reprise-orientation.yml", "w").write(text)

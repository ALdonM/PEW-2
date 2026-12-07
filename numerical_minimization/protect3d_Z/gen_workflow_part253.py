"""part253 : balayage de l'orientation relative de deux noeuds (rotation spatiale du noeud B autour de x, axe de la paire), d=24, piege x0=12 kappa=0,01, L64 N=128.
Tranche A : relaxation libre depuis le depart tourne (theta = 0, 30, 60, 90). Tranche B : bruit (amp 0,01, env 24, graine 5) sur l'etat final de A, puis relaxation (test de stabilite du plateau).
Predictions : claude/claude_PREDICTIONS_20261207_part253_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import dl
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part253 balayage orientation relative des noeuds")
Q = dl(P.Q1[0], P.Q1[1])
S = f"depart/{P.Q1[2]}"
J = []
for deg in (0, 30, 60, 90):
    k = f"r{deg}"
    kw = dict(trap="--trap 12,0.01", x0=12, kap=0.01, extra=f"--trace 20 --plat plat_{k} --gplat 5e-5 --lplat 200")
    J.append(P.job(k, Q, f"python paire_depart.py {S} --h 0.5 --dir x --s 24 --charge same --rc 0.1 --rot-axis x --rot-deg {deg} --tag {k}", f"depart_{k}.npy", suf="_A", **kw))
    J.append(P.job(k, Q + ["      - name: Champ de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair249_{k}_A", "          path: numerical_minimization/protect3d_Z/depart"],
                   f"python perturbe.py depart/relaxe_{k}.npy --mode bruit --amp 0.01 --env 24 --seed 5 --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", needs=f"{k}_A", suf="_B", **kw))
text = (H + "".join(J)).replace("part249", "part253").replace("pair249_", "pair253_").replace("plat249_", "plat253_").replace("res249_", "res253_")
if __name__ == "__main__":
    open("../../.github/workflows/pew-part253-orientation-relative.yml", "w").write(text)

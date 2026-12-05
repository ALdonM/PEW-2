"""part251 : meme test que part250 applique au noeud SEUL sous piege (L64, x0=12 et 14).
Predictions : claude/claude_PREDICTIONS_20261205_part251_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import dl
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part251 stabilite du noeud seul sous piege")
Q = dl(P.Q1[0], P.Q1[1])
J = []
for d, art, run, fich in ((28, "pair246_d28_solo_trap", P.RUN246, "relaxe_d28_solo_trap.npy"), (24, "pair247_d24solo", P.RUN247, "relaxe_d24solo.npy")):
    for suf, opt in (("ctl", "--mode ctl"), ("n1", "--mode bruit --amp 0.01 --env 24 --seed 1"), ("n2", "--mode bruit --amp 0.01 --env 24 --seed 2")):
        k = f"o{d}{suf}"
        kw = dict(trap=f"--trap {d / 2:g},0.01", x0=d / 2, kap=0.01, extra=f"--trace 20 --plat plat_{k} --gplat 5e-5 --lplat 200")
        J.append(P.job(k, Q + dl(art, run), f"python perturbe.py depart/{fich} {opt} --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", suf="_A", **kw))
        J.append(P.job(k, Q + ["      - name: Champ de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair249_{k}_A", "          path: numerical_minimization/protect3d_Z/depart"],
                       f"python perturbe.py depart/relaxe_{k}.npy --mode ctl --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", needs=f"{k}_A", suf="_B", **kw))
text = (H + "".join(J)).replace("part249", "part251").replace("pair249_", "pair251_").replace("plat249_", "plat251_").replace("res249_", "res251_")
if __name__ == "__main__":
    open("../../.github/workflows/pew-part251-stabilite-solo-piege-L64.yml", "w").write(text)

"""part252 : (1) tenseur de moments complet des etats de reference (solo et paire repulsifs) ; (2) bruit sur le NOUVEAU solo piege (part251) et sur la paire ATTRACTIVE (part250), graines 3 et 4, deux tranches.
Predictions : claude/claude_PREDICTIONS_20261206_part252_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import dl
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part252 tenseur et stabilite des nouveaux etats")
Q = dl(P.Q1[0], P.Q1[1])
R250, R251 = 47503740462, 47566150899
J = []
TENS = "python tenseur.py depart/{f} --moitiees | tee tenseur_{k}.txt; "
# (1) tenseurs des references (calcul presque nul : --tmax 60)
for k, art, run, fich, x0 in (("t24solo", "pair247_d24solo", P.RUN247, "relaxe_d24solo.npy", 12), ("t28solo", "pair246_d28_solo_trap", P.RUN246, "relaxe_d28_solo_trap.npy", 14),
                              ("t24pair", "pair247_d24", P.RUN247, "relaxe_d24.npy", 12), ("t28pair", "pair246_d28_same_trap", P.RUN246, "relaxe_d28_same_trap.npy", 14)):
    J.append(P.job(k, Q + dl(art, run), TENS.format(f=fich, k=k) + f"python perturbe.py depart/{fich} --mode ctl --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy",
                   trap=f"--trap {x0},0.01", x0=x0, kap=0.01, extra="--trace 20", tmax=60, suf="_A"))
# (2) bruit sur les nouveaux etats
for pref, art, run, fich_k, x0 in (("u24", "pair251_o24n1_B", R251, "o24n1", 12), ("u28", "pair251_o28n1_B", R251, "o28n1", 14),
                                   ("a24", "pair250_s24ctl_B", R250, "s24ctl", 12), ("a28", "pair250_s28ctl_B", R250, "s28ctl", 14)):
    fich = f"relaxe_{fich_k}.npy"
    for suf, seed in (("a", 3), ("b", 4)):
        k = f"{pref}{suf}"
        kw = dict(trap=f"--trap {x0},0.01", x0=x0, kap=0.01, extra=f"--trace 20 --plat plat_{k} --gplat 5e-5 --lplat 200")
        J.append(P.job(k, Q + dl(art, run), TENS.format(f=fich, k=k) + f"python perturbe.py depart/{fich} --mode bruit --amp 0.01 --env 24 --seed {seed} --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", suf="_A", **kw))
        J.append(P.job(k, Q + ["      - name: Champ de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair249_{k}_A", "          path: numerical_minimization/protect3d_Z/depart"],
                       f"python perturbe.py depart/relaxe_{k}.npy --mode ctl --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", needs=f"{k}_A", suf="_B", **kw))
text = (H + "".join(J)).replace("part249", "part252").replace("pair249_", "pair252_").replace("plat249_", "plat252_").replace("res249_", "res252_")
text = text.replace("; cp relaxe_", "; cp tenseur_*.txt relaxe_")
if __name__ == "__main__":
    open("../../.github/workflows/pew-part252-tenseur-stabilite-nouveaux-etats.yml", "w").write(text)

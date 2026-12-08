"""parts 255 a 258 (08/12/2026), quatre workflows :
 part255 : Hessien (plus petites valeurs propres, Lanczos) de l'etat attractif (r0c), du col repulsif (r0_A de part253), du nouveau solo piege (part251) et du solo de reference (part247, col suppose).
 part256 : rotation du noeud B autour de z et de y (45, 90 deg), tranches A (relaxation) puis B (bruit seed 5 sur l'etat final de A).
 part257 : isorotation de B (phase sur Z2 : 45, 90, 135, 180 deg), tranches A puis B.
 part258 : seconde graine de bruit sur l'etat attractif (depuis r90_B et r0c) : amp 0,01 graine 6 et amp 0,03 graine 7.
Predictions : claude/claude_PREDICTIONS_20261208_parts255_258_avant_resultats.md"""
import gen_workflow_part249 as P
import gen_workflow_part233 as G233
from gen_workflow_part233 import PRE, dl
Q = dl(P.Q1[0], P.Q1[1])
S = f"depart/{P.Q1[2]}"
R253, R254, R251, R247 = 47873498593, 48019290077, 47566150899, P.RUN247
OUT = "../../.github/workflows/"


def hjob(k, get, fich, x0, sujet):
    L = [f"  {k}:", f"    name: part255 {k}"] + PRE + get + [
        "      - name: Hessien (Lanczos)",
        f"        run: python hessien.py depart/{fich} --h 0.5 --trap {x0:g},0.01 --xmax 28 --ymax 12 --zmax 12 --m 300 --chk 25 --tmax 15500 --nev 12 --out hess_{k}.json | tee hess_{k}.log",
        "      - name: Resultats en artefact"] + P.art(f"res249_{k}", [f"hess_{k}.json", f"hess_{k}.log"]) + P.archive(k, f"hess_{k}.json hess_{k}.log")
    return "\n".join(L) + "\n"


def finish(text, n):
    t = text.replace("part249", f"part{n}").replace("pair249_", f"pair{n}_").replace("plat249_", f"plat{n}_").replace("res249_", f"res{n}_")
    return t


# ---- part255 : Hessien
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part255 Hessien")
J = [hjob("hattr", dl("pair254_r0c_A", R254), "relaxe_r0c.npy", 12, "etat attractif"),
     hjob("hcol", dl("pair253_r0_A", R253), "relaxe_r0.npy", 12, "col repulsif"),
     hjob("hsolonew", dl("pair251_o24n1_B", R251), "relaxe_o24n1.npy", 12, "nouveau solo"),
     hjob("hsoloold", dl("pair247_d24solo", R247), "relaxe_d24solo.npy", 12, "solo de reference")]
open(OUT + "pew-part255-hessien.yml", "w").write(finish(H + "".join(J), 255))


def ab(k, start, get, kw):
    a = P.job(k, get, start, f"depart_{k}.npy", suf="_A", **kw)
    b = P.job(k, get + ["      - name: Champ de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair249_{k}_A", "          path: numerical_minimization/protect3d_Z/depart"],
              f"python perturbe.py depart/relaxe_{k}.npy --mode bruit --amp 0.01 --env 24 --seed 5 --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", needs=f"{k}_A", suf="_B", **kw)
    return a + b


def kw(k): return dict(trap="--trap 12,0.01", x0=12, kap=0.01, extra=f"--trace 20 --plat plat_{k} --gplat 5e-5 --lplat 200")


# ---- part256 : rotations perpendiculaires
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part256 rotation de B autour de z et y")
J = []
for ax in ("z", "y"):
    for deg in (45, 90):
        k = f"{ax}{deg}"
        J.append(ab(k, f"python paire_depart.py {S} --h 0.5 --dir x --s 24 --charge same --rc 0.1 --rot-axis {ax} --rot-deg {deg} --tag {k}", Q, kw(k)))
open(OUT + "pew-part256-rotation-perpendiculaire.yml", "w").write(finish(H + "".join(J), 256))

# ---- part257 : isorotation
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part257 isorotation de B")
J = []
for deg in (45, 90, 135, 180):
    k = f"i{deg}"
    J.append(ab(k, f"python paire_depart.py {S} --h 0.5 --dir x --s 24 --charge same --rc 0.1 --iso-deg {deg} --tag {k}", Q, kw(k)))
open(OUT + "pew-part257-isorotation.yml", "w").write(finish(H + "".join(J), 257))

# ---- part258 : seconde graine de bruit
H = P.H.replace("name: PEW part249 paliers, stabilite etat lie, boite L80", "name: PEW part258 bruit graines 6 et 7 sur l'etat attractif")
J = []
for k, art, run, fich, amp, seed in (("n90a", "pair253_r90_B", R253, "relaxe_r90.npy", 0.01, 6), ("n90b", "pair253_r90_B", R253, "relaxe_r90.npy", 0.03, 7),
                                     ("n0a", "pair254_r0c_A", R254, "relaxe_r0c.npy", 0.01, 6), ("n0b", "pair254_r0c_A", R254, "relaxe_r0c.npy", 0.03, 7)):
    J.append(P.job(k, Q + dl(art, run), f"python perturbe.py depart/{fich} --mode bruit --amp {amp} --env 24 --seed {seed} --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", suf="_A", **kw(k)))
open(OUT + "pew-part258-bruit-graines-6-7.yml", "w").write(finish(H + "".join(J), 258))

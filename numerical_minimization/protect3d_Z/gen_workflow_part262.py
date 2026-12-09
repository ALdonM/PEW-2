"""parts 262 et 263 (09/12/2026), suites approuvees (3 : direction de sortie, raffinement du col, inertie remplacee par Lanczos long sur etat raffine) :
 part262 : quotient de Rayleigh au col sur la VRAIE direction de sortie sous bruit (col bruite relaxe 100/300/1000 it) et sur le bruit seul (controle) ; graines 5 et 6.
 part263 : Newton-MINRES jusqu'a |g| minimal sur le col et sur l'etat attractif, puis Lanczos long (m=600, float32, masque y,z<=9) sur le champ raffine.
Predictions : claude/claude_PREDICTIONS_20261209_parts262_263_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head, R253, R254
OUT = "../../.github/workflows/"


def gjob(n, k, get, cmd, files, needs=None):
    L = [f"  {k}:", f"    name: part{n} {k}"] + ([f"    needs: {needs}", "    if: ${{ !cancelled() }}"] if needs else []) + PRE + get + ["      - name: Calcul", f"        run: {cmd}", "      - name: Resultats en artefact"] + \
        P.art(f"res249_{k}", files) + P.archive(k, " ".join(f for f in files if not f.endswith(".npy")))
    return "\n".join(L) + "\n"


def exitjob(seed, tag):
    rel = "python halo_relax_pen2.py --in depart_x.npy --N 128 --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 --trap 12,0.01 --maxit {n} --save 100000 --tmax 6000 --no-degree --out ex_{n}.npy"
    cmd = ("(python perturbe.py depart/relaxe_r0.npy --mode bruit --amp 0.01 --env 24 --seed %d --h 0.5 --out depart_x.npy && " % seed
           + " && ".join(rel.format(n=n) for n in (100, 300, 1000))
           + " && python rq_descente.py depart/relaxe_r0.npy depart_x.npy ex_100.npy ex_300.npy ex_1000.npy --trap 12,0.01 --ts 0,0.1,0.3,0.5,1 --out rqexit_%s.json) 2>&1 | tee exit_%s.log" % (tag, tag))
    return gjob(262, tag, dl("pair253_r0_A", R253), cmd, [f"rqexit_{tag}.json", f"exit_{tag}.log"])


J = [exitjob(5, "xs5"), exitjob(6, "xs6")]
open(OUT + "pew-part262-direction-sortie.yml", "w").write(finish(head(262, "direction de sortie du col sous bruit") + "".join(J), 262))


def dlr(k):
    return ["      - name: Champ raffine", "        uses: actions/download-artifact@v4", "        with:", f"          name: res249_{k}", "          path: numerical_minimization/protect3d_Z/depart"]


J = []
for k, art, run, fich in (("ncol", "pair253_r0_A", R253, "relaxe_r0.npy"), ("nattr", "pair254_r0c_A", R254, "relaxe_r0c.npy")):
    J.append(gjob(263, k, dl(art, run), f"python newton_raffine.py depart/{fich} --trap 12,0.01 --nstep 4 --miniter 120 --tmax 9000 --out raff_{k}.npy --json raff_{k}.json | tee raff_{k}.log", [f"raff_{k}.npy", f"raff_{k}.json", f"raff_{k}.log"]))
    J.append(gjob(263, "l" + k, dlr(k), f"python hessien.py depart/raff_{k}.npy --h 0.5 --trap 12,0.01 --xmax 28 --ymax 9 --zmax 9 --m 600 --chk 25 --tmax 15500 --nev 12 --qdtype float32 --out hess_l{k}.json | tee hess_l{k}.log", [f"hess_l{k}.json", f"hess_l{k}.log"], needs=k))
open(OUT + "pew-part263-newton-lanczos.yml", "w").write(finish(head(263, "raffinement Newton puis Lanczos") + "".join(J), 263))

"""part249 : (a) paliers d18-d23 avec trace D/force/energie du piege ; (b) perturbations de l'etat lie f16b ; (c) boite L80 (N=160) pour le decalage +13,5.
Predictions : claude/claude_PREDICTIONS_20261205_part249_avant_resultats.md"""
import gen_workflow_part238 as G
from gen_workflow_part233 import PRE, HEAD, dl
H = HEAD.replace("name: PEW part233 suites de part232 (Q2 L64, anisotropie depuis etat relaxe, eponge, dt et h)", "name: PEW part249 paliers, stabilite etat lie, boite L80")
Q1 = G.Q1L64; RUN246 = 47051275598; RUN247 = 47104745061; RUN248 = 47213465603
RELAX = "python halo_relax_pen2.py --in {inp} --N {N} --h 0.5 --mu 0.375 --e0 0.25 --d2 1e-3 --nu 0 {trap} {extra} --maxit 3000 --save 100 --tmax {tmax} --no-degree --out relaxe_{k}.npy | tee relaxe_{k}{suf}.log"


def art(name, path):
    return ["        if: always()", "        uses: actions/upload-artifact@v4", "        with:", f"          name: {name}", "          path: |"] + [f"            numerical_minimization/protect3d_Z/{p}" for p in path] + ["          if-no-files-found: ignore", "          retention-days: 30"]


def archive(k, files):
    return ["      - name: Archive", "        if: always()", "        run: |", f"          mkdir -p ../../resultats/part249/{k}; cp {files} ../../resultats/part249/{k}/ 2>/dev/null || true"] + G.GIT + [
        f"          git add resultats/part249/{k}; git commit -q -m 'part249 {k}' || exit 0",
        "          ok=0; for i in $(seq 1 60); do git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main && ok=1 && break; git rebase --abort 2>/dev/null || true; sleep $((RANDOM % 240 + 5)); done", "          test $ok = 1"]


def job(k, get, start, inp, N=128, trap="", x0=0, kap=0, extra="", tmax=17500, needs=None, suf=""):
    key = k + suf
    L = [f"  {key}:", f"    name: part249 {key}"] + ([f"    needs: {needs}", "    if: ${{ !cancelled() }}"] if needs else []) + PRE + get + [
        "      - name: Depart", f"        run: {start}",
        "      - name: Relaxation", f"        run: {RELAX.format(inp=inp, N=N, trap=trap, extra=extra, k=k, tmax=tmax, suf=suf)}",
        "      - name: Champ en artefact"] + art(f"pair249_{key}", [f"relaxe_{k}.npy"]) + [
        "      - name: Paliers en artefact"] + art(f"plat249_{key}", [f"plat_{k}_*.npy", f"plat_{k}_*.json"]) + [
        "      - name: Mesure", "        if: always()", f"        run: python paire_pen_mesure.py relaxe_{k}.npy --seul depart/{Q1[2]} --x0 {x0:g} --kappa {kap:g} --nu 0 --h 0.5 --tag {key} --out paire_{key}.json | tee paire_{key}.log",
        "      - name: Resultats en artefact"] + art(f"res249_{key}", [f"relaxe_{k}{suf}.log", f"paire_{key}.json", f"paire_{key}.log", f"plat_{k}_*.json"]) + \
        archive(key, f"relaxe_{k}{suf}.log paire_{key}.json paire_{key}.log plat_{k}_*.json")
    return "\n".join(L) + "\n"


S = f"depart/{Q1[2]}"
J = []
# (a) paliers
for d in (18, 19, 20, 21, 22, 23):
    k = f"d{d}"
    J.append(job(k, dl(Q1[0], Q1[1]), f"python paire_depart.py {S} --h 0.5 --dir x --s {d} --charge same --rc 0.1 --tag {k}", f"depart_{k}.npy",
                 trap=f"--trap {d / 2:g},0.01", x0=d / 2, kap=0.01, extra=f"--trace 20 --plat plat_{k} --gplat 5e-5 --lplat 200"))
# (b) perturbations de l'etat lie
F16 = dl(Q1[0], Q1[1]) + dl("pair248_f16b", RUN248)
for k, opt in (("pctl", "--mode ctl"), ("pstx", "--mode stx --f 1.15"), ("psqx", "--mode sqx --f 0.87"), ("psty", "--mode sty --f 1.15"),
               ("pbr1", "--mode bruit --amp 0.08 --seed 1"), ("pbr2", "--mode bruit --amp 0.08 --seed 2")):
    J.append(job(k, F16, f"python perturbe.py depart/relaxe_f16b.npy {opt} --h 0.5 --out depart_{k}.npy", f"depart_{k}.npy", extra="--trace 20"))
# (c) boite L80 (N=160), deux tranches
for k, a, run, fich, x0, kap in (("b28", "pair246_d28_same_trap", RUN246, "relaxe_d28_same_trap.npy", 14, 0.01),
                                ("b28s", "pair246_d28_solo_trap", RUN246, "relaxe_d28_solo_trap.npy", 14, 0.01),
                                ("b24", "pair247_d24", RUN247, "relaxe_d24.npy", 12, 0.01),
                                ("b24s", "pair247_d24solo", RUN247, "relaxe_d24solo.npy", 12, 0.01),
                                ("bfree", None, None, None, 0, 0)):
    get = dl(Q1[0], Q1[1]) + (dl(a, run) if a else [])
    inp = f"depart/{fich}" if a else S
    trap = f"--trap {x0:g},{kap:g}" if kap else ""
    ex = "--slab 20 --maxcor 10 --trace 50"
    J.append(job(k, get, f"python bord.py {inp}", inp, N=160, trap=trap, x0=x0, kap=kap, extra=ex, tmax=16500, suf="_A"))
    J.append(job(k, dl(Q1[0], Q1[1]) + ["      - name: Champ de la tranche A", "        uses: actions/download-artifact@v4", "        with:", f"          name: pair249_{k}_A", "          path: numerical_minimization/protect3d_Z/depart"],
                 f"python bord.py depart/relaxe_{k}.npy", f"depart/relaxe_{k}.npy", N=160, trap=trap, x0=x0, kap=kap, extra=ex, tmax=16500, needs=f"{k}_A", suf="_B"))

if __name__ == "__main__":
    open("../../.github/workflows/pew-part249-paliers-stabilite-L80.yml", "w").write(H + "".join(J))

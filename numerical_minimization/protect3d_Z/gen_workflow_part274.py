"""part274 (14/12/2026) : comparer les champs finaux des relaxations (c1p, c1m, part273) a l'attractif raffine (res263_nattr) modulo U(2) global, translations y,z (x impose 0, piege), 16 operations discretes (compare_champs.py). Trois comparaisons : c1p/attractif, c1m/attractif, c1p/c1m.
Predictions : claude/claude_PREDICTIONS_20261214_parts274_275_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN273 = 49006419277
OUT = "../../.github/workflows/"
k = "cmp"
cmd = ("(python compare_champs.py depart/raff_nattr.npy depart/rel2_c1p.npy --out cmp_p_att.json; python compare_champs.py depart/raff_nattr.npy depart/rel2_c1m.npy --out cmp_m_att.json; "
       "python compare_champs.py depart/rel2_c1p.npy depart/rel2_c1m.npy --out cmp_p_m.json)")
L = [f"  {k}:", f"    name: part274 {k}"] + PRE + dl("res263_nattr", RUN263) + dl("res273_c1p", RUN273) + dl("res273_c1m", RUN273) + ["      - name: Calcul", f"        run: {cmd} 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res274_{k}", ["cmp_p_att.json", "cmp_m_att.json", "cmp_p_m.json", f"{k}.log"]) + P.archive(k, f"cmp_p_att.json cmp_m_att.json cmp_p_m.json {k}.log")
open(OUT + "pew-part274-comparaison-champs.yml", "w").write(finish(head(274, "comparaison des champs finaux a l attractif modulo symetries") + "\n".join(L) + "\n", 274))

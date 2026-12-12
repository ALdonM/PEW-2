"""part272 (12/12/2026) : certificat de Gram de l'indice de Morse du col : V = [vec_cb 0,1 (modes 1,2) + vec_m4 0,1,2 (modes 3,4,5 du complement)], G = V^T H V ; nb de valeurs propres < 0 de G = borne inferieure du nb de valeurs propres negatives de H.
Predictions : claude/claude_PREDICTIONS_20261212_part272_avant_resultats.md"""
import gen_workflow_part249 as P
from gen_workflow_part233 import PRE, dl
from gen_workflow_part259 import finish, head
from gen_workflow_part264 import RUN263
RUN269, RUN271 = 48624775206, 48984498258
OUT = "../../.github/workflows/"
k = "gr"
cmd = "python gram_cert.py depart/raff_ncol.npy --trap 12,0.01 --sel depart/vec_cb.npy:0,1 --sel depart/vec_m4.npy:0,1,2 --out gram_col.json"
L = [f"  {k}:", f"    name: part272 {k}"] + PRE + dl("res263_ncol", RUN263) + dl("res269_cb", RUN269) + dl("res271_m4", RUN271) + ["      - name: Calcul", f"        run: ({cmd}) 2>&1 | tee {k}.log", "      - name: Resultats en artefact"] + P.art(f"res272_{k}", ["gram_col.json", f"{k}.log"]) + P.archive(k, f"gram_col.json {k}.log")
open(OUT + "pew-part272-gram-col.yml", "w").write(finish(head(272, "certificat de Gram indice de Morse du col") + "\n".join(L) + "\n", 272))

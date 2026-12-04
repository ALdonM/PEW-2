"""part249 : ecart max au vide (1,0,0,0) sur les faces du champ (controle avant immersion)."""
import sys, numpy as np
p = np.load(sys.argv[1]).astype(np.float64)
p[0] -= 1
print("N", p.shape[1], "bord max |phi-vide|", max(float(np.sqrt((np.take(p, [0, -1], axis=ax) ** 2).sum(0)).max()) for ax in (1, 2, 3)))

"""part280 : analyse de gram13.json : valeurs propres du bloc 8x8 (colonnes 0-7 = Y) et de la matrice complete, pour eps et eps/10 ; Rayleigh du bloc, couplage Y / reste.
usage : python gram_post.py gram13.json out.json"""
import json, sys, numpy as np
d = json.load(open(sys.argv[1])); out = {}
for nom in ("eps", "eps10"):
    G = np.array(d[nom]["G"]); n = G.shape[0]
    A = G[:8, :8]; wA = np.linalg.eigvalsh(A); wG = np.linalg.eigvalsh(G)
    B = G[:8, 8:]; C = G[8:, 8:]
    out[nom] = dict(n=n, bloc8_valeurs_propres=wA.tolist(), complet_valeurs_propres=wG.tolist(), C_valeurs_propres=np.linalg.eigvalsh(C).tolist(),
                    norme_couplage_B=float(np.linalg.norm(B, 2)), asym=d[nom]["asymetrie_max"], nb_neg_bloc8=int((wA < 0).sum()), nb_neg_complet=int((wG < 0).sum()))
    print(nom, "bloc 8x8 :", wA, "\n complet :", wG, "\n ||B||2 =", out[nom]["norme_couplage_B"], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)

"""part246 : noeud seul decale de s mailles en +x (reference 'noeud seul sous piege'). usage : python solo_depart.py noeud.npy --s 12 --tag T"""
import argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('noeud'); ap.add_argument('--s', type=int, required=True); ap.add_argument('--tag', required=True)
a = ap.parse_args()
k1 = np.load(a.noeud).astype(np.float32)
np.save('depart_%s.npy' % a.tag, np.roll(k1, a.s, axis=1)); print('noeud seul decale de %d mailles en +x' % a.s)

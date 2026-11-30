"""part237 -- depart d'une paire de noeuds Q1 relaxes en boite L64 (N=128, h=0.5), centres en x = -s et +s mailles (separation d = 2 s h), produit de quaternions A*B.
charge 'same' : B = A deplace ; charge 'opp' : B = miroir x de A (le centre du noeud est invariant par le retournement d'indice). Les champs sont decales par np.roll (queues periodiques conservees).
usage : python make_pair237.py noeud_L64.npy SORTIE.npy S_MAILLES same|opp"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pairs_Z'))
import pair
k = np.load(sys.argv[1]).astype(np.float64); out, s, ch = sys.argv[2], int(sys.argv[3]), sys.argv[4]
assert k.shape[0] == 4 and k.shape[1] == k.shape[2] == k.shape[3] and ch in ('same', 'opp')
B0 = np.ascontiguousarray(k[:, ::-1]) if ch == 'opp' else k
A = np.roll(k, -s, axis=1); B = np.roll(B0, +s, axis=1)
P = pair.qmul(A, B)
np.save(out, P.astype(np.float32))
r = np.sqrt((P**2).sum(0)); print('paire', out, 'N', k.shape[1], 's', s, 'd', 2 * s * 0.5, ch, 'rho_min %.3f rho_max %.3f' % (r.min(), r.max()))

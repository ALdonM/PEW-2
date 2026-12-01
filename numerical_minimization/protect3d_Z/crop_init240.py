"""part240 : decoupe le champ relaxe L48 (N=96, h=0,5) en son cube central N=64 (L32) : indices 16..79 sur les 3 axes (le centre de grille (N-1)/2 = 47,5 devient 31,5 : meme convention _xg). Usage : python crop_init240.py IN.npy OUT.npy"""
import sys, numpy as np
a = np.load(sys.argv[1]).astype(np.float64); assert a.shape == (4, 96, 96, 96)
c = a[:, 16:80, 16:80, 16:80]
r = np.sqrt((c ** 2).sum(0)); edge = np.concatenate([c[:, 0].reshape(4, -1), c[:, -1].reshape(4, -1), c[:, :, 0].reshape(4, -1), c[:, :, -1].reshape(4, -1), c[:, :, :, 0].reshape(4, -1), c[:, :, :, -1].reshape(4, -1)], 1)
print('crop', c.shape, 'rho_min %.3f' % r.min(), 'ecart au vide au bord (max |phi-(1,0,0,0)|) = %.2e' % np.abs(edge - np.array([1, 0, 0, 0])[:, None]).max())
np.save(sys.argv[2], c.astype(np.float32))

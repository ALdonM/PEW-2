"""part280 : fabrique sym.npy = 6 generateurs de symetrie du champ (4 U(2) + dy + dz), memes formules que hessien_lobpcg.py --symY --transY. usage : python make_sym.py champ.npy out.npy"""
import sys, numpy as np
P = np.load(sys.argv[1]).astype(np.float64); N = P.shape[1]; h = 0.5
p4 = P.reshape(4, -1)
g = [np.stack([-p4[1], p4[0], -p4[3], p4[2]]), np.stack([p4[2], p4[3], -p4[0], -p4[1]]), np.stack([-p4[1], p4[0], p4[3], -p4[2]]), np.stack([-p4[3], p4[2], -p4[1], p4[0]])]
kf = 2 * np.pi * np.fft.fftfreq(N, d=h)
for ax in (1, 2):
    shp = [1, 1, 1]; shp[ax] = N
    g.append(np.stack([np.real(np.fft.ifft(1j * kf.reshape(shp) * np.fft.fft(P[c], axis=ax), axis=ax)) for c in range(4)]))
M = np.stack([x.ravel() / np.linalg.norm(x.ravel()) for x in g], axis=1).astype(np.float32)
np.save(sys.argv[2], M); print("sym.npy", M.shape)

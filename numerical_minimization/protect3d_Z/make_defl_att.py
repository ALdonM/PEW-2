"""part279 : fabrique defl_att.npy = colonnes [Lx P, vec_atc[:,0]] (float32, dim 4*N^3) pour --yvec de hessien_lobpcg.py.
usage : python make_defl_att.py champ.npy vec_atc.npy out.npy"""
import sys, numpy as np
P = np.load(sys.argv[1]).astype(np.float64); N = P.shape[1]; h = 0.5
kf = 2 * np.pi * np.fft.fftfreq(N, d=h)
der = lambda ax: np.stack([np.real(np.fft.ifft(1j * kf.reshape([N if i == ax else 1 for i in range(3)]) * np.fft.fft(P[c], axis=ax), axis=ax)) for c in range(4)])
xc = (np.arange(N) - N / 2 + 0.5) * h
Lx = (xc.reshape(1, N, 1) * der(2) - xc.reshape(1, 1, N) * der(1)).ravel()
v0 = np.array(np.load(sys.argv[2], mmap_mode="r")[:, 0], dtype=np.float64)
Lx /= np.linalg.norm(Lx); v0 /= np.linalg.norm(v0)
print("cos(Lx, vec_atc0) = %.6f  dim %d" % (float(Lx @ v0), Lx.size))
np.save(sys.argv[3], np.stack([Lx, v0], axis=1).astype(np.float32))

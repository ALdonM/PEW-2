#!/usr/bin/env python3
"""Analyse part241 (Poisson hors ligne, porteuse sans masse). Usage: python3 -I analyse_part241.py ../../resultats/part241 [kappa=300.0]
Lit poisson_{Q1,Q2,Q3}.json ; imprime Q/E, delta_A lin vs delta_rho mesure, pente locale r^2|dA/dr|/(Q/4 pi kappa),
rapport force statique / Newton ponctuel, rapport U ~ Q^2, seuil kappa (nl diverge ?)."""
import json,sys,numpy as np
d=sys.argv[1]; kap=sys.argv[2] if len(sys.argv)>2 else '300.0'; K=float(kap)
rs=[8,12,16,20,24]; Qs={}
for q in ('Q1','Q2','Q3'):
    r=json.load(open(f'{d}/poisson_{q}.json')); k=r['kappa'][kap]; Q=r['Q']; Qs[q]=(Q,k['lin']['U'])
    dA=k['lin']['delta_A']; dr=r['delta_rho']; ref=Q/(4*np.pi*K)
    print(q,'Q=%.1f'%Q)
    for a,b in zip(rs[:-1],rs[1:]):
        g=(dA[str(a)]-dA[str(b)])/(b-a); rm=(a+b)/2
        n=np.log(dr[str(a)]/dr[str(b)])/np.log(b/a)
        print('  r=%d-%d slope r2|dA/dr|/(Q/4pi k)=%.3f  n_local(rho mesure)=%.2f'%(a,b,rm*rm*g/ref,n))
    for x in rs: print('  r=%d dA=%.5f drho=%.5f ratio=%.2f'%(x,dA[str(x)],dr[str(x)],dA[str(x)]/dr[str(x)]))
    acc=k['lin']['acc_over_E']; nw=k['newton_acc_over_E']
    print('  acc/E lin / Newton:',{x:round(acc[x]/-nw[x],2) for x in nw if x in acc})
for a,b in (('Q1','Q2'),('Q1','Q3')):
    for x in ('12','16'): print('U(%s)/U(%s) d=%s : %.2f  Q^2 ratio %.2f'%(b,a,x,Qs[b][1][x]/Qs[a][1][x],(Qs[b][0]/Qs[a][0])**2))

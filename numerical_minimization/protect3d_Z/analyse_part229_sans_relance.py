"""part229 (analyses SANS relance decidees par l'audit de part220-227) : (1) x_odd par estimateur (x4, position d'impulsion xP=int(P/E)dt avec E=Etot+vide, centre d'energie `centres`), (2) retard du centroide delta=x4-xP vs fraction de halo 1-Fx_loc/Fx_tot et test x_loc, (3) derive transverse y4,z4 de chaque noeud (+g,-g).
usage : cd resultats && python ../numerical_minimization/protect3d_Z/analyse_part229_sans_relance.py   (necessite part224,226,227,228). Resultats [C], non audites."""
import json,numpy as np
def L(paths):
    d={}
    for p in paths:
        for l in open(p):
            x=json.loads(l); d[round(x['t'],3)]=x
    return [d[k] for k in sorted(d)]
def run(q,box):
    if box=='L64':
        if q=='Q1': f=lambda s:[f'part228/p228_Q1_{s}_s1/p228_Q1_{s}_history.jsonl',f'part228/p228_Q1_{s}_s2/p228_Q1_{s}_history.jsonl']
        else: f=lambda s:[f'part226/p226_{q}_{s}/p226_{q}_{s}_history.jsonl']
    else:
        if q=='Q1': f=lambda s:[f'part224/p224_{s}020/p224_{s}020_history.jsonl']
        else: f=lambda s:[f'part227/p227_{q}_{s}/p227_{q}_{s}_history.jsonl']
    return L(f('gp')),L(f('gm'))
VAC={'L64':36.8,'L48':15.5}
D={}
for box in ['L64','L48']:
    for q in ['Q1','Q2','Q3']:
        A,B=run(q,box); n=min(len(A),len(B)); A,B=A[:n],B[:n]
        t=np.array([a['t'] for a in A])
        g=lambda k,S=1:np.array([(a.get(k,np.nan)+S*b.get(k,np.nan))/2 for a,b in zip(A,B)])
        d=dict(t=t,x4=g('x4',-1),P=g('Px_tot',-1),E=g('Etot',1)+VAC[box],F=g('Fx_tot',-1),Fl=g('Fx_loc',-1),Pl=g('Px_loc',-1))
        d['xP']=np.concatenate([[0],np.cumsum(0.5*(d['P'][1:]/d['E'][1:]+d['P'][:-1]/d['E'][:-1])*np.diff(t))]) if not np.isnan(d['P'][0]) else None
        c0a,c0b=A[0]['centres'][0],B[0]['centres'][0]
        d['xc']=np.array([((a['centres'][0][0]-c0a[0])-(b['centres'][0][0]-c0b[0]))/2 for a,b in zip(A,B)])
        d['yc']=np.array([((a['centres'][0][1]-c0a[1])-(b['centres'][0][1]-c0b[1]))/2 for a,b in zip(A,B)])
        d['zc']=np.array([((a['centres'][0][2]-c0a[2])-(b['centres'][0][2]-c0b[2]))/2 for a,b in zip(A,B)])
        d['y4']=g('y4',-1); d['z4']=g('z4',-1)
        d['y4p']=np.array([a['y4'] for a in A]);d['y4m']=np.array([b['y4'] for b in B])
        d['z4p']=np.array([a['z4'] for a in A]);d['z4m']=np.array([b['z4'] for b in B])
        d['x40']=(A[0]['x4'],B[0]['x4'],A[0]['y4'],A[0]['z4'])
        D[(box,q)]=d
I=lambda d,k,tt:np.interp(tt,d['t'],d[k])
print("=== 1. x_odd par estimateur, gaps vs Q1")
for box in ['L64','L48']:
    for est in ['x4','xP','xc']:
        if D[(box,'Q1')][est if est!='xP' else 'xP'] is None and est=='xP':
            print(box,est,': Q1 sans Px (p224) -> comparer Q2 vs Q3 seulement')
        print(box,est)
        for tt in [4,8,12,16,20,24]:
            if tt>min(D[(box,q)]['t'][-1] for q in ['Q1','Q2','Q3'])+1e-9 and not (box=='L48' and tt<=24): continue
            try:
                v=[I(D[(box,q)],est,tt) if D[(box,q)][est] is not None else np.nan for q in ['Q1','Q2','Q3']]
                print('  t=%2d %8.3f %8.3f %8.3f | Q2-Q3 %+.3f (%.1f%%)  Q1-Q2 %+.3f'%(tt,*v,v[1]-v[2],100*(v[1]-v[2])/v[1],v[0]-v[1]))
            except Exception as e: pass

I=lambda d,k,tt:np.interp(tt,d['t'],d[k])
print("=== 2a. retard delta=x4-xP, fractions de halo (L64)")
print('noeud  f_halo=1-Fl/F(0)  | delta(t=4,8,12,16,20) | tau(x4(t)=xP(t-tau)) t=8,12,16,20')
for q in ['Q1','Q2','Q3']:
    d=D[('L64',q)]; f=d['Fl'][0]/d['F'][0]
    dl=[I(d,'x4',tt)-I(d,'xP',tt) for tt in (4,8,12,16,20)]
    # tau: inverser xP (monotone decroissant)
    taus=[]
    for tt in (8,12,16,20):
        x=I(d,'x4',tt); m=d['t']>0
        tp=np.interp(-x,-d['xP'][m],d['t'][m]); taus.append(tt-tp)
    print(q,'  %.3f'%(1-f),' | ',' '.join('%+.3f'%v for v in dl),' | ',' '.join('%.2f'%v for v in taus))
print("\n=== 2b. test quantitatif transport halo->coeur : x_loc=integrale( P_loc/(f*E) ) , f=Fl(0)/F(0) (proxy fraction d'energie dans r<12)")
for box in ['L64','L48']:
  for q in ['Q1','Q2','Q3']:
    d=D[(box,q)]
    if np.isnan(d['Pl'][0]): continue
    t=d['t']; f=d['Fl'][0]/d['F'][0]
    v=d['Pl']/(f*d['E']); xl=np.concatenate([[0],np.cumsum(0.5*(v[1:]+v[:-1])*np.diff(t))])
    print(box,q,'f=%.3f'%f,'  t=8,12,16,20 : x4 %s | x_loc %s | xP %s'%tuple(' '.join('%.3f'%np.interp(tt,t,a) for tt in (8,12,16,20) if tt<=t[-1]) for a in (d['x4'],xl,d['xP'])))
print("\n=== 2c. rapport x4/xP et x_loc/x4 a t=12 (1 = parfait)")
for box in ['L64']:
  for q in ['Q1','Q2','Q3']:
    d=D[(box,q)]; t=d['t']; f=d['Fl'][0]/d['F'][0]
    v=d['Pl']/(f*d['E']); xl=np.concatenate([[0],np.cumsum(0.5*(v[1:]+v[:-1])*np.diff(t))])
    print(q,' '.join('t=%d: x4/xP=%.2f xloc/x4=%.2f'%(tt,np.interp(tt,t,d['x4'])/np.interp(tt,t,d['xP']),np.interp(tt,t,xl)/np.interp(tt,t,d['x4'])) for tt in (8,12,16,20)))
print("\n=== 2d. d'ou vient l'ecart xP Q1-Q2 (L64) : P/E, F/E, perte d'impulsion P/int(F)")
for q in ['Q1','Q2','Q3']:
    d=D[('L64',q)]; t=d['t']; IF=np.concatenate([[0],np.cumsum(0.5*(d['F'][1:]+d['F'][:-1])*np.diff(t))])
    print(q,' '.join('t=%d: F/E=%.5f P/E=%.4f P/IntF=%.3f'%(tt,np.interp(tt,t,d['F']/d['E']),np.interp(tt,t,d['P']/d['E']),np.interp(tt,t,d['P'])/np.interp(tt,t,IF)) for tt in (4,12,20)))

print("=== 3. positions de depart (x4,y4,z4 a t=0) +g / -g")
for box in ['L48','L64']:
    for q in ['Q1','Q2','Q3']:
        d=D[(box,q)]; print(box,q,'t=0 (+g): x4=%.3f y4=%.3f z4=%.3f | y4(-g)=%.3f z4(-g)=%.3f'%(d['x40'][0],d['x40'][2],d['x40'][3],d['y4m'][0],d['z4m'][0]))
print("\n=== y4, z4 depuis t=0 : +g, -g, impair (y_odd=(+ - -)/2), pair ((+ + -)/2 - depart)")
for box in ['L48','L64']:
    for q in ['Q1','Q2','Q3']:
        d=D[(box,q)]; t=d['t']
        yp=d['y4p']-d['y4p'][0]; ym=d['y4m']-d['y4m'][0]; zp=d['z4p']-d['z4p'][0]; zm=d['z4m']-d['z4m'][0]
        row=[]
        for tt in (4,8,12,16,20):
            if tt>t[-1]: continue
            f=lambda a:np.interp(tt,t,a)
            row.append('t=%d y:(%+.3f,%+.3f) z:(%+.3f,%+.3f)'%(tt,f(yp),f(ym),f(zp),f(zm)))
        print(box,q,'(+g,-g)\n    '+'\n    '.join(row))

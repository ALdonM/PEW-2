"""part232 : analyse par script des jobs finis (P1-P6). Usage : python -I analyse_part232.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'resultats', 'part232')
KEYS = ['t','x4','y4','z4','Px_tot','Fx_tot','Etot','Hcons','Iner','Py_tot','Pz_tot','xe','ye','ze']
def load(tag):
    p = os.path.join(R, 'p232_'+tag, 'p232_%s_history.jsonl' % tag)
    if not os.path.exists(p): return None
    d = {}
    for l in open(p):
        l = l.strip()
        if not l: continue
        try: r = json.loads(l)
        except Exception: continue
        if 't' in r: d[round(r['t'],6)] = r
    ts = sorted(d); h = {'n': len(ts)}
    for k in KEYS:
        if k == 'Iner':
            h[k] = np.array([d[t].get(k) or [np.nan]*6 for t in ts], float)
        else:
            h[k] = np.array([d[t].get(k) if d[t].get(k) is not None else np.nan for t in ts], float)
    return h
def at(h,k,tq): return np.interp(tq,h['t'],h[k])
def ratio(h,t1,t2):
    m=(h['t']>=t1-1e-9)&(h['t']<=t2+1e-9)
    IF=np.trapezoid(h['Fx_tot'][m],h['t'][m]); return (h['Px_tot'][m][-1]-h['Px_tot'][m][0])/IF, IF
print('=== P1 t1old : ratio (P(8)-P(2))/int Fx_tot (nouveau t1: kp 0.931?, km 1.005 ?) ===')
for tag in ['t1old_kp','t1old_km']:
    h=load(tag)
    if h is None: print(tag,'absent'); continue
    r,IF=ratio(h,2,8); print('%-10s t_end=%.2f ratio=%.4f IF=%.3f n=%d'%(tag,h['t'][-1],r,IF,h['n']))
print('\n=== P2/P3 Hcons (sans eponge) ===')
for tag in ['cons_g0_n1','cons_g_n1','cons_g_n2']:
    h=load(tag)
    if h is None: print(tag,'absent'); continue
    hc=h['Hcons']; i2=np.argmin(abs(h['t']-2))
    print('%-11s t_end=%.2f H0=%.3f H(t~0.25)=%.3f H(2)=%.3f H_end=%.3f drift_tot=%.3e drift(2->end)=%.3e std(diff)/H=%.2e Etot0=%.3f Etot_end=%.3f'%(
        tag,h['t'][-1],hc[0],at(h,'Hcons',0.25),hc[i2],hc[-1],hc[-1]/hc[0]-1,hc[-1]/hc[i2]-1,np.std(np.diff(hc))/hc[0],h['Etot'][0],h['Etot'][-1]))
print('\n=== P4 aniso Q3 : x4, x_odd, Iner ===')
H={t:load(t) for t in ['aniso_Q3_ref_gp','aniso_Q3_ref_gm','aniso_Q3_ry_gp','aniso_Q3_ry_gm']}
for o in ['ref','ry']:
    hp,hm=H['aniso_Q3_%s_gp'%o],H['aniso_Q3_%s_gm'%o]
    if hp is None or hm is None: print(o,'incomplet'); continue
    print(o,' | '.join('t=%d x4+=%.4f x4-=%.4f x_odd=%.4f'%(tq,at(hp,'x4',tq),at(hm,'x4',tq),(at(hp,'x4',tq)-at(hm,'x4',tq))/2) for tq in (4,8,12)))
for tag,h in H.items():
    if h is None: continue
    I=h['Iner'][0]; M=np.array([[I[0],I[3],I[4]],[I[3],I[1],I[5]],[I[4],I[5],I[2]]])
    w,v=np.linalg.eigh(M); Ie=h['Iner'][-1]; Me=np.array([[Ie[0],Ie[3],Ie[4]],[Ie[3],Ie[1],Ie[5]],[Ie[4],Ie[5],Ie[2]]]); we=np.linalg.eigvalsh(Me)
    print('%-16s Iner t0 eig=%s  fin eig=%s  y4(12)=%.4f z4(12)=%.4f  Ixy,Ixz fin=%.4f,%.4f'%(tag,np.round(w,3),np.round(we,3),at(h,'y4',12),at(h,'z4',12),Ie[3],Ie[4]))

print('\n=== P4 (suite) : alignement derive transverse (y,z)(0->12) vs (Ixy,Ixz) a t=0, modulo 180 deg ===')
for tag in ['aniso_Q3_ref_gp','aniso_Q3_ref_gm','aniso_Q3_ry_gp','aniso_Q3_ry_gm']:
    h=load(tag); I=h['Iner'][0]
    dy=at(h,'y4',12)-h['y4'][0]; dz=at(h,'z4',12)-h['z4'][0]
    a1=np.degrees(np.arctan2(dz,dy)); a2=np.degrees(np.arctan2(I[4],I[3])); print('%-16s drift(dy,dz)=(%.4f,%.4f) ecart angulaire mod180 = %.1f deg'%(tag,dy,dz,(a1-a2+90)%180-90))

print('\n=== P5 : temoins L64 g=0 : decalage constant a t=0 et variation temporelle de x4,y4,z4 ; derive Etot ===')
for q in ['Q1','Q2','Q3']:
    h=load('../p232_t0L64_%s'%q) if False else None
import os
for q in ['Q1','Q2','Q3']:
    tag='t0L64_'+q; h=load(tag)
    if h is None: print(tag,'absent'); continue
    X=np.array([h['x4'],h['y4'],h['z4']]).T
    print('%s x4(0)=%s max|x(t)-x(0)|=%s dEtot=%.4f%% (t_end=%.1f)'%(tag,X[0].round(4),np.abs(X-X[0]).max(0).round(5),100*(h['Etot'][-1]/h['Etot'][0]-1),h['t'][-1]))

print('\n=== P6 : relaxation Q3 L48 (part214 -> part232 suite) ===')
a=json.load(open(os.path.join(R,'..','part214','halo_Q3_nu0.json'))); b=json.load(open(os.path.join(R,'Q3_nu0_suite','halo_Q3_nu0_suite.json')))
print('E brut %.4f -> %.4f (%.4f %%)'%(a['totaux_bruts']['Etot_brut'],b['totaux_bruts']['Etot_brut'],100*(b['totaux_bruts']['Etot_brut']/a['totaux_bruts']['Etot_brut']-1)))
va,vb=a['inertie_energie']['valeurs_propres'],b['inertie_energie']['valeurs_propres']
print('inertie (r<8)',np.round(va,3),'->',np.round(vb,3),[round(100*(y/x-1),2) for x,y in zip(va,vb)],'%')

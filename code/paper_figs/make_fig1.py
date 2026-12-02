import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
ENG='#1d6b8a'; OPU='#7b4fa0'; SON='#c8414b'; JEV='#d99a2b'; HAI='#8a93a3'; SP='#5a5a5a'
fig,(a,b)=plt.subplots(1,2,figsize=(10,4.4),gridspec_kw={'width_ratios':[1.25,1]})
# panel a: Table 1 identical trips
C=[('Engine',2e-5,-2.423,ENG),('Sonnet 5.5 30-shot',6.3,-2.231,SON),('Sonnet 5.5 0-shot',13.0,-3.112,SON),
   ('Jev 1.13 30-shot',0.3,-2.942,JEV),('Haiku 4.5 30-shot',5.1,-3.577,HAI),('Haiku 4.5 0-shot',3.7,-4.058,HAI)]
T=[('Engine',1e-5,-2.238,ENG),('Sonnet 5.5 30-shot',2.7,-2.218,SON)]
for n,x,y,c in C: a.scatter(x,y,s=40,color=c,edgecolor='white',linewidth=1,zorder=3)
for n,x,y,c in T: a.scatter(x,y,s=40,marker='s',color=c,edgecolor='black',linewidth=0.6,zorder=3)
lab={'Engine (calibrated)':(2.8e-5,-2.36),'Sonnet 5.5 30-shot':(0.35,-2.14),'Sonnet 5.5 0-shot':(1.0,-3.05),'Jev 1.13 30-shot':(0.02,-2.86),'Haiku 4.5 30-shot':(0.25,-3.66),'Haiku 4.5 0-shot':(0.2,-4.06)}
for n,(x,y) in lab.items(): a.text(x,y,n,fontsize=8)
a.axhline(-3.401,ls=':',lw=0.9,color='black'); a.text(1.2e-5,-3.37,'chance (30 options)',fontsize=7.5)
a.set_xscale('log'); a.set_xlim(5e-6,60); a.set_ylim(-4.2,-2.0)
a.set_xlabel('Seconds per decision (log scale)'); a.set_ylabel('Held-out log-likelihood per decision')
a.scatter([],[],marker='o',color='white',edgecolor='black',label='Concepción (150 trips)'); a.scatter([],[],marker='s',color='white',edgecolor='black',label='Twin Cities (119 trips)')
a.legend(loc='lower left',fontsize=7.5,frameon=False); a.set_title('(a) Accuracy and latency, identical trips',fontsize=9.5,loc='left')
# panel b: engine minus Sonnet 30-shot
rows=[('Concepción, 150 trips',-0.192,-0.433,0.011,'o'),('Concepción, 300 trips',-0.026,-0.168,0.098,'o'),('Concepción, 297 trips,\naveraged over orders',-0.026,-0.163,0.092,'o'),
      ('Twin Cities, 119 trips',-0.020,-0.170,0.127,'s'),('Twin Cities, 298 trips',-0.078,-0.168,0.011,'s'),('Twin Cities, 276 trips,\naveraged over orders',-0.083,-0.171,0.006,'s')]
opus=[('Concepción, 300 trips',-0.156,-0.307,-0.025,'o'),('Twin Cities, 300 trips',0.011,-0.099,0.115,'s')]
for i,(n,m,l,h,mk) in enumerate(rows):
    y=len(rows)-i
    b.plot([l,h],[y,y],color=ENG,lw=2,solid_capstyle='round'); b.scatter(m,y,marker=mk,s=40,color=ENG,edgecolor='white',zorder=3)
# reversed-order point (no interval)
for i,(n,m,l,h,mk) in enumerate(opus):
    y=-i-0.2
    b.plot([l,h],[y,y],color=OPU,lw=2,solid_capstyle='round'); b.scatter(m,y,marker=mk,s=40,color=OPU,edgecolor='white',zorder=3)
b.axhline(0.4,color='#cccccc',lw=0.6)
b.plot([],[],color=ENG,lw=2,label='vs Sonnet 5.5'); b.plot([],[],color=OPU,lw=2,label='vs Opus 5.5')
b.legend(loc='lower left',fontsize=7.5,frameon=False)
b.set_yticks([6,5,4,3,2,1,-0.2,-1.2]); b.set_yticklabels([r[0] for r in rows]+[o[0] for o in opus],fontsize=8)
b.axvline(0,color='black',lw=0.8)
for m in (-0.1,-0.2): b.axvline(m,color='grey',lw=0.8,ls='--')
b.text(-0.205,6.55,'−0.2',fontsize=7,ha='right',color='grey'); b.text(-0.095,6.55,'−0.1',fontsize=7,ha='left',color='grey')
b.set_xlim(-0.48,0.2); b.set_ylim(-1.8,6.8)
b.set_xlabel('Engine minus LLM, 30-shot (nats per decision);\ndashed: non-inferiority margins')
b.set_title('(b) Paired difference, 95% household bootstrap',fontsize=9.5,loc='left')
fig.tight_layout(); fig.savefig('figures/Fig1_llm_vs_engine.png',dpi=300)

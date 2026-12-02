import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK,INK2,GRID,SURF="#0b0b0b","#52514e","#e4e3df","#fcfcfb"; BLUE,ORANGE,GRAY="#2a78d6","#eb6834","#8a8984"
plt.rcParams.update({"font.size":10,"axes.edgecolor":GRID,"text.color":INK,"axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"figure.facecolor":SURF,"axes.facecolor":SURF})
R=json.load(open("resultados_bluebikes.json")); Bt=json.load(open("bootstrap_bluebikes.json"))
r=R[0]["B_destinos"]
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,5.2),gridspec_kw={"width_ratios":[1,1.15]})
names=["Observado","Sin distancia","Euclídea","Camino más corto","Integral de caminos (energía libre)"]
vals=[r["Euclídea"]["cruce_observado"]]+[r[k]["cruce_predicho"] for k in names[1:]]
cols=[INK,GRAY,GRAY,ORANGE,BLUE]
lab=["Observed","No\ndistance","Straight\nline","Shortest\npath","Path\nintegral"]
a1.bar(range(5),[100*v for v in vals],color=cols,width=0.6,edgecolor=SURF)
for i,v in enumerate(vals): a1.text(i,100*v+0.8,f"{100*v:.1f} %",ha="center",fontsize=9,color=INK2)
a1.axhline(100*vals[0],color=INK,lw=0.8,ls=":")
a1.set_xticks(range(5),lab,fontsize=9); a1.set_ylabel("Trips crossing the Charles River (%)")
a1.grid(axis="y",color=GRID); a1.set_axisbelow(True)
for s in ("top","right"): a1.spines[s].set_visible(False)
a1.set_title("The straight line ignores the river and overestimates crossings\n(August 2026, models fitted on July)",loc="left",fontsize=11)
keys=[("Camino más corto − Euclídea","Shortest path vs straight line",ORANGE),("Integral de caminos − Euclídea","Path integral vs straight line",BLUE),("Integral de caminos − Camino más corto","Path integral vs shortest path",BLUE)]
splits=list(Bt.keys()); y=0; yt=[]; yl=[]
SPLIT_EN={"Julio 2026 → agosto 2026":"July 2026 → August 2026","Julio 2024 → agosto 2026":"July 2024 → August 2026"}
for split,mk in zip(splits,["o","s"]):
    for k,l,c in keys:
        d=Bt[split][k]; est=d["mejora_LL_por_viaje"]; lo,hi=d["IC95"]
        a2.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt=mk,color=c,ms=7,capsize=3,lw=1.5)
        yt.append(y); yl.append(f"{l}\n{SPLIT_EN.get(split, split)}"); y+=1
    y+=0.6
a2.axvline(0,color=INK2,lw=1); a2.set_yticks(yt,yl,fontsize=8.5); a2.invert_yaxis()
a2.grid(axis="x",color=GRID); a2.set_axisbelow(True)
for s in ("top","right","left"): a2.spines[s].set_visible(False)
a2.set_xlabel("Log-likelihood improvement per trip (95 % CI, station bootstrap)")
a2.set_title("The path integral predicts destinations better\nin both splits (every interval excludes zero)",loc="left",fontsize=11)
fig.suptitle("Bluebikes Boston–Cambridge: which distance explains where people go?",x=0.01,ha="left",fontsize=13,fontweight="bold")
fig.tight_layout(); fig.savefig("bluebikes_resultados.png",dpi=140)

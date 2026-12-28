import json,numpy as np,pandas as pd,geopandas as gpd,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mp, matplotlib.ticker as mt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
import sys
A=sys.argv[1]  # folder with the model and descriptive outputs
SHP=sys.argv[2]; INDEX=sys.argv[3]; NATIONAL=sys.argv[4]
M=json.load(open(A+"/summary.json"))
dr=pd.read_csv(A+"/INLA_District_SpatialRR.csv"); fe=pd.read_csv(A+"/INLA_AllModels_FixedEffects.csv")
yr=pd.read_csv(A+"/R2_R5_Yearly_Inequality_Moran_CRC.csv"); p=pd.read_csv(A+"/panel_clean_v2_CRC.csv")
shp=gpd.read_file(SHP); shp["sigungu_cd"]=shp.sigungu_cd.astype(str).str.strip().str.zfill(5)
ix=pd.read_csv(INDEX); ix["sigungu_cd"]=ix.sigungu_cd.astype(str).str.strip().str.zfill(5)
g=shp.merge(ix[["sigungu_cd","region_id"]],on="sigungu_cd")
def sir(ys):
    a=p[p.year.isin(ys)].groupby("region_id")[["y_resp","E_offset"]].sum(); return a.y_resp/a.E_offset
e,l=sir(range(2011,2018)),sir(range(2018,2025))
def reg(r):
    if r.adj_exc_prob>=0.95: return "H1" if l[r.region_id]>=e[r.region_id] else "H2"
    if r.adj_exc_prob<=0.05: return "C"
    return "I"
dr["regime"]=dr.apply(reg,axis=1); g=g.merge(dr,on="region_id")
assert len(g)==229
counts=dr.regime.value_counts().to_dict(); print(counts)
plt.rcParams.update({"font.family":"Arial","font.size":11})
def letter(ax,s,x=-0.02,y=1.04): ax.text(x,y,s,transform=ax.transAxes,fontsize=22,fontweight="bold",va="top",ha="right")
def north(ax):
    ax.annotate("",xy=(0.93,0.95),xytext=(0.93,0.80),xycoords="axes fraction",arrowprops=dict(arrowstyle="-|>",color="k",lw=2.2,mutation_scale=22))
    ax.text(0.93,0.78,"N",transform=ax.transAxes,ha="center",va="top",fontsize=16,fontweight="bold")
def save(f,n):
    f.savefig(n+".png",dpi=200); f.savefig(n+".tiff",dpi=500,pil_kwargs={"compression":"tiff_lzw"}); plt.close(f)
    Image.MAX_IMAGE_PIXELS=None; Image.open(n+".tiff").convert("RGB").save(n+".tiff",compression="tiff_lzw",dpi=(500,500))
f=plt.figure(figsize=(12,11.6)); gs=f.add_gridspec(2,2,height_ratios=[1.35,1],hspace=0.32,wspace=0.32,left=0.08,right=0.91,top=0.97,bottom=0.1)
ax=f.add_subplot(gs[0,0]); d=max(1-np.percentile(dr.adj_RR,2),np.percentile(dr.adj_RR,98)-1)
g.plot(column="adj_RR",ax=ax,cmap="RdYlBu_r",norm=TwoSlopeNorm(vmin=1-d,vcenter=1,vmax=1+d),edgecolor="#555",linewidth=0.2,legend=True,legend_kwds={"label":"Adjusted relative risk","shrink":0.6,"pad":0.01})
ax.set_axis_off(); letter(ax,"A",0.02); north(ax)
ax=f.add_subplot(gs[0,1]); col={"H1":"#B03A2E","H2":"#E67E22","I":"#D6EAF8","C":"#1B4F72"}
g.plot(color=g.regime.map(col),ax=ax,edgecolor="#555",linewidth=0.2); ax.set_axis_off(); letter(ax,"B",0.02); north(ax)
lab={"H1":"Higher, ratio not falling","H2":"Higher, ratio falling","I":"Not clearly different","C":"Lower"}
ax.legend(handles=[mp.Patch(color=col[k],label=f"{lab[k]} (n = {counts.get(k,0)})") for k in col],loc="upper center",bbox_to_anchor=(0.5,0.02),ncol=2,fontsize=10,frameon=False)
ax=f.add_subplot(gs[1,0]); ax.fill_between(yr.year,yr.moran_null_lo,yr.moran_null_hi,color="#BDC3C7",alpha=0.5,label="95% permutation band")
ax.plot(yr.year,yr.moran_I,"-o",color="#1B4F72",lw=2,label="Observed"); ax.axhline(0,color="#666",ls="--",lw=0.8)
ax.set_xlabel("Year"); ax.set_ylabel("Global Moran's I"); ax.set_ylim(-0.15,0.65); ax.legend(loc="center right",fontsize=10,frameon=False); letter(ax,"C",-0.1,1.08)
ax=f.add_subplot(gs[1,1]); a,=ax.plot(yr.year,yr.p90_p10,"-s",color="#B03A2E",lw=2,label="P90/P10 ratio (left axis)")
ax.set_ylim(1.0,1.6); ax.set_ylabel("P90/P10 ratio",color="#B03A2E"); ax.set_xlabel("Year")
b2=ax.twinx(); b,=b2.plot(yr.year,yr.ci_deprivation,"--^",color="#117864",lw=2,label="Deprivation concentration index (right axis)")
b2.set_ylim(-0.03,0.015); b2.axhline(0,color="#117864",ls=":",lw=0.8); b2.set_ylabel("Concentration index",color="#117864")
ax.legend(handles=[a,b],loc="upper center",bbox_to_anchor=(0.5,-0.14),fontsize=10,frameon=False); letter(ax,"D",-0.1,1.08)
save(f,"Figure1")
names={"urban_population_share":"Urban population share","physicians_per_1000":"Physicians per 1,000","sex_ratio":"Sex ratio (males per 100 females)","fiscal_autonomy":"Fiscal autonomy","pop80_share":"Population aged ≥ 80 years","general_recipient_rate":"Social welfare recipients","university_graduate_share":"University graduates","smoking_rate":"Current smoking","obesity_rate":"Obesity","walking_rate":"Walking practice","public_sport_fac_per100k":"Public sports facilities","screening_uptake":"General health screening uptake","clinics_per100k":"Outpatient clinics"}
terms=list(names)[::-1]; y=np.arange(len(terms))
def get(model,pre=""):
    s=fe[fe.model==model].set_index("term"); return s.reindex([pre+t for t in terms])
def eb(ax,s,dy,c,m,lb):
    ax.errorbar(s.rr,y+dy,xerr=[s.rr-s.rr_lcl,s.rr_ucl-s.rr],fmt=m,color=c,capsize=2.5,ms=5,lw=1.4,label=lb)
f=plt.figure(figsize=(12,11.6)); gs=f.add_gridspec(2,2,height_ratios=[1.3,1],hspace=0.36,wspace=0.12,left=0.25,right=0.97,top=0.96,bottom=0.07)
a1=f.add_subplot(gs[0,0]); eb(a1,get("M1_Main_BYM2"),0.15,"#1B4F72","o","Main model (M1)"); eb(a1,get("M3_SpatialPlus","splus_"),-0.15,"#B03A2E","^","Spatially filtered (M3)")
a1.set_yticks(y); a1.set_yticklabels([names[t] for t in terms]); letter(a1,"A",-0.02,1.06)
a2=f.add_subplot(gs[0,1],sharey=a1); eb(a2,get("M4_WithinBetween_Mundlak","btw_"),0.15,"#6C3483","D","Between districts"); eb(a2,get("M4_WithinBetween_Mundlak","wth_"),-0.15,"#CA6F1E","o","Within districts")
plt.setp(a2.get_yticklabels(),visible=False); letter(a2,"B",0.02,1.06)
for a in (a1,a2):
    a.axvline(1,color="#333",ls="--",lw=1); a.set_xlabel("Rate ratio per 1 SD (95% CrI)"); a.grid(axis="x",alpha=0.25); a.set_xlim(0.93,1.075)
    a.legend(loc="upper center",bbox_to_anchor=(0.5,-0.12),ncol=2,fontsize=10,frameon=False)
bb=gs[1,0].get_position(f); ax=f.add_axes([0.10,bb.y0,0.36,bb.height])
nt=pd.read_csv(NATIONAL)  # year,c : national totals over all districts
ax.plot(nt.year,nt.c,"-o",color="#1B4F72",lw=2); ax.set_ylim(0,190000); ax.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}")); ax.set_xlabel("Year"); ax.set_ylabel("Treated patients per year"); letter(ax,"C",-0.14,1.08)
ax=f.add_axes([0.58,bb.y0,0.39,bb.height]); ex=np.sort(np.maximum(0,(lambda a:a.y_resp-a.E_offset)(p.groupby("region_id")[["y_resp","E_offset"]].sum())).values)[::-1]; px=np.r_[0,np.arange(1,len(ex)+1)/len(ex)*100]; py=np.r_[0,np.cumsum(ex)/ex.sum()*100]
ax.plot([0,100],[0,100],"--",color="#777",label="Equal distribution"); ax.plot(px,py,color="#117864",lw=2.4,label="Observed")
ax.set_xlim(0,100); ax.set_ylim(0,103); ax.set_xlabel("Districts, ranked by excess (cumulative %)"); ax.set_ylabel("Patients above expected (cumulative %)"); ax.legend(loc="lower right",fontsize=10,frameon=False); letter(ax,"D",-0.12,1.08)
save(f,"Figure2")

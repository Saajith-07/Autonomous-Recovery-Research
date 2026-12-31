"""Reproduce evidence-driven vector figures (development validation only)."""
import argparse
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 m=pd.read_csv(a.root/'controls/control_metrics.csv').query("group=='all'");order=['historical69_equal','mixed69_equal','target_local55','baseline69','shuffled108','enhanced108'];names=['Historical\n69 (equal N)','Mixed\n69 (equal N)','Target-local\n55','Original\n69','Shuffled\n108','Proposed\n108'];v=[100*m[m.model==k].ap.to_numpy() for k in order]
 fig,ax=plt.subplots(figsize=(7.1,3.2));x=np.arange(len(v));ax.bar(x,[z.mean() for z in v],color=['#9CA3AF','#477E95','#A9B7C1','#69829A','#D69B58','#1D7572'],width=.7)
 for i,z in enumerate(v):
  ax.scatter(i+np.linspace(-.12,.12,len(z)),z,color='#17263B',s=14,zorder=3);ax.text(i,z.max()+.16,f'{z.mean():.2f}',ha='center',fontsize=9)
 ax.set_xticks(x,names);ax.set_ylim(36,44);ax.set_ylabel('Average precision (%)');ax.set_title('Matched development comparison (three seeds)');ax.grid(axis='y',alpha=.18);fig.tight_layout()
 for ext in ('pdf','png'):fig.savefig(a.out/f'prediction_controls.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
 df=pd.read_csv(a.root/'action_risk/recovery_summary.csv');fig,axes=plt.subplots(1,2,figsize=(7.3,3.1))
 for k,b,c in [('V4',df[df.policy.str.startswith('v4_')|df.policy.eq('frozen_v4')],'#637991'),('Action-risk',df[df.policy.str.startswith('v6_only_')],'#148078')]:
  b=b.sort_values('availability');unsafe=1000*b.unsafe/(3*b.frames)
  for ax,y,label in [(axes[0],unsafe,'Unsafe trusted / 1,000 sensor-frames'),(axes[1],b.fallback_pct,'Fallback frames (%)')]:
   ax.plot(b.availability,y,marker='o',label=k,color=c,markersize=4,linewidth=1.5);ax.set_xlabel('Normal availability (%)');ax.set_ylabel(label);ax.grid(alpha=.2)
  for ax,y in [(axes[0],unsafe),(axes[1],b.fallback_pct)]:
   mask=b.policy.eq('frozen_v4')|b.policy.eq('v6_only_0.2_m0.0');ax.scatter(b.loc[mask,'availability'],y[mask],s=85,facecolors='none',edgecolors=c,lw=1.5,zorder=4)
 axes[0].legend(frameon=False);fig.suptitle('Recovery threshold sweep (development replay)');fig.tight_layout(w_pad=2)
 for ext in ('pdf','png'):fig.savefig(a.out/f'recovery_tradeoff.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
if __name__=='__main__':main()

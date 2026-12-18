import json, sys, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=sys.argv[1]; OUT=sys.argv[2]
ev=json.load(open(P+'/results/eval/scheduler_evaluation.json'))
mdl=json.load(open(P+'/models/interference_model.json'))
ds=pd.read_csv(P+'/data/processed/cc_dataset.csv')
live=pd.read_csv(P+'/results/eval/live_scheduler_trials.csv')
camp=json.load(open(P+'/results/campaign_2026_12_13/campaign_summary.json'))

plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
 'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','axes.linewidth':0.6,
 'xtick.color':'#444444','ytick.color':'#444444','axes.grid':True,'grid.color':'#e3e3e3','grid.linewidth':0.5,
 'axes.axisbelow':True,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02})
BLUE='#257de0'; GRAY='#9a9a9a'; DGRAY='#5c5c5c'; ORANGE='#f47230'
GOOD='#0aac23'; WARN='#fbb315'; CRIT='#dc3c3d'; NEUT='#c4c4c4'
SEQ=['#cce3fd','#9dc8f7','#6aabf1','#338ced','#2370cd','#1757ac','#0e3d7e']
W1=3.45  # IEEE column width in
POL=['k8s_default_resource','gpu_availability_resource','baseline_heuristic','prediction_only','uncertainty_aware']
PL={'k8s_default_resource':'K8s default','gpu_availability_resource':'GPU avail.','baseline_heuristic':'Heuristic','prediction_only':'Pred.-only','uncertainty_aware':'Unc.-aware\n(ours)'}
stats={}
def save(f,n): f.savefig(f'{OUT}/{n}.pdf'); f.savefig(f'{OUT}/{n}.png',dpi=200); plt.close(f)
rng=np.random.default_rng(42)
def boot_ci(x,B=5000):
    x=np.asarray(x); m=rng.choice(x,(B,len(x))).mean(1); return np.percentile(m,[2.5,97.5])
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return max(0,c-h),min(1,c+h)

# Fig 1: slowdown by regime (strip + mean & bootstrap CI)
order=['isolated','distributed','colocated_staggered','colocated_2way','colocated_3way']
lab={'isolated':'Isolated','distributed':'Distributed\n(2 GPUs)','colocated_staggered':'Co-located\nstaggered','colocated_2way':'Co-located\n2-way','colocated_3way':'Co-located\n3-way'}
f,ax=plt.subplots(figsize=(W1,2.15))
reg={}
for i,r in enumerate(order):
    y=ds.loc[ds.regime==r,'p95_slowdown_ratio'].values
    xj=i+rng.uniform(-0.18,0.18,len(y))
    col=GRAY if r in('isolated','distributed') else BLUE
    ax.scatter(xj,y,s=9,color=col,alpha=0.55,linewidths=0)
    lo,hi=boot_ci(y); m=y.mean()
    ax.errorbar(i+0.3,m,yerr=[[m-lo],[hi-m]],fmt='o',color='#191919',ms=3.5,capsize=2,lw=0.9)
    reg[r]=dict(n=int(len(y)),mean=round(float(m),3),median=round(float(np.median(y)),3),sd=round(float(y.std(ddof=1)),3),ci_lo=round(float(lo),3),ci_hi=round(float(hi),3),max=round(float(y.max()),3),p_gt_1_5=round(float((y>1.5).mean()),3))
ax.axhline(1,color=DGRAY,lw=0.7,ls='--'); ax.text(4.45,1.03,'no slowdown',fontsize=6,color=DGRAY,ha='right',va='bottom')
ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{lab[r]}\nn={reg[r]['n']}" for r in order],fontsize=6.3)
ax.set_ylabel('p95 slowdown ratio (obs./isolated)'); ax.set_xlim(-0.5,4.6); ax.grid(axis='x',visible=False)
save(f,'fig_slowdown_regime'); stats['regime']=reg
# Mann-Whitney U colocated(2way) vs isolated, normal approx
a=ds.loc[ds.regime=='colocated_2way','p95_slowdown_ratio'].values; b=ds.loc[ds.regime=='isolated','p95_slowdown_ratio'].values
allv=np.concatenate([a,b]); ranks=pd.Series(allv).rank().values; R1=ranks[:len(a)].sum(); n1,n2=len(a),len(b)
U=R1-n1*(n1+1)/2; mu=n1*n2/2; sg=math.sqrt(n1*n2*(n1+n2+1)/12); z=(U-mu)/sg
p=math.erfc(abs(z)/math.sqrt(2))
stats['mwu_2way_vs_iso']=dict(U=float(U),z=round(z,2),p=p,cles=round(U/(n1*n2),3))
# Cohen's d
sp=math.sqrt(((n1-1)*a.var(ddof=1)+(n2-1)*b.var(ddof=1))/(n1+n2-2)); stats['cohen_d']=round((a.mean()-b.mean())/sp,2)

# Fig 2: heatmap workload x regime
wt=['matrix','memory','resnet18','transformer_nlp','llm_inference','mnist_training']
wl={'matrix':'Matrix FP16','memory':'Memory sweep','resnet18':'ResNet-18','transformer_nlp':'Transformer','llm_inference':'LLM decode','mnist_training':'MNIST CNN'}
piv=ds.groupby(['workload_type','regime']).p95_slowdown_ratio.mean().unstack().reindex(index=wt,columns=order)
cnt=ds.groupby(['workload_type','regime']).size().unstack().reindex(index=wt,columns=order)
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('b',['#f4f8fd']+SEQ)
f,ax=plt.subplots(figsize=(W1,2.05))
im=ax.imshow(piv.values,cmap=cm,vmin=0.8,vmax=3.8,aspect='auto')
for i in range(len(wt)):
    for j in range(len(order)):
        v=piv.values[i,j]
        if np.isnan(v): ax.text(j,i,'–',ha='center',va='center',fontsize=7,color='#888'); continue
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=6.8,color='white' if v>2.3 else '#191919')
ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[r].replace('\n',' ') for r in order],rotation=20,ha='right',fontsize=6.3)
ax.set_yticks(range(len(wt))); ax.set_yticklabels([wl[w] for w in wt]); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
cb=f.colorbar(im,ax=ax,fraction=0.04,pad=0.02); cb.ax.tick_params(labelsize=6); cb.set_label('mean p95 slowdown',fontsize=6.5); cb.outline.set_visible(False)
save(f,'fig_slowdown_heatmap')

# Fig 3: Dec 13 controlled campaign isolated vs co-located (measured)
sw=camp['scenario_workload_stats']
def get(sid,prof,g):
    for s in sw:
        if s['scenario_id']==sid and s['profile_id']==prof and s['gpu_id']==g: return s
pairs=[('Matrix FP16',get('2_isolated_matrix','matrix_heavy',1),get('3_concurrent_matrix_both_gpus','matrix_heavy',1),get('5_colocated_mixed_same_gpu','matrix_heavy',1)),
       ('Memory sweep',get('4_mixed_memory_matrix_cross_gpu','mem_heavy',0),None,get('5_colocated_mixed_same_gpu','mem_heavy',1))]
f,axs=plt.subplots(1,2,figsize=(W1,1.75))
camp_out={}
for ax,(name,iso,cross,colo) in zip(axs,pairs):
    items=[('Alone /\nother GPU',iso,GRAY),('Same GPU\nco-located',colo,BLUE)]
    for k,(l,s,c) in enumerate(items):
        ax.bar(k,s['mean_p95_ms'],yerr=s['std_p95_ms'],color=c,width=0.6,capsize=2,error_kw=dict(lw=0.7))
        ax.text(k,s['mean_p95_ms']*1.03+s['std_p95_ms'],f"{s['mean_p95_ms']:.2f}",ha='center',va='bottom',fontsize=6.5)
    r=colo['mean_p95_ms']/iso['mean_p95_ms']; camp_out[name]=dict(base=iso['mean_p95_ms'],colo=colo['mean_p95_ms'],ratio=round(r,2))
    ax.set_title(f'{name}  ({r:.2f}$\\times$)',fontsize=7.5); ax.set_xticks([0,1]); ax.set_xticklabels([i[0] for i in items],fontsize=6.3)
    ax.set_ylim(0,max(colo['mean_p95_ms'],iso['mean_p95_ms'])*1.25); ax.grid(axis='x',visible=False)
axs[0].set_ylabel('p95 latency (ms), n = 5')
f.tight_layout(w_pad=1.2); save(f,'fig_campaign_colocation'); stats['campaign']=camp_out

# Fig 4: model comparison two panels
me=ev['model_test_evaluation']; mk=['heuristic_baseline','ridge_regression','random_forest','gradient_boosted_trees']
ml=['Heur.','Ridge','RF','GBT']
f,axs=plt.subplots(1,2,figsize=(W1,1.85))
for ax,key,tt,fmt in [(axs[0],'mae','Slowdown-ratio MAE','{:.3f}'),(axs[1],'latency_mae_ms','Latency MAE (ms)','{:.2f}')]:
    vals=[me[k][key] for k in mk]; best=int(np.argmin(vals))
    cols=[BLUE if i==best else GRAY for i in range(4)]
    ax.bar(range(4),vals,color=cols,width=0.62)
    for i,v in enumerate(vals): ax.text(i,v*1.02,fmt.format(v),ha='center',va='bottom',fontsize=6.3)
    ax.set_xticks(range(4)); ax.set_xticklabels(ml,fontsize=6.3); ax.set_title(tt+'\n(lower is better)',fontsize=7); ax.set_ylim(0,max(vals)*1.2); ax.grid(axis='x',visible=False)
f.tight_layout(w_pad=1.0); save(f,'fig_model_comparison')

# Fig 5: actual vs predicted p95 (test)
av=pd.DataFrame(ev['actual_vs_predicted_test'])
f,ax=plt.subplots(figsize=(W1*0.72,2.1))
ax.scatter(av.actual_p95_ms,av.predicted_p95_ms,s=12,color=BLUE,alpha=0.8,edgecolors='white',linewidths=0.4)
lim=[0.1,max(av.actual_p95_ms.max(),av.predicted_p95_ms.max())*1.3]
ax.plot(lim,lim,color=DGRAY,lw=0.7,ls='--'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Measured p95 (ms)'); ax.set_ylabel('RF predicted p95 (ms)')
lr=np.corrcoef(np.log(av.actual_p95_ms),np.log(av.predicted_p95_ms))[0,1]
ax.text(0.04,0.95,f'n = {len(av)}\nlog-log r = {lr:.2f}',transform=ax.transAxes,va='top',fontsize=6.5)
save(f,'fig_pred_vs_actual'); stats['avp']=dict(n=len(av),logr=round(lr,3),within20=round(float((abs(av.predicted_p95_ms-av.actual_p95_ms)/av.actual_p95_ms<=0.2).mean()),3))

# Fig 6: feature importance
fi=mdl['top_feature_importances'][:10][::-1]
f,ax=plt.subplots(figsize=(W1,1.95))
ax.barh(range(len(fi)),[x['importance'] for x in fi],color=BLUE,height=0.62)
ax.set_yticks(range(len(fi))); ax.set_yticklabels([x['feature'].replace('_','\\_') if False else x['feature'] for x in fi],fontsize=6.5)
for i,x in enumerate(fi): ax.text(x['importance']+0.004,i,f"{x['importance']:.3f}",va='center',fontsize=6.3)
ax.set_xlabel('RF split importance'); ax.set_xlim(0,0.36); ax.grid(axis='y',visible=False)
save(f,'fig_feature_importance')

# Fig 7: coverage vs target, adaptive vs standard (+ widths)
cur=ev['calibration_and_shift']['alpha_calibration_curve']
tg=[c['target_coverage']*100 for c in cur]
f,axs=plt.subplots(1,2,figsize=(W1,1.75))
x=np.arange(len(cur)); w=0.36
axs[0].bar(x-w/2,[c['empirical_coverage']*100 for c in cur],w,color=BLUE,label='Locally weighted (ours)')
axs[0].bar(x+w/2,[c['standard_conformal_coverage']*100 for c in cur],w,color=GRAY,label='Standard')
for i,t in enumerate(tg): axs[0].plot([i-0.42,i+0.42],[t,t],color='#191919',lw=0.9)
axs[0].set_xticks(x); axs[0].set_xticklabels([f'{t:.0f}%' for t in tg]); axs[0].set_xlabel('target coverage'); axs[0].set_ylabel('empirical coverage (%)'); axs[0].set_ylim(60,100)
axs[0].set_title('Coverage (line = target)',fontsize=7)
axs[1].bar(x-w/2,[c['mean_width'] for c in cur],w,color=BLUE); axs[1].bar(x+w/2,[c['standard_conformal_mean_width'] for c in cur],w,color=GRAY)
axs[1].set_xticks(x); axs[1].set_xticklabels([f'{t:.0f}%' for t in tg]); axs[1].set_xlabel('target coverage'); axs[1].set_ylabel('mean width'); axs[1].set_title('Interval width (lower = tighter)',fontsize=7)
for a_ in axs: a_.grid(axis='x',visible=False)
h,l=axs[0].get_legend_handles_labels(); f.legend(h,l,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(0.5,1.1))
f.tight_layout(w_pad=1.0); save(f,'fig_conformal_coverage')

# Fig 8: workload shift coverage (leave-one-type-out)
sh=ev['calibration_and_shift']['workload_shift_eval']; ks=sorted(sh,key=lambda k:sh[k]['empirical_coverage_at_90'])
f,ax=plt.subplots(figsize=(W1,1.75))
vals=[sh[k]['empirical_coverage_at_90']*100 for k in ks]
ax.bar(range(len(ks)),vals,color=[CRIT if v<90 else BLUE for v in vals],width=0.6)
for i,k in enumerate(ks): ax.text(i,vals[i]+1,f"{vals[i]:.1f}%\n(n={sh[k]['ood_count']})",ha='center',va='bottom',fontsize=5.8)
ax.axhline(90,color='#191919',lw=0.8,ls='--'); ax.text(-0.45,91.5,'90% target',fontsize=6,ha='left',va='bottom')
ax.set_xticks(range(len(ks))); ax.set_xticklabels([wl[k].replace(' ','\n') for k in ks],fontsize=6.3); ax.set_ylim(40,122); ax.set_ylabel('coverage (%)'); ax.grid(axis='x',visible=False)
save(f,'fig_workload_shift')

# Outcomes: live
def outcomes_live(p):
    s=live[live.policy==p]
    adm=s[s.admission_decision=='ADMIT']; vio=int((adm.slo_violated==True).sum())
    return dict(met=len(adm)-vio,viol=vio,queued=int((s.admission_decision=='QUEUE').sum()),rej=int((s.admission_decision=='REJECT').sum()),n=len(s))
LO={p:outcomes_live(p) for p in POL}
op=ev['offline_policy_replay']['policies']
OO={p:dict(met=op[p]['admitted']-op[p]['slo_violations'],viol=op[p]['slo_violations'],queued=op[p]['queued'],rej=op[p]['rejected'],n=op[p]['total_requests']) for p in POL}
def stacked(D,name,title,ylab):
    f,ax=plt.subplots(figsize=(W1,1.95))
    segs=[('met','SLO met (goodput)',GOOD),('viol','Admitted, SLO violated',CRIT),('queued','Queued (not run)',WARN),('rej','Rejected',NEUT)]
    for i,p in enumerate(POL):
        b=0
        for k,l,c in segs:
            v=D[p][k]
            if v: ax.bar(i,v,bottom=b,color=c,width=0.6,edgecolor='white',linewidth=1.0,label=l if i==0 or True else None)
            if v and v>=2 if D[p]['n']<=10 else v>=3: ax.text(i,b+v/2,str(v),ha='center',va='center',fontsize=6.3,color='white' if k in('met','viol') else '#191919')
            b+=v
    h,l=[],[]
    import matplotlib.patches as mp
    for k,lab_,c in segs: h.append(mp.Patch(color=c)); l.append(lab_)
    ax.legend(h,l,ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.28),fontsize=6.3)
    ax.set_xticks(range(5)); ax.set_xticklabels([PL[p] for p in POL],fontsize=6.3); ax.set_ylabel(ylab); ax.grid(axis='x',visible=False)
    save(f,name)
stacked(LO,'fig_live_outcomes','','requests (2 trials $\\times$ 5)')
stacked(OO,'fig_offline_outcomes','','requests (simulated replay)')
# Wilson CIs
stats['live']={p:dict(**LO[p],goodput_ci=[round(x,2) for x in wilson(LO[p]['met'],10)],viol_admitted=f"{LO[p]['viol']}/{LO[p]['met']+LO[p]['viol']}",viol_ci=[round(x,2) for x in wilson(LO[p]['viol'],LO[p]['met']+LO[p]['viol'])]) for p in POL}
stats['offline']={p:dict(**OO[p],goodput_ci=[round(x,2) for x in wilson(OO[p]['met'],38)]) for p in POL}

# Fig: live per-case decisions (p95 measured / U vs SLO) - tradeoff plot goodput vs violation rate
f,ax=plt.subplots(figsize=(W1,1.95))
for p in POL:
    gl=LO[p]['met']/10*100; adm=LO[p]['met']+LO[p]['viol']; vr=LO[p]['viol']/adm*100 if adm else 0
    go=OO[p]['met']/38*100; ao=OO[p]['met']+OO[p]['viol']; vo=OO[p]['viol']/ao*100
    c=BLUE if p=='uncertainty_aware' else (ORANGE if p=='prediction_only' else GRAY)
    ax.scatter(vr,gl,s=34,color=c,marker='o',edgecolors='white',linewidths=0.8,zorder=3)
    ax.scatter(vo,go,s=34,color=c,marker='s',edgecolors='white',linewidths=0.8,zorder=3)
for (x0,y0,t,dx,dy) in [(0,20,'Unc.-aware, live (2/10)',6,-3),(0,23.7,'Unc.-aware, sim. (9/38)',6,-1),(0,28.9,'Pred.-only, sim. (11/38)',6,2),
    (50,20,'Pred.-only, live (2/10)',6,-3),(40,60,'3 baselines, live (6/10)',-30,7),(42.1,57.9,'GPU avail. & Heur., sim. (22/38)',-20,-11),(68.4,31.6,'K8s default, sim. (12/38)',-40,7)]:
    ax.annotate(t,(x0,y0),(dx,dy),textcoords='offset points',fontsize=5.8,va='center')
import matplotlib.lines as ml_
ax.legend([ml_.Line2D([],[],marker='o',ls='',color=DGRAY),ml_.Line2D([],[],marker='s',ls='',color=DGRAY)],['Live run (n=10/policy)','Offline replay, simulated (n=38)'],frameon=False,fontsize=6.3,loc='lower right')
ax.set_xlabel('SLO violations among admitted (%)  $\\leftarrow$ better'); ax.set_ylabel('goodput: SLO met / requests (%)'); ax.set_xlim(-6,80); ax.set_ylim(0,75)
ax.text(-4,71,'ideal: top-left',fontsize=6,color=DGRAY,va='top')
save(f,'fig_tradeoff')

json.dump(stats,open(OUT+'/../stats.json','w'),indent=1,default=float)
print(json.dumps(stats,indent=1,default=float))

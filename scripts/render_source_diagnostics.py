"""Render existing frozen-checkpoint diagnostic results; no model execution."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'logs/v1_selection_diagnostics'
report=json.loads((folder/'report.json').read_text())
pairs=list(csv.DictReader((folder/'pair_effects.csv').open()))
horizons=list(csv.DictReader((folder/'horizon_effects.csv').open()))
names=[d['destination'] for d in report['destinations']]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(4,2,figsize=(13,12),sharex=True)
for ax,d in zip(axes.flat,report['destinations']):
    rows=[r for r in horizons if r['destination']==d['destination'] and r['source']==d['measured_source']]
    rows.sort(key=lambda r:int(r['horizon']))
    x=[int(r['horizon']) for r in rows]
    ax.plot(x,[float(r['val_gain']) for r in rows],label='Validation',color='#2563eb')
    ax.plot(x,[float(r['test_gain']) for r in rows],label='Test (diagnostic only)',color='#d97706')
    ax.axhline(0,color='#666666',linewidth=.8)
    ax.set_title(f"{d['destination']} <- {d['measured_source']} (fixed from validation)")
    ax.set_ylabel('MSE off - MSE on')
    ax.grid(alpha=.15)
    ax.legend(fontsize=8)
axes.flat[-1].axis('off')
for ax in axes[-1]: ax.set_xlabel('Forecast step (1-96)')
fig.suptitle('Same source and forecast step: validation gain versus test gain',fontsize=15)
fig.tight_layout(rect=[0,0,1,.97])
fig.savefig(folder/'source_gain_horizons.png',dpi=140)
plt.close(fig)
weights=np.full((7,7),np.nan)
effects=weights.copy()
for r in pairs:
    i=names.index(r['destination']);j=names.index(r['source'])
    weights[i,j]=float(r['tanh_weight'])
    effects[i,j]=100*float(r['test_delta_rms_over_own_rms'])
fig,axes=plt.subplots(1,2,figsize=(13,6))
for ax,matrix,title,cmap in zip(axes,[weights,effects],['Learned mixing weight tanh(alpha)','Test change RMS / own forecast RMS (%)'],['RdBu_r','YlOrRd']):
    options={'vmin':-np.nanmax(np.abs(matrix)),'vmax':np.nanmax(np.abs(matrix))} if cmap=='RdBu_r' else {'vmin':0}
    im=ax.imshow(np.ma.masked_invalid(matrix),cmap=cmap,**options)
    ax.set_xticks(range(7),names,rotation=45,ha='right');ax.set_yticks(range(7),names)
    ax.set_xlabel('Source');ax.set_ylabel('Destination');ax.set_title(title)
    for i in range(7):
        for j in range(7):
            if i!=j:
                ax.text(j,i,f'{matrix[i,j]:.3f}' if cmap=='RdBu_r' else f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
fig.tight_layout();fig.savefig(folder/'pair_mixing_effects.png',dpi=140);plt.close(fig)
metrics=report['metrics']
labels={'source_off':'No source','checkpoint_kan_source':'Saved KAN source','validation_measured_fixed':'Validation measured gain: fixed','validation_measured_per_horizon':'Validation measured gain: per horizon'}
lines=['# Frozen v1 checkpoint: source selection and mixing diagnostics','',
'CPU / ETTh1 / features=M / L=512 / T=96 / full validation and test: 2,785 windows each.',
'All parameters, buffers, and checkpoint bytes were verified unchanged. Choices were fixed using validation before the test pass.',
'',f"Checkpoint SHA-256: `{report['checkpoint_sha256']}`",'',
'Gain here is **MSE off - MSE on**, not the shuffled-source label used to train the original KAN. Positive gain means the source helps.',
'', '| Mode | Test MSE | Test MAE | MSE improvement vs off |','|---|---:|---:|---:|']
for key,value in metrics.items():
    improvement=100*(metrics['source_off']['mse']-value['mse'])/metrics['source_off']['mse']
    lines.append(f"| {labels[key]} | {value['mse']:.9f} | {value['mae']:.9f} | {improvement:.5f}% |")
lines+=['','## One fixed source per destination','',
'Try every one of six sources, average validation gain across windows and horizon, then choose the best. Use own history if maximum gain is nonpositive. All seven fixed choices had positive validation gain, so none used the fallback.',
'', '| Destination | Saved source | Measured source | Validation gain | Test gain |','|---|---|---|---:|---:|']
for d in report['destinations']:
    row=next(r for r in pairs if r['destination']==d['destination'] and r['source']==d['measured_source'])
    lines.append(f"| {d['destination']} | {d['checkpoint_source']} | {d['measured_source']} | {d['best_validation_gain']:.7f} | {float(row['test_gain']):.7f} |")
flip=report['val_positive_test_negative_pair_horizons'];positive=report['val_positive_pair_horizons']
fallback=sum(s<0 for dest in report['horizon_choices'] for s in dest)
lines+=['','## Mixing magnitude and horizon behavior','',
'Across 42 directed pairs, abs(tanh(alpha)) ranges from 0.000299 to 0.159880. Mean absolute test forecast change ranges from 0.000087 to 0.066931 on the loader-standardized scale.',
'For OT -> MUFL, test change RMS is 0.083131 (7.53% of own forecast RMS), with a maximum absolute change of 0.546581. For OT -> LUFL, RMS is only 0.002499 (0.31%). Thus mixing affects some pairs clearly and others weakly.',
f"{report['pairs_with_mixed_validation_gain_sign']}/42 pairs have both positive and negative gain over validation horizons. This triggers the per-horizon experiment: choose a fixed source or SELF for every destination/horizon using validation mean gain only. {fallback}/672 destination/horizon choices fall back to SELF.",
f"Of {positive} pair/horizon cells with positive validation gain, {flip} ({100*flip/positive:.2f}%) have negative test gain. For fixed measured choices, HULL, LULL and OT have positive validation gain but negative mean test gain.",
'', '## Interpretation','',
'Measured validation selection improves test MSE over the saved KAN selection. Per-horizon selection improves MSE further. All source-enabled variants still have higher MAE than the no-source path.',
'This supports a limitation in the old selection criterion and in averaging source utility across horizons. It does not establish that mixing is globally ineffective: some output changes are material. Validation/test gain reversals indicate instability of source benefits across these splits, but do not prove temporal drift or statistical significance because windows overlap and no uncertainty analysis was performed.',
'', '![Gain by horizon](source_gain_horizons.png)','', '![Pair effects](pair_mixing_effects.png)','',
'## Reproduce','', '```bash','conda activate cawkan2','python -m unittest discover -s tests -p test_source_diagnostics.py -v','python scripts/diagnose_source_selection.py','python scripts/render_source_diagnostics.py','```','',
'Full 42-pair metrics: `pair_effects.csv`. Full 4,032 pair/horizon metrics: `horizon_effects.csv`. Selection and checkpoint audit: `report.json`.']
(folder/'summary.md').write_text('\n'.join(lines)+'\n')
print(folder/'summary.md')

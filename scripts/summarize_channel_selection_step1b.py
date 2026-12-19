"""Build human-readable Step 1B report and fixed-alpha mask interventions."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from channel_selection_step1b import stats,mse,serial


def main():
    out=ROOT/'results/channel_selection_step1b';path=out/'report.json';d=json.loads(path.read_text())
    channels=d['channels'];protocols=d['protocols']
    with np.load(out/'train_val_cpu64_predictions.npz') as f:x=f['val_x'].copy();r=f['val_r'].copy()
    mid=len(x)//2
    sets={'Val':(x,r),'Val1':(x[:mid-95],r[:mid-95]),'Val2':(x[mid:],r[mid:])}
    # C2 -> C2b also reselects shared alpha. Separate both contributions.
    gate_alpha={};intervention_rows=[]
    for protocol,methods in protocols.items():
        with np.load(out/(protocol+'_C2_weights.npz')) as f:b2=f['B'].copy()
        with np.load(out/(protocol+'_C2b_weights.npz')) as f:bb=f['B'].copy();gb=f['gate'].copy()
        gate_alpha[protocol]={}
        for split,(sx,sr) in sets.items():
            st=stats(sx,sr);old=mse(b2,np.ones(7),st);new=mse(bb,gb,st)
            mask_only=mse(b2,gb,st);alpha_only=mse(bb,np.ones(7),st)
            mask=.5*((old-mask_only)+(alpha_only-new))
            alpha=.5*((old-alpha_only)+(mask_only-new))
            assert np.allclose(mask+alpha,old-new,atol=1e-12,rtol=0)
            gate_alpha[protocol][split]=dict(mask_contribution=mask,alpha_contribution=alpha,
                mean_mask=float(mask.mean()),mean_alpha=float(alpha.mean()),mean_total=float((old-new).mean()))
            for c,ch in enumerate(channels):intervention_rows.append(dict(protocol=protocol,split=split,channel=ch,
                C2_mse=float(old[c]),C2b_mse=float(new[c]),C2_alpha_C2b_mask_mse=float(mask_only[c]),
                C2b_alpha_all_on_mse=float(alpha_only[c]),mask_contribution=float(mask[c]),alpha_contribution=float(alpha[c])))
    d['C2_to_C2b_mask_alpha_decomposition']=gate_alpha
    d['conventions'].append('C2->C2b changes both mask and shared alpha; its 80.01% gain fraction is not a pure mask attribution. Additional fixed-alpha/mask interventions and symmetric Shapley attribution isolate both effects.')
    with (out/'mask_alpha_interventions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(intervention_rows[0]));w.writeheader();w.writerows(intervention_rows)
    # Flag reproducibility separately from completing the requested diagnostics.
    d['decision']=dict(step1b_completed=True,ready_for_fixed_alpha_fixed_mask_onestage=False,
        reason='Temporal transfer and gates remain unstable; validation reused for backbone and design, no independent confirmation.',
        C4_cpu64_exact_1e_6=d['checks']['C4_reproduced_within_1e_6'])
    d['protocols']['A_FullVal']['C0']['alpha_finite']=[None]*7
    d['protocols']['B_Val1']['C0']['alpha_finite']=[None]*7
    path.write_text(json.dumps(d,indent=2,default=serial)+'\n')
    # Mark baseline alpha as inapplicable in detailed CSV.
    with (out/'metrics.csv').open(newline='') as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    for row in rows:
        if row['control']=='C0':row['alpha_finite']=''
    with (out/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    A=protocols['A_FullVal'];B=protocols['B_Val1'];dec=d['decomposition']['A_FullVal']['Val']
    lines=['# Step 1B ? Channel selection diagnostics','',
      'Checkpoint backbone gi? nguy?n. Forward, feature, residual v? solver ??u ch?y CPU float64. Kh?ng train, kh?ng ??i ki?n tr?c, kh?ng t?nh prediction ho?c metric Test.',
      'Prediction theo c?a s? c? kh?ng c?n, n?n ?? forward l?i Train/Val r?i l?u cache. ??c s? li?u dataset gi?i h?n 11.520 h?ng; checksum to?n file ch? d?ng provenance.',
      '', '## Giao th?c v? gi?i h?n','',
      '- A: ch?n alpha/gate tr?n full Val; ch? ?o kh? n?ng bi?u di?n, kh?ng ph?i holdout.',
      '- B: ch?n alpha/gate tr?n Val-1 (1.297 c?a s?), b? 95 c?a s? giao target, ??nh gi? Val-2 (1.393 c?a s?). C0/C2b/C3 ???c t?nh l?i c?ng giao th?c.',
      '- C4 gi? selector Train-OOF c?. Kh?ng t?m th?m selector OOF. Train-OOF ? c?c b?ng refit B theo c?c fold c?, nh?ng gi? alpha/gate ?? ch?n; kh?ng ph?i nested OOF.',
      '- Backbone v? scaler d?ng full Train, backbone t?ng ???c ch?n tr?n full Val; Val-2 ?? t?ng ???c xem. T?t c? k?t lu?n l? diagnostic.',
      '- C8 ch?nh: eta=0.1 c? ??nh, lambda_g=eta ? mean_c sum(D_c?) tr?n selector, m?t lambda chung. eta=0.01 v? 1 ch? l? sensitivity, kh?ng ch?n theo Val-2.',
      '- V?i channel b? t?t trong C3/C4, alpha h?u h?n l?y ?ng vi?n h?u h?n t?t nh?t theo selector c?a ch?nh ph??ng ph?p ??. Gi? nguy?n alpha h?u h?n c?a c?c channel b?t t? b?o c?o c?.',
      '- SE/OOF kh?ng ???c t?i ?u th?m ? Step 1B.','',
      '## T?ng h?p hai giao th?c','',
      '| Control | A: full Val | A: Val-2 (?? d?ng selection) | B: Val-1 | B: Val-2 | B: gain Val-2 so C0 |',
      '|---|---:|---:|---:|---:|---:|']
    for n in ['C0','C1','C2','C2b','C3','C4','C5','C6','C7','C8','C8_eta0.01','C8_eta1']:
        am=A[n]['metrics'];bm=B[n]['metrics']
        lines.append(f"| {n} | {am['Val']['mse']:.9f} | {am['Val2']['mse']:.9f} | {bm['Val1']['mse']:.9f} | {bm['Val2']['mse']:.9f} | {bm['Val2']['gain']:+.9f} |")
    lines+=['','## Gain ??n t? mask hay alpha?','',
      f"C2b thu h?i {d['recovery']['C2b_fraction']:.2%} gain C3. C2?C2b chi?m {d['recovery']['C2_to_C2b_fraction']:.2%} t?ng gain, nh?ng ph?p chuy?n n?y ??i c? alpha chung: kh?ng th? g?i ?? l? t?c d?ng ri?ng c?a mask.",
      '', '| Ph?p chuy?n (A, full Val) | ??ng g?p mask | ??ng g?p alpha | T?ng c?i thi?n |',
      '|---|---:|---:|---:|']
    for label,z in [('C2 ? C2b',gate_alpha['A_FullVal']['Val']),('C4 ? C3',dec)]:
        lines.append(f"| {label} | {z['mean_mask']:+.9f} | {z['mean_alpha']:+.9f} | {z.get('mean_total',0):+.9f} |")
    lines+=['','??ng g?p d?ng trung b?nh hai th? t? thay ??i mask/alpha (Shapley hai y?u t?). Gi? tr? ?m l? y?u t? ?? l?m x?u h?n trong ph?p chuy?n. C?c ph?p ho?n ??i gi? alpha/mask c?n l?i c? ??nh.','',
      '## Channel g?y m?t gain c?a C4','',
      '| Channel | C3 alpha h?u h?n | C3 gate | C4 alpha h?u h?n | C4 gate | C4?C3 MSE | Ph?n mask | Ph?n alpha |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in np.argsort(-np.array(dec['channel_C4_minus_C3'])):
        lines.append(f"| {channels[c]} | {A['C3']['alpha_finite'][c]:.6g} | {A['C3']['gate'][c]:.3f} | {A['C4']['alpha_finite'][c]:.6g} | {A['C4']['gate'][c]:.3f} | {dec['channel_C4_minus_C3'][c]:+.9f} | {dec['mask_contribution'][c]:+.9f} | {dec['alpha_contribution'][c]:+.9f} |")
    lines+=['','## Gain theo channel v? ?? ?n ??nh','',
      'B?ng d??i d?ng C3 A ?? xem gain c?a nghi?m full-Val; c?t B d?ng C8 eta=0.1 v?i gate ch?n t? Val-1. Gain d??ng l? t?t h?n baseline.',
      '', '| Channel | C3 A: TrainOOF gain | C3 A: Val-1 gain | C3 A: Val-2 gain | C3 A: full Val gain | C8 B gate | C8 B Val-2 gain | C8 B gain qua 4 ?o?n |',
      '|---|---:|---:|---:|---:|---:|---:|---|']
    stable_lookup={(s['protocol'],s['control'],s['channel']):s for s in d['stability']}
    channel_evidence=[]
    for c,ch in enumerate(channels):
        stable=stable_lookup[('B_Val1','C8',ch)]
        am=A['C3']['metrics'];bm=B['C8']['metrics']
        evidence=dict(channel=ch,C8_B_gate=B['C8']['gate'][c],C8_B_Val2_gain=bm['Val2']['channel_gain'][c],
            C8_B_TrainOOF_gain=bm['TrainOOF']['channel_gain'][c],fixed_gain_status=stable['status'],
            segment_gain=stable['segment_gain'],ungated_segment_gain=stable['ungated_segment_gain'])
        channel_evidence.append(evidence)
        lines.append(f"| {ch} | {am['TrainOOF']['channel_gain'][c]:+.7f} | {am['Val1']['channel_gain'][c]:+.7f} | {am['Val2']['channel_gain'][c]:+.7f} | {am['Val']['channel_gain'][c]:+.7f} | {B['C8']['gate'][c]:.4f} | {bm['Val2']['channel_gain'][c]:+.7f} | {stable['status']} |")
    d['channel_evidence']=channel_evidence
    lines+=['','## Gain t?ng band c?a C3 A theo channel (full Val)','',
      '| Channel | '+' | '.join(d['bands'])+' |','|---|'+'---:|'*6]
    for c,ch in enumerate(channels):lines.append('| '+ch+' | '+' | '.join(f'{z:+.8f}' for z in A['C3']['metrics']['Val']['band_gain'][c])+' |')
    lines+=['','## K?t lu?n','',
      f"- Shared B + binary gate (C5) ch? thu h?i {d['recovery']['C5_fraction']:.2%} gain C3 tr?n full Val: ch?a ?? thay per-channel B.",
      f"- Continuous gate C7 c? A Val MSE={A['C7']['metrics']['Val']['mse']:.9f}; binary C6={A['C6']['metrics']['Val']['mse']:.9f}. Tr?n giao th?c B, Val-2 t??ng ?ng {B['C7']['metrics']['Val2']['mse']:.9f} v? {B['C6']['metrics']['Val2']['mse']:.9f}.",
      f"- C8 eta=0.1 cho B Val-2 MSE={B['C8']['metrics']['Val2']['mse']:.9f}. ??y l? m?c ph?t ??nh tr??c; c?c eta sensitivity kh?ng ph?i b?ng ch?ng l?a ch?n tr?n holdout.",
      '- Channel th?t s? c?n correction ph?i ???c x?t theo d?u gain ? c?c ?o?n, kh?ng ch? mask full-Val. B?ng channel_evidence v? gate_stability.csv ghi c? gain tr??c gate c?a channel b? t?t ?? tr?nh k?t lu?n v?ng tr?n.',
      '- Ch?a ?? b?ng ch?ng cho One-stage VarPro v?i fixed alpha v? fixed mask: chuy?n giao theo th?i gian ch?a gi? ???c gain full-Val, gate ph? thu?c ?o?n, v? kh?ng c? holdout ??c l?p. Ch?a tri?n khai One-stage, ch?a train th?m.',
      '', '## Ki?m tra','',
      '- ? CPU float64; kh?ng train ho?c ??i ki?n tr?c; kh?ng Test forward/evaluation; checkpoint gi? nguy?n.',
      '- ? C6 = C2b; continuous gate kh?ng k?m binary tr?n selector; ho?n ??i mask/alpha ph?n r? c?ng ??ng t?ng ch?nh l?ch.',
      '- ? C0/C2b/C3 t?i hi?n trong ng??ng 1e-6.',
      f"- {'?' if d['checks']['C4_reproduced_within_1e_6'] else '?'} C4 t?i hi?n trong ng??ng 1e-6: sai l?ch CPU64 {d['reproduction_mse_gaps']['C4']:.9g}. Kh?ng g?i l? t?i hi?n ch?nh x?c.",
      '- ? Ch?a x?c nh?n fixed alpha + fixed mask ?? ?n ??nh ?? chuy?n One-stage.',
      '', '## File k?t qu?','',
      '- metrics.csv: m?i h?ng protocol/control/split/channel, baseline, alpha, gate, MSE tr??c/sau, gain 6 band, RMS correction, norm B.',
      '- gate_stability.csv: fixed gate v? gate t?i ?u c?c b? trong 4 ?o?n. report.json c?n c? ungated_segment_gain ?? xem channel ?ang t?t.',
      '- mask_alpha_interventions.csv: c?c ph?p ??i mask v? alpha ri?ng trong C2?C2b.',
      '- report.json: ??y ?? ch? s?, C3/C4 swaps, decomposition, conventions v? checksum ??u v?o.',
      '- train_val_cpu64_predictions.npz: cache Train/Val; kh?ng ch?a Test.','']
    lines += ['## Channel assessment', '', 'OT: strongest stable correction candidate. LUFL: large gain but time-unstable. MUFL: keep off under this diagnostic. HUFL/HULL: harmful transfer on Val2. MULL: tentative. LULL: weak/inconsistent.', '']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    path.write_text(json.dumps(d,indent=2,default=serial)+'\n')
    print('C2->C2b attribution',json.dumps(gate_alpha['A_FullVal']['Val'],default=serial))
    print('C4 failure',json.dumps(dec))
    print('CHANNELS',json.dumps(channel_evidence))
    import runpy
    runpy.run_path(str(ROOT/'scripts/render_channel_selection_report.py'),run_name='__main__')
    print('REPORT',out/'report.md')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):main()

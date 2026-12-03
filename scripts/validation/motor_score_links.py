"""Relate within-patient changes on matched scan pairs to motor improvement rates."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

project = Path(__file__).resolve().parents[2]
results = project / "results"
clinical = project.parent / "WEiDA_105_作者全流程_20261201/clinical"
scores = pd.read_csv(clinical / "paired_inputs_pseudonyms.csv")
links = pd.read_csv(clinical / "workbook_row_links_pseudonyms.csv")
assert scores.research_pair.is_unique and links.research_pair.is_unique
assert len(scores) == 25 and set(scores.research_pair) == set(links.research_pair)
np.testing.assert_allclose(scores.improvement_UPDRS3,
                           1 - scores.UPDRS_III_ON / scores.UPDRS_III_OFF)
transitions = pd.read_csv(results / "middle_K4_transitions/scan_transitions.csv")
rows = []
for atlas, folder in [('AAL94','middle_CAP4_20261202'), ('Schaefer400','middle_Schaefer400_K4')]:
    phase = pd.read_csv(results / folder / 'phase/scan_phase.csv')
    cap = phase[(phase['mode']=='all') & phase.state.str.startswith('CAP')]
    tp = transitions[transitions.atlas == atlas].copy()
    tp['state'] = tp.source.astype(str) + '->' + tp.target.astype(str)
    for metric, data in [('FO',cap), ('separation',cap), ('probability',tp)]:
        for state, g in data.groupby('state'):
            off = g[g.condition=='OFF'].set_index(g[g.condition=='OFF'].scan.str.lower())
            on = g[g.condition=='ON'].set_index(g[g.condition=='ON'].scan.str.lower())
            assert off.index.is_unique and on.index.is_unique
            off = off.loc[scores.OFF_scan.str.lower()]
            on = on.loc[scores.ON_scan.str.lower()]
            np.testing.assert_array_equal(off.person, on.person)
            assert off.person.nunique() == 25
            delta = on[metric].to_numpy() - off[metric].to_numpy()
            for outcome in scores.filter(regex='^improvement_'):
                values = scores[outcome].to_numpy()
                keep = np.isfinite(values) & np.isfinite(delta)
                rho,p = stats.spearmanr(delta[keep],values[keep])
                rows.append((atlas,metric,state,outcome,int(keep.sum()),rho,p))
table = pd.DataFrame(rows,columns=['atlas','metric','state','outcome','n','rho','p'])
table['q_family'] = table.groupby(['atlas','metric','outcome']).p.transform(stats.false_discovery_control)
table['q_all'] = stats.false_discovery_control(table.p)
out = results / 'middle_K4_motor_scores'
out.mkdir(exist_ok=True)
table.to_csv(out/'motor_associations.csv',index=False)
table['q_across_5_scores'] = table.groupby(['atlas','metric','state']).p.transform(stats.false_discovery_control)
table.to_csv(out/'motor_associations_weida_fdr.csv',index=False)
print(table.query("outcome=='improvement_UPDRS3' and ((atlas=='AAL94' and state in ['CAP4','4->1']) or (atlas=='Schaefer400' and state in ['CAP1','1->4']))").round(4).to_string(index=False))
print('family hits',table.query('q_family<0.05').round(4).to_string(index=False))
print('global min',table.q_all.min())

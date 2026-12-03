"""Verify the committed group-level handoff, without clinical or imaging inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parents[1] / "results"
overlap = pd.read_csv(root / "middle_Schaefer400_K4/frame_overlap.csv", index_col=0)
counts = overlap.to_numpy()
assert counts.shape == (4, 4) and counts.sum() == 12917
i, j = linear_sum_assignment(-counts)
print(f"Same-frame agreement: {counts[i,j].sum()/counts.sum():.2%}")
for folder, state in [('middle_CAP4_20261202','CAP4'), ('middle_Schaefer400_K4','CAP1')]:
    t = pd.read_csv(root / folder / 'phase/group_tests.csv')
    g = t.query("mode == 'all' and metric == 'FO' and state == @state").set_index('contrast')
    assert (g.loc[['OFF-HC','ON-OFF'],'q'] < .05).all()
    print(folder, state, 'HC/OFF/ON (%)', np.round(100*np.array([
        g.at['OFF-HC','mean0'], g.at['OFF-HC','mean1'], g.at['ON-OFF','mean1']]),2))
matrices = pd.read_csv(root / 'middle_K4_transitions/group_matrices.csv')
assert len(matrices) == 96
np.testing.assert_allclose(matrices.groupby(['atlas','condition','source'])['mean'].sum(), 1)
clinical = pd.read_csv(root / 'middle_K4_motor_scores/motor_associations_weida_fdr.csv')
assert len(clinical) == 240
recomputed = clinical.groupby(['atlas','metric','state']).p.transform(stats.false_discovery_control)
np.testing.assert_allclose(recomputed, clinical.q_across_5_scores)
print("Six transition matrices and clinical corrections verified.")

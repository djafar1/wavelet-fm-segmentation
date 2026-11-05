"""Regenerate final A-G tables from saved measurements; stdlib only, no model/data access."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];rows=json.loads((root/'results/ag_measurements.json').read_text())['records'];assert len(rows)==28
out=a.output;out.mkdir(parents=True,exist_ok=True)
with (out/'ag_results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
header='| Dataset | Method | Encoder | VAL Dice (%) | Trainable | Full TRAIN min | Peak allocated GiB |\n|---|---|---|---:|---:|---:|---:|\n'
labels={'A':'RGB448','B':'RGB224','C':'LL224','D':'Early raw HF','E':'Early energy HF','F':'Late raw HF','G':'Late energy HF'}
body=''.join(f"| {r['dataset']} | {r['arm']}: {labels[r['arm']]} | {r['adaptation']} | {r['Dice']*100:.2f} | {r['trainable']:,} | {r['train_minutes']:.2f} | {r['peak_allocated_GiB']:.3f} |\n" for r in rows)
(out/'ag_results.md').write_text(header+body)
print('Regenerated 28 rows from saved measurements. No training, weights or TEST access.')

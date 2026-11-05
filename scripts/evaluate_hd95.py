"""VAL-only Dice-BEST evaluation with the preserved native-pixel HD95 protocol."""
import argparse,csv,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,engine,data,metrics
from hd95_metric import hd95_case,aggregate_hd95,PROTOCOL_VERSION
model,c,device=engine.load_run(a.run,checkpoint='best');samples=engine.dataset(c,'validation');records=[];model.eval()
with torch.no_grad():
 for batch in engine.loader(c,samples):
  image,valid=(batch[k].to(device) for k in ['image','valid'])
  with engine.autocast(c,device):logits=model(image,valid)
  for i,geometry in enumerate(batch['geometry']):
   restored=data.restore_logits(logits[i].float().cpu(),geometry);truth=batch['original_masks'][i];pred=metrics.logits_to_labels(restored,c['task'])
   q=metrics.per_case_metrics(restored,truth,c['task']);h=hd95_case(pred.numpy()==1,truth.numpy()==1,truth.numpy()!=c['task']['ignore_index'])
   records.append({**q,**h,'sample_id':batch['sample_id'][i]})
a.output.mkdir(parents=True,exist_ok=False)
with (a.output/'cases.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
result={'split':'validation','checkpoint':'best','protocol':PROTOCOL_VERSION,'metrics':metrics.aggregate_case_metrics(records,c['task']),'hd95':aggregate_hd95(records)}
(a.output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('VAL-only metrics saved:',a.output)

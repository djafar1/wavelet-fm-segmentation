"""Prepare only the archived TRAIN/VAL membership. Never assigns or opens TEST cases."""
import argparse,csv,json,hashlib,re,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['kvasir','busi'],required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1];rows=json.loads((root/'results'/f'{a.dataset}_preparation.json').read_text())
assert set(r['split'] for r in rows)=={'train','validation'}
if a.check_only:print('Recorded TRAIN/VAL membership:',len(rows),'rows; TEST excluded');raise SystemExit(0)
import numpy as np
from PIL import Image
files=list(a.input.rglob('*'));imgs={}
for f in files:
 if f.is_file() and f.suffix.lower() in ['.png','.jpg','.jpeg'] and '_mask' not in f.stem:
  imgs.setdefault(f.name,[]).append(f)
out=a.output;out.mkdir(parents=True,exist_ok=True);prepared=out/'prepared';prepared.mkdir(exist_ok=True)
for r in rows:
 matches=imgs.get(r['original_filename'],[])
 if a.dataset=='busi':matches=[f for f in matches if r['category'] in f.parts]
 matches=[f for f in matches if hashlib.sha256(f.read_bytes()).hexdigest()==r['image_file_sha256']]
 if len(matches)!=1:raise ValueError('Missing/ambiguous original image for '+r['sample_id'])
 image=matches[0];stem=image.stem;maskpaths=[]
 for f in files:
  if not f.is_file() or f.suffix.lower() not in ['.png','.jpg','.jpeg']:continue
  if a.dataset=='kvasir' and f.stem==stem and 'masks' in [x.lower() for x in f.parts]:maskpaths.append(f)
  elif a.dataset=='busi' and r['category'] in f.parts and re.fullmatch(re.escape(stem)+r'_mask(?:_\d+)?',f.stem,re.I):maskpaths.append(f)
 if not maskpaths:raise ValueError('No explicit mask for '+r['sample_id'])
 arr=[np.asarray(Image.open(f).convert('L'))>(127 if a.dataset=='kvasir' else 0) for f in maskpaths];union=np.logical_or.reduce(arr).astype('uint8')
 target=prepared/(r['sample_id']+'.png');Image.fromarray(union).save(target)
 image_out=out/'images'/(r['sample_id']+image.suffix.lower());image_out.parent.mkdir(exist_ok=True)
 if image_out.exists() and hashlib.sha256(image_out.read_bytes()).hexdigest()!=r['image_file_sha256']:raise ValueError('Existing output image differs')
 if not image_out.exists():shutil.copyfile(image,image_out)
 r['image']=image_out.relative_to(out).as_posix();r['mask']=target.relative_to(out).as_posix();r['group_id']=''
with (out/'manifest.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['sample_id','image','mask','split','group_id'],extrasaction='ignore');w.writeheader();w.writerows(rows)
print('Prepared original TRAIN/VAL membership only:',len(rows),'rows. Patient grouping unknown.')

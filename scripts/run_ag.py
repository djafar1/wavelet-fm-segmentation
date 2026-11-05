"""Print the exact finite A-G command matrix; training requires explicit --execute."""
import argparse,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['lora','frozen'],required=True);p.add_argument('--paths',required=True);p.add_argument('--output-root',required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]
for arm in ['A_rgb448','B_rgb224','C_ll_only','D_early_raw9','E_early_energy3','F_late_raw9','G_late_energy3']:
 cfg=root/'configs'/('mostafa_direct_hf_'+('frozen_' if a.mode=='frozen' else '')+arm+'.yaml')
 cmd=[sys.executable,str(root/'run.py'),'train','--config',str(cfg),'--paths',a.paths,'--output',str(Path(a.output_root)/arm)]
 print(subprocess.list2cmdline(cmd),flush=True)
 if a.execute:subprocess.run(cmd,check=True)

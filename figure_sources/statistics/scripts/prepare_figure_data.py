"""Extract portable figure inputs from an existing glacier analysis directory."""
from pathlib import Path
import argparse, hashlib, json
import pandas as pd
parser=argparse.ArgumentParser()
parser.add_argument('--research-root',type=Path,required=True,help='Directory containing WP6 and WP7')
parser.add_argument('--output-root', type=Path, required=True, help='New extraction directory; contains data/ and input_provenance.json')
a=parser.parse_args();root=a.output_root.expanduser().resolve();out=root/'data';out.mkdir(parents=True, exist_ok=True)
pred=a.research_root/'WP7/prospective/pred_frozen_v2.csv'
units=a.research_root/'WP6/units.csv'
p=pd.read_csv(pred,dtype={'o2region':str})
u=pd.read_csv(units,dtype={'o2region':str,'o1region':str})
q=p[['rgi_id','had_event_2016_2025','o2region']].merge(u[['rgi_id','o1region','area_km2','zmin_m','zmax_m','slope_deg']],on='rgi_id',validate='one_to_one')
q['relief_m']=q.zmax_m-q.zmin_m
assert len(q)==132195 and q.had_event_2016_2025.sum()==28
assert not q.isna().any().any()
q.to_csv(out/'geometry_evaluation.csv.gz',index=False)
p.to_csv(out/'frozen_evaluation.csv.gz',index=False)
source_info={}
for f in [pred,units]:source_info[str(f.relative_to(a.research_root))]={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size}
for name in ['main.json','supp_v24.json','spatial.json','noib.json','groups.json','bootstrap.json','loo.json','test_events_v2.csv']:
 f=a.research_root/'WP7/results_v2'/name;(out/name).write_bytes(f.read_bytes())
 source_info[str(f.relative_to(a.research_root))]={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size}
(root/'input_provenance.json').write_text(json.dumps(source_info,indent=2))

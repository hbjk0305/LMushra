"""Read-only progress, safe to call while curation is active."""
from pilot_io import *
import sqlite3
def main():
 d=sqlite3.connect((W/'work/build.sqlite').as_uri()+'?mode=ro',uri=True)
 tables={r[0] for r in d.execute("select name from sqlite_master where type='table'")}
 res={'release_ready':(W/'release/SHA256SUMS').exists(),'identities':d.execute('select count(*) from identities').fetchone()[0]}
 if 'review' in tables:
  res['reviewed']=dict(d.execute("select c.a,count(*) from candidates c join review r using(id) group by c.a"))
  res['approved_before_quota_selection']=dict(d.execute("select c.a,count(*) from candidates c join review r using(id) where r.grade!='reject' group by c.a"))
 for p in ['qualification','fresh_gate','blind_gate','qualification_loader']:
  f=W/'reports'/(p+'.json')
  if f.exists():
   r=json.loads(f.read_text());res[p]=r.get('passed',r.get('pairs'))
 print(json.dumps(res,indent=2))
if __name__=='__main__':main()

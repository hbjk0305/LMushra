from curate import *
def main():
 db=connect();used={x['pair_id'] for x in lines(W/'work/qualification_ids.jsonl')}
 # Separate reviewer cache during concurrent qualification; GPU files are content addressed.
 rows=[]
 with (V2/'manifests/base_audio_index.jsonl').open('rb') as f:
  for a in ART:
   n=0
   for r in db.execute("select * from candidates where a=? and source!='reuse' order by sortkey desc limit 300",(a,)):
    if r['id'] in used:continue
    rows.append(dict(dict(r),facts=facts(read_base(f,r))));n+=1
    if n==64:break
 res=assess(rows,'writer-test');flags={r['id']:r['a'] for r in rows}
 counts=Counter(flags[i] for i,act,text,grade,rids in res if grade!='reject')
 write(W/'work/writer_qualification.jsonl',[dict(id=i,action=a,text=t,verdict=g,receipts=r) for i,a,t,g,r in res])
 passed=all(counts[a]>=40 for a in ART)
 save(W/'reports/writer_qualification.json',dict(per_family_attempted=64,accepted=counts,reviewer_changed=False,passed=passed))
 save(W/'work/brief_writer_families.json',sorted(a for a in ART if counts[a]>=40))
 print(counts,passed,flush=True)
if __name__=='__main__':main()

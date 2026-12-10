"""Quota-constrained full-release selection; stable membership and restartable GPU receipts."""
from curate import *
from itertools import islice
QUOTA=105786
def cell(r):
 return (r['a'],r['corpus'],r['lev'],int(r['quality']//20))
def allocations(counts):
 quotas={}
 for a in ART:
  ks=sorted(k for k in counts if k[0]==a);n=sum(counts[k] for k in ks)
  for k in ks:quotas[k]=counts[k]*QUOTA//n
  left=QUOTA-sum(quotas[k] for k in ks)
  for k in sorted(ks,key=lambda k:(-(counts[k]*QUOTA%n),k))[:left]:quotas[k]+=1
 return quotas
def main():
 assert json.loads(GATE.read_text())['passed'], 'qualification gate did not pass'
 assert json.loads((W/'reports/fresh_gate.json').read_text())['passed'], 'fresh challenge did not pass'
 d=connect(); d.execute('pragma journal_mode=WAL')
 d.execute('create table if not exists review(id text primary key,action text,caption text,grade text,receipts text)')
 d.execute('create table if not exists selected(id text primary key)')
 with d:d.executemany('insert or ignore into review values(?,?,?,?,?)',[(r['id'],r['action'],r['text'],r['verdict'],r['receipts']) for r in lines(W/'work/qualification_decisions.jsonl')])
 if (W/'work/writer_qualification.jsonl').exists():
  with d:d.executemany('insert or ignore into review values(?,?,?,?,?)',[(r['id'],r['action'],r['text'],r['verdict'],r['receipts']) for r in lines(W/'work/writer_qualification.jsonl')])
 buckets=defaultdict(list)
 # Interleave recording groups within corpus/level/quality cells.
 query="""select id,a,corpus,lev,quality,row_number() over(partition by a,corpus,lev,cast(quality/20 as integer),g order by sortkey) as group_rank,sortkey from candidates order by group_rank,sortkey"""
 for r in d.execute(query):buckets[cell(r)].append(r['id'])
 counts={k:len(v) for k,v in buckets.items()};quota=allocations(counts)
 # Include a 5% surplus so choosing better captions can change membership.
 want={k:min(counts[k],math.ceil(1.05*v)) for k,v in quota.items()}
 orders=sorted(buckets)
 allinfo={r['id']:r for r in d.execute('select id,a,corpus,lev,quality from candidates')}
 with (V2/'manifests/base_audio_index.jsonl').open('rb') as f:
  while True:
   done=set();good=Counter()
   for row in d.execute('select id,grade from review'):
    i=row['id'];done.add(i)
    if row['grade']!='reject':good[cell(allinfo[i])]+=1
   todo=[]
   for k in orders:
    n=max(0,want[k]-good[k])
    if n:todo.extend(islice((i for i in buckets[k] if i not in done),n))
   if not todo:
    # Once a cell is exhausted, use approved surplus, then remaining eligible
    # candidates from other cells of that artifact. Repeat after any rejections.
    extra=[]
    for a in ART:
     keys=[k for k in orders if k[0]==a]
     missing=QUOTA-sum(good[k] for k in keys)
     if missing<=0:continue
     streams=[(k,iter(i for i in buckets[k] if i not in done)) for k in keys]
     while streams and missing>0:
      remaining=[]
      for k,it in streams:
       i=next(it,None)
       if i is not None:
        extra.append(i);remaining.append((k,it));missing-=1
        if missing==0:break
      streams=remaining
    if not extra:break
    todo=extra
   todo.sort(key=lambda i:sha('batch/'+i))
   for start in range(0,len(todo),1024):
    ids=todo[start:start+1024];rows=[]
    for i in ids:
     r=dict(d.execute('select * from candidates where id=?',(i,)).fetchone());r['facts']=facts(read_base(f,r));rows.append(r)
    stage='full-'+sha(pack(ids))[:16]
    result=assess(rows,stage)
    with d:d.executemany('insert into review values(?,?,?,?,?)',result)
    print('reviewed',len(done)+start+len(rows),'of current pass',len(done)+len(todo),flush=True)
 # Pair-specific grade first, then balance recording coverage, then text repetition.
 sortedrows=defaultdict(list)
 for r in d.execute("""select c.id,c.a,c.corpus,c.lev,c.quality,rv.grade,
 row_number() over(partition by c.a,c.corpus,c.lev,cast(c.quality/20 as integer),rv.grade,c.g order by c.sortkey) as gr,
 count(*) over(partition by c.a,rv.caption) as rep,c.sortkey
 from candidates c join review rv using(id) where rv.grade!='reject'
 order by case rv.grade when 'specific' then 0 else 1 end,gr,rep,c.sortkey"""):
  sortedrows[cell(r)].append(r['id'])
 chosen=[];deficits={}
 for a in ART:
  pool=[]
  for k in orders:
   if k[0]!=a:continue
   chosen.extend(sortedrows[k][:quota[k]]);pool.extend(sortedrows[k][quota[k]:])
  missing=QUOTA-sum(allinfo[i]['a']==a for i in chosen)
  chosen.extend(pool[:missing]);deficits[a]=max(0,missing-len(pool))
 save(W/'reports/selection.json',dict(target_each=QUOTA,shortfalls=deficits,selected=len(chosen),strata=[dict(key=k,target=quota[k],approved=len(sortedrows[k])) for k in orders]))
 with d:
  d.execute('delete from selected');d.executemany('insert into selected values(?)',[(i,) for i in chosen])
 assert not any(deficits.values()),deficits
 print('Selection complete',len(chosen),flush=True)
if __name__=='__main__':main()

from shared import *
def main():
    c=db()
    def query(sql):return [dict(zip([v[0] for v in cur.description],row)) for cur in [c.execute(sql)] for row in cur]
    pop=' from p join refs r using(ref,split) '
    tables={}
    for name,field in [('family','a'),('level','lev'),('corpus','corpus'),('domain','domain'),('operator','op'),('quality_bin','min(4,cast(q/20 as int))')]:
        tables[name]=query(f'select split,ok,{field} as value,count(*) n'+pop+' group by 1,2,3')
    tables['detailed']=query('select split,ok,corpus,domain,a,op,lev,min(4,cast(q/20 as int)) as quality_quintile,count(*) n,min(q) as proxy_min,max(q) as proxy_max'+pop+' group by 1,2,3,4,5,6,7,8')
    tables['ref_counts']=query('select split,ok,count(*) clips,count(distinct g) groups,count(distinct parenthash) parents from refs group by 1,2')
    tables['caption_counts']=query("select p.split,r.ok,p.a,c.status,c.action,count(*) as n from p join refs r using(ref,split) left join captions c on c.id=p.id group by 1,2,3,4,5")
    tables['paths']=query("select count(*) as pairs,count(distinct refpath) as ref_paths,count(distinct degpath) as degraded_paths from inputs")
    tables['digests']=query('select count(distinct ref) as ref_sha,count(distinct dsha) as processed_sha,count(*)-count(distinct dsha) as duplicate_processed from p')
    tables['input_split_ref_census']=query('select split,count(*) as refs,count(distinct g) as groups,count(distinct parenthash) as parents from refs group by 1')
    tables['proxy_summary']=query('select a,min(q) as min_quality,max(q) as max_quality,min(e) as min_relative_energy,max(e) as max_relative_energy from p group by 1')
    tables['v1_identity']=query('select sum(ref=dsha) as equal_hashes,sum(refpath=degpath) as equal_paths,sum(e<1e-12) as below_gate from p join inputs using(id)')
    tables['read_only_input_hashes']={str(p):digest(p) for p in [CK/'validation.json',V1/'production_config.json',V1/'state/frozen_generator_hashes.json',PG/'manifests/lock_source_reservation.jsonl']}
    save('audit/distribution.json',tables)
if __name__=='__main__':main()


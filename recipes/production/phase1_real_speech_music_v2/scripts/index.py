from shared import *
import argparse
def inspect_side(s,split):
    m=s['metadata']; src=m['source']; sp=src['source_provenance']; d=m['degradation']; k=m['sampling']; h=m['audio']; a=d['artifact_type']; i=s['sample_id']
    assert m['sample_id']==i and s['training_split']==split and a in ART
    assert s['audio_roles']==['reference','degraded'] and src['sample_count']==441000 and src['sample_rate']==44100 and src['channels']==1 and s['production_validation']['audio_verified_at_write']
    paths={role:str(V1/path) for role,path in s['audio_paths'].items()}
    assert set(paths)=={'reference','degraded','residual'} and Path(paths['degraded']).parent.name==i and Path(paths['reference']).stem==h['reference']['sha256']
    e=m['measurements']['relative_residual_energy'];cal=m['calibration_estimate'];coef=k['chosen_parameter'];mn,mx=k['supported_parameter_range']
    assert e>=1e-12 and math.isclose(e,m['measurements']['residual_energy']/m['measurements']['reference_energy'],rel_tol=1e-8)
    assert cal['support_status']=='inside' and mn-1e-8<=coef<=mx+1e-8 and cal['has_actual_human_ratings'] is False
    assert h['reference']['sha256']!=h['degraded']['sha256'] and s['source_id']==sp['recording_group_id']
    ref=h['reference']['sha256']; level=k['nominal_condition_id'] or 'continuous'
    op=a+'/'+str(d['algorithm_evidence']['algorithm_version'])
    b=dict(pair_id=i,reference_id=ref,split=split,source_group=s['source_id'],parent_recording=sp['recording_id'],parent_sha256=sp['original_source_checksum_sha256'],segment_id=sp['segment_id'],dataset=sp['dataset'],domain=src['content_category'],audio_paths=paths,sha256={j:v['sha256'] for j,v in h.items()},artifact=a,operator=op,parameters=d['parameters'],level=level,calibration=cal,relative_residual_energy=e,measurements=m['measurements'],profile=m['schema_version'],configuration=m['provenance'],perceived_severity=None,technical=m['descriptions']['technical'])
    return b,sp
def main(smoke=False):
    if smoke:
        for sp in ['train','valid']:
            for j,s in enumerate(rows(CK/(sp+'.metadata.jsonl'))):
                inspect_side(s,sp)
                if j==63:break
        print('128 checkpoint records passed');return
    start=time.monotonic();c=db()
    c.executescript('''create table p(id text primary key,a text,ref text,split text,lev text,e real,q real,lo real,hi real,op text,off integer,md integer,rawsha text,dsha text);
    create table refs(ref text primary key,g text,corpus text,domain text,parent text,parenthash text,segment text,wider text,split text,path text,ok integer default 1,reason text default '');
    create table inputs(id text primary key,refpath text,degpath text,split text,technical text);
    create table captions(id text primary key,off integer,md integer,status text,action text,flags text,description text);
    ''')
    ref_seen={};config=set();source_hash={};counts=Counter()
    with (W/'manifests/base_audio_index.jsonl').open('wb') as f:
        for split in ['train','valid']:
            model=CK/(split+'.jsonl');side=CK/(split+'.metadata.jsonl')
            for r in rows(model):
                a,b=r['audios'];i=Path(b).parent.name
                assert set(r)=={'messages','audios'} and r['messages'][0]['content']==FREE
                c.execute('insert into inputs values(?,?,?,?,?)',(i,a,b,split,r['messages'][1]['content']))
            c.commit()
            with side.open('rb') as fp:
                off=0
                for raw in fp:
                    s=json.loads(raw);b,sp=inspect_side(s,split);i=b['pair_id'];ref=b['reference_id'];paths=b['audio_paths'];cal=b['calibration']
                    expected=(*[s['audio_paths'][j] for j in ('reference','degraded')],split,b['technical'])
                    assert c.execute('select refpath,degpath,split,technical from inputs where id=?',(i,)).fetchone()==expected
                    key=(b['source_group'],b['dataset'],b['domain'],b['parent_recording'],b['parent_sha256'],b['segment_id'],pack(wider(sp)),split)
                    if ref in ref_seen: assert ref_seen[ref]==key
                    else:
                        ref_seen[ref]=key;c.execute('insert into refs(ref,g,corpus,domain,parent,parenthash,segment,wider,split,path) values(?,?,?,?,?,?,?,?,?,?)',(ref,*key,paths['reference']))
                    lo,hi=cal['conditional_reference_listener_weight_95_band'];b['v1_metadata_byte_offset']=off
                    c.execute('insert into p values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(i,b['artifact'],ref,split,b['level'],b['relative_residual_energy'],cal['estimated_quality_mean'],lo,hi,b['operator'],f.tell(),off,hashlib.sha256(raw.rstrip(b'\r\n')).hexdigest(),b['sha256']['degraded']))
                    f.write((pack(b)+'\n').encode());off+=len(raw);counts[split]+=1
                    if counts[split]%50000==0:c.commit();print(split,counts[split],flush=True)
            for fl in (model,side):source_hash[str(fl)]=digest(fl)
    assert counts==json.loads((CK/'validation.json').read_text())['split_counts']
    c.executescript('create index p_ref on p(ref);create index p_digest on p(dsha);create index refs_g on refs(g);')
    c.commit()
    hist={}
    for stage,res in json.loads((PG/'results/02b_supervision.json').read_text()).items():
        if stage=='continuation': continue
        file=Path(res['manifest']); labels=Counter();same=Counter();overlap=Counter()
        for r in rows(file):
            a,b=r['audios'];label=json.loads(r['messages'][-1]['content'])['artifact'];labels[label]+=1
            if a==b:same[label]+=1;overlap['identity_reference_in_v1']+=int(Path(a).stem in ref_seen)
            else:
                i=Path(b).parent.name; hit=c.execute('select ref,a from p where id=?',(i,)).fetchone()
                overlap['changed_id_ref_family_in_v1']+=int(hit==(Path(a).stem,label))
        assert dict(labels)==res['family_counts'];hist[stage]=dict(manifest=str(file),sha256=digest(file),counts=labels,same_path=same,overlap=overlap)
    reject=Counter()
    for r in rows(V1/'rejected/reasons.jsonl'):reject.update(r['reasons'])
    save('audit/index.json',dict(counts=counts,historical=hist,v1_hashes=source_hash,rejections=reject,seconds=time.monotonic()-start))
if __name__=='__main__':main('--smoke' in sys.argv)


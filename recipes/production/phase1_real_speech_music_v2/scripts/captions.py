from shared import *
def review(description,m):
    d=description.lower();a=m['degradation']['artifact_type'];met=m['measurements'];flags=[];errors=[]
    if re.search(r'\b(?:digitally identical|bit.identical|exactly identical|identical sample.for.sample)\b',d):errors.append('exact_identity_on_changed_pair')
    names={'LP':'low.pass filter','SH':'spectral holes','UN':'unmasked noise','QN':'quantization.like noise'}
    for other,pattern in names.items():
        if other!=a and re.search(r'(?:processed (?:with|by)|applied|introduces) (?:a |an )?'+pattern,d):errors.append('explicit_wrong_operator')
    if a=='LP' and re.search(r'(?:boosts|amplifies) (?:the )?(?:upper|high)[ -]frequenc',d):errors.append('lowpass_direction')
    if met.get('affected_tf_ratio',1)<.5 and re.search(r'(?:selected|masked) (?:over half|most|a majority) of (?:the )?time.frequency (?:cells|bins)',d):errors.append('explicit_mask_majority')
    if re.search(r'\baudib|\binaudib|noticeabl|perceptib|perceptual impact|sound[s]? (?:worse|better)',d):flags.append('listening_claim')
    if re.search(r'\b(clipp\w+|distort\w+|hiss|crackl\w+|silence|glitch\w+)\b',d):flags.append('specific_sound_or_distortion')
    if re.search(r'\b(singer|piano|guitar|instrument|speaker|vocals?|speech|drums?)\b',d):flags.append('source_attribution')
    if re.search(r'\b(?:\d+(?:\.\d+)?\s*(?:khz|hz|seconds?|ms|%)|majority|throughout|entire clip|always|never)\b',d):flags.append('specific_extent')
    if re.search(r'(?:lower|higher|low|high)[ -]frequenc',d) and a in ('SH','UN','QN'):flags.append('frequency_scope')
    if re.search(r'\b(severe|inaudible|imperceptible|transparent|barely audible|indistinguishable)\b',d):flags.append('severity_unverified')
    return ('repair' if errors else 'review' if flags else 'reuse'),sorted(set(errors+flags))
def main():
    c=db();t=time.monotonic();actions=Counter();statuses=Counter();flags_n=Counter();source_hash={};rejections={}
    canonical=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    c.execute('create temp table model_caption(id text primary key,off integer,description text)')
    for split,tag in [('train','train'),('valid','val')]:
        model=CAP/(tag+'.jsonl');meta=CAP/(tag+'.metadata.jsonl')
        with model.open('rb') as f:
            off=0
            for line in f:
                r=json.loads(line);a,b=r['audios'];i=Path(b).parent.name
                assert set(r)=={'messages','audios'} and [x['role'] for x in r['messages']]==['user','assistant'] and r['messages'][0]['content']==FREE
                expect=c.execute('select refpath,degpath,split from inputs where id=?',(i,)).fetchone()
                assert (str(V1/expect[0]),str(V1/expect[1]),expect[2])==(a,b,split)
                c.execute('insert into model_caption values(?,?,?)',(i,off,r['messages'][1]['content']));off+=len(line)
        original={s['sample_id']:canonical(s['metadata']) for s in rows(CK/(split+'.metadata.jsonl'))}
        with meta.open('rb') as f,(W/'manifests'/('caption_audit_'+split+'.jsonl')).open('w') as out:
            off=0
            for raw in f:
                s=json.loads(raw);i=s['sample_id'];an=s['annotation'];m=s['metadata'];orig=s['original_record']
                assert orig['sample_id']==m['sample_id']==an['output']['sample_id']==i and orig['checkpoint']==str(CK) and orig['split']==s['training_split']==split
                assert orig['metadata_sha256']==original[i]==canonical(m)
                mo,description=c.execute('select off,description from model_caption where id=?',(i,)).fetchone()
                assert description==an['output']['description'] and not an['human_verified']
                ap=s['audio_paths']; assert Path(ap['degraded']).parent.name==i and Path(ap['reference']).stem==m['audio']['reference']['sha256'] and s['audio_roles']==['reference','degraded']
                act,flags=review(description,m);target=description if act=='reuse' else m['descriptions']['technical']
                c.execute('insert into captions values(?,?,?,?,?,?,?)',(i,mo,off,an['status'],act,pack(flags),target))
                put(out,dict(pair_id=i,split=split,artifact=m['degradation']['artifact_type'],original_text=description,original_model_byte_offset=mo,original_metadata_byte_offset=off,teacher_status=an['status'],v2_action=act,changed_fields=[] if act=='reuse' else ['description'],reasons=flags,selected_text=target,target_origin='calibrated_llm' if act=='reuse' else 'verified_operator_template',perceived_severity=None))
                actions[split+'|'+act]+=1;statuses[an['status']]+=1;flags_n.update(flags);off+=len(raw)
        c.commit();source_hash[str(model)]=digest(model);source_hash[str(meta)]=digest(meta)
    missing=dict(c.execute('select p.id,p.split from p left join captions c using(id) where c.id is null'))
    ledger=sqlite3.connect('file:'+str(CAP.parents[2]/'state.sqlite')+'?mode=ro',uri=True)
    for i,split in missing.items():
        data=ledger.execute("select status,errors from jobs where sid=? and strategy='calibrated_llm'",(i,)).fetchone()
        assert data and data[0]=='rejected';rejections[i]=dict(split=split,status=data[0],errors=json.loads(data[1]))
    save('audit/caption_rejections.json',rejections)
    assert c.execute('select count(*) from model_caption').fetchone()==c.execute('select count(*) from captions').fetchone()
    save('audit/captions.json',dict(actions=actions,teacher_status=statuses,flag_counts=flags_n,source_hashes=source_hash,missing=Counter(missing.values()),seconds=time.monotonic()-t))
if __name__=='__main__':main()


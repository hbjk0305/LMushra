"""Read-only audit of LP and SH unique and balanced training supervision; no dev/test inputs."""
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
H=ROOT/'production/phase1_real_speech_music_v2_curated_half_v1'
D=H/'mixed_dev_v1'
sys.path.insert(0,str(H/'code'))
from claim_terms import SIGN
from pilot_io import REV,pack,sha

def read(path):
    with path.open('rb') as f:
        for line in f: yield json.loads(line)
def db(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def pctlim(values):
    return {str(k):float(np.percentile(values,k)) for k in (10,50,90)} if values else {}
def countdict():
    return defaultdict(Counter)
def accumulate(counts,s,flag):
    counts[s]['total']+=1
    if flag: counts[s]['flagged']+=1

rubric_rev='459e13925a51f8c91691e370d1aecf6ed07e1d71'
code=subprocess.check_output(['git','-C',str(ROOT/'LMushra'),'show',rubric_rev+':eval/rubric/make_labels.py'],text=True)
rx={n.targets[0].id:re.compile(ast.literal_eval(n.value.args[0]),re.I) for n in ast.parse(code).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in {'HF_CUE','HOLES_CUE','BROKEN_GRAMMAR'}}
artifacts=['LP','SH']
answer=db(H/'work/responses.sqlite')
@lru_cache(maxsize=None)
def semantics(text):
    key=sha(pack([REV,SIGN,{'caption':text},0,'claim']))
    row=answer.execute('select value from answers where rid=?',(key,)).fetchone()
    if not row or not row[0]:return key,None
    return key,json.loads(row[0])
def check(text,rule):
    return bool(rx[rule].search(text))

def main():
    with db(H/'work/build.sqlite') as d:
        query="""select c.id,c.a,c.g,c.ref,c.corpus,c.lev,c.quality,c.off,c.original,c.published,
                        r.caption,r.action,r.grade,r.receipts from candidates c join selected s using(id)
                        join review r using(id) where c.a in ('LP','SH')"""
        d.row_factory=sqlite3.Row
        candidates={x['id']:dict(x) for x in d.execute(query)}
    ids=[]
    for cap in read(D/'train.caption.jsonl'):
        ref,proc=cap['audios']
        if ref==proc:continue
        pid=Path(proc).parent.name
        if pid not in candidates:continue
        x=candidates[pid]
        assert x['ref']==Path(ref).stem and x['caption']==cap['messages'][-1]['content']
        ids.append(pid)
    assert len(set(ids))==len(ids)==194589
    mult=Counter(row['pair_id'] for row in read(D/'train.balanced.ids.jsonl'))
    ids.sort(key=lambda i:candidates[i]['off'])
    text_counts={a:Counter() for a in artifacts}
    rows_by_art=defaultdict(list)
    decisions=countdict(); signatures=countdict(); cells=countdict()
    confusion=Counter(); balanced=countdict(); cov=defaultdict(list)
    corpus_stats=countdict(); quality_stats=countdict();levels=countdict()
    original_counts={a:Counter() for a in artifacts}
    pub_counts={a:Counter() for a in artifacts}
    raw_counts={a:Counter() for a in artifacts}
    examples={}; pair_summary={}; representative={}
    base=ROOT/'production/phase1_real_speech_music_v2/manifests/base_audio_index.jsonl'
    with base.open('rb') as f, gzip.open(OUT/'pair_screen.jsonl.gz','wt',encoding='utf-8') as side:
        for i in ids:
            x=candidates[i];a=x['a'];text=x['caption'];t=norm(text);flag=a=='SH' and check(text,'HF_CUE') and not check(text,'HOLES_CUE')
            dec=x['action']; signature_key,sig=semantics(text)
            receipt=[s for s in json.loads(x['receipts']) if s[0]==dec and s[-1] in ('specific','grounded')]
            assert len(receipt)==1 and receipt[0][1].split('/')[0]==signature_key
            claims=set([sig['primary'],sig['secondary']]) if sig else set()
            claims.discard('none')
            cat='missing' if not sig else ('band_gaps' if 'band_gaps' in claims else ('upper_loss_without_gaps' if 'upper_loss' in claims else 'other'))
            f.seek(x['off']);b=json.loads(f.readline()); assert (b['pair_id'],b['split'],b['artifact'])==(i,'train',a)
            m=b['measurements'];top=m['spectral_energy_change_db_by_band']['10000-22051Hz']
            atten=m.get('selected_cell_energy_change_db_after_istft');mask=m.get('eligible_tf_selection_ratio')
            for k,val in [('displayed_score',x['quality']),('top_change_db',top),('selected_change_db',atten),('eligible_mask_fraction',mask),('reference_energy_in_selected_cells',m.get('selected_reference_spectral_energy_fraction'))]:
                if val is not None:cov[a+'/'+cat+'/'+k].append(val)
            text_counts[a][t]+=1;raw_counts[a][text]+=1;representative.setdefault((a,t),(i,text))
            if x['original']:original_counts[a][norm(x['original'])]+=1
            if x['published']:pub_counts[a][norm(x['published'])]+=1
            rows_by_art[a].append(i)
            signatures[a][cat]+=1;decisions[a+'/'+dec][cat]+=1
            decisions[a+'/'+dec]['rubric_flag']+=flag
            corpus_stats[a+'/'+x['corpus']][cat]+=1
            quality_stats[a+'/'+str(int(x['quality']//20))][cat]+=1
            levels[a+'/'+x['lev']][cat]+=1
            cells[a+'/'+cat]['hf_only_rule']+=flag
            cells[a+'/'+cat]['grammar_screen']+=check(text,'BROKEN_GRAMMAR')
            cells[a+'/'+cat]['top_energy_below_-0.1_db']+=top is not None and top<-.1
            balanced[a][cat]+=mult[i]
            balanced[a]['hf_only_rule']+=mult[i]*flag
            min_key=(a,cat,str(flag))
            if min_key not in examples or sha(i)<sha(examples[min_key]['pair_id']):
                examples[min_key]={'pair_id':i,'text':text,'action':dec,'top_change_db':top,'selected_change_db':atten,'mask_fraction':mask}
            pair_summary[i]=(t,cat,flag)
            record={'pair_id':i,'artifact':a,'action':dec,'signature':sig,'sh_hf_only':flag,'normalized_text_sha256':sha(t),'training_exposures':mult[i]}
            side.write(json.dumps(record,separators=(',',':'))+'\n')
    def overlap(counter):
        common=set(counter['LP'])&set(counter['SH'])
        return {'shared_strings':len(common),'LP_rows':sum(counter['LP'][t] for t in common),'SH_rows':sum(counter['SH'][t] for t in common),
            'LP_distinct':len(counter['LP']),'SH_distinct':len(counter['SH']),'LP_rows_total':sum(counter['LP'].values()),'SH_rows_total':sum(counter['SH'].values()),
            'minimum_text_only_artifact_errors':sum(min(counter['LP'][t],counter['SH'][t]) for t in common)}
    overlap_stats={k:overlap(v) for k,v in [('exact',raw_counts),('normalized',text_counts),('original_v1_normalized',original_counts),('parent_v2_normalized',pub_counts)]}
    common=set(text_counts['LP'])&set(text_counts['SH'])
    shared_examples=[]
    for t in sorted(common,key=lambda s:(-min(text_counts['LP'][s],text_counts['SH'][s]),s))[:8]:
        shared_examples.append({a:{'rows':text_counts[a][t],'id':representative[a,t][0],'caption':representative[a,t][1]} for a in artifacts})
    summary=dict(unique_pairs={a:len(rows_by_art[a]) for a in artifacts},rubric_commit=rubric_rev,overlap=overlap_stats,actions=decisions,claims=signatures,
        exposure_weighted=balanced,signals_by_claim={k:pctlim(v) for k,v in cov.items()},rule_counts=cells,
        corpus_by_claim=corpus_stats,quality_bin_by_claim=quality_stats,nominal_level_by_claim=levels,shared_examples=shared_examples,
        receipt_examples={'/'.join(k):v for k,v in examples.items()})
    save('summary.json',summary)
    print('population screened',summary['unique_pairs'],summary['claims'],summary['overlap']['exact'],flush=True)
    # All distinct opposite-family captions form the search index. Sample queries by pair, not by unique wording.
    texts=sorted(set(text_counts['LP'])|set(text_counts['SH']))
    stop='a an and are as at audio be been by clip compared counterpart does excerpt has have in is it its of original processed processing recording reference signal than that the this to version was with'.split()
    vec=TfidfVectorizer(ngram_range=(1,2),stop_words=stop,sublinear_tf=True,dtype=np.float32)
    matrix=vec.fit_transform(texts); ix={t:j for j,t in enumerate(texts)}
    near={};near_examples=[]
    for a,op in [('LP','SH'),('SH','LP')]:
        source=sorted(rows_by_art[a],key=lambda i:sha('lp-sh-screen-v1/'+i))[:2048]
        comp=sorted(text_counts[op]); trans=matrix[[ix[t] for t in comp]].T.tocsr()
        by=Counter(); sim_values=[]; sims=defaultdict(list)
        for start in range(0,len(source),16):
            chunk=source[start:start+16]
            sim=(matrix[[ix[pair_summary[i][0]] for i in chunk]] @ trans).toarray()
            for p,scores in zip(chunk,sim):
                t,cat,flag=pair_summary[p];best=int(np.argmax(scores));value=float(np.clip(scores[best],0,1))
                is_same=t in text_counts[op]
                by['identical_normalized']+=is_same
                for threshold in (.8,.9,.95):
                    by[f'ge_{threshold}']+=value>=threshold
                    by[f'nonidentical_ge_{threshold}']+=not is_same and value>=threshold
                sim_values.append(value);sims[cat].append(value)
                if a=='SH' and .9<=value<.98 and not is_same and len(near_examples)<8:
                    near_examples.append({'cosine':value,'SH':[p,candidates[p]['caption']],'LP':representative[op,comp[best]]})
        near[a]=dict(queries=len(source),count=by,percentiles=pctlim(sim_values),score_percentiles_by_claim={k:pctlim(v) for k,v in sims.items()})
    summary.update(nearest=near,near_examples=near_examples)
    save('summary.json',summary)
    print('nearest-neighbor screen complete',near,flush=True)
if __name__=='__main__':main()

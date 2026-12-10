from shared import *
import subprocess, platform, importlib.metadata, datetime
def fetch(f):return json.loads((W/'audit'/f).read_text())
def md(path,text):(W/path).write_text(text.strip()+'\n')
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join('---' for _ in head)+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def format_n(n):return f'{n:,}'
def release():
    c=db();cens=fetch('distribution.json');idx=fetch('index.json');spl=fetch('splits.json');groups=fetch('groups.json')
    caps=fetch('captions.json');ground=fetch('grounding.json');gen=fetch('rendering.json');exp=fetch('exports.json')['counts'];sam=fetch('sampling_train_4000.json')
    con=fetch('contrastive.json');v1valid=json.loads((CK/'validation.json').read_text());alt=list(rows(W/'manifests/targeted_audio.jsonl'))
    sources={**idx['v1_hashes'],**caps['source_hashes'],**cens['read_only_input_hashes'],**spl['source_files']}
    for s in idx['historical'].values():sources[s['manifest']]=s['sha256']
    for fn in ('01_repository_audit','01_dataset_integrity','02a_stage_summary','02a_residual_energy_shortcut','02a_change_detection_bias','02b_stage_summary','02b_input_supervision_audit','02b_identity_un_interventions','02b_representation_probing','02b_external_generalization_pilot'):
        p=PG/'reports'/(fn+'.md');sources[str(p)]=digest(p)
    p=PG/'external/odaq_original_team160_v1/REPORT.md';sources[str(p)]=digest(p)
    for p in [PG/'scripts/common.py',PG/'scripts/energy_control.py',ROOT/'LMushra/scripts/production_run.py',ROOT/'LMushra/src/deepmushra_mapped/generators.py',ROOT/'LMushra/src/deepmushra_data/audioio.py',ROOT/'LMushra/src/deepmushra_annotations/smoke.py']:
        sources[str(p)]=digest(p)
    save('configs/input_lock.json',sources)
    save('configs/runtime.json',dict(python=platform.python_version(),packages={x:importlib.metadata.version(x) for x in ('numpy','scipy','soundfile','pytest')},repo_revision=subprocess.check_output(['git','-C',str(ROOT/'LMushra'),'rev-parse','HEAD'],env={**os.environ,'GIT_CONFIG_GLOBAL':'/dev/null'},text=True).strip(),host=platform.node(),seed=SEED))
    source_rows=cens['ref_counts'];groups_eligible=sum(r['groups'] for r in source_rows if r['ok']);refs=sum(spl['eligible_identity'].values());elig=sum(r['n'] for r in cens['family'] if r['ok'])
    dbrows=c.execute('select count(distinct refpath),count(distinct degpath) from inputs').fetchone();reuse=dbrows[0]+dbrows[1]+1000000
    counted={}
    for split in ('train','valid'):
        for taskfolder in ('abx','abx_extended'):
            folder=W/'views'/taskfolder;ks={r['trial_id']:r for r in rows(folder/(split+'.key.jsonl'))};st=defaultdict(lambda:dict(scores=[],answers=[],refs=set(),groups=set(),pairs=set(),domains=Counter(),contrasts=Counter()))
            byref={r['pair_id']:r['reference_id'] for r in alt};byref.update({sid('identity-v2',r[0]):r[0] for r in c.execute('select ref from refs where ok')})
            whole=set()
            for t in rows(folder/(split+'.jsonl')):
                k=ks[t['trial_id']];q=st[k['task']];q['scores'].append(k['energy_only_credit']);q['answers'].append(k['answer']);q['groups'].update(k['source_groups']);q['domains'][k.get('domain','see pair index')]+=1;q['contrasts']['/'.join(k['artifact_contrast'])]+=1
                for role in 'abx':
                    i=t[role]
                    if i not in byref:byref[i]=c.execute('select ref from p where id=?',(i,)).fetchone()[0]
                    q['pairs'].add(i);whole.add(i);q['refs'].add(byref[i])
            for k,q in st.items():counted[split+'|'+k]=dict(n=len(q['scores']),energy_only=sum(q['scores'])/len(q['scores']),A=q['answers'].count(0),B=q['answers'].count(1),groups=len(q['groups']),refs=len(q['refs']),pairs=len(q['pairs']),domains=q['domains'],contrasts=q['contrasts'])
            counted[split+'|'+taskfolder+'_union']=dict(n=len(ks),pairs=len(whole),groups=len(set().union(*(q['groups'] for q in st.values()))),refs=len({byref[i] for i in whole}))
    save('audit/abx_final.json',counted)
    ranks={sp:sum(1 for _ in rows(W/'views/relative_quality'/(sp+'.jsonl'))) for sp in ('train','valid')}
    cases=sum(len(v['audio_rows_checked']) for v1 in fetch('loader.json')['strategies'].values() for v in v1.values())
    tests={}
    for name in ('v1','v2'):
        raw=(W/'logs'/(name+'_tests.log')).read_text();assert ' failed' not in raw
        tests[name]=int(re.findall(r'(\d+) passed',raw)[-1])
    vols={d:sum(p.stat().st_size for p in (W/d).rglob('*') if p.is_file()) for d in ['audio','manifests','views','audit']}
    archive=json.loads((V1/'state/storage_accounting.json').read_text())
    counts=dict(review_and_evaluation=fetch('panels.json'),indexed_v1_triplets=1000000,indexed_v1_audio_locators=reuse,v1_source_reference_paths=dbrows[0],physical_additions_pairs=len(alt),new_wavs=gen['production_wav_count'],all_logical_pairs=1000000+refs+len(alt),eligible_v1_pairs=elig,eligible_logical_pairs=elig+refs+len(alt),virtual_identity=refs,eligible_groups=groups_eligible,caption_sft={sp:sum(v for k,v in exp.items() if k.startswith(sp+'|') and not k.endswith('extension_only')) for sp in ('train','valid')},relative_quality_trials=ranks,contrastive_rows=con['rows'],main_abx={sp:counted[sp+'|abx_union'] for sp in ('train','valid')},extended_abx={sp:counted[sp+'|abx_extended_union'] for sp in ('train','valid')},new_audio_bytes=gen['bytes'],storage_apparent_bytes=vols,eligible_caption_text_actions=exp,tests_passed=tests,tests_failed=0,actual_loader_rows=cases,actual_loader_gain_checks=len(fetch('loader_gain.json')))
    save('audit/verification.json',counts)
    dominant=table(['Split','LP','SH','UN','QN','Identities'],[[sp]+[format_n(sum(r['n'] for r in cens['family'] if r['split']==sp and r['value']==a)) for a in ART]+[0] for sp in ('train','valid')])
    eligtable=table(['Split','LP','SH','UN','QN','Virtual identities'],[[sp]+[format_n(sum(r['n'] for r in cens['family'] if r['split']==sp and r['ok'] and r['value']==a)) for a in ART]+[format_n(spl['eligible_identity'][sp])] for sp in ('train','valid')])
    pilot=table(['Pilot','none','LP','SH','UN','QN','Distinct groups','Max exposures per group'],[[name]+[v['exposures'][a] for a in ('none',*ART)]+[v['groups'],v['max_group_exposures']] for name,v in sorted(sam.items())])
    md('reports/V2_BASE_DISTRIBUTION.md',f"""# Base population and eligibility

{dominant}

All four families have 250,000 accepted examples. Source content is uneven. Film, commercial music mixtures and conversational ensembles are outside this release.

{table(['Corpus','Accepted examples'],[(co,format_n(sum(r['n'] for r in cens['corpus'] if r['value']==co))) for co in sorted({r['value'] for r in cens['corpus']})])}

{table(['Family','Low proxy','High proxy','Min relative energy','Max relative energy'],[(r['a'],round(r['min_quality'],3),round(r['max_quality'],3),f"{r['min_relative_energy']:.4g}",f"{r['max_relative_energy']:.4g}") for r in cens['proxy_summary']])}

V2 eligibility preserves the assigned split of every retained row.

{eligtable}

The machine census in `audit/distribution.json` crosses split, eligibility, corpus, domain, family, implementation, nominal Q1–Q5 or continuous setting, and 20-point quality-proxy bin. `audit/sampling_train_4000.json` records the same pilot exposure dimensions and the number of unique available pairs. Production human severity is null throughout.""")
    md('reports/V2_AUDIT.md',f"""# Evidence and population audit

The authoritative inputs were `{CK}` and `{CAP}`. Their release rows were read independently. The processed locator identifies the stable pair ID. The reference hash, ordered WAV paths, original checkpoint, split, nested canonical metadata hash and teacher-output ID bind caption rows to that pair. The SQLite primary keys reject duplicates. Every accepted ID joins to its original two-input row. All 999,773 issued captions join to one accepted ID. The caption ledger confirms the remaining 218 training and 9 validation IDs were rejected. Those teacher outputs stay excluded. Scaffold text for eligible missing captions comes from the pre-existing technical template.

{dominant}

The 1M physical triplet records reference 29,514 distinct saved reference digests, 13,008 parent-file digests and 1,097 source groups. Degraded digests are unique in the checkpoint. Zero accepted records have equal reference/processed hashes, identical locators or relative residual energy below 1e-12. This census uses recorded write-time evidence. The independent V2 check reread 64 existing triplets, eight per family and split. Rehashing every WAV would add substantial I/O.

## How identities entered supervision

The production configuration schedules four artifact families, with a target of 250,000 each. `LMushra/scripts/production_run.py` rejects no-effect/missing-quality records and relative-energy values below 1e-12 before publication. The rejection ledger counted {idx['rejections']}. These exclusions were processing attempts. None became an intentional identity. The downstream calibrated export began with this identity-free accepted population. Its rejections and caption deduplication cannot explain the original absence.

| Historical training manifest | LP | SH | UN | QN | none | Total |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join('| '+' | '.join(map(str,[k]+[v['counts'][a] for a in (*ART,'none')]+[sum(v['counts'].values())]))+' |' for k,v in idx['historical'].items())+"""

Every historical changed training ID matched its V1 reference and family. Every original projection/LoRA identity reused a V1 reference in both input slots. The 85 LoRA identities cover 85 parent recordings and 70 groups. They use the literal target severity `none`. The historical two-stage adapter script selects fields and input roles. The upstream creator's rationale for the number of extra identities was unavailable. The severity preprocessing directory under the teammate's account was access-restricted. The manifests establish exposure opportunity, and the archived runs report one epoch. Per-rank optimizer sampling histories were not replayed. The imbalance alone does not establish why a trained model calls identity UN.

## Research evidence

The Stage 1 reports document overlap among prior research panels and the 222/240 scalar-energy result. Stage 2A showed energy-controlled matching and identity errors on development audio. Stage 2B preserved strong early acoustic discrimination for weak UN versus gain and weak final-prompt discrimination. The independent speaker and team160 reports motivate source/operator controls. The reports were read for protocol design. V2 construction used source reservations and V1 measurements. It used no benchmark responses, ODAQ scores, locked DAPS signals or development mistake lists. Input hashes, historical manifests and the exact research reports are listed in `configs/input_lock.json`. No model was trained.""")
    md('reports/V2_SOURCE_SPLIT_AUDIT.md',f"""# Source partitions

| Partition | V1 references | V1 parent recordings | V1 groups | Eligible references | Eligible parents | Eligible groups |
|---|---:|---:|---:|---:|---:|---:|
| Train | 28,456 | 12,610 | 1,043 | 25,872 | 12,381 | 917 |
| Validation | 1,058 | 398 | 54 | 20 | 2 | 2 |

The original splits remain intact in the base index. The training denylist uses the historical diagnostic groups, Stage 1/2 formal development sources, AISHELL development controls, known parent/reference digests, and wider aliases from the audited research grouping function. DAPS and ODAQ are reserved in full. Train groups sharing a validation work, catalog/opus, book or identified song alias are excluded. The formal development MAESTRO year is reserved. Year alone outside that reservation and a shared performance chart are recorded as session/content indicators. Observed cross-split context counts were {spl['cross_split_contexts']}. Neither parent hashes nor declared groups cross the eligible partitions. Source decisions, including key lists and exclusion reasons, are available per reference in `manifests/source_eligibility.jsonl`.

**Validation independence is limited.** All 54 V1 validation groups were used in historical diagnostics. Rejecting all such groups yields zero V1 validation references. The published validation panel instead requires previously unused parents and excerpts, excludes formal development groups and their wider keys, and maintains complete source-group separation from V2 training. The remaining 20 clips come from two MAESTRO parent recordings in two historically exposed composition groups. No V1 validation speech qualifies. Validation trials reuse this small pool. They cannot establish broad source generalization, and there is no fully historical-group-unseen validation claim. Historical validation-based checkpoint selection, unknown aliases/edited derivatives and pretraining exposure remain limitations. A future independent recording panel is a separate team decision.""")
    md('reports/V2_DESIGN.md',f"""# V2 design and sampling

The V2 root is a sibling of the frozen production release. `manifests/base_audio_index.jsonl` retains every accepted V1 record with stable IDs and original paths. Each row points by byte offset into the respective frozen checkpoint metadata for masks, seed, source provenance and all processing details. The base index itself retains parameters, configuration fingerprints, measurements and the transferred quality estimate. No raw shard concatenation was used. Records with an exclusion remain available in this index.

**Identity.** One deterministic pair per eligible saved-reference SHA-256. Both paths resolve to the same existing WAV. The virtual sidecar represents 441,000 exact float64 zeros. No files are needed to represent it.

**Exposure.** Each pilot has 4,000 unique exposures. Family streams use a common seed. The sampler interleaves source corpora and groups, rotates the available domain/operator/level/quality-bin strata within a group, and exhausts a class before replacement. When requested exposures exceed class supply, its stream begins another seeded pass. This is a group-aware experimental design. The original-distribution control preserves eligible artifact proportions while using the same group policy. A direct sequential view of natural accepted rows is available in the base index. At an epoch of 1,000,000 draws with 20% identities, each eligible training identity would be used an average of {200000/25872:.2f} times. No WAV duplication is involved.

{pilot}

**Counterfactuals.** Groups use saved reference hashes. Weak and stronger denote the lowest and highest quartiles of the supported parameter axis, after orienting SH probability upward and LP cutoff, UN crossover and QN SNR downward for increasing nominal strength. The middle half remains available. The exact Q knot or continuous parameter is retained independently. Each variant records its energy, mask/change ratios, quality prior and original index offset. Missing slots are explicit. `counterfactual_extensions.jsonl` adds new controls by the same group ID. Each eligible reference supplies a virtual identity.

The full SFT file lists accepted changed rows and then virtual identities. Use the pre-shuffled matched pilots or enable training-time shuffling for full-epoch studies.

**Input boundary.** Supervision keys, residuals, masks, operator names, quality proxies, row IDs and paths are excluded from the text prompt. The Swift media resolver consumes two file locators and supplies ordered waveform features. `scripts/pair_inputs.py` gives classification and ABX consumers only the waveform arrays for each role and rejects out-of-partition keys. Forwarding raw filename strings to an encoder or a text prompt would violate this contract.

**Target boundary.** The original free-text SFT uses exactly `messages` and `audios`. The separately named structured pilot keeps that envelope and uses the historical three-field JSON response. Digital identities have severity `"none"`. Changed records use JSON null for unverified perceptual severity, consistent with V1 perceptual metadata. Legacy severity scorers that require a positive category will need a masked severity loss or explicit null handling. No proxy is promoted to a human label.""")
    def abtable(sp):
        return table(['Task','Trials','Correct A/B','References','Groups','Unique pairs','Energy-only accuracy'],[(k,lenv['n'],f"{lenv['A']}/{lenv['B']}",lenv['refs'],lenv['groups'],lenv['pairs'],f"{100*lenv['energy_only']:.2f}%") for k in ('T1','T2','T3','T4','T5','T6','T7','T6-extension') if (lenv:=counted.get(sp+'|'+k))])
    md('reports/V2_ABX_DATASET_AUDIT.md',f"""# ABX and ranking views

Each role refers to one ordered reference–processed pair. A and B share a reference. X comes from another group in the same content domain. Positions are balanced per task. Trial inputs contain only opaque IDs. Answers and design strata live in separate key files. Every trial shares one inherited partition. Canonical candidate-set/query combinations were deduplicated across main families in each split.

| Task | Target rule |
|---|---|
| T1 | Match the processing family across content. |
| T2 | Match family with the entire A/B/X energy span within 2 dB. Half the trials favor the correct candidate by energy. |
| T3 | A/B share one Q knot, X shares the correct family at a different knot. |
| T4 | Match family while the incorrect candidate is at least 3 dB closer to X in energy. |
| T5 | Match digital identity or change. Changed queries may use another changed family. |
| T6 | UN versus QN with the T2 constraints. An indexed train-only same-reference match bank supplies scarce eligible anchors. |
| T6-extension | UN versus gain or additional QN with equal candidate energy by construction. Both answer families appear. |
| T7 | Match within-family transferred quality. Even the worst-case distance to the correct candidate across the three stored bands must beat the best-case distance to the incorrect one by over 2 points. |

The Stage 2A scalar is E = sum((d−r)²) / sum(r²), compared using absolute distances in 10 log10 E. Digital zero is handled exactly. Ties within 1e-7 dB receive half credit. Stored measurements agree with 64 decoded V1 triplets. No fitted baseline or model is involved. T2 and T4 scalar performance follows the design and is not evidence of learned robustness.

## Training

{abtable('train')}

## Validation

{abtable('valid')}

The main validation T6 UN/QN panel had zero qualifying trials. Eight diagnostic QNs at UN-matched energy support the separate extension. The main training bank searches a seeded group-aware pool of at most 5,000 references plus the full eligible same-reference UN/QN index. The reproducible all-reference option supports larger studies. Validation choices use a fixed construction rule; no evaluation predictions are inspected. V2 development has only two source groups.

Same-reference strict pairs use the closest available combination per contrast per reference. Counts within 2 dB: {groups['matched']}. Available anchors before the tolerance gate: {groups['attempted_same_ref']}. UN/LP had zero strict matches. The separate relative-quality manifests contain {ranks['train']:,} training and {ranks['valid']} validation comparisons between disjoint conditional bands. These bands describe the original reference domain. There is no validated synthetic transfer interval or human ABX target. Family/domain counts and union coverage appear in `audit/abx_final.json`.""")
    md('reports/V2_CAPTION_QUALITY_AUDIT.md',f"""# Caption provenance and factual checks

Joined all 999,773 accepted calibrated-teacher rows to V1. Teacher statuses were {caps['teacher_status']}. The teacher's accepted/unchecked/warning status and V2 factual-review status describe separate checks.

{table(['Scope','Reused wording','Clear repairs','Uncertain, flagged'],[[sp,ground['actions'].get(sp+'|reuse',0),ground['actions'].get(sp+'|repair',0),ground['actions'].get(sp+'|review',0)] for sp in ('train','valid')])}

The checks cover explicit operator or exact-identity contradictions, LP direction, UN tonal contrast, selected time-frequency coverage, listener/audibility language, content attribution, specific locations and severity language. Direction checks compare both logged UN contrast statistics. An explicit TF majority claim is screened against selected coverage and measured magnitude-change coverage with a dead band around one half. UN/SH mentions of high-frequency processing can be supported by the actual crossover/start parameter. Qualified statements and ambiguous acoustic extents remain review flags. The final nonexclusive flag counts are {ground['flag_counts']}.

No caption met the implemented high-confidence factual-repair rule in this population. This result does not establish a zero semantic error rate. Flagged rows keep the original wording and use their canonical technical description in the conservative SFT view. There were 227 rejected captions. Eligible underlying audio can still use its independent V1 technical target, with explicit provenance. Synthetic human audibility, quality category and perceived severity remain unknown. Calibrated numerical targets are retained separately for proxy ranking.

`manifests/caption_audit_*.jsonl` stores original text, original/sidecar offsets, first-pass flags and selected text. Apply `caption_grounding_delta_*.jsonl` by ID for final evidence and decisions. `audit/index.sqlite.captions` holds the merged decision. All original LLM exports remain intact. A 256-case training-only review pilot in `views/caption_review_pilot/train.jsonl` pairs original and conservative wording with operator evidence. It includes 64 distinct source groups per artifact. Review outcomes are pending. No LLM calls or manual listening labels were added. The lexical checks can miss paraphrases and can flag sound descriptions compatible with the signal. The high fallback rate changes text style; compare against the original caption view before any large LoRA study.

The contrastive pilot has {con['rows']} training comparisons over {con['unique_pairs']} unique pairs and {con['groups']} groups. Positive and negative statements contrast known operators or identity, and some probe the logged passband edge. UN/QN and UN/gain examples test both directions. Parameter-decoy cases require operator-level attribution and are not proof that a listener can recover the exact cutoff. Pair-level provenance is in `views/contrastive_caption/train.jsonl`.""")
    md('reports/V2_INCREMENTAL_GENERATION_REPORT.md',f"""# Additional audio and processing costs

{table(['Split','Gain-change','Alternative LP','Matched QN'],[[sp]+[gen['counts'].get(sp+'|'+a,0) for a in ('gain_change','LP','QN')] for sp in ('train','valid')])}

Every new pair reuses an eligible saved reference and writes processed and residual DOUBLE WAVs. The pilot produced {len(alt)} logical pairs and {gen['production_wav_count']} new WAVs, totaling {gen['bytes']:,} bytes. Three disposable smoke fixtures took {gen['smoke_seconds']:.3f} s. The retained pilot took {gen['wall_seconds']:.2f} s wall and {gen['cpu_seconds']:.2f} CPU s, including readback. No GPU or LLM was used. Full archive indexing took {idx['seconds']:.1f} s and the original caption scan {caps['seconds']:.1f} s; the subsequent grounding pass took {ground['seconds']:.1f} s. These are stage timings, not total CPU billing. A fresh reproduction records each stage with GNU time.

Gain uses g = 1 − sqrt(E_UN), selecting a weak nominal UN when available on the same reference. Gain is strictly positive and below unity. Subtraction against the exact saved reference gives the residual. Float32 loader checks retain the difference. A subsequent consumer that independently normalizes both clips could erase it. Gain has its own control label and no assigned quality.

The independent LP operator is a causal minimum-phase FIR derived from a 255-tap Kaiser-windowed prototype with unit DC gain and design cutoffs at 8, 11.5 or 15 kHz. Coefficient hashes, uncompensated phase and measured stopband response are recorded. Its cutoff convention differs from the original Butterworth passband edge. The eight additional QNs reuse the validated local additive-noise operator at SNR = −10 log10(E_UN) to support validation energy coverage. They have no transferred calibration value. No training UN/LP pairing was manufactured or acceptance threshold loosened.

Every retained render was read back at 44.1 kHz mono for 441,000 samples, checked for clipping, numerical identity and exact residual equality. The reference and processed audio preserved gain and alignment. The stereo/downmix proposal was deferred. PE and TM are held out; phase and STFT support in permitted operators may still produce overlapping acoustic characteristics.""")
    comp=[
    ['Existing audio reused','1,000,000 accepted triplets',f'All 1,000,000 indexed; {elig:,} eligible changed pairs'],
    ['Newly rendered audio','1,000,000 accepted original triplets',f'{len(alt)} additional pairs; {gen["production_wav_count"]} additional WAVs'],
    ['Unique reference clips','29,514',f'29,514 indexed; {refs:,} eligible'],
    ['Unique source groups','1,097',f'1,097 indexed; {groups_eligible:,} eligible'],
    ['Intentional identity examples','0',f'{refs:,} virtual pairs'],
    ['LP/SH/UN/QN distribution','250,000 each','See eligible counts below; 24 LP and 8 QN additional diagnostics'],
    ['Effective identity training exposure','0% in production; 85/289,515 in historical LoRA','0%, 5%, 10%, 20% configured; one pass of full SFT includes one per eligible clip'],
    ['Counterfactual groups','No published grouped view',f'{refs:,} indexed groups'],
    ['Gain-only controls','0 labeled',str(gen['counts']['train|gain_change']+gen['counts']['valid|gain_change'])],
    ['Energy-matched artifact controls','No released checkpoint match list',f"{sum(groups['matched'].values()):,} strict same-reference pairs, plus 8 rendered QN controls"],
    ['ABX trial families','No checkpoint ABX view; separate historical diagnostics','7 main tasks plus extended T6 controls'],
    ['Alternative operators','Canonical family operators','1 new minimum-phase FIR LP operator'],
    ['Captions reused','999,773 original accepted pseudo-captions',f"{sum(v for k,v in exp.items() if k.endswith('|reuse')):,} eligible changed rows reuse original wording"],
    ['Captions repaired','No V2 checks applied',str(sum(v for k,v in ground['actions'].items() if k.endswith('|repair')))],
    ['Captions flagged','832,556 teacher warnings',f"{sum(v for k,v in ground['actions'].items() if k.endswith('|review')):,} across the accepted caption population"],
    ['Storage cost',f"{archive['physical_bytes_including_downloads']:,} bytes (archived production measurement incl. downloads)",f"{sum(vols.values()):,} logical bytes in audio, manifests, views and audit; {gen['bytes']:,} in new audio"],
    ['Rendering cost','Historical total CPU charge unmeasured',f"{gen['wall_seconds']:.2f} s wall / {gen['cpu_seconds']:.2f} s CPU for retained pilot"]]
    md('reports/V2_DISTRIBUTION_COMPARISON.md',f"""# V1 and V2 comparison

{table(['Property','V1','V2'],comp)}

{eligtable}

**Counting units.** The base index reuses {reuse:,} distinct WAV locators including 1M residual sidecars and {dbrows[0]:,} reference locators. Several reference locators share one of 29,514 saved digests. Physical inode counts were not remeasured. The two-waveform input has {1_000_000+dbrows[0]:,} distinct V1 locators. The V2 union contains {counts['all_logical_pairs']:,} logical pairs across eligible and excluded sources. The eligible extended universe has {counts['eligible_logical_pairs']:,}. The standard SFT contains {counts['caption_sft']['train']:,} training and {counts['caption_sft']['valid']:,} validation rows. Gain, alternative LP and extra QN stay in separate diagnostic views.

{pilot}

Classifier targets and ranking trials reference these same audio assets. Each main training ABX trial is a comparison across three pairs. A trial count, caption count or repeated sampler exposure does not increase recorded hours. Residual energy is sufficient for exact digital identity in T5 by design. T2, T4 and T6 are the relevant controls for operator matching beyond energy.""")
    md('reports/V2_LIMITATIONS.md',"""# Limitations and team decisions

1. **Validation sources.** The V2 panel has only two MAESTRO parents. Approve a new independently recorded speech and music development set before comparing small model differences. Retain the locked DAPS and team160 evaluations for their original protocols.
2. **Identity exposure.** Compare the matched 0%, 5%, 10% and 20% pilots with the same optimizer budget. Choose a deployment prior and false-positive cost separately. Experimental identity augmentation is not a prevalence estimate.
3. **Caption semantics.** Decide whether changed examples with JSON null use a masked severity loss. Independently review a stratified sample of retained and flagged wording. Current automated checks do not estimate human caption accuracy or audibility.
4. **Controls and ontology.** Keep gain in a diagnostic vocabulary until training consumers distinguish digital change from loss of perceptual quality. Decide whether to adopt technical parameter decoys for training or retain them strictly for analysis.
5. **Operator transfer.** The single alternative FIR and out-of-grid energy controls carry no calibrated severity. UN/LP had no strict same-reference matches under the 2 dB rule. An expansion would require an explicit budget and design.
6. **Scope.** Whole-DAPS reservation is conservative. Known corpus groups and file hashes cannot identify every edited alias, shared performer or upstream model exposure. The original mixed licensing and scratch storage/backup conditions carry forward. Stereo preprocessing, annotation with another LLM and human severity calibration are deferred.""")
    md('DATASET_CARD.md',f"""# DeepMUSHRA synthetic dataset V2

**Use.** Compare a 10-second, 44.1 kHz mono recorded reference with its processed counterpart. The input order is reference first. Residuals are diagnostic sidecars. All V1 roles retain their original absolute destinations on NNN.

| Resource | Train | Validation |
|---|---:|---:|
| Eligible V1 changed pairs | 872,175 | 709 |
| Virtual exact identities | 25,872 | 20 |
| Standard caption or classification examples | {counts['caption_sft']['train']:,} | {counts['caption_sft']['valid']:,} |
| Rendered diagnostic pairs | 96 | 28 |
| Main ABX trials | {counts['main_abx']['train']['n']:,} | {counts['main_abx']['valid']['n']:,} |
| Additional exact-energy ABX controls | {counts['extended_abx']['train']['n']} | {counts['extended_abx']['valid']['n']} |
| Relative-quality pairs | {ranks['train']:,} | {ranks['valid']} |

Seven source corpora contribute to the frozen audio. V2 validation is piano-only. Processing labels and digital identity are known. The quality proxy transfers an existing stereo reference-domain mapping onto approximate synthetic mono operators. Its bands omit synthetic transfer uncertainty. No additional ratings were used and there are no human severity or ABX labels. Preserve the source-specific licenses and recording provenance in original metadata before sharing examples. [Source audit](reports/V2_SOURCE_SPLIT_AUDIT.md) · [Comparison](reports/V2_DISTRIBUTION_COMPARISON.md) · [Limitations](reports/V2_LIMITATIONS.md)""")
    md('README.md',f"""# DeepMUSHRA V2 on NNN

Start with [the distribution comparison](reports/V2_DISTRIBUTION_COMPARISON.md) and [dataset card](DATASET_CARD.md). The release is stored at `{W}`. It depends on the original WAV paths, accepted checkpoint, and caption release remaining available on NNN.

| Experiment | Entry point |
|---|---|
| Caption-only SFT | `views/caption_sft/train.jsonl` and `valid.jsonl`. Two ordered audios and messages. Final provenance is separate in `views/caption_sidecars/`. |
| Matched LoRA pilots | `views/pilots/{{original_distribution,identity_05,identity_10,identity_20}}/structured.jsonl`. Each contains 4,000 exposures. Use sibling `caption.jsonl` for prose. The `_original_artifacts` variants preserve relative artifact proportions. |
| Acoustic family prediction or digital change | `views/artifact_classification/` or `views/change_detection/`. Resolve IDs through `views/pairs/` or `scripts/pair_inputs.py`. |
| Energy-controlled ABX | `views/abx/{{train,valid}}.jsonl` and separate answer keys. Report T1, T2, T4 and T6 separately. Gain-only and additional matched QN are in `views/abx_extended/`. |
| Relative-quality and caption ranking | `views/relative_quality/` for proxy targets; `views/contrastive_caption/train.jsonl` for factual caption comparisons. |
| Evaluation cases | Use the five dedicated, separately keyed panels in `views/evaluation/` for eligible changed examples, matched identity/change, energy matches, gain-only challenges and alternative LP. For the underlying evidence, filter `manifests/energy_matches.jsonl` for existing strict matches and `views/extended_controls/valid.jsonl` for gain, FIR or matched QN. |

## Reproduction

Run on NNN with the installed project and pinned loader environments. A fresh build requires room for roughly 11 GB of derived data and continued access to the frozen source population. It uses CPUs. Absolute paths for new files change with the destination; stable IDs and WAV contents are deterministic. Use the published SHA manifest for in-place integrity verification.

```bash
cd {W}
sha256sum --quiet --check SHA256SUMS
bash scripts/reproduce.sh {W.parent}/phase1_real_speech_music_v2_replay
```

For a different exposure budget use a fresh output name. This creates ID manifests, which can be resolved lazily. For all-reference ABX mining use a fresh destination.

```bash
source {ROOT}/env.sh
python scripts/sample.py --exposures 100000 --output pilots_100k
python scripts/abx.py --all-references --scale 1 --destination {W}/views/abx_all_ref_replay
```

`audit/index.sqlite` provides indexed lookup for IDs, source groups, eligibility, original metadata byte offsets and final caption decisions. `manifests/base_audio_index.jsonl` contains the full portable records. `manifests/virtual_identities.jsonl`, `counterfactual_groups.jsonl`, `counterfactual_extensions.jsonl` and `targeted_audio.jsonl` describe additions. Read caption audit and grounding-delta records by ID. Absolute locators are consumed by the audio loader only.

Validation uses {tests['v1']} existing V1 tests and {tests['v2']} V2 tests, plus the archived ms-swift loader/DAC collator on {cases} fixture rows. The structural and target checks cover the full standard SFT export. The actual loader uses a bounded sample and fixture text token IDs. No model forward or training was run. [Audit](reports/V2_AUDIT.md) · [Design](reports/V2_DESIGN.md) · [ABX evidence](reports/V2_ABX_DATASET_AUDIT.md) · [Caption audit](reports/V2_CAPTION_QUALITY_AUDIT.md) · [Rendering costs](reports/V2_INCREMENTAL_GENERATION_REPORT.md)""")
    files=[f for d in ('manifests','views','configs','scripts','tests','audio','reports') for f in sorted((W/d).rglob('*')) if f.is_file() and '__pycache__' not in f.parts]
    files+=sorted((W/'audit').glob('*.json'))+[W/'README.md',W/'DATASET_CARD.md',W/'audit/index.sqlite']
    with (W/'SHA256SUMS').open('w') as out:
        for f in files:out.write(digest(f)+'  '+str(f.relative_to(W))+'\n')
if __name__=='__main__':release()


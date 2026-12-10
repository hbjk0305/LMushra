"""Summarize the actual release, proxy extrapolation and screening."""
import json,statistics
from collections import Counter,defaultdict
from pathlib import Path
from select_pool import W,lines
def main():
    s=json.loads((W/'reports/selection.json').read_text());v=json.loads((W/'reports/verification.json').read_text());loader=json.loads((W/'reports/loader.json').read_text())
    final=json.loads((W/'reports/release_verification.json').read_text())
    o=W/'release';ss=list(lines(o/'supplement.metadata.jsonl'));main=list(lines(o/'main.metadata.jsonl'))
    group=defaultdict(list)
    for x in ss:group[x['artifact'],x['estimated_quality_category']].append(x)
    tables=[]
    units={'LP':'Hz passband edge','SH':'hole probability','UN':'Hz crossover','QN':'dB added-noise SNR'}
    for (a,category),rows in sorted(group.items()):
        p=lambda r:r['extrapolation']['parameter_value'];q=sorted({r['rubric_integer'] for r in rows})
        unit=units[a];prec=3 if a in ('SH','QN') else 0
        if a=='LP':metric='Upper band energy change';vals=[r['evidence']['upper_change_db'] for r in rows]
        elif a=='SH':
            metric='Extra attenuation in selected versus adjacent retained regions';vals=[r['evidence']['retained_neighbor_change_db']-r['evidence']['selected_change_db'] for r in rows]
        elif a=='UN':metric='Loss of tonal peak contrast';vals=[r['evidence']['peak_contrast_loss_db'] for r in rows]
        else:metric='Measured waveform SNR';vals=[r['evidence']['added_noise_snr_db'] for r in rows]
        tables.append(f"| {a} | {category} | {len(rows)} | {', '.join(map(str,q))} | {min(map(p,rows)):.{prec}f}–{max(map(p,rows)):.{prec}f} {unit} | {metric}, {statistics.median(vals):.2f} dB |")
    examples=[]
    for kind,rr in [('main',main),('supplement',ss)]:
        keys=sorted({(r['artifact'],r['estimated_quality_category'] if kind=='supplement' else '') for r in rr})
        for a,g in keys:
            r=next(x for x in rr if x['artifact']==a and (not g or x['estimated_quality_category']==g))
            examples.append(f"| {kind} | {a} | {r['rubric_integer']} | {r['pair_id']} | {r['description']} |")
    take=lambda p:json.loads(p.read_text())
    txt=f"""# DeepMUSHRA corrective captions and extrapolated quality pilot

The main training file contains 2,000 unique V2 pairs. Its supervision is 200 exact identities and 450 each of LP, SH, UN and QN. All {s['references']} reference clips come from the eligible mixed training split, covering {s['source_groups']} groups and {len(s['corpora'])} corpora. There are {s['same_reference_LP_SH']} reference clips represented by both LP and SH. Main-file targets reuse V2's mapped proxy or its 100-point identity convention.

| File under `release/` | Description |
|---|---|
| `main.rubric.jsonl` | 2,000 pairs in the fixed 10% / 22.5% / 22.5% / 22.5% / 22.5% training mix. |
| `main.metadata.jsonl` | Matching IDs, waveform evidence, prior caption, new description, review receipts and full parent record. |
| `supplement.rubric.jsonl` | 100 additional changed pairs with experimental extrapolated rubric scores. |
| `supplement.metadata.jsonl` | Matching targets, mathematical rule, calibration limits, parameter, seed, measurements, paths, mask where applicable, hashes and source provenance. |
| `SHA256SUMS` | Checksums of the four exports. |

Paths are absolute NNN paths. Every training input has two audio entries in reference/processed order and the same pinned rubric prompt. The assistant response has degradation_type, description and the rounded mushra_score. Store targets and receipts outside model inputs. Human MUSHRA and perceived severity are unknown. The supplement uses different training reference clips from the main file. Combining the files naively changes the class proportions. Preserve the 10% identity and 22.5% per changed family in the sampler if using the supplement during continuation. With uniform sampling inside each class, per-row probabilities are 0.10/200 for identity, 0.225/490 for SH, and 0.225/470 each for LP, UN and QN. If both files are simply concatenated and sampled uniformly, identity exposure becomes 9.52%. The existing mixed validation manifest and the team's held-out evaluation portal retain their roles.

## Extrapolated targets

| Family | Rubric bin | Pairs | Target scores | Physical settings | Median observed signal measure |
|---|---|---:|---|---|---|
{chr(10).join(tables)}

Endpoint extension is versioned as `tails-v1`. Let p0,q0 be the nearest terminal parameter and quality, and p1,q1 the adjacent knot. Let m=(q1-q0)/(p1-p0). LP, SH and QN use p=p0+(q-q0)/m. UN uses p=p0*exp((q-q0)/(m*p0)), a positive-frequency tail that matches both the value and first derivative at 3 kHz. The straight-line UN results are negative at every requested Bad score. Its metadata includes both results. The log-frequency assumption is a choice with no listener validation. SH settings are restricted to (0,1); a linear extension with zero probability cannot represent a changed excellent example. QN uses the original waveform-SNR operator. Whole-waveform clipping, numerical no-ops, missing in-band signal evidence and failed contrast checks are rejected.

The last segment constrains the slope at its endpoint. It does not establish what people would score farther out. UN is the longest extrapolation in proxy points. The supplement contains 100 reused reference WAV paths and 200 new WAVs (processed and residual). All saved residuals in this extension round-trip exactly. No scores or audio from held-out ODAQ or DAPS were used. The frozen mapping and original dataset are intact.

## Caption construction

Selection starts with eligible training IDs, separates supplement references, checks disjointness against known mixed-development groups, parent hashes and reference IDs, and tests pair-specific evidence on the saved 44.1 kHz waveforms. The objective filters require broad upper loss and preserved lower energy for LP, at least 5 dB of extra attenuation in selected versus nearby retained active regions for SH, more than 2 dB loss of reference tonal peak contrast for UN, and signal-shaped addition with correct waveform SNR and positively tracking noise envelope for QN. Identities use the same verified audio twice. Actual numerical gates are in `code/evidence.py`. They define eligibility for describing a contrast; human audibility was not tested.

The pinned Qwen3-32B writer receives measured evidence. A text-only pass reads captions without true labels or scores, and a separate pass checks scope and naturalness against the evidence-supported fact statement. Both passes use the same teacher, so they are not independent human or model judgments. The scope checks require both a direction and an artifact-specific contrast. Descriptions with unsupported strength adjectives, undirected comparisons, or a noise overlay in a replacement claim are excluded. A minimal edit may remove a degree adjective. Each exact revised sentence receives all three reviews and retains its preceding wording and reason in the sidecar. Eligible original V2 prose can be retained. A dedicated copy-editing pass checks grammar and ordinary listening vocabulary. Its calibration and the earlier combined-style false rejections are recorded in reports/style_controls_v2.json and reports/caption_controls.json. An explicitly marked authored reserve is possible for supplemental cells. Targets include {s['caption_origin']}. The review and the comparison screen apply to the main set and supplement together. The two-pass teacher and objective checks still permit missed errors.

Normalized exact matches, word unigram/bigram TF–IDF cosine ≥0.72, character 3–5-gram TF–IDF cosine ≥0.76 and MiniLM sentence cosine ≥0.78 are excluded across artifact classes. The final combined screen tested {s['combined_cross_pairs']:,} cross-family pair comparisons and found zero remaining flags. A separate blind comparison reviewed all {final['near_pairs']:,} final near-neighbor caption pairs in the shortlist. This covers every cross-family text pair with sentence cosine at least 0.70 plus the highest 24 per family combination where available. Earlier selections yielded {final['vetoed_pairs_seen_across_rounds']} vetoed combinations; none survives in the final files. The pairwise reviewer alone detected the intended decision on {final['pair_controls_passed']}/{final['pair_controls_total']} challenge cases, missing a tonal-replacement paraphrase. The full procedure, including the independent reading of each caption’s acoustic claim by the same teacher, passed {final['combined_pair_controls_passed']}/{final['pair_controls_total']}. The final evidence and data hashes are bound in reports/release_verification.json. These operational thresholds measure wording and embedding proximity. They cannot prove that all readers would interpret each pair of descriptions differently. Reuse of wording within a class is allowed, with a maximum of 12 rows per exact changed-class caption. Automated source/evidence selection and the shared teacher can bias phrasing and clip selection.

## Example exported targets

| File | Family | Integer proxy | Pair ID | Description |
|---|---|---:|---|---|
{chr(10).join(examples)}

## Verification

All {v['training_pairs']} exported pairs passed schema, join, split, audio ordering, identity and waveform checks. The actual ms-swift DAC loader and collator passed {loader['pairs']} stratified fixtures. `reports/selection.json` gives per-family maximum similarities, counts, source coverage and corpus distribution. `reports/verification.json` gives artifact and quality cells and file hashes. `reports/extrapolation.json` identifies knots, target settings, rejection counts and inverse checks. Preserve the trained V2 checkpoint as the baseline when testing continuation on unseen recording groups. Evaluate changes to descriptions, artifact classification, identity and score behavior separately. No model training was performed.
"""
    (W/'README.md').write_text(txt)
if __name__=='__main__':main()

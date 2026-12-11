"""Restrict the writer to the evidence types the reviewer can verify."""
STYLE="Write ONE grammatical sentence comparing the acoustic structure of this processed excerpt with its reference, in plain audio vocabulary. Lead with the core change. Never report numbers, parameter settings, band lists, audibility, timing, unverified degree, listening impressions or a codec. Do not recite the evidence. Include at most one supporting observation if it reads naturally. Respect the distinction between noise addition and replacement. Do not imply any separate change."
def brief(r,attempt):
 a=r['a'];f=r['facts']
 base={'LP':'Upper-frequency components are attenuated by the low-pass roll-off.', 'SH':'Selected upper bands are removed, leaving gaps among the retained frequencies.', 'UN':'Noise-like detail replaces original tonal structure within selected upper bands.', 'QN':'A spectrum-shaped noise component is added to the existing signal.'}[a]
 detail=None
 if a=='LP' and 'Aggregate top band energy is lower.' in f: detail='The processed uppermost band has lower aggregate energy.'
 if a=='SH' and any('selected cells falls' in s for s in f): detail='The selected regions have lower energy even after reconstruction.'
 if a=='UN' and any('lower mean contrast' in s for s in f):detail='The contrast of the reference tonal peaks is reduced.'
 if a=='QN' and any('aligned shapes' in s for s in f):detail='The added noise has a frequency profile that closely follows the profile of this excerpt.'
 if not detail and a=='QN':detail='The reference components are retained underneath this added component.'
 return dict(core_acoustic_change=base,supported_detail=detail,original_clause_to_preserve_if_valid=r['original'] if attempt==1 else '')


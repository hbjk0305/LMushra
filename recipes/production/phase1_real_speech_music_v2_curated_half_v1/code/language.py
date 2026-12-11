"""Narrow edits for unsupported degree, extent and content; all variants still require semantic QC."""
import re
DEGREE=r'\b(?:faint(?:ly)?|noticeabl[ey]|noticeable|perceptibl[ey]|perceptible|subtl[ey]|slight(?:ly)?|mild(?:ly)?|barely|moderate(?:ly)?|pronounced|obvious(?:ly)?|clearly audible|audibly|easily heard)\b'
EXTENT=r'\b(?:(?:entire|whole|full|complete) (?:duration|clip|spectrum|frequency range|recording|time span)|across all (?:frequencies|frames|bands)|throughout(?: the)?(?: processed)? (?:recording|signal|audio|clip)|(?:evenly|uniformly|continuously|consistently) (?:across|throughout)|(?:consistent|constant|present|persistent|sustained) (?:across|throughout) (?:the |its )?(?:duration|recording|signal|clip))\b'
GLOBAL=r'\b(?:fundamental character|underlying character|overall listening experience|entirely unchanged|loss of fidelity|listening quality|perceived quality|notice|evident to|easy to hear|hard to hear|easy to detect|hard to detect|stands out to|adds? (?:a |an )?sense of|slight but tentative)\b'
def concerns(text):
    patterns=[('unverified_degree',DEGREE),('unsupported_extent',EXTENT),('unsupported_listener_or_character',GLOBAL)]
    return [name for name,p in patterns if re.search(p,text,re.I)]
def clause_edit(text):
    if not text:return ''
    out=[]
    for sentence in re.split(r'(?<=[.!?])\s+',text.strip()):
        if re.search(r'\b(?:overall impact|overall quality|perceived quality|perceptual (?:impact|effect)|listening experience|listener|quality (?:impact|degradation))\b',sentence,re.I):
            sentence=re.split(r',\s*(?:suggesting|indicating|which|with|resulting|leading)|;\s*',sentence,maxsplit=1,flags=re.I)[0]
            if re.search(r'\b(?:overall impact|overall quality|perceived quality|perceptual (?:impact|effect)|listening experience|listener|quality (?:impact|degradation))\b',sentence,re.I):continue
        sentence=re.sub(r',?\s+(?:with (?:the |this )?(?:noise|change|difference|effect) (?:affecting|spanning|covering)|(?:that|which) (?:is|remains) (?:consistent|present|constant)|(?:consistently|continuously) (?:throughout|across))\b.*$','',sentence,flags=re.I)
        sentence=re.sub(r'\s+(?:throughout|across|over|during) (?:the |its )?(?:entire |whole |full )?(?:duration|clip|recording|frequency range)(?: and frequency range)?[.!?]?$','',sentence,flags=re.I)
        sentence=re.sub(DEGREE+r'\s*','',sentence,flags=re.I)
        sentence=re.sub(r'\b(?:a|an) presence of (added|extra)\b',r'\1',sentence,flags=re.I)
        sentence=re.sub(r'\b(?:but|and) tentative\b','',sentence,flags=re.I)
        sentence=re.sub(r'\s+([,.])',r'\1',sentence)
        sentence=' '.join(sentence.split()).strip(' ,.;')
        if sentence and len(sentence.split())>=4:out.append(sentence[0].upper()+sentence[1:]+'.')
    return ' '.join(out)


"""Require two complementary observations, in addition to blind and evidence-conditioned model reads."""
import re
def has(t,pattern):return re.search(pattern,t,re.I) is not None
def grounded_contrast(a,t):
    if has(t,r'\b(echo(?:es)?|reverb\w*|pitch shift|clips? out|underwater|telephon\w*|distorted|distortion|masking|liveliness|less lively|listener|obviously|obvious|unmistakabl\w*|clearly audible)\b'):return False
    if has(t,r'\b(faint(?:ly)?|barely|subtl[ey]|subtly|severe(?:ly)?|overwhelm\w*|overpower\w*|annoy\w*|hardly|slight(?:ly)?|noticeabl\w*|dramatic\w*|inaudib\w*|obtrusive|intrusive|envelope.shaped|tonal contrast|reference peaks|tonal peaks|rhythm\w*|stereo|piano|vocal\w*|guitar|cymbal|percuss\w*|singer|voice|sibilan\w*|bell.like|melod\w*)\b'):return False
    # Unordered A/B wording does not identify which recording changed.
    if has(t,r'^(?:in )?one\b|\bthe other\b|\bone (?:clip|version|recording)\b'):return False
    if a=='UN' and has(t,r'overlay|added |on top|layer|overlaid|superimpos'):return False
    if a=='QN' and has(t,r'replac|gives? way|loses? (?:its |their )?pitch'):return False
    if a=='SH' and has(t,r'comes? (and|back)|moment|intermittent|puls|flicker|now and then|on and off|time to time|flutter|every so often|in and out|brief|from time|throughout|over time'):return False
    if a=='none':return has(t,r'identical|same|match|unchanged|no (?:change|difference)')
    if a=='LP':
        return has(t,r'top|upper|high|treble|bright|sheen|sparkle|air\b') and has(t,r'low|bottom|body|bass|foundation|deeper') and has(t,r'stay|remain|still|keep|retain|much the same|unchanged|holds|preserv|as before|intact|similar|carries through')
    if a=='SH':
        return has(t,r'missing|gap|patch|thin|fades?|weaken|less present|drop|fall away|absen|cut out|los[set]|quieter|reduced|muted') and has(t,r'other|alongside|neighbor|nearby|either side|around|next to|in between|beside|adjacent|rest of|surround|side by side') and has(t,r'remain|still|stay|retain|intact|present|preserv|comes? through|carr(?:y|ies)|hold|as before|unchanged|keep|clear')
    if a=='UN':return has(t,r'pitch|ton[ae]|tony|ring|harmonic|note') and has(t,r'grain|nois|hiss|fuzz|rustl|rough|diffuse|airier|breath|rasp|fray|swish|sandy|spread.out|wash|airy') and has(t,r'replac|giv\w* way|in (?:its|their) place|los[est]|lost|less|instead|blur|turn|becom|trad|dissolv|shift|soften|fray|takes? on|take on|break')
    return has(t,r'grain|nois|hiss|grit|fuzz|rough|static|rustl|rasp|sandy|crackl') and has(t,r'layer|overlay|on top|overlaid|over the|added|adds?\b|addition|underneath|underlying|alongside|superimpos|accompan|extra') and has(t,r'follow|track|rise|ris(?:es|ing)|fall|swell|ebb|fad|grow|louder|quiet|var(?:ies|ying)|level|underneath|underlying|beside|on top of|over the original|over the existing|with the (?:original|main|underlying|sound)')

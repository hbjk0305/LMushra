from claim_terms import CODES,QUAL,SIGN
from language import concerns,clause_edit
import re
FORM=re.compile(r'\b(audib\w*|inaudib\w*|hear|heard|listeners?|unmistakable|seconds?|milliseconds?|onset|dropouts?|vocal(?:s|ist|ists)?|instrument(?:s|al)?|performer|bassline|bass drum|cymbals?|singing|melody|sung|spoken|speech|voice|piano|guitar|singer|piano|drums?|clipping|mushra|snr|decibels?|khz|hz|passband edge|waveform snr)\b|\d',re.I)
def admissible(text):
 return bool(text and 5<=len(text.split())<=75 and not FORM.search(text) and not concerns(text))
def direction_guard(row,text):
 a=row['a']; t=text.casefold()
 if a=='LP' and re.search(r'boost|amplif|emphasi[sz]|brighten|high[ -]shelf|stronger|lifted|accentuat',t):return False
 if a=='SH' and re.search(r'restor|replenish|refill|filled|fills|repair|add(?:ed|ing)? energy|bridge[ds]? (?:the )?gaps?',t):return False
 return True
def supported(row,sig,text):
 # A single grammatical substitution can mention both noise and tones.
 # A second additive operation needs independent evidence; exclude conjunctions
 # and explicit layering/retention verbs from this disambiguation.
 if (row['a']=='UN' and sig.get('primary')=='tone_replaced' and sig.get('secondary')=='noise_added'
     and re.search(r'\b(?:replac\w*|tak(?:e[sn]?|ing) the place of|substitut\w*|gives? way to|in place of)\b',text,re.I)
     and not re.search(r'[;.!?].+\w|\b(?:and|while|but|also|add\w*|extra|layer\w*|background|remain\w*|retain\w*|preserv\w*)\b',text,re.I)):
  sig=dict(sig,secondary='none')
 a=row['a'];f=row['facts'];specific={'LP':{'upper_loss'},'SH':{'band_gaps'},'UN':{'tone_replaced'},'QN':{'noise_added','local_noise_shape'}}[a].copy()
 if a=='SH' and 'Aggregate top band energy is lower.' in f:specific.add('upper_loss')
 if a=='UN' and any('lower mean contrast' in s for s in f):specific.add('tone_less')
 extra={'low_band_preserved'} if any(s.startswith('Aggregate low band energy changes by less') for s in f) else set()
 claims={sig.get('primary'),sig.get('secondary')}-{'none'}
 return sig.get('risk')=='none' and bool(claims & specific) and claims<=specific|extra
def check_batch(stage,rows,texts,model,pack,loads):
 ans=[('surface-check-v2','reject')]*len(rows)
 idx=[j for j,t in enumerate(texts) if admissible(t) and direction_guard(rows[j],t)]
 # Interpret individual sentences as well as the whole passage. This prevents
 # a true first sentence from masking an unsupported second observation.
 sub=[];owners=[]
 for j in idx:
  parts=re.split(r'(?<=[.!?])\s+',texts[j].strip())
  if len(parts)>1:
   for t in parts:
    sub.append((rows[j]['id'],SIGN,dict(caption=t),'claim',0));owners.append(j)
 bad=set()
 for jj,(j,(rid,value)) in enumerate(zip(owners,model(stage+'-sentences',sub))):
  sig=loads(value) if value else {}
  if not supported(rows[j],sig,sub[jj][2]['caption']):bad.add(j);ans[j]=(rid,'reject')
 idx=[j for j in idx if j not in bad]
 items=model(stage+'-read',[(rows[j]['id'],SIGN,dict(caption=texts[j]),'claim',0) for j in idx])
 ok=[]
 for j,(rid,value) in zip(idx,items):
  sig=loads(value) if value else {};ans[j]=(rid,'reject')
  if supported(rows[j],sig,texts[j]):ok.append((j,rid))
 return ans,ok


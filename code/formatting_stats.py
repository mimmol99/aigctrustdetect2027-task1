"""How often each formatting cue occurs in each class of the official training file (table in the technical report)."""
import json,re
from collections import Counter
from pathlib import Path
C={k:Counter() for k in 'HGR'}
for x in json.load(open(Path(__file__).resolve().parent.parent / 'data/task1/train.json')):
    for c,k in (('H','human_written_text'),('G','llm_generated_text'),('R','llm_refined_text')):
        t=re.sub(r'\s+',' ',x[k]).strip(); d=C[c]; d['n']+=1
        d['bold']+= '**' in t; d['any markdown mark']+= bool(re.search(r'[*#`_|~]',t)); d['bullet']+=bool(re.search(r'(?<!\S)[-•]+(?!\S)',t))
        d['ends with punctuation']+=bool(re.search(r'[.。!！?？؟…:;,،，"\'”’»)\]]$',t)); d['ends with full stop']+=bool(re.search(r'[.。]$',t))
for c in C: print(c,{k:round(100*v/C[c]['n'],1) for k,v in C[c].items() if k!='n'})

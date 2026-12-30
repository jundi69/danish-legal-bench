# Six models against the mean of three stored passes of the untuned 9B, whole decisions (or series) redrawn. Totals only.
import json,glob,numpy as np
R=''  # run from the repository root
it=[json.loads(l) for l in open(R+'items/auto_skat_v4_test_law.jsonl',encoding='utf8') if l.strip()]
key=np.array([x['options'][x['answer']]=='Ja' for x in it]); unit=[x.get('series') or x['source_eli'] for x in it]
groups={}
for i,u in enumerate(unit): groups.setdefault(u,[]).append(i)
G=[np.array(g) for g in groups.values()]
rng=np.random.default_rng(0); D=[np.concatenate([G[k] for k in rng.integers(0,len(G),len(G))]) for _ in range(2000)]
def load(f):
    a={}
    for l in open(f,encoding='utf8'):
        r=json.loads(l)
        if r['id'] not in a or a[r['id']].get('error'): a[r['id']]=r
    assert all(x['id'] in a for x in it),f
    return np.array([a[x['id']].get('answer')==x['options'][x['answer']] for x in it],float),a
def bal(c,i): k=key[i]; return (c[i][k].mean()+c[i][~k].mean())/2
A=np.arange(len(it)); ci=lambda v:'[%.1f, %.1f]'%tuple(100*np.percentile(v,[2.5,97.5]))
base=np.mean([load(R+f'results/v4-test-c-s{s}/qwen3.5-9b-untuned.jsonl')[0] for s in (1,2,3)],0)
print(len(it),'questions',len(G),'units',int(key.sum()),'Ja')
bb=np.array([bal(base,d) for d in D]); print('9B untuned, mean of 3: balanced %.1f %s right %.1f%% Ja %.1f Nej %.1f'%(100*bal(base,A),ci(bb),100*base.mean(),100*base[key].mean(),100*base[~key].mean()))
for f in sorted(glob.glob(R+'results/test278-2026-12-30/*.jsonl')):
    c,a=load(f); v=np.array([bal(c,d) for d in D]); rows=list(a.values())
    print('%-28s balanced %.1f %s | right %d (%.1f%%) | Ja %.1f Nej %.1f | said Ja %d | minus 9B %+.1f %s | providers %s | $%.2f | median out tokens %d'%(rows[0]['model'],100*bal(c,A),ci(v),c.sum(),100*c.mean(),100*c[key].mean(),100*c[~key].mean(),sum(r.get('answer')=='Ja' for r in rows),100*(bal(c,A)-bal(base,A)),ci(v-bb),len({r.get('provider') for r in rows}),sum(r.get('cost') or 0 for r in rows),np.median([r['usage']['completion_tokens'] for r in rows])))

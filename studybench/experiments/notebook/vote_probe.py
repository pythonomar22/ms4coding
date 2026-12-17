"""Probe: rank by likeness to practice questions and let the nearest ones vote for their own evidence lines."""
import collections, json, math, random, statistics as st, sys
from ...notebook import Notebook, tokens, K1, B

def bm25_index(texts):
    docs=[tokens(t) for t in texts]; lengths=[len(d) for d in docs]; mean=st.fmean(lengths)
    post=collections.defaultdict(list)
    for i,d in enumerate(docs):
        for t,c in collections.Counter(d).items(): post[t].append((i,c))
    def scored(query, skip=()):
        s=collections.defaultdict(float)
        for t in set(tokens(query)):
            hits=post.get(t)
            if not hits: continue
            w=math.log(1+(len(docs)-len(hits)+0.5)/(len(hits)+0.5))
            for i,c in hits: s[i]+=w*c*(K1+1)/(c+K1*(1-B+B*lengths[i]/mean))
        return sorted(((v,i) for i,v in s.items() if i not in skip), reverse=True)
    return scored

def covered(ev, shown):
    n=0
    for path,lo,hi in ev:
        lines=set(range(lo,hi+1)); seen=set()
        for p,a,b in shown:
            if p==path: seen|=lines & set(range(a,b+1))
        n+=2*len(seen)>=len(lines)
    return n/len(ev)

def size(nb_lines, path, lo, hi):
    return sum(min(len(l),300)+8 for l in nb_lines[path][lo-1:hi]) + len(path) + 40

for cb in ("commerce","openbot"):
    nb=Notebook.of(cb)
    lines=collections.defaultdict(list)
    for c in nb.chunks: lines[c["path"]].extend(c["lines"])
    qs=[json.loads(l) for l in open(f"runs/study/{cb}/questions.jsonl")]
    scored=bm25_index([q["question"] for q in qs])
    def vote_pages(query, K, power, n_pages, skip=(), room=7100, pad=0):
        near=scored(query, skip)[:K]
        line_score=collections.defaultdict(float)
        for s,i in near:
            for e in qs[i]["evidence"]:
                for ln in range(max(1,e["start"]-pad), e["end"]+pad+1): line_score[e["path"],ln]+=s**power
        # passages: the practice questions' own evidence spans, by the mean score of their lines
        cands={}
        for s,i in near:
            for e in qs[i]["evidence"]:
                k=(e["path"], max(1,e["start"]-pad), min(len(lines[e["path"]]), e["end"]+pad))
                if k[2]>=k[1]: cands[k]=sum(line_score[k[0],ln] for ln in range(k[1],k[2]+1))/(k[2]-k[1]+1)
        shown, pages, left = set(), [[]], room
        for (path,lo,hi),_ in sorted(cands.items(), key=lambda kv:-kv[1]):
            new=[ln for ln in range(lo,hi+1) if (path,ln) not in shown]
            if not new: continue
            lo2,hi2=min(new),max(new)
            cost=size(lines,path,lo2,hi2)
            if cost>left and pages[-1]:
                if len(pages)==n_pages: break
                pages.append([]); left=room
            left-=cost; pages[-1].append((path,lo2,hi2)); shown.update((path,ln) for ln in range(lo2,hi2+1))
        return pages
    dev=[json.loads(l) for d in ("a","b") for l in open(f"devsets/{d}/{cb}.jsonl")]
    rng=random.Random(0); sample=rng.sample([i for i,q in enumerate(qs) if q.get("round",1)>=3], 300)
    def evaluate(K, power, pad):
        out={}
        for label, items in (("practice, itself left out", [(qs[i]["question"], [(e["path"],e["start"],e["end"]) for e in qs[i]["evidence"]], (i,)) for i in sample]),
                             ("development", [(q["question"], [(e["path"],e["start_line"],e["end_line"]) for e in q["evidence"]], ()) for q in dev])):
            rows=[]
            for query, ev, skip in items:
                pages=vote_pages(query, K, power, 5, skip, pad=pad)
                rows.append([covered(ev, [s for p in pages[:n] for s in p]) for n in (1,2,3,5)])
            out[label]=[100*st.fmean(r[j] for r in rows) for j in range(4)]
        return out
    print("==", cb)
    for K,power,pad in ((5,1,0),(10,1,0),(20,1,0),(50,1,0),(20,2,0),(50,2,0),(20,1,3),(20,2,3)):
        r=evaluate(K,power,pad)
        print(f"  nearest {K:2d} questions vote, weight score^{power}, pad {pad}: " + " || ".join(f"{k}: " + " / ".join(f"{v:4.1f}" for v in vals) for k,vals in r.items()))

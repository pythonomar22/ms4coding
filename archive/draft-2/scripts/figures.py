"""Make the ICML figures as native vector drawings with embedded TeX fonts.

Coordinates are in printer's points at the intended publication size. No plot
needs to be scaled when placed in the paper. Only the loss curves use logs
outside the numerical supplement.
"""
from itertools import accumulate
import json
import math
import statistics

from tables import BUDGETS, EXAMS, PAPER, ROOT, SHORT_NAMES, SYSTEMS, TRAININGS

OUT = PAPER / "figures"
PALETTE = {
    "ink": "203749", "sea": "006F91", "clay": "A9480A", "pine": "087461",
    "dim": "4E6370", "rule": "8299A5", "grid": "C9D6DB", "wash": "D2EBF3",
    "sand": "F9E5D2", "mist": "E5EBF0",
}
SYSTEM_COLORS = ("ink", "clay", "sea")
MARKERS = ("circle", "square", "triangle")
DASHES = ("dash pattern=on 4pt off 2.4pt", "dash pattern=on 1pt off 2.2pt", "solid")


def pt(x, y):
    return f"({x:.2f},{y:.2f})"


def scale(lo, hi, start, end):
    return lambda v: start + (end-start) * (v-lo) / (hi-lo)


def sign(v):
    return f"${v:+.1f}$"


class Chart:
    def __init__(self, width, height):
        self.lines = [
            "% Rebuild with scripts/figures.py.",
            r"\begingroup",
            *[rf"\definecolor{{{k}}}{{HTML}}{{{v}}}" for k, v in PALETTE.items()],
            r"\begin{tikzpicture}[x=1pt,y=1pt,line join=round,line cap=round,inner sep=0pt,outer sep=0pt]",
            rf"\useasboundingbox (0,0) rectangle {pt(width,height)};",
        ]

    def save(self, name):
        lines = self.lines + [r"\end{tikzpicture}", r"\endgroup"]
        (OUT / f"fig_{name}.tex").write_text("\n".join(lines)+"\n")

    def text(self, x, y, label, *, where="center", color="ink", bold=False, size=8.2, rotation=0):
        font = rf"\sffamily\fontsize{{{size}}}{{{size+1.5}}}\selectfont" + (r"\bfseries" if bold else "")
        self.lines.append(rf"\node[anchor={where},text={color},rotate={rotation},font={{{font}}}] at "
                          rf"{pt(x,y)} {{{label}}};")

    def line(self, coords, color="grid", width=.55, style="solid"):
        path = " -- ".join(pt(x, y) for x, y in coords)
        self.lines.append(rf"\draw[draw={color},line width={width}pt,{style}] {path};")

    def rect(self, x1, y1, x2, y2, *, fill="white", edge="none", style="solid", width=.6):
        self.lines.append(rf"\draw[fill={fill},draw={edge},line width={width}pt,{style}] "
                          rf"{pt(x1,y1)} rectangle {pt(x2,y2)};")

    def mark(self, x, y, color, shape="circle", r=2.8, edge="white"):
        if shape == "circle":
            path = f"{pt(x,y)} circle[radius={r}pt]"
        elif shape == "square":
            d = .88*r
            path = f"{pt(x-d,y-d)} rectangle {pt(x+d,y+d)}"
        else:
            offsets = {"triangle": [(0,1.23), (-1.17,-.86), (1.17,-.86)],
                       "diamond": [(0,1.23), (-1.17,0), (0,-1.23), (1.17,0)]}
            path = " -- ".join(pt(x+dx*r,y+dy*r) for dx, dy in offsets[shape]) + " -- cycle"
        self.lines.append(rf"\draw[fill={color},draw={edge},line width=.6pt] {path};")

    def interval(self, X, y, estimate, color, marker="circle", radius=2.9):
        mean, lo, hi = estimate
        self.line([(X(lo), y), (X(hi), y)], color, 1.3)
        for x in (lo, hi):
            self.line([(X(x), y-1.95), (X(x), y+1.95)], color, .75)
        self.mark(X(mean), y, color, marker, r=radius)

    def vertical_grid(self, X, ticks, bottom, top):
        for v in ticks:
            self.line([(X(v),bottom), (X(v),top)], "dim" if not v else "grid", .8 if not v else .55)
            self.text(X(v), bottom-8, "0" if not v else f"${v:+g}$", color="dim", size=8)


def opening(released):
    c = Chart(232, 108)
    X = scale(-15, 20, 63, 201)
    c.vertical_grid(X, (-15, -10, -5, 0, 5, 10, 15, 20), 26, 106)
    for y, policy, label in zip((97, 79, 61), BUDGETS, ("Closed book", "5 calls", "20 calls")):
        effect = released["effects"][f"adapter/ordinary/{policy}/score"]
        c.text(1, y, label, where="west")
        c.interval(X, y, effect, "ink", radius=3.1)
        c.text(231, y, sign(effect[0]), where="east")
    c.line([(1,49), (231,49)], "rule")
    c.text(1, 36, "Expertise", bold=True, where="west", color="sea")
    effect = released["menus"]["default"]["gap"]
    c.interval(X, 36, effect, "sea", "diamond", radius=3.6)
    c.text(231, 36, sign(effect[0]), color="sea", bold=True, where="east")
    c.text(132, 4.2, "Adapter minus base model (points)", size=8.2)
    c.save("opening")


def method():
    c = Chart(484, 119)

    def block(x0, x1, y, value, kind="input"):
        fill, edge, text = {
            "input": ("white", "rule", "ink"), "train": ("sea", "sea", "white"),
            "unused": ("white", "clay", "clay"),
        }[kind]
        style = "dash pattern=on 3pt off 2pt" if kind == "unused" else "solid"
        c.rect(x0, y-9, x1, y+9, fill=fill, edge=edge, width=.75, style=style)
        c.text(.5*(x0+x1), y, value, size=8.15, color=text)

    def track(y, entries):
        x = 117
        for stop, val, kind in entries:
            block(x, stop, y, val, kind)
            x = stop + 3

    c.text(1, 112, "Training examples", bold=True, where="west", size=8.7)
    for x, color, label, style in ((150, "rule", "Context", "solid"),
                                   (247, "sea", "Supervised tokens", "solid"),
                                   (374, "clay", "Omitted after grading", "dashed")):
        c.rect(x,108.2,x+12,116.2,fill="sea" if color == "sea" else "white",edge=color,style=style,width=.8)
        c.text(x+17,112,label,where="west",size=8.0)
    c.line([(1,102), (483,102)], "grid", .65)
    c.text(1, 88, "1", bold=True, color="sea", where="west",size=9.2)
    c.text(14, 88, "Closed book", bold=True, where="west")
    c.text(14, 65, "With tools", bold=True, where="west")
    track(88, [(179,"Question","input"), (269,"Source locations","train"),
               (344,"Facts","train"), (483,"Checked solution","train")])
    track(65, [(179,"Question","input"), (269,"First reads","train"),
               (344,"Code","input"), (483,"Checked solution","train")])
    c.line([(1,49), (483,49)],"grid",.65)
    c.text(1,34,"2",bold=True, color="sea", where="west",size=9.2)
    c.text(14,34,"Further searches",bold=True,where="west")
    c.text(14,11,"Final turn",bold=True,where="west")
    track(34, [(179,"Question","input"), (269,"Student reads","input"), (308,"Code","input"),
               (373,"Search","train"), (413,"Code","input"), (483,"Search","train")])
    track(11, [(179,"Question","input"), (344,"All searches and returned code","input"),
               (425,"Reasoning prefix","train"), (483,"Answer","unused")])
    c.save("method")


def effects(data):
    c = Chart(484, 145)
    four = data["four"]
    rows = [(repo, label, 118-15*i) for i, (repo, label) in enumerate(EXAMS)]
    rows += [("four", "Pooled", 52), ("released", "StudyBench", 35)]
    for key, label, y in rows:
        c.text(1, y, label, where="west", bold=key in ("four", "released"), size=8.25)
    c.line([(1,62), (482,62)], "rule", .55)
    for j, (policy, label) in enumerate(zip(BUDGETS, ("Closed book", "5 calls", "20 calls"))):
        left = 62 + 143*j
        X = scale(-20,25,left,left+128)
        c.text(left+64,138,label, bold=True, size=8.7)
        c.vertical_grid(X, (-20, -10, 0, 10, 20), 26, 127)
        for key, _, y in rows:
            if key in data:
                v = data[key]["effects"][f"adapter/ordinary/{policy}/score"]
                c.interval(X,y,v, "sea" if key=="four" else "clay", "diamond" if key=="four" else "square", 3.3)
            else:
                v = four["repositories"][key]["gaps"]["base"][policy]
                c.interval(X,y,v,"ink")
    c.text(269,4.6,"Adapter minus base model (rubric points)",size=8.3)
    c.save("effects")


def budget(controls):
    c = Chart(484, 132)
    Y = scale(-7,14,30,111)
    c.text(6,70.5,"Score difference",rotation=90)
    for j,(name, label) in enumerate((("ordinary","Standard tools"), ("source","Source index"),
                                       ("expanded","Expanded index"))):
        start = 34+j*154
        X = scale(0,3,start+13,start+118)
        c.text(start+65,125,label,bold=True,size=8.7)
        for v in (-5,0,5,10):
            c.line([(start,Y(v)), (start+131,Y(v))], "dim" if not v else "grid", .8 if not v else .55)
            if j == 0:
                c.text(start-5,Y(v),f"${v:+g}$" if v else "0",where="east",color="dim",size=8)
        for i,limit in enumerate(("10000", "20000", "40000", "80000")):
            d = (controls["mixtures"][limit] if j==0 else controls["indexed_mixtures"][limit][name])
            mean,lo,hi = d["gap"]
            x=X(i)
            c.text(x,20,f"{int(limit)//1000}k",color="dim",size=8)
            color, marker = ("ink", "sea", "clay")[j], MARKERS[j]
            c.line([(x,Y(lo)),(x,Y(hi))],color,1.25)
            for v in [lo,hi]:
                c.line([(x-2.2,Y(v)),(x+2.2,Y(v))],color,.8)
            c.mark(x,Y(mean),color,marker,r=3.2)
    c.text(253,5,"Mean allowance (weighted tokens per answer)",size=8.25)
    c.save("budget")


def matched_score(controls):
    """Display the fitted probability of each call limit at half credit."""
    c = Chart(484, 138)
    values = controls["cost_at_score"]["50"]
    colors = ("wash", "sea", "ink")
    for x, color, name in zip((144,235,305), colors, ("Closed book", "5 calls", "20 calls")):
        c.rect(x,128,x+11,135,fill=color,edge="rule" if color=="wash" else color)
        c.text(x+15,131.5,name,where="west")
    for j, (repo, label) in enumerate(EXAMS[:2]):
        x = 4 + j*247
        c.text(x,116,label,where="west",bold=True,size=8.75)
        c.line([(x,108),(x+228,108)],"rule")
        for i, (s, name) in enumerate((("ordinary","Standard"), ("source","Source"), ("expanded","Expanded"))):
            y = 93 - i*35
            c.text(x,y-6.5,name,where="west",size=8.1)
            for n, (key, title) in enumerate((("base","Base"),("adapter","Adapter"))):
                plan = values[s]["allocations"][key][repo]
                k5, k20 = plan.get("k5",0.), plan.get("k20",0.)
                shares = [1-k5-k20, k5, k20]
                start = x+78
                center = y - 13*n
                c.text(x+72,center,title,where="east",size=8.1)
                for h, (frac, color) in enumerate(zip(shares, colors)):
                    stop = start + frac*150
                    if frac>1e-10:
                        c.rect(start,center-5.55,stop,center+5.55,fill=color)
                        if frac >= .18:
                            c.text((start+stop)/2,center,rf"{100*frac:.1f}\%",
                                   color="ink" if h==0 else "white",size=8.)
                        start = stop
                assert math.isclose(start, x+228, abs_tol=1e-5)
    c.save("allocations")


def overview(four):
    """Observed score vs. cost and change in expertise on adding the direct policy."""
    c = Chart(484,156)
    X = lambda x: scale(math.log(2400),math.log(130000),31,247)(math.log(x))
    Y = scale(16,89,47,147)
    c.text(5,97,"Rubric points",rotation=90)
    for v in (20,40,60,80):
        c.text(24,Y(v),v,where="east",color="dim",size=8)
        c.line([(31,Y(v)), (247,Y(v))])
    for v in (3000,10000,30000,100000):
        c.line([(X(v),47),(X(v),147)])
        c.text(X(v),38,f"{v//1000}k",color="dim",size=8)
    c.text(139,23,"Weighted tokens per answer (log scale)")
    for i, (m, (_, name)) in enumerate(zip(SHORT_NAMES, SYSTEMS)):
        color = SYSTEM_COLORS[i]
        points = [four["cells"][f"{m}/ordinary/{p}"] for p in BUDGETS]
        path = []
        best = -1
        for v in sorted(points, key=lambda v:v["cost"]):
            if v["score"]>best:
                path.append((X(v["cost"]),Y(v["score"])))
                best = v["score"]
        c.line(path,color,1.4,DASHES[i])
        for marker, entry in zip(MARKERS, points):
            c.mark(X(entry["cost"]), Y(entry["score"]),color,marker,3.2)
        if m=="adapter":
            x0=X(points[0]["cost"])
            c.text(x0+1,Y(points[0]["score"])+11,f"{points[0]['cost']:,.0f}",
                   where="west",bold=True,color=color, size=7.9)
        x0 = (28, 96, 182)[i]
        c.line([(x0,5),(x0+17,5)],color,1.5,DASHES[i])
        c.text(x0+21,5,name,where="west",size=8.0)
    c.line([(261,22),(261,149)],"grid")
    X = scale(0,33,327,473)
    for v in (0,10,20,30):
        c.line([(X(v),47),(X(v),147)])
        c.text(X(v),38,v,color="dim",size=8)
    c.text(400,23,"Expertise points")
    for i,(m,(_,label)) in enumerate(zip(SHORT_NAMES,SYSTEMS)):
        y=131-33*i
        color=SYSTEM_COLORS[i]
        both, tools = (four["menus"][k][m][0] for k in ("default","tools"))
        c.text(319,y,label,where="east",color=color,bold=True)
        c.rect(X(0),y-6,X(tools),y+6,fill=color)
        if both-tools>.01:
            c.rect(X(tools),y-6,X(both),y+6,fill="wash",edge=color,width=.6)
            c.text((X(tools)+X(both))/2,y+13,f"+{both-tools:.1f} closed book",color=color,size=8.0)
            c.text((X(0)+X(tools))/2,y,f"{tools:.1f}",color="white",size=7.9,bold=True)
        c.text(X(both)+4,y,f"{both:.1f}",where="west",bold=True,color=color)
    for x, marker, label in zip((282,368,429),MARKERS,("Closed book", "5 calls", "20 calls")):
        c.mark(x,5,"dim",marker,3)
        c.text(x+8,5,label,where="west",size=8)
    c.save("overview")


def area(four):
    c = Chart(484, 142)
    Y = scale(0,88,33,117)
    c.text(5,75,"Best affordable score",rotation=90,size=8.1)
    for i,(m,(_,name)) in enumerate(zip(SHORT_NAMES,SYSTEMS)):
        d = four["repositories"]["commerce"]["models"][m]
        points=sorted((d["cost"][p],d[p][0]) for p in BUDGETS)
        color=SYSTEM_COLORS[i]
        start=33+i*155
        X=scale(0,1,start,start+134)
        for v in (0,20,40,60,80):
            c.line([(X(0),Y(v)),(X(1),Y(v))])
            if not i:
                c.text(start-5,Y(v),v,where="east",color="dim",size=8)
        for v in (0,.5,1):
            c.line([(X(v),Y(0)),(X(v),Y(88))])
            c.text(X(v),23,f"{v:g}",color="dim",size=8)
        c.text(X(.5),133,name,bold=True,size=8.85,color=color)
        path = [(X(0),Y(0))]
        last=best=total=0.
        for cost,score in points + [(float("inf"),0)]:
            z=max(0.,1-3000/cost)
            if best>0 and z>last:
                c.rect(X(last),Y(0),X(z),Y(best),fill=("mist","sand","wash")[i])
            path.append((X(z),Y(best)))
            total+=best*(z-last)
            last=z
            best=max(best,score)
            path.append((X(z),Y(best)))
        assert math.isclose(d["E3"][0],total)
        c.line(path,color,1.25)
        c.text(X(.08),Y(69),rf"$E_3={total:.1f}$",where="west",color=color,size=8.75)
    c.text(255,6,"Cumulative weight below each cost threshold")
    c.save("area")


def losses():
    c = Chart(484,139)
    Y = lambda y: scale(math.log(.04),math.log(1.65),32,114)(math.log(y))
    c.text(5,75,"Loss per token",rotation=90)
    for j,((repo,first,second),(_,name)) in enumerate(zip(TRAININGS,EXAMS)):
        groups=[]
        offset=0.
        for run in [first,second]:
            path = ROOT / "runs/train" / run / repo / "metrics.jsonl"
            with path.open() as f:
                rows = [json.loads(line) for line in f]
            xs = list(accumulate((r["tokens"]/1e6 for r in rows), initial=offset))[1:]
            ys = [r["loss"] for r in rows]
            ys = [statistics.mean(ys[max(0,i-14):i+1]) for i in range(len(ys))]
            assert min(ys) >= .04 and max(ys) <= 1.65
            groups.append(list(zip(xs,ys)))
            offset=xs[-1]
        start=37+j*114
        stop=start+100
        X=scale(0,offset*1.02,start,stop)
        for v in (.05,.1,.2,.5,1):
            c.line([(start,Y(v)), (stop,Y(v))])
            if not j:
                c.text(start-4.5,Y(v),f"{v:g}",where="east",size=8,color="dim")
        tick=(50,100,50,100)[j]
        for x in range(0,round(offset)+1,tick):
            c.text(X(x),23,str(x),color="dim",size=8)
        c.text(start+50,131,name,bold=True,size=8.75)
        boundary=X(groups[0][-1][0])
        c.line([(boundary,32),(boundary,114)],"dim",.75,"dashed")
        for color, measurements in zip(("sea","clay"),groups):
            # Limit the number of coordinates in one path for small TeX installations.
            for i in range(0,len(measurements)-1,160):
                c.line([(X(x),Y(y)) for x,y in measurements[i:i+161]],color,.82)
    c.text(255,5.5,"Cumulative training tokens (millions)")
    c.save("loss")


def anchor_sensitivity(data):
    """Trace the exact dependence on the minimum budget between recorded means."""
    c = Chart(484, 154)
    Y = scale(-16, 29, 34, 131)
    c.text(5,83,"Expertise difference (points)",rotation=90,size=8.2)
    for i,(key,name) in enumerate((("four","Four repositories"),("released","StudyBench"),("controls","Controls"))):
        series = data[key]
        start=37+i*154
        X=lambda v: scale(3,5,start,start+129)(math.log10(v))

        def value(repo, model, minimum):
            m = repo["models"][model]
            points = sorted((m["cost"][p],m[p][0]) for p in BUDGETS)
            best=total=0.
            for cost,score in points:
                total += max(0.,score-best)*min(1.,minimum/cost)
                best = max(score,best)
            return total

        def difference(minimum):
            return statistics.mean(value(r,"adapter",minimum)-value(r,"base",minimum)
                                   for r in series["repositories"].values())

        grid = [1000*10**(j/60) for j in range(121)]
        for r in series["repositories"].values():
            for m in ("base","adapter"):
                grid.extend(v for v in r["models"][m]["cost"].values() if 1000<v<100000)
        for v in (-10,0,10,20):
            c.line([(start,Y(v)),(start+129,Y(v))],"dim" if v==0 else "grid",.8 if v==0 else .55)
            if not i:
                c.text(start-5,Y(v),f"${v:+g}$" if v else "0",where="east",size=8,color="dim")
        for v in (1000,3000,10000,30000,100000):
            if v==3000:
                c.line([(X(v),34),(X(v),131)],"rule",.7,"dashed")
            c.text(X(v),23,f"{v//1000}k",size=8,color="dim")
        c.text(start+64.5,146,name,bold=True,size=8.75)
        c.line([(X(v),Y(difference(v))) for v in sorted(grid)],"sea",1.35)
        for anchor,vals in series["anchors"].items():
            mean,lo,hi = vals["gap"]
            x = X(int(anchor))
            assert math.isclose(mean,difference(int(anchor)),abs_tol=1e-8)
            c.line([(x,Y(lo)),(x,Y(hi))],"ink",1.05)
            for z in lo,hi:
                assert -16<=z<=29
                c.line([(x-2,Y(z)),(x+2,Y(z))],"ink",.8)
            c.mark(x,Y(mean),"ink",r=2.6)
    c.text(255,5,"Minimum budget (weighted tokens, log scale)")
    c.save("anchor")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = json.loads((PAPER / "analysis/results.json").read_text())
    opening(data["released"])
    method()
    overview(data["four"])
    effects(data)
    budget(data["controls"])
    matched_score(data["controls"])
    area(data["four"])
    losses()
    anchor_sensitivity(data)

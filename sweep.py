"""Reproduce the factorial sensitivity experiment and figures.
Run: python3 sweep.py (matplotlib is needed only for drawing).
"""
import csv
import itertools
import math
import random
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
CLASSES = ("lan", "backup", "fcoe", "mgmt", "voice")
LIMITS = (10, 20, 10, 8, 5)
FREE = (0, 1, 3, 4)
SEEDS = (0, 1, 2)
LOADS = tuple(range(30, 81, 5))
CAPACITIES = (800, 900, 1000, 1100, 1200)
PROFILES = {"P1": (25, 25, 25, 10, 15), "P2": (330, 280, 260, 150, 180)}
STATIC = (1, 1, 1, 0, 0)
ALTERNATING = (0, 1, 1, 0, 1)

def scaled_rates(total, weights):
    denominator = sum(weights)
    rates = [total * w // denominator for w in weights]
    order = sorted(range(5), key=lambda k: (-(total * weights[k] % denominator), k))
    for k in order[:total - sum(rates)]:
        rates[k] += 1
    assert sum(rates) == total
    return tuple(rates)

def gene(bits):
    a, b, c, d = bits
    return (a, b, 1, c, d)

def run_case(rates, mu2, mu3):
    cap = .8
    def score(x):
        a = sum(r*v for r,v in zip(rates, x))
        b = sum(rates) - a
        violation = max(0,a-cap*mu2)+max(0,b-cap*mu3)
        if violation > 1e-8:
            return (1, violation)
        d = (1000/(mu3-b), 1000/(mu2-a))
        violation = sum(max(0,d[v]-lim) for v,lim in zip(x,LIMITS))
        if violation > 1e-8:
            return (1, violation)
        return (0, (a*d[1]+b*d[0])/(a+b))
    # Memoization does not change the genetic algorithm or its fitness.
    fitness = {}
    def evaluate(x):
        if x not in fitness:
            fitness[x] = score(x)
        return fitness[x]
    def ga(seed):
        rng = random.Random(seed)
        pop = [gene([rng.randrange(2) for _ in FREE]) for _ in range(100)]
        for _ in range(200):
            nxt = sorted(pop, key=evaluate)[:2]
            while len(nxt)<100:
                a,b = [min(rng.sample(pop,3), key=evaluate) for _ in range(2)]
                cut = rng.randrange(1,5)
                child = list(a[:cut]+b[cut:] if rng.random()<.8 else a)
                for i in FREE:
                    if rng.random()<.01:
                        child[i] ^= 1
                nxt.append(tuple(child))
            pop = nxt
        return evaluate(min(pop,key=evaluate))
    greedy=[0,0,1,0,0]
    totals=[0,rates[2]]
    for i in sorted(FREE,key=lambda i:-rates[i]):
        v=min((0,1),key=lambda v:(totals[v]+rates[i])/(mu3,mu2)[v])
        greedy[i]=v
        totals[v]+=rates[i]
    exact = min(score(gene(x)) for x in itertools.product((0,1),repeat=4))
    results=[ga(seed) for seed in SEEDS]
    assert all(r[0]==exact[0] and math.isclose(r[1],exact[1],abs_tol=1e-9) for r in results)
    def delay(s):
        return s[1] if s[0]==0 else None
    return [delay(score(STATIC)),delay(score(ALTERNATING)),delay(score(tuple(greedy))),delay(results[0]),delay(exact)], results

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10.5, "axes.labelsize":11, "axes.spines.top":False, "axes.spines.right":False})
    chosen=[r for r in rows if r["profile"]=="P2" and r["mu_l2_pps"]==900]
    fig,ax=plt.subplots(figsize=(4.5,3.35), constrained_layout=True)
    for k,label,marker,color,style in [
        ("static_ms","Статическое","x","#999999","--"),
        ("alternating_ms","Чередующееся","s","#a6611a","--"),
        ("greedy_ms","Жадное","^","#2369a1","-"),
        ("ga_ms","Генетический алгоритм","o","#14865a","-"),
        ("exact_ms","Полный перебор","x","#202020",":")]:
        ax.plot(LOADS,[r[k] if r[k] is not None else np.nan for r in chosen], label=label,marker=marker,color=color,ls=style,lw=1.5,ms=5)
    ax.set(xlabel="Суммарная нагрузка, %", ylabel="Средневзвешенная\nзадержка, мс", xticks=LOADS)
    ax.grid(alpha=.22)
    ax.legend(loc="upper left",fontsize=8,frameon=False)
    fig.savefig(ROOT/"images/delay_sweep.png",dpi=220); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(8.5,5.3),constrained_layout=True)
    gains=[100*(r["greedy_ms"]-r["ga_ms"])/r["greedy_ms"] for r in rows if r["greedy_ms"] is not None and r["ga_ms"] is not None]
    top=max(gains+[1.0])
    cmap=plt.get_cmap("YlGn").copy(); cmap.set_bad("#e0e0e0")
    for profile,ax in zip(PROFILES,axes):
        grid=np.full((len(CAPACITIES),len(LOADS)),np.nan)
        for i,mu in enumerate(CAPACITIES):
            for j,load in enumerate(LOADS):
                r=next(r for r in rows if r["profile"]==profile and r["mu_l2_pps"]==mu and r["load_pct"]==load)
                if r["greedy_ms"] is not None and r["ga_ms"] is not None:
                    v=100*(r["greedy_ms"]-r["ga_ms"])/r["greedy_ms"]
                    grid[i,j]=v
                    txt=f"{v:.1f}".replace(".",",")
                else:
                    txt="Г" if r["ga_ms"] is not None else "—"
                ax.text(j,i,txt,ha="center",va="center",fontsize=8.5,color="#ffffff" if not np.isnan(grid[i,j]) and grid[i,j]>top*.65 else "#111111")
        im=ax.imshow(grid,cmap=cmap,vmin=0,vmax=top,aspect="auto")
        ax.set(yticks=range(len(CAPACITIES)),yticklabels=[f"{mu}/{2000-mu}" for mu in CAPACITIES],xticks=range(len(LOADS)),xticklabels=LOADS,title=f"Профиль {profile[-1]}",ylabel="Скорости путей, пакет/с")
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("Суммарная нагрузка, %")
    fig.colorbar(im,ax=axes,label="Снижение задержки, %",shrink=.9)
    fig.savefig(ROOT/"images/gain_sweep.png",dpi=220);plt.close(fig)

def main():
    dataset, rows, per_seed = [], [], []
    for profile,weights in PROFILES.items():
        for mu2 in CAPACITIES:
            for load in LOADS:
                mu3=2000-mu2
                rates=scaled_rates(20*load,weights)
                base={"profile":profile,"load_pct":load,"mu_l2_pps":mu2,"mu_l3_pps":mu3,"max_utilization":.8}
                data={**base,**dict(zip((c+"_pps" for c in CLASSES),rates)),**dict(zip((c+"_max_ms" for c in CLASSES),LIMITS))}
                dataset.append(data)
                scores,runs=run_case(rates,mu2,mu3)
                rows.append({**base,**dict(zip(("static_ms","alternating_ms","greedy_ms","ga_ms","exact_ms"),scores))})
                for seed,score in zip(SEEDS,runs):
                    per_seed.append({**base,"seed":seed,"feasible":int(score[0]==0),"delay_ms":score[1] if score[0]==0 else None})
    write_csv(ROOT/"data/sensitivity_scenarios.csv",dataset)
    write_csv(ROOT/"data/sensitivity_results.csv",rows)
    write_csv(ROOT/"data/sensitivity_runs.csv",per_seed)
    common=[r for r in rows if r["greedy_ms"] is not None and r["ga_ms"] is not None]
    gain=[100*(r["greedy_ms"]-r["ga_ms"])/r["greedy_ms"] for r in common]
    better=[v for v in gain if v>1e-8]
    print("scenarios",len(rows),"runs",len(per_seed),"GA feasible",sum(r["ga_ms"] is not None for r in rows),"greedy feasible",sum(r["greedy_ms"] is not None for r in rows),"both",len(common),"better",len(better),"ties",len(common)-len(better),"GA only",sum(r["ga_ms"] is not None and r["greedy_ms"] is None for r in rows),"neither",sum(r["ga_ms"] is None for r in rows),"max_pct",max(gain),"median_positive_pct",median(better) if better else 0,flush=True)
    for r in common:
        if math.isclose(100*(r["greedy_ms"]-r["ga_ms"])/r["greedy_ms"],max(gain)): print("max_case",r,flush=True)
    draw(rows)

if __name__=="__main__":
    main()

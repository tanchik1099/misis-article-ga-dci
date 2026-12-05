"""Synthetic M/M/1 experiment; no measured network data."""
import itertools
import random
import math

LIMITS = (10, 20, 10, 8, 5)
FREE = (0, 1, 3, 4)

def experiment(load):
    rates = [load * 2000 * p for p in (.25, .25, .25, .10, .15)]
    def score(x):
        a = sum(r*v for r,v in zip(rates,x))
        b = sum(rates)-a
        violation = max(0,a-800)+max(0,b-800)
        if violation > 1e-8:
            return (1, violation)
        d = (1000/(1000-b),1000/(1000-a))
        violation = sum(max(0,d[v]-lim) for v,lim in zip(x,LIMITS))
        if violation > 1e-8:
            return (1, violation)
        return (0,(a*d[1]+b*d[0])/(a+b))
    def gene(bits):
        a,b,c,d=bits
        return (a,b,1,c,d)
    exact=min(map(gene,itertools.product((0,1),repeat=4)),key=score)
    def ga(seed):
        rng=random.Random(seed)
        pop=[gene([rng.randrange(2) for _ in FREE]) for _ in range(100)]
        for _ in range(200):
            nxt=sorted(pop,key=score)[:2]
            while len(nxt)<100:
                a,b=[min(rng.sample(pop,3),key=score) for _ in range(2)]
                cut=rng.randrange(1,5)
                child=list(a[:cut]+b[cut:] if rng.random()<.8 else a)
                for i in FREE:
                    if rng.random()<.01: child[i]^=1
                nxt.append(tuple(child))
            pop=nxt
        return min(pop,key=score)
    greedy=[0,0,1,0,0]
    totals=[0,rates[2]]
    for i in sorted(FREE,key=lambda i:-rates[i]):
        v=min((0,1),key=lambda v:totals[v])
        greedy[i]=v
        totals[v]+=rates[i]
    results=[score(ga(seed)) for seed in range(10)]
    print(load, 'static',score((1,1,1,0,0)), 'alternating',score((0,1,1,0,1)), 'least loaded',score(greedy),'exact',score(exact),'GA',results)
    assert all(r[0]==0 and math.isclose(r[1],score(exact)[1]) for r in results)

if __name__ == '__main__':
    for load in (.30,.60,.75): experiment(load)

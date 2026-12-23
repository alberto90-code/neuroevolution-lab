"""Validation-only ablation of inherited weights and mutations for Adam MLPs.

Predeclared protocol: data seed 42, optimizer seeds 42/123/456/789/2026.
Target sin(3*x1)*cos(3*x2); 1200 train, 300 validation; no held-out rows.
Widths 8/16/32, 3 generations, 2000 updates per generation and width.
A: independent restarts. B: inherit elite weights, reset optimizer.
C: inherit elite weights, add Gaussian mutation (sigma=.05), reset optimizer.
D: uninterrupted Adam for 6000 steps per width (control for longer training).
Each group has 18000 updates per seed, same width-weighted operation budget.
Evaluate validation every 25 updates. Winner is lowest finite validation MSE.
Success criterion for mutation: median C <= 0.9*median B; report paired wins
and comparisons with A and D regardless of outcome. No tuning after results.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import platform
import time
from pathlib import Path
import numpy as np

SEEDS = (42, 123, 456, 789, 2026)
WIDTHS = (8, 16, 32)
MODES = ("restart", "inherit", "mutate", "continuous")
SOURCE_TRAIN_BLOB = "7aa7aaa991cb4e82960a0b000c086309e4481ba2"

def data():
    x = np.random.default_rng(42).uniform(-1, 1, (1500, 2))
    y = np.sin(3*x[:, :1])*np.cos(3*x[:, 1:2])
    return x[:1200], y[:1200], x[1200:], y[1200:]

def initial(seed, width, generation=0):
    rng = np.random.default_rng(seed + width + 1000*generation)
    return [rng.normal(0,.35,(2,width)), np.zeros((1,width)),
            rng.normal(0,.35,(width,1)), np.zeros((1,1))]

def clone(p):
    return [x.copy() for x in p]

def mutate(p, seed, width, generation, sigma=.05):
    rng = np.random.default_rng(np.random.SeedSequence([seed, width, generation, 2345]))
    return [x + rng.normal(0,sigma,x.shape) for x in p]

def mse(p, x, y):
    w,b,v,c = p
    return float(np.mean((np.tanh(x@w+b)@v+c-y)**2))

def train(start, rows, steps, interval=25, state=None):
    """Continue Adam from current weights and optimizer, or reset optimizer."""
    x,y,xv,yv = rows
    p=clone(start)
    if state is None:
        m=[np.zeros_like(z) for z in p]
        v=[np.zeros_like(z) for z in p]
        offset=0
    else:
        m,v,offset=state
        m,v=clone(m),clone(v)
    best=float("inf")
    best_p=None
    checked=0
    for i in range(1,steps+1):
        t=offset+i
        w,b,z,c=p
        h=np.tanh(x@w+b)
        pred=h@z+c
        d=2*(pred-y)/len(x)
        dh=(d@z.T)*(1-h*h)
        grads=[x.T@dh,dh.sum(axis=0,keepdims=True),h.T@d,d.sum(axis=0,keepdims=True)]
        for j,(param,g) in enumerate(zip(p,grads)):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            param-=.01*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        if i%interval==0:
            val=mse(p,xv,yv)
            checked+=1
            if np.isfinite(val) and val<best:
                best,best_p=val,clone(p)
    if best_p is None:
        raise FloatingPointError("No finite validation MSE at any checkpoint")
    return best,best_p,p,(m,v,offset+steps),checked

def run(seed, mode, steps=2000, widths=WIDTHS, generations=3, interval=25):
    if mode not in MODES or steps<interval or steps%interval or generations<1 or not widths:
        raise ValueError("Invalid mode or budget")
    rows=data()
    start_time=time.perf_counter()
    candidates=[]
    for width in widths:
        elite=None
        elite_score=float("inf")
        optimizer=None
        current=None
        for g in range(generations):
            if g==0 or mode=="restart":
                p=initial(seed,width,g)
                opt=None
            elif mode=="continuous":
                p=current
                opt=optimizer
            else:
                p=clone(elite) if mode=="inherit" else mutate(elite,seed,width,g)
                opt=None
            best,weights,current,optimizer,checks=train(p,rows,steps,interval,opt)
            if best<elite_score:
                elite_score,elite=best,weights
            candidates.append({"generation":g,"width":width,"parameters":4*width+1,
                 "validation_mse":best,"elite_mse":elite_score,"updates":steps,
                 "validation_checks":checks})
    winner=min(candidates,key=lambda r:r["validation_mse"])
    return {"seed":seed,"mode":mode,"winner":winner,"candidates":candidates,
        "updates":sum(r["updates"] for r in candidates),
        "validation_checks":sum(r["validation_checks"] for r in candidates),
        "width_weighted_updates":sum(r["width"]*r["updates"] for r in candidates),
        "seconds":time.perf_counter()-start_time}

def summarize(results):
    grouped={mode:[r for r in results if r["mode"]==mode] for mode in MODES}
    med={m:float(np.median([r["winner"]["validation_mse"] for r in rows]))
         for m,rows in grouped.items()}
    comparisons={}
    for candidate,baseline in (("inherit","restart"),("mutate","inherit"),("mutate","restart"),
                               ("mutate","continuous"),("inherit","continuous")):
        a={r["seed"]:r["winner"]["validation_mse"] for r in grouped[candidate]}
        b={r["seed"]:r["winner"]["validation_mse"] for r in grouped[baseline]}
        comparisons[candidate+"_vs_"+baseline]={
            "median_relative_gain":1-med[candidate]/med[baseline],
            "paired_wins":sum(a[s]<b[s] for s in a),"n":len(a)}
    return {"median_mse":med,"comparisons":comparisons,
            "mutation_success_predeclared":med["mutate"]<=.9*med["inherit"]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="evolution_ablation_results.json")
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    pairs=[(s,m) for s in SEEDS for m in MODES]
    results=[]
    started=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,s,m) for s,m in pairs]
        for task in concurrent.futures.as_completed(futures):
            row=task.result()
            results.append(row)
            print(row["seed"], row["mode"], row["winner"]["validation_mse"],flush=True)
    results.sort(key=lambda r:(r["seed"],MODES.index(r["mode"])))
    doc={"python":platform.python_version(),"numpy":np.__version__,
         "source_train_blob":SOURCE_TRAIN_BLOB,"target":"sin(3*x1)*cos(3*x2)",
         "data_seed":42,"optimizer_seeds":SEEDS,"widths":WIDTHS,"mutation_sigma":0.05,
         "generations":3,"steps":2000,"validation_interval":25,
         "train":1200,"validation":300,"heldout_rows_generated":0,
         "workers":args.workers,"wall_seconds":time.perf_counter()-started,
         "runs":results,"summary":summarize(results)}
    Path(args.output).write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    print(json.dumps(doc["summary"],indent=2),flush=True)

if __name__=="__main__":
    main()

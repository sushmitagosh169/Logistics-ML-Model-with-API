"""Simple population stability index (PSI) drift check for numeric features."""
import argparse, json
import numpy as np, pandas as pd
FEATURES=["distance_km","package_weight_kg","scheduled_delivery_hours"]
def psi(expected,actual,bins=10):
    expected=np.asarray(expected,dtype=float); actual=np.asarray(actual,dtype=float)
    cuts=np.unique(np.quantile(expected,np.linspace(0,1,bins+1)))
    if len(cuts)<3: return 0.0
    cuts[0],cuts[-1]=-np.inf,np.inf
    e=np.histogram(expected,bins=cuts)[0]/len(expected)
    a=np.histogram(actual,bins=cuts)[0]/len(actual)
    e=np.clip(e,1e-6,None); a=np.clip(a,1e-6,None)
    return float(np.sum((a-e)*np.log(a/e)))
def main(reference,current):
    ref=pd.read_csv(reference); cur=pd.read_csv(current); out={}
    for f in FEATURES:
        out[f]=psi(ref[f].dropna(),cur[f].dropna())
    print(json.dumps(out,indent=2))
    if any(v>=0.2 for v in out.values()): print("WARNING: meaningful feature drift detected")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("reference"); p.add_argument("current")
    a=p.parse_args(); main(a.reference,a.current)

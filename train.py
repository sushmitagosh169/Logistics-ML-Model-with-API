import argparse
from src.pipeline import load_and_clean, train_all
p=argparse.ArgumentParser()
p.add_argument("--data",default="data/shipments_demo.csv")
p.add_argument("--output",default="models")
args=p.parse_args()
df=load_and_clean(args.data)
model,report=train_all(df,args.output)
print(report)

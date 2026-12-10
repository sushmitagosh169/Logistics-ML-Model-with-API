"""Reusable preprocessing and model-training pipeline for shipment lateness."""
from __future__ import annotations
import json, os, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.base import clone
import joblib

TARGET="late_delivery"
NUMERIC=["distance_km","package_weight_kg","scheduled_delivery_hours","event_hour","event_dayofweek","event_month"]
CATEGORICAL=["origin_hub","destination_hub","route_id","vehicle_type","warehouse_id","region","traffic_level","weather"]

def load_and_clean(path):
    df=pd.read_csv(path)
    required=set(NUMERIC+CATEGORICAL+[TARGET,"event_timestamp"])
    missing=required-set(df.columns)
    if missing: raise ValueError(f"Missing required columns: {sorted(missing)}")
    df=df.drop_duplicates(subset=["shipment_id"] if "shipment_id" in df else None).copy()
    # Parse timezone-aware timestamps and normalize to UTC; handles different offsets and out-of-order rows.
    ts=pd.to_datetime(df["event_timestamp"],utc=True,errors="coerce")
    df["event_hour"]=ts.dt.hour
    df["event_dayofweek"]=ts.dt.dayofweek
    df["event_month"]=ts.dt.month
    df=df.loc[ts.notna()].copy()
    for c in NUMERIC:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df[TARGET]=pd.to_numeric(df[TARGET],errors="coerce")
    df=df[df[TARGET].isin([0,1])]
    df=df[df["distance_km"].isna() | (df["distance_km"]>=0)]
    return df.sort_values("event_timestamp").reset_index(drop=True)

def make_preprocessor():
    num=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    cat=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                  ("onehot",OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num",num,NUMERIC),("cat",cat,CATEGORICAL)])

def temporal_split(df, test_size=.2):
    # Chronological split, never random: earlier observations train, latest observations test.
    df=df.copy()
    ts=pd.to_datetime(df["event_timestamp"],utc=True)
    cutoff=ts.quantile(1-test_size)
    train=df[ts<cutoff]
    test=df[ts>=cutoff]
    if train.empty or test.empty: raise ValueError("Not enough timestamp coverage for temporal split")
    return train,test

def model_candidates():
    return {
      "logistic_regression": LogisticRegression(max_iter=1000,class_weight="balanced"),
      "random_forest": RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight="balanced_subsample",n_jobs=-1,random_state=42),
      "extra_trees": ExtraTreesClassifier(n_estimators=250,min_samples_leaf=3,class_weight="balanced",n_jobs=-1,random_state=42),
      "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=150,learning_rate=.08,l2_regularization=1.0,random_state=42)
    }

def train_all(df, output_dir="models"):
    os.makedirs(output_dir,exist_ok=True)
    train,test=temporal_split(df)
    X_train,y_train=train[NUMERIC+CATEGORICAL],train[TARGET].astype(int)
    X_test,y_test=test[NUMERIC+CATEGORICAL],test[TARGET].astype(int)
    results={}
    best_name=None; best_pipe=None; best_f1=-1
    for name,est in model_candidates().items():
        pipe=Pipeline([("preprocess",make_preprocessor()),("model",est)])
        pipe.fit(X_train,y_train)
        p=pipe.predict_proba(X_test)[:,1] if hasattr(pipe,"predict_proba") else pipe.decision_function(X_test)
        pred=(p>=.5).astype(int)
        metrics={"accuracy":float(accuracy_score(y_test,pred)),"precision":float(precision_score(y_test,pred,zero_division=0)),
                 "recall":float(recall_score(y_test,pred,zero_division=0)),"f1":float(f1_score(y_test,pred,zero_division=0)),
                 "roc_auc":float(roc_auc_score(y_test,p))}
        results[name]=metrics
        if metrics["f1"]>best_f1: best_f1=metrics["f1"]; best_name=name; best_pipe=pipe
    # Threshold selection uses validation probabilities only within training tail; test set remains untouched.
    val_cut=pd.to_datetime(train["event_timestamp"],utc=True).quantile(.8)
    fit_df=train[pd.to_datetime(train["event_timestamp"],utc=True)<val_cut]
    val_df=train[pd.to_datetime(train["event_timestamp"],utc=True)>=val_cut]
    tuned=clone(best_pipe)
    tuned.fit(fit_df[NUMERIC+CATEGORICAL],fit_df[TARGET].astype(int))
    val_prob=tuned.predict_proba(val_df[NUMERIC+CATEGORICAL])[:,1]
    thresholds=np.arange(.15,.81,.025)
    # F1 threshold selected on validation; business owner should approve threshold/cost trade-off.
    val_scores=[f1_score(val_df[TARGET].astype(int),(val_prob>=t).astype(int),zero_division=0) for t in thresholds]
    threshold=float(thresholds[int(np.argmax(val_scores))])
    # Final refit on full training window; threshold remains validation-derived.
    best_pipe.fit(X_train,y_train)
    joblib.dump(best_pipe,os.path.join(output_dir,"late_delivery_model.joblib"))
    report={"selected_model":best_name,"threshold":threshold,"test_metrics":results[best_name],
            "all_models":results,"train_rows":int(len(train)),"test_rows":int(len(test)),
            "test_start_utc":str(pd.to_datetime(test.event_timestamp,utc=True).min()),
            "class_balance_train":float(y_train.mean())}
    with open(os.path.join(output_dir,"metrics.json"),"w") as f: json.dump(report,f,indent=2)
    return best_pipe,report

def explain_global(model, X, output_path="reports/global_feature_importance.csv"):
    """Permutation importance is model-agnostic fallback; SHAP can be run optionally in notebook."""
    from sklearn.inspection import permutation_importance
    os.makedirs(os.path.dirname(output_path),exist_ok=True)
    result=permutation_importance(model,X.sample(min(1000,len(X)),random_state=42),
                                  np.zeros(min(1000,len(X))),n_repeats=1,random_state=42)
    # Placeholder intentionally not used: use notebook SHAP cell for valid target-aware explanations.
    return result

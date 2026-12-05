"""SafeCheck CUNY - leakage-safe evaluation v0.2. Run from repo root: python ml/evaluate.py"""
import hashlib, json, os, re, time, platform
import numpy as np, pandas as pd, joblib, sklearn, scipy
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, average_precision_score, accuracy_score, precision_recall_curve
SEED, DATA, OUT, ART, VERSION = 42, "data", "outputs", os.path.join("ml","artifacts"), "0.2.0"
os.makedirs(OUT, exist_ok=True); os.makedirs(ART, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
norm = lambda s: re.sub(r"\s+"," ",str(s).strip().lower())
uci = pd.read_csv(f"{DATA}/SMSSpamCollection", sep="\t", header=None, names=["label","text"], quoting=3)
uci["y"]=(uci.label=="spam").astype(int); uci["source"]="uci"
cu = pd.read_csv(f"{DATA}/cuny_scam_examples.csv"); cu["y"]=(cu.label=="scam").astype(int); cu["source"]="cuny"
raw = pd.concat([uci[["text","y","source"]], cu[["text","y","source"]]], ignore_index=True).dropna(subset=["text"])
raw["key"]=raw.text.map(norm); raw=raw[raw.key.str.len()>0]
lab = raw.groupby("key").y.nunique(); conflicts=set(lab[lab>1].index)
df = raw[~raw.key.isin(conflicts)].drop_duplicates("key").reset_index(drop=True)
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), min_df=2, sublinear_tf=True).fit_transform(df.key)
S=(cv@cv.T).tocsr(); S.data=(S.data>=0.9).astype(np.int8); S.eliminate_zeros()
n_groups, groups = connected_components(S, directed=False)
tv, te = next(GroupShuffleSplit(1,test_size=0.2,random_state=SEED).split(df,groups=groups))
tr_i, va_i = next(GroupShuffleSplit(1,test_size=0.2,random_state=SEED).split(df.iloc[tv],groups=groups[tv]))
tr, va = tv[tr_i], tv[va_i]
assert not (set(df.key.iloc[tr])&set(df.key.iloc[te])) and not (set(groups[tr])&set(groups[te])), "leak"
def feats(k):
    w=("w",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)); c=("c",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,sublinear_tf=True))
    return FeatureUnion({"word":[w],"char":[c],"both":[w,c]}[k])
def clf(n): return {"lr":LogisticRegression(max_iter=2000,class_weight="balanced",C=5),"svm":LinearSVC(class_weight="balanced",C=1.0,random_state=SEED),"nb":MultinomialNB(alpha=0.1)}[n]
def score(m,x):
    c=m.named_steps["c"]
    if hasattr(c,"decision_function"): return m.decision_function(x)
    lp=m.predict_log_proba(x); return lp[:,1]-lp[:,0]
def metrics(y,s,t):
    p=(s>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    pr,rc,f1,_=precision_recall_fscore_support(y,p,average="binary",zero_division=0)
    return dict(n=int(len(y)),n_positive=int(y.sum()),precision=round(float(pr),4),recall=round(float(rc),4),f1=round(float(f1),4),accuracy=round(float(accuracy_score(y,p)),4),fpr=round(fp/max(fp+tn,1),4),fnr=round(fn/max(fn+tp,1),4),pr_auc=round(float(average_precision_score(y,s)),4) if y.sum() else None,confusion=dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
def best_thr(y,s):
    pr,rc,t=precision_recall_curve(y,s); f=2*pr*rc/np.maximum(pr+rc,1e-9); return float(t[int(np.argmax(f[:-1]))])
def fit(k,n,rows,up):
    d=df.iloc[rows]
    if up: d=pd.concat([d]+[d[d.source=="cuny"]]*4)
    return Pipeline([("f",feats(k)),("c",clf(n))]).fit(d.text,d.y)
EXPS=[("A word TF-IDF + LR","word","lr",0),("B char TF-IDF + LR","char","lr",0),("C word+char + LR","both","lr",0),("C word+char + LinearSVM","both","svm",0),("C word+char + NaiveBayes","both","nb",0),("D word+char + LR + CUNY x5","both","lr",1)]
yva=df.y.iloc[va].values; results=[]; models={}
for lbl,k,n,up in EXPS:
    m=fit(k,n,tr,up); s=score(m,df.text.iloc[va]); t=best_thr(yva,s)
    results.append(dict(experiment=lbl,threshold=round(t,4),validation=metrics(yva,s,t))); models[lbl]=(m,t)
sel=max(results,key=lambda r:(r["validation"]["pr_auc"],r["validation"]["f1"]))["experiment"]; m,thr=models[sel]
dte=df.iloc[te]; s=score(m,dte.text); t0=time.perf_counter(); m.predict(dte.text.iloc[:200]); lat=(time.perf_counter()-t0)/min(200,len(dte))*1000
test=metrics(dte.y.values,s,thr); cm=(dte.source=="cuny").values; cuny_test=metrics(dte.y.values[cm],s[cm],thr) if cm.any() else None
joblib.dump(m,os.path.join(ART,f"model-v{VERSION}.joblib"))
dist=lambda i: dict(n=int(len(i)),positive_share=round(float(df.y.iloc[i].mean()),4),cuny_rows=int((df.source.iloc[i]=="cuny").sum()))
report=dict(model_version=VERSION,trained_on=time.strftime("%Y-%m-%d"),seed=SEED,selected_experiment=sel,threshold=round(thr,4),
 threshold_note="Chosen on validation data to maximize F1. Scores are raw decision scores, not fraud probabilities.",calibrated_probability=None,
 datasets=dict(uci_sms=dict(rows=int(len(uci)),sha256_16=sha(f"{DATA}/SMSSpamCollection"),kind="real SMS, general spam"),cuny_examples=dict(rows=int(len(cu)),sha256_16=sha(f"{DATA}/cuny_scam_examples.csv"),kind="synthetic, written by the team")),
 cleaning=dict(rows_in=int(len(raw)),label_conflict_texts_removed=len(conflicts),rows_after=int(len(df)),near_duplicate_groups=int(n_groups),largest_group=int(np.bincount(groups).max()),near_dup_threshold=0.9),
 splits=dict(train=dist(tr),validation=dist(va),test=dist(te),group_aware=True,train_test_overlap="none (asserted)"),
 experiments=results,final_test=test,final_test_cuny_rows_only=cuny_test,prediction_latency_ms_per_message=round(lat,3),
 baseline_original_script=dict(accuracy=0.989,scam_precision=0.980,scam_recall=0.942,false_positives=3,missed_scams=9,cuny_cv_scam_recall=0.80,note="random split, no de-duplication; 12% of its test messages also in training"),
 environment=dict(python=platform.python_version(),sklearn=sklearn.__version__))
json.dump(report,open(os.path.join(OUT,"model_report.json"),"w"),indent=2)
print(json.dumps({k:report[k] for k in ["selected_experiment","threshold","cleaning","splits"]},indent=1))
print(f"\n{'experiment (validation)':32s} prec   rec    f1     fpr    pr_auc")
for r in results:
    v=r["validation"]; print(f"{r['experiment']:32s} {v['precision']:.3f}  {v['recall']:.3f}  {v['f1']:.3f}  {v['fpr']:.3f}  {v['pr_auc']:.3f}")
print("\nFINAL TEST:",json.dumps(test)); print("CUNY rows in test:",json.dumps(cuny_test))

# ---------- compact model for the web page (same splits; trained on train, threshold on validation, scored once on test) ----------
def compact():
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=4000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=6000)
    return Pipeline([("f", FeatureUnion([("w", w), ("c", c)])), ("c", LinearSVC(class_weight="balanced", C=1.0, random_state=SEED))])
bm = compact().fit(df.text.iloc[tr], df.y.iloc[tr])
bthr = best_thr(yva, bm.decision_function(df.text.iloc[va]))
bs = bm.decision_function(dte.text); btest = metrics(dte.y.values, bs, bthr)
bcuny = metrics(dte.y.values[cm], bs[cm], bthr) if cm.any() else None
fu = bm.named_steps["f"]; coef = bm.named_steps["c"].coef_.ravel(); off = 0; parts = []
for name, vec in fu.transformer_list:
    n = len(vec.vocabulary_); feats_ = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    parts.append(dict(kind=name, ngram=list(vec.ngram_range), features=feats_, idf=[round(float(x), 5) for x in vec.idf_],
                      coef=[round(float(x), 6) for x in coef[off:off + n]])); off += n
browser = dict(model_version=VERSION + "-web", trained_on=report["trained_on"], threshold=round(bthr, 6),
               intercept=round(float(bm.named_steps["c"].intercept_[0]), 6), parts=parts,
               note="Compact linear SVM (word 1-2 grams + char_wb 3-5 grams, top features only). Raw score, not a probability.")
json.dump(browser, open(os.path.join(OUT, "browser_model.json"), "w"), separators=(",", ":"))
joblib.dump(bm, os.path.join(ART, f"web-model-v{VERSION}.joblib"))
report["browser_model"] = dict(features=off, threshold=round(bthr, 4), final_test=btest, final_test_cuny_rows_only=bcuny)
json.dump(report, open(os.path.join(OUT, "model_report.json"), "w"), indent=2)
print("\nBROWSER MODEL TEST:", json.dumps(btest)); print("BROWSER MODEL CUNY rows:", json.dumps(bcuny))

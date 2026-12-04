"""
SafeCheck CUNY - Step 2: Train the scam classifier
Run:  python train_model.py
Needs in data/: SMSSpamCollection (from UCI zip), cuny_scam_examples.csv
Writes: model.joblib + outputs/model_report.txt
"""
import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline, FeatureUnion

DATA, OUT = "data", "outputs"
os.makedirs(OUT, exist_ok=True)

# --- Load UCI SMS Spam Collection (tab-separated: label \t text) ---
uci_path = os.path.join(DATA, "SMSSpamCollection")
if os.path.exists(uci_path):
    uci = pd.read_csv(uci_path, sep="\t", header=None, names=["label", "text"], quoting=3)
    uci["label"] = (uci["label"] == "spam").astype(int)
    uci["source"] = "uci"
else:
    print("WARNING: data/SMSSpamCollection not found - training on CUNY examples only")
    uci = pd.DataFrame(columns=["label", "text", "source"])

# --- Load our CUNY-style examples ---
cuny = pd.read_csv(os.path.join(DATA, "cuny_scam_examples.csv"))
cuny["label"] = (cuny["label"] == "scam").astype(int)
cuny["source"] = "cuny"

base = pd.concat([uci[["text", "label", "source"]], cuny[["text", "label", "source"]]], ignore_index=True)


def upweight(d):
    """Repeat CUNY examples 5x (they're few but closest to what students will paste)."""
    return pd.concat([d] + [d[d.source == "cuny"]] * 4, ignore_index=True)


df = upweight(base)
print(f"training rows: {len(df):,}  (scam share {df.label.mean():.1%})")


def make_model():
    # word n-grams + character n-grams (catches things like 'cuny-aid-refund.co')
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=5))])


# --- Evaluation 1: held-out test set on everything ---
# Split first, then upweight only the training part -> no copies of test messages in training
tr, te = train_test_split(base, test_size=0.2, stratify=base.label, random_state=42)
tr = upweight(tr)
model = make_model().fit(tr.text, tr.label)
X_te, y_te = te.text, te.label
pred = model.predict(X_te)
report = ["=== Held-out test set (UCI + CUNY) ===",
          classification_report(y_te, pred, target_names=["legit", "scam"], digits=3),
          "Confusion matrix [[legit->legit, legit->scam], [scam->legit, scam->scam]]:",
          str(confusion_matrix(y_te, pred))]

# --- Evaluation 2: how well does it do on CUNY-style messages specifically? (5-fold CV, no duplicates) ---
cv_df = pd.concat([uci[["text", "label"]], cuny[["text", "label"]]], ignore_index=True)
is_cuny = pd.Series([False] * len(uci) + [True] * len(cuny))
cv_pred = cross_val_predict(make_model(), cv_df.text, cv_df.label,
                            cv=StratifiedKFold(5, shuffle=True, random_state=0))
report += ["\n=== CUNY-style messages only (5-fold cross-validation) ===",
           classification_report(cv_df.label[is_cuny], cv_pred[is_cuny.values],
                                 target_names=["legit", "scam"], digits=3, zero_division=0)]

text = "\n".join(report)
print(text)
with open(os.path.join(OUT, "model_report.txt"), "w") as f:
    f.write(text)

# --- Train final model on all data and save ---
final = make_model().fit(df.text, df.label)
joblib.dump(final, "model.joblib")
print("\nsaved model.joblib")

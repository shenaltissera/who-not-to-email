"""Data loading, uplift learners and evaluation, shared by the notebook, the app and the tests."""
import hashlib
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="X does not have valid feature names")

SEED = 42
ARMS = {0: "No email", 1: "Men's email", 2: "Women's email"}
URL = ("http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_"
       "E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
DATA = Path(__file__).parent / "data" / "hillstrom.csv"


# ---------- Data ----------

def load_data(path=DATA):
    """Download the data once, check it is the expected file, and label each customer's group."""
    if not path.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        content = urllib.request.urlopen(request, timeout=60).read()
        check_file(content)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    check_file(path.read_bytes())
    df = pd.read_csv(path)
    df["arm"] = df["segment"].map({"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2})
    df["buyer"] = np.select([df.mens.eq(1) & df.womens.eq(1), df.womens.eq(1)],
                            ["Both", "Women's only"], "Men's only")
    return df


def check_file(content):
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("The data file is not the expected version. Delete data/ and try again.")


def make_features(df):
    """Only facts known before the email was sent."""
    return pd.DataFrame({
        "recency": df.recency, "log_history": np.log(df.history), "mens": df.mens, "womens": df.womens,
        "newbie": df.newbie, "urban": df.zip_code.eq("Urban"), "rural": df.zip_code.eq("Rural"),
        "phone": df.channel.eq("Phone"), "multichannel": df.channel.eq("Multichannel"),
    }).astype(float)


def split_half(df, seed=SEED):
    """Row positions of the development and test halves, balanced on group and outcomes."""
    strata = df[["arm", "visit", "conversion"]].astype(str).agg("-".join, axis=1)
    return train_test_split(np.arange(len(df)), test_size=0.5, stratify=strata, random_state=seed)


def pair(arm, idx, email):
    """Customers in idx who got this email or none, and a 0/1 flag for who got it."""
    i = idx[np.isin(arm[idx], [0, email])]
    return i, (arm[i] == email).astype(int)


# ---------- Learners: each takes training X, treatment w, outcome y, and customers Z to score ----------

TREES = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=300, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, verbose=-1, n_jobs=4, random_state=0)


def tree_clf():
    return LGBMClassifier(**TREES)


def tree_reg():
    return LGBMRegressor(**TREES)


def lin_clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1))


def lin_reg():
    return make_pipeline(StandardScaler(), Ridge(100))


def prob(clf, X, y, Z):
    return clf().fit(X, y).predict_proba(Z)[:, 1]


def response(X, w, y, Z):
    """Normal practice: chance of visiting, ignoring what the email changes."""
    return prob(tree_clf, X, y, Z)


def t_learner(clf):
    return lambda X, w, y, Z: prob(clf, X[w == 1], y[w == 1], Z) - prob(clf, X[w == 0], y[w == 0], Z)


def x_learner(clf, reg):
    def fit(X, w, y, Z):
        t, c = w == 1, w == 0
        effect_t = reg().fit(X[t], y[t] - prob(clf, X[c], y[c], X[t]))
        effect_c = reg().fit(X[c], prob(clf, X[t], y[t], X[c]) - y[c])
        return 0.5 * effect_t.predict(Z) + 0.5 * effect_c.predict(Z)
    return fit


def dr_learner(clf, reg):
    def fit(X, w, y, Z):
        m0, m1 = np.zeros(len(y)), np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(X, w):  # cross-fitting
            m0[b] = prob(clf, X[a][w[a] == 0], y[a][w[a] == 0], X[b])
            m1[b] = prob(clf, X[a][w[a] == 1], y[a][w[a] == 1], X[b])
        # 0.5: random assignment makes the chance of treatment known
        pseudo = m1 - m0 + w * (y - m1) / 0.5 - (1 - w) * (y - m0) / 0.5
        return reg().fit(X, pseudo).predict(Z)
    return fit


# ---------- Evaluation ----------

def diff_ci(y, treated):
    """Difference in means with a 95% interval (unequal variances)."""
    a, b = y[treated], y[~treated]
    d, se = a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - 1.96 * se, d + 1.96 * se


def gain_curve(score, w, y, weight=None):
    """Extra outcomes per 1,000 customers when emailing the top-ranked share. Ties are broken at random."""
    order = np.lexsort((np.random.default_rng(0).random(len(score)), -score))
    v = np.ones(len(y)) if weight is None else weight[order]
    w, y = w[order], y[order]
    nt, nc = np.cumsum(v * w), np.cumsum(v * (1 - w))
    share = np.cumsum(v) / v.sum()
    lift = np.cumsum(v * w * y) / np.maximum(nt, 1) - np.cumsum(v * (1 - w) * y) / np.maximum(nc, 1)
    return share, 1000 * share * lift


def qini(score, w, y, weight=None):
    """Average height of the gain curve above random targeting."""
    share, gain = gain_curve(score, w, y, weight)
    return (gain - share * gain[-1]).mean()

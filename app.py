"""Live demo of the email test. Run: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

import uplift

st.set_page_config(page_title="Who should not get the marketing email?", layout="wide")
MODEL = uplift.dr_learner(uplift.lin_clf, uplift.lin_reg)
METHODS = {"Uplift model": "#257de0", "Womenswear rule": "#f47230", "Response model": "#00b894", "Random": "#898781"}


@st.cache_data(show_spinner="Training on half the customers, testing on the other half...")
def run_experiment():
    """Gain curves on the test half, on a 0-100% grid, for each email."""
    df = uplift.load_data()
    X, arm, visit = uplift.make_features(df).to_numpy(), df.arm.to_numpy(), df.visit.to_numpy()
    dev, test = uplift.split_half(df)
    grid, curves = np.arange(101), {}
    for email in (1, 2):
        tr, w_tr = uplift.pair(arm, dev, email)
        te, w = uplift.pair(arm, test, email)
        scores = {
            "Uplift model": MODEL(X[tr], w_tr, visit[tr], X[te]),
            "Womenswear rule": df.womens.to_numpy()[te],
            "Response model": uplift.response(X[tr], w_tr, visit[tr], X[te]),
        }
        out = pd.DataFrame(index=pd.Index(grid, name="Share emailed (%)"))
        for name, s in scores.items():
            share, gain = uplift.gain_curve(s, w, visit[te])
            out[name] = np.interp(grid, np.r_[0, 100 * share], np.r_[0, gain])
        out["Random"] = grid / 100 * out["Uplift model"].iloc[-1]
        curves[email] = out
    return curves


@st.cache_data
def predict(customer):
    """Predicted extra visits per 100 emails for one customer, for each email."""
    df = uplift.load_data()
    X, arm, visit = uplift.make_features(df).to_numpy(), df.arm.to_numpy(), df.visit.to_numpy()
    dev, _ = uplift.split_half(df)
    z = uplift.make_features(pd.DataFrame([customer])).to_numpy()
    out = {}
    for email in (1, 2):
        i, w = uplift.pair(arm, dev, email)
        out[email] = 100 * MODEL(X[i], w, visit[i], z)[0]
    return out


st.title("Who should not get the marketing email?")
st.write("Based on a real randomised test: 64,000 customers got a men's clothing email, a women's one, or nothing.")
plan, person = st.tabs(["Plan a campaign", "Look at one customer"])

with plan:
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        email = st.radio("Which email?", [2, 1], format_func=uplift.ARMS.get)
        share = st.slider("Share of customers to email (%)", 5, 100, 50, 5)
        visit_value = st.number_input("Value of one extra visit ($)", 0.0, 100.0, 1.0, 0.25)
        cost = st.number_input("Cost of one email, including customer patience ($)", 0.0, 10.0, 0.02, 0.01)
        st.caption("Both dollar figures are your assumptions. They are not in the data.")
    curve = run_experiment()[email]
    total = curve["Uplift model"].iloc[-1]
    with right:
        kept = curve.loc[share] / total
        for col, name in zip(st.columns(3), METHODS):
            col.metric(name, f"{kept[name]:.0%}", help="Share of all the extra visits you keep at this list size")
        st.caption(f"Share of all extra visits kept when emailing {share}% of customers")
        st.line_chart(curve[list(METHODS)], color=list(METHODS.values()),
                      x_label="Share of customers emailed (%)", y_label="Extra visits per 1,000 customers", height=340)
        value = visit_value * curve.loc[share] - cost * 10 * share
        st.dataframe(pd.DataFrame({"Extra visits per 1,000 customers": curve.loc[share].round(1),
                                   "Net value per 1,000 customers ($)": value.round(2)}).loc[list(METHODS)], width="stretch")
    if email == 2:
        st.info("This is one random split. Over 40 splits, emailing half the list keeps 82% of the extra visits with the uplift model, "
                "81% with the rule and 58% with the response model.")
    else:
        st.warning("The men's email works on almost everyone, so targeting adds little. The uplift model is not reliably better than random here.")

with person:
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        bought = st.radio("Bought in the past year", ["Menswear only", "Womenswear only", "Both"])
        recency = st.slider("Months since last purchase", 1, 12, 6)
        history = st.slider("Spend in the past year ($)", 30, 3000, 160, 10)
        channel = st.selectbox("Channel", ["Web", "Phone", "Multichannel"])
        # "Surburban" is how the source file spells it
        area = st.selectbox("Area", ["Surburban", "Urban", "Rural"], format_func=lambda a: a.replace("Surb", "Sub"))
        newbie = st.checkbox("New customer in the past year")
    up = predict(dict(recency=recency, history=history, mens=int(bought != "Womenswear only"), womens=int(bought != "Menswear only"),
                      newbie=int(newbie), zip_code=area, channel=channel))
    with right:
        a, b = st.columns(2)
        a.metric("Women's email", f"{up[2]:+.1f}", help="Predicted extra visits per 100 emails to customers like this")
        b.metric("Men's email", f"{up[1]:+.1f}", help="Predicted extra visits per 100 emails to customers like this")
        st.caption("Predicted extra visits per 100 emails to customers like this one")
        gap = up[2] - up[1]
        if max(up.values()) <= 0:
            st.write("**Suggestion: send nothing.** Neither email is predicted to help.")
        elif abs(gap) < 1:
            st.write("**Suggestion: either email.** The predictions are too close to separate.")
        else:
            st.write(f"**Suggestion: {uplift.ARMS[2 if gap > 0 else 1].lower()}.** It is predicted to add {abs(gap):.1f} more visits per 100.")
        st.info("These are averages for similar customers, not a promise about one person. In testing, choosing the email per customer "
                "was no better, within the noise, than sending everyone the men's email.")

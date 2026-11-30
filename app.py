import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Who will leave next month?", layout="wide")
st.title("Who will leave next month?")
st.caption("Business First ML  |  Telecom churn case  |  Results on test customers the trees never saw")

scores = pd.read_csv("scores.csv")
trees = [c for c in scores.columns if c != "left"]

st.sidebar.header("Your choices")
tree = st.sidebar.selectbox("Tree", trees, index=len(trees) - 1)
share = st.sidebar.slider("Share of customers to call (%)", 1, 100, 20) / 100
st.sidebar.header("Money assumptions (Rs)")
value = st.sidebar.number_input("Value of a saved customer", 500, 20000, 2400, step=100)
save_rate = st.sidebar.slider("Share of leavers an offer saves (%)", 5, 60, 25) / 100
cost = st.sidebar.number_input("Cost of each offer", 10, 2000, 200, step=10)

risk = scores[tree].values
left = scores["left"].values
order = np.argsort(-risk)
n = len(risk)

def result(s):
    called = order[: int(s * n)]
    caught = left[called].sum()
    net = caught * save_rate * value - len(called) * cost
    return len(called), caught, net * 100000 / n / 100000      # rupees lakh per lakh customers

called, caught, net = result(share)
st.subheader("Model results")
c1, c2, c3 = st.columns(3)
c1.metric("Customers called", f"{called:,} of {n:,}")
c2.metric("Precision: leavers among those called", f"{caught / max(called, 1):.0%}")
c3.metric("Reach: share of all leavers caught", f"{caught / left.sum():.0%}")

st.subheader("Business outcome")
b1, b2, b3 = st.columns(3)
b1.metric("Offers wasted on customers who would stay", f"{called - caught:,}")
b2.metric("Net value per lakh customers", f"Rs {net:.1f} lakh")
b3.metric("Break-even risk", f"{cost / (value * save_rate):.0%}")

grid = np.arange(1, 101) / 100
curve = [result(s)[2] for s in grid]
best = grid[int(np.argmax(curve))]
st.subheader("Net value by share called")
st.line_chart(pd.DataFrame({"Net value (Rs lakh per lakh customers)": curve}, index=(grid * 100).astype(int)))
st.write(f"With these assumptions, the best share to call with this tree is **{best:.0%}**.")
if max(curve) <= 0:
    st.warning("No call list makes money with these assumptions. Consider a cheaper offer, or fixing the cause instead.")

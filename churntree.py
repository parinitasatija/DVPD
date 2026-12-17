import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                PageBreak, HRFlowable, KeepTogether)

BLUE, ORANGE, GREY = "#1f77b4", "#e66100", "#555555"
CSV = sys.argv[1] if len(sys.argv) > 1 else "WA_Fn-UseC_-Telco-Customer-Churn.csv"
os.makedirs("figs", exist_ok=True)

def synthetic(n=7043, seed=7):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(n)],
        "gender": r.choice(["Male", "Female"], n),
        "SeniorCitizen": r.binomial(1, .16, n),
        "Partner": r.choice(["Yes", "No"], n),
        "Dependents": r.choice(["Yes", "No"], n, p=[.3, .7]),
        "tenure": np.clip(r.gamma(1.4, 26, n).astype(int), 0, 72),
        "Contract": r.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .21, .24]),
        "InternetService": r.choice(["DSL", "Fiber optic", "No"], n, p=[.34, .44, .22]),
        "OnlineSecurity": r.choice(["Yes", "No"], n, p=[.3, .7]),
        "TechSupport": r.choice(["Yes", "No"], n, p=[.3, .7]),
        "PaperlessBilling": r.choice(["Yes", "No"], n, p=[.59, .41]),
        "PaymentMethod": r.choice(["Electronic check", "Mailed check",
                                   "Bank transfer", "Credit card"], n, p=[.34, .23, .22, .21]),
    })
    base = np.where(d.InternetService == "Fiber optic", 70, np.where(d.InternetService == "DSL", 45, 22))
    d["MonthlyCharges"] = np.round(base + r.normal(0, 8, n), 2).clip(18.25, 118.75)
    d["TotalCharges"] = np.round(d.MonthlyCharges * d.tenure * r.uniform(.92, 1.05, n), 2).astype(str)
    d.loc[d.tenure == 0, "TotalCharges"] = " "
    z = (-0.6 + 1.5 * (d.Contract == "Month-to-month") - 1.2 * (d.Contract == "Two year")
         - 0.04 * d.tenure + 0.025 * (d.MonthlyCharges - 65)
         + 0.7 * (d.InternetService == "Fiber optic") + 0.5 * (d.PaymentMethod == "Electronic check")
         - 0.5 * (d.OnlineSecurity == "Yes") - 0.4 * (d.TechSupport == "Yes") + 0.2 * d.SeniorCitizen)
    d["Churn"] = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return d

SYNTH = not os.path.exists(CSV)
df = synthetic() if SYNTH else pd.read_csv(CSV)
n_rows, n_cols = df.shape
n_num = df.select_dtypes("number").shape[1]
n_cat = n_cols - n_num

df = df.drop(columns="customerID")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
n_blank = int(df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)
y = (df.pop("Churn") == "Yes").astype(int)
for c in df.columns:
    if set(df[c].unique()) <= {"Yes", "No"}:
        df[c] = (df[c] == "Yes").astype(int)
X = pd.get_dummies(df, drop_first=False)
X.columns = [c.replace("_", " = ") for c in X.columns]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)

tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                              class_weight="balanced", random_state=42).fit(Xtr, ytr)
pred = tree.predict(Xte)
cm = confusion_matrix(yte, pred)
acc, prec, rec = accuracy_score(yte, pred), precision_score(yte, pred), recall_score(yte, pred)
base = y.mean()
imp = pd.Series(tree.feature_importances_, X.columns).sort_values(ascending=False)
imp = imp[imp > 0]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

cr = y.groupby(df['Contract']).mean().to_dict()
order = ["Month-to-month", "One year", "Two year"]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
vals = [cr[k] * 100 for k in order]
ax.barh(order[::-1], vals[::-1], color=[BLUE, BLUE, ORANGE][::-1])
for i, v in enumerate(vals[::-1]):
    ax.text(v + .6, i, f"{v:.0f}%", va="center")
ax.set_xlim(0, max(vals) * 1.2); ax.set_xlabel("Customers who churned (%)")
ax.set_title("Churn rate by contract type", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig("figs/c1_contract.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6.2))
plot_tree(tree, feature_names=list(X.columns), class_names=["Stays", "Churns"],
          filled=True, rounded=True, impurity=False, proportion=True, fontsize=8, ax=ax,
          precision=2)
for t in ax.texts:
    t.set_color("black")
fig.tight_layout(); fig.savefig("figs/c2_tree.png", dpi=200); plt.close(fig)

top = imp.head(8)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.barh(top.index, top.values * 100, color=BLUE)
for i, v in enumerate(top.values * 100):
    ax.text(v + .5, i, f"{v:.0f}%", va="center")
ax.set_xlim(0, top.max() * 100 * 1.18); ax.set_xlabel("Share of the tree's decision power (%)")
ax.set_title("Feature importances", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig("figs/c3_importance.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14,
            color="white" if v > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["Stays", "Churns"]); ax.set_yticks([0, 1], ["Stayed", "Churned"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion matrix (test set)", loc="left", fontweight="bold")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("figs/c4_confusion.png", dpi=200); plt.close(fig)

tn, fp, fn, tp = cm.ravel()
ten_col = "tenure"
short = y[X[ten_col] <= 12].mean()
mtm, two = cr["Month-to-month"], cr["Two year"]
top3 = list(imp.index[:3])
n_train, n_test = len(Xtr), len(Xte)

S = lambda n, **k: ParagraphStyle(n, fontName=k.pop("f", "Helvetica"), **k)
h0 = S("h0", fontSize=20, leading=24, spaceAfter=2)
sub = S("sub", fontSize=10, leading=13, alignment=1, textColor=colors.HexColor(GREY))
h1 = S("h1", fontSize=14, leading=18, spaceBefore=8, spaceAfter=4)
bd = S("bd", fontSize=10, leading=13.5)
bl = S("bl", fontSize=10, leading=13.5, leftIndent=12, bulletIndent=2)
cap = S("cap", fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=2)
tk = S("tk", fontSize=10, leading=13.5, spaceAfter=6)
small = S("sm", fontSize=8.5, leading=11, textColor=colors.HexColor(GREY))
rule = lambda: HRFlowable(width="100%", thickness=.6, color=colors.HexColor("#999999"),
                          spaceBefore=4, spaceAfter=2)
B = lambda t: Paragraph(t, bl, bulletText="\u2022")
W = 170 * mm
def img(p, w):
    from PIL import Image as PI
    iw, ih = PI.open(p).size
    return Image(p, width=w, height=w * ih / iw)

def stamp(c, d):
    if SYNTH:
        c.saveState(); c.setFont("Helvetica-Bold", 8); c.setFillColor(colors.HexColor("#b00020"))
        c.drawString(20 * mm, 10 * mm, "DRAFT: figures generated on a synthetic stand-in dataset. "
                     "Re-run with the real Kaggle CSV for final numbers.")
        c.restoreState()

doc = SimpleDocTemplate("Churn_Decision_Tree_Report.pdf", pagesize=A4, leftMargin=20*mm,
                        rightMargin=20*mm, topMargin=18*mm, bottomMargin=18*mm,
                        title="Explainable Decision Tree: Telco Churn", author="Vedant Abbi")
st = []
st += [Paragraph("Vedant Abbi<br/>25103178<br/>Data Visualization for Product Design", bd), Spacer(1, 10),
       Paragraph("Explainable Decision Tree: Telco Customer Churn", h0),
       Paragraph("(A scikit-learn analysis with a stakeholder brief)", sub), Spacer(1, 8), rule(),
       Paragraph("1. Question &amp; Data", h1),
       B("<b>Product question:</b> Which customers are most likely to churn, and which simple, "
         "explainable rules separate them from customers who stay?"),
       B("<b>Data source:</b> Kaggle, Telco Customer Churn (IBM sample data)."),
       B(f"<b>Size &amp; types:</b> {n_rows:,} rows and {n_cols} columns: {n_num} numeric "
         f"(e.g. tenure, MonthlyCharges), {n_cat} categorical or string (e.g. Contract, "
         f"InternetService, PaymentMethod, TotalCharges stored as text). Target: Churn (Yes/No), "
         f"{base*100:.0f}% Yes."),
       rule(), Paragraph("2. Data Preprocessing", h1),
       Paragraph("The following steps were taken and justified:", bd),
       B(f"<b>Missing values:</b> {n_blank} rows had a blank TotalCharges. All have tenure 0 (new "
         "customers with no bill yet), so they were set to 0 rather than dropped. customerID was "
         "removed because it is an identifier, not a signal."),
       B("<b>Outliers:</b> Not removed. Decision trees split on thresholds, so extreme "
         "MonthlyCharges or tenure values cannot distort the model, and high spenders are real customers."),
       B("<b>Scaling:</b> Not applied. Trees are insensitive to feature scale."),
       B("<b>Encoding:</b> Yes/No columns mapped to 1/0; multi-category columns (Contract, "
         "InternetService, PaymentMethod) one-hot encoded because scikit-learn trees need numeric input."),
       B(f"<b>Split &amp; model:</b> 80/20 stratified split ({n_train:,} train, {n_test:,} test), "
         "random_state 42. Tree depth capped at 4 with at least 50 customers per leaf so every rule "
         "can be read and explained. Classes weighted to balance the minority group (churners)."),
       rule(), Paragraph("3. Visuals &amp; Insights", h1),
       Paragraph("Chart 1: Churn Rate by Contract Type", cap),
       img("figs/c1_contract.png", 140 * mm),
       Paragraph(f"<b>Takeaway:</b> Month-to-month customers churn at {mtm*100:.0f}% versus "
                 f"{two*100:.0f}% on two-year contracts. Contract length is strongly associated with "
                 "leaving, which is why the tree uses it as an early split.", tk),
       PageBreak(),
       Paragraph("Chart 2: The Decision Tree (depth 4)", cap),
       img("figs/c2_tree.png", W),
       Paragraph("Each box shows the rule applied, the share of customers reaching it, and the split of "
                 "stayers versus churners. Orange-tinted boxes are predicted churners and blue-tinted are "
                 "predicted stayers; darker means more certain. Follow a path from the top to read one "
                 "customer segment as a plain if-then rule.", tk),
       Paragraph(f"<b>Takeaway:</b> The tree separates customers with a handful of rules built on "
                 f"{', '.join(top3)}. Segments with the shortest paths to a churn prediction are the "
                 "ones to target first.", tk),
       Paragraph("Chart 3: Feature Importances", cap),
       img("figs/c3_importance.png", 130 * mm),
       Paragraph(f"<b>Takeaway:</b> {top3[0]} accounts for the largest share of the tree's decisions, "
                 f"followed by {top3[1]} and {top3[2]}. Importance shows what the model relies on, "
                 "not what causes churn: this is correlation, not causation.", tk),
       PageBreak(),
       Paragraph("Chart 4: Confusion Matrix", cap),
       img("figs/c4_confusion.png", 85 * mm),
       Paragraph(f"<b>Takeaway:</b> On {n_test:,} unseen customers the tree catches {rec*100:.0f}% of "
                 f"actual churners (recall) and {prec*100:.0f}% of customers it flags really do leave "
                 f"(precision); overall accuracy is {acc*100:.0f}%. It misses {fn} churners and wrongly "
                 f"flags {fp} loyal customers. Accuracy alone would be misleading because only "
                 f"{base*100:.0f}% of customers churn, so recall and precision are reported too. "
                 "We favour recall because losing a customer costs more than a retention offer sent in error.", tk),
       Paragraph("4. Reproducibility", h1),
       Paragraph("The whole project is reproducible via a single Python script.", bd),
       Paragraph("Files: churn_tree.py. Place the Kaggle CSV (WA_Fn-UseC_-Telco-Customer-Churn.csv) "
                 "in the same folder.", bd),
       Paragraph("Install: pip install pandas numpy scikit-learn matplotlib reportlab pillow", bd),
       Paragraph("How to Run: python churn_tree.py", bd),
       Paragraph("GitHub Repository: add your link here", bd),
       PageBreak()]

st += [Paragraph("One-Page Brief for Stakeholders", h0), Paragraph("Why customers leave and who to call first", sub),
       Spacer(1, 6), rule(),
       Paragraph("What we did", h1),
       Paragraph(f"We studied {n_rows:,} past telecom customers and built a simple decision tree: a "
                 "flowchart of yes/no questions that sorts customers into groups with high or low risk "
                 "of cancelling. We kept it small on purpose so anyone can follow every step.", bd),
       Paragraph("What we found", h1),
       B(f"About <b>{base*100:.0f}%</b> of customers leave. That is the baseline to beat."),
       B(f"<b>Contract type matters most.</b> Month-to-month customers leave at {mtm*100:.0f}%; "
         f"two-year customers at {two*100:.0f}%."),
       B(f"<b>New customers are the most fragile.</b> Customers in their first 12 months leave at "
         f"{short*100:.0f}%."),
       B(f"The factors the tree leans on most are <b>{top3[0]}</b>, <b>{top3[1]}</b> and <b>{top3[2]}</b>."),
       Paragraph("How reliable is it?", h1),
       Paragraph(f"Tested on {n_test:,} customers the model had never seen, it spotted <b>{rec*100:.0f}%</b> "
                 f"of the people who actually left. When it flags someone, it is right "
                 f"<b>{prec*100:.0f}%</b> of the time. It will sometimes flag people who would have stayed, "
                 "so offers should be low-cost.", bd),
       Paragraph("What we recommend", h1),
       B("Offer new month-to-month customers an incentive to move to a longer plan."),
       B("Start a check-in programme for customers in their first year."),
       B("Use the flagged-customer list to prioritise outreach, and test every offer against a "
         "control group so we measure real impact."),
       Paragraph("Please keep in mind", h1),
       B("The tree shows patterns, not causes. Contract type may be a symptom of how happy a customer is, "
         "not the reason they leave."),
       B("It reflects past behaviour and should be re-checked as plans and prices change."),
       B("It should guide human decisions about who to contact, not replace them.")]
doc.build(st, onFirstPage=stamp, onLaterPages=stamp)
print("synthetic" if SYNTH else "real", f"acc={acc:.3f} rec={rec:.3f} prec={prec:.3f}", top3, f"base={base:.3f}")

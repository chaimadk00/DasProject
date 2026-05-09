import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic — Data Science Pipeline",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global style ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 18px 20px 14px 20px;
        border-left: 4px solid #4a9eff;
        margin-bottom: 8px;
    }
    .metric-card .mc-label {
        color: #aab4c8;
        font-size: 13px;
        font-weight: 500;
        margin-bottom: 6px;
    }
    .metric-card .mc-value {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .metric-card .mc-delta {
        color: #4caf50;
        font-size: 13px;
        font-weight: 600;
        margin-top: 4px;
    }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
        margin: 2px;
    }
    .badge-blue  { background: #E3F2FD; color: #1565C0; }
    .badge-green { background: #E8F5E9; color: #2E7D32; }
    .badge-red   { background: #FFEBEE; color: #C62828; }
</style>
""", unsafe_allow_html=True)

def metric_card(col, label, value, delta=None, accent="#4a9eff"):
    """Render a custom metric card that works on any Streamlit theme."""
    delta_html = f'<div class="mc-delta">&#8593; {delta}</div>' if delta else ""
    html = (
        f'<div class="metric-card" style="border-left-color:{accent}">'
        f'<div class="mc-label">{label}</div>'
        f'<div class="mc-value">{value}</div>'
        f'{delta_html}'
        f'</div>'
    )
    col.markdown(html, unsafe_allow_html=True)

# ── Load & cache data ─────────────────────────────────────────────────────────
@st.cache_data
def make_synthetic():
    """Generate realistic synthetic Titanic data as fallback."""
    np.random.seed(42)
    n = 780
    pclass  = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex     = np.random.choice(['male', 'female'], n, p=[0.65, 0.35])
    age     = np.clip(np.random.normal(29, 14, n), 1, 80).round(1)
    fare    = np.where(pclass == 1, np.random.exponential(80, n),
              np.where(pclass == 2, np.random.exponential(20, n),
                       np.random.exponential(10, n))).round(2)
    embarked = np.random.choice(['S', 'C', 'Q'], n, p=[0.72, 0.19, 0.09])
    sibsp   = np.random.choice([0,1,2,3,4], n, p=[0.68,0.23,0.05,0.03,0.01])
    parch   = np.random.choice([0,1,2,3], n, p=[0.76,0.13,0.08,0.03])
    # survival logic: female >> male, 1st >> 3rd
    base = (
        0.74 * (sex == 'female') +
        0.19 * (sex == 'male') +
        0.10 * (pclass == 1) -
        0.15 * (pclass == 3) +
        np.random.normal(0, 0.1, n)
    )
    survived = (base > 0.45).astype(int)

    titles = np.where(sex == 'female',
                      np.random.choice(['Miss', 'Mrs', 'Ms'], n, p=[0.45, 0.50, 0.05]),
                      np.random.choice(['Mr', 'Master', 'Dr'], n, p=[0.88, 0.08, 0.04]))
    family_size = sibsp + parch + 1
    is_alone    = (family_size == 1).astype(int)

    raw = pd.DataFrame({
        'PassengerId': range(1, n+1),
        'Survived': survived,
        'Pclass': pclass,
        'Name': [f'Passenger_{i}, {t}.' for i, t in enumerate(titles)],
        'Sex': sex,
        'Age': age,
        'SibSp': sibsp,
        'Parch': parch,
        'Ticket': [f'T{np.random.randint(10000,99999)}' for _ in range(n)],
        'Fare': fare,
        'Cabin': np.where(np.random.random(n) < 0.23, [f'C{np.random.randint(10,99)}' for _ in range(n)], np.nan),
        'Embarked': embarked,
    })

    clean = pd.DataFrame({
        'Survived': survived,
        'Pclass': pclass,
        'Sex': sex,
        'Age': age,
        'Fare': fare,
        'Embarked': embarked,
        'Title': titles,
        'FamilySize': family_size,
        'IsAlone': is_alone,
        'SibSp': sibsp,
        'Parch': parch,
    })
    return raw, clean

@st.cache_data
def load_raw():
    try:
        df = pd.read_csv('titanic.csv')
        return df
    except FileNotFoundError:
        raw, _ = make_synthetic()
        return raw

@st.cache_data
def load_clean():
    try:
        df = pd.read_csv('titanic_clean.csv')
        df['Survived'] = df['Survived'].astype(int)
        return df
    except FileNotFoundError:
        _, clean = make_synthetic()
        clean['Survived'] = clean['Survived'].astype(int)
        return clean

@st.cache_data
def train_models(df):
    df_m = df.copy()
    df_m = pd.get_dummies(df_m, columns=['Sex', 'Embarked', 'Title'], drop_first=True)
    df_m['Pclass'] = df_m['Pclass'].astype(int)
    df_m.drop(columns=['SibSp', 'Parch'], inplace=True, errors='ignore')
    bool_cols = df_m.select_dtypes(include='bool').columns
    df_m[bool_cols] = df_m[bool_cols].astype(int)

    FEATURES = [c for c in df_m.columns if c != 'Survived']
    X = df_m[FEATURES].astype(float)
    y = df_m['Survived'].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_test)

    ols   = LinearRegression().fit(Xtr, y_train)
    ridge = Ridge(alpha=1.0).fit(Xtr, y_train)
    lasso = Lasso(alpha=0.01, max_iter=5000).fit(Xtr, y_train)

    preds = {
        'OLS':   ols.predict(Xte),
        'Ridge': ridge.predict(Xte),
        'Lasso': lasso.predict(Xte),
    }
    coefs = {
        'OLS':   dict(zip(FEATURES, ols.coef_)),
        'Ridge': dict(zip(FEATURES, ridge.coef_)),
        'Lasso': dict(zip(FEATURES, lasso.coef_)),
    }

    cv = cross_val_score(LinearRegression(), Xtr, y_train, cv=5, scoring='r2')

    # regularization path
    alphas = np.logspace(-3, 1, 50)
    paths = []
    for a in alphas:
        m = Lasso(alpha=a, max_iter=5000).fit(Xtr, y_train)
        paths.append(m.coef_.copy())

    return {
        'features': FEATURES,
        'y_test':   y_test,
        'preds':    preds,
        'coefs':    coefs,
        'cv':       cv,
        'alphas':   alphas,
        'paths':    np.array(paths),
        'intercept': ols.intercept_,
    }

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚢 Titanic Project")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Overview", "📡 Collection", "🧹 Preprocessing", "📊 EDA", "🤖 Modeling"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown("Titanic — Kaggle")
    st.markdown("**Target**")
    st.markdown("`Survived` (0 = died, 1 = survived)")
    st.markdown("---")
    st.caption("Final Project · Data Science Pipeline")

df_raw   = load_raw()
df_clean = load_clean()

# Detect if running on synthetic data (no CSV files present)
import os
_using_synthetic = not os.path.exists('titanic.csv')


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 0 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🚢 Titanic — Full Data Science Pipeline")
    if _using_synthetic:
        st.info("ℹ️ **Demo mode:** CSV files not found — displaying with synthetic data that mirrors real Titanic statistics. Place `titanic.csv` and `titanic_clean.csv` in the same folder as `app.py` to use real data.")
    st.markdown(
        "This dashboard presents every step of the project: "
        "**data collection → preprocessing → EDA → modeling**. "
        "Use the sidebar to navigate between sections."
    )
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    surv_rate = df_clean['Survived'].mean()
    metric_card(c1, "Total Passengers", f"{len(df_clean)}", accent="#4a9eff")
    metric_card(c2, "Survived", f"{df_clean['Survived'].sum()}", delta=f"{surv_rate*100:.1f}%", accent="#4caf50")
    metric_card(c3, "Did Not Survive", f"{(df_clean['Survived']==0).sum()}", accent="#ef5350")
    metric_card(c4, "Features (clean)", f"{df_clean.shape[1]}", accent="#ab47bc")

    st.markdown("---")
    st.markdown("### Pipeline Steps")

    steps = [
        ("📡", "1. Collection", "Sourced the primary dataset from Kaggle, containing historical passenger information from the Titanic.", "#E3F2FD"),
        ("🧹", "2. Preprocessing", "Cleaned Titanic dataset: imputed Age by Title+Pclass group, dropped Cabin (77% missing), extracted Title, engineered FamilySize and IsAlone.", "#E8F5E9"),
        ("📊", "3. EDA", "Explored survival patterns by Sex, Pclass, Fare, Embarked, and Title. Found Sex and Pclass as the dominant predictors.", "#FFF3E0"),
        ("🤖", "4. Modeling", "Applied OLS Linear Regression (Linear Probability Model), compared with Ridge (L2) and Lasso (L1) regularization.", "#FCE4EC"),
    ]

    cols = st.columns(4)
    for col, (icon, title, desc, bg) in zip(cols, steps):
        col.markdown(
            f"""<div style='background:{bg};border-radius:10px;padding:18px;min-height:180px'>
            <div style='font-size:28px;margin-bottom:8px'>{icon}</div>
            <b style='color:#1a1a2e;font-size:15px'>{title}</b><br><br>
            <span style='font-size:13px;color:#444;line-height:1.5'>{desc}</span>
            </div>""",
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("### Key Findings at a Glance")
    f1, f2, f3 = st.columns(3)
    f1.info("👩 **Gender matters most** — females survived at ~74%, males at ~19%")
    f2.info("💰 **Class & Fare** — 1st class had 63% survival vs 24% in 3rd class")
    f3.info("👨‍👩‍👦 **Solo travelers** fared worse than passengers with small families")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1 — COLLECTION
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📡 Collection":
    st.title("📡 Data Collection")
    st.markdown("### Titanic Dataset — Kaggle")
    st.markdown(
        "The data was sourced from the [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic). "
        "It contains demographic and travel information for 891 passengers aboard the RMS Titanic (1912)."
    )

    col1, col2, col3, col4 = st.columns(4)
    metric_card(col1, "Rows", df_raw.shape[0], accent="#4a9eff")
    metric_card(col2, "Columns", df_raw.shape[1], accent="#4a9eff")
    metric_card(col3, "Missing values", int(df_raw.isnull().sum().sum()), accent="#ef5350")
    metric_card(col4, "Survival rate (raw)", f"{df_raw['Survived'].mean()*100:.1f}%", accent="#4caf50")

    st.markdown("#### Raw data preview")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.markdown("#### Feature Descriptions")
    features_desc = pd.DataFrame({
        'Column': ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'],
        'Description': [
            'Unique ID for each passenger',
            'Survival (0 = No, 1 = Yes)',
            'Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)',
            'Full name and title',
            'Gender',
            'Age in years',
            '# of siblings/spouses aboard',
            '# of parents/children aboard',
            'Ticket number',
            'Passenger fare',
            'Cabin number',
            'Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)'
        ]
    })
    st.dataframe(features_desc, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🧹 Preprocessing":
    st.title("🧹 Preprocessing — Titanic Dataset")

    st.markdown("### Missing values — before vs after")

    raw_missing = df_raw.isnull().sum()
    raw_missing = raw_missing[raw_missing > 0]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Raw dataset — nulls per column**")
        fig = px.bar(
            x=raw_missing.values,
            y=raw_missing.index,
            orientation='h',
            color=raw_missing.values,
            color_continuous_scale='Reds',
            labels={'x': 'Missing count', 'y': 'Column'},
            title='Missing values in titanic.csv'
        )
        fig.update_layout(height=300, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**After cleaning — nulls per column**")
        clean_missing = df_clean.isnull().sum()
        st.success(f"✅ Total nulls after cleaning: {clean_missing.sum()}")
        st.dataframe(
            pd.DataFrame({'Column': clean_missing.index, 'Nulls': clean_missing.values}),
            hide_index=True, use_container_width=True
        )

    st.markdown("---")
    st.markdown("### What was done — step by step")

    steps_data = {
        'Step': [
            'Drop Cabin', 'Drop PassengerId, Name, Ticket',
            'Extract Title from Name',
            'Impute missing Age',
            'Fill missing Embarked',
            'Remove duplicates',
            'Fix data types',
            'Engineer FamilySize',
            'Engineer IsAlone'
        ],
        'Reason': [
            '77% missing — too sparse to impute reliably',
            'No predictive value as-is',
            'Title encodes age + gender + social class in one feature',
            '~20% missing — filled with median per Title+Pclass group',
            'Only 2 rows — filled with mode (S)',
            'Data quality check',
            'Survived, Pclass, Sex, Embarked, Title → category dtype',
            'SibSp + Parch + 1 — more informative than the two raw columns',
            '1 if FamilySize == 1 — captures solo vs group traveler'
        ],
        'Type': [
            'Drop', 'Drop', 'Feature engineering',
            'Imputation', 'Imputation', 'Deduplication',
            'Type fix', 'Feature engineering', 'Feature engineering'
        ]
    }
    steps_df = pd.DataFrame(steps_data)

    type_colors = {'Drop': '🔴', 'Feature engineering': '🟢', 'Imputation': '🟡',
                   'Deduplication': '🔵', 'Type fix': '🟣'}
    steps_df['Type'] = steps_df['Type'].map(lambda x: f"{type_colors.get(x,'')} {x}")
    st.dataframe(steps_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Before → After shape")
        shape_data = pd.DataFrame({
            'Dataset': ['Raw (titanic.csv)', 'Clean (titanic_clean.csv)'],
            'Rows': [df_raw.shape[0], df_clean.shape[0]],
            'Columns': [df_raw.shape[1], df_clean.shape[1]],
            'Nulls': [int(df_raw.isnull().sum().sum()), int(df_clean.isnull().sum().sum())]
        })
        st.dataframe(shape_data, hide_index=True, use_container_width=True)

    with c2:
        st.markdown("### Title distribution after extraction")
        title_counts = df_clean['Title'].value_counts()
        fig = px.bar(
            x=title_counts.index, y=title_counts.values,
            labels={'x': 'Title', 'y': 'Count'},
            color=title_counts.values,
            color_continuous_scale='Blues',
            title='Extracted Title distribution'
        )
        fig.update_layout(height=280, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Clean dataset preview")
    if st.checkbox("Show titanic_clean.csv"):
        st.dataframe(df_clean.head(20), use_container_width=True)
    st.write(f"Shape: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")

    st.markdown("### Column types after cleaning")
    dtype_df = pd.DataFrame({'Column': df_clean.dtypes.index, 'dtype': df_clean.dtypes.astype(str).values})
    st.dataframe(dtype_df, hide_index=True, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EDA
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    df = df_clean.copy()

    # ── KPIs ─────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    metric_card(c1, "Total passengers", len(df), accent="#4a9eff")
    metric_card(c2, "Survival rate", f"{df['Survived'].mean()*100:.1f}%", accent="#4caf50")
    metric_card(c3, "Female survival", f"{df[df['Sex']=='female']['Survived'].mean()*100:.1f}%", accent="#4caf50")
    metric_card(c4, "Male survival", f"{df[df['Sex']=='male']['Survived'].mean()*100:.1f}%", accent="#ef5350")
    metric_card(c5, "1st class survival", f"{df[df['Pclass']==1]['Survived'].mean()*100:.1f}%", accent="#ab47bc")

    st.markdown("---")

    # ── Target distribution ───────────────────────────────────────────────────
    st.markdown("### Target Variable — Survived")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            x=['Did not survive', 'Survived'],
            y=df['Survived'].value_counts().sort_index().values,
            color=['Did not survive', 'Survived'],
            color_discrete_map={'Did not survive': '#EF5350', 'Survived': '#42A5F5'},
            labels={'x': '', 'y': 'Count'},
            title='Survival count'
        )
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        surv_pie = df['Survived'].value_counts()
        fig = px.pie(
            values=surv_pie.values,
            names=['Did not survive', 'Survived'],
            color_discrete_sequence=['#EF5350', '#42A5F5'],
            title='Survival proportion'
        )
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Categorical features ──────────────────────────────────────────────────
    st.markdown("### Survival Rate by Categorical Feature")
    cat_choice = st.selectbox(
        "Select feature",
        ['Sex', 'Pclass', 'Embarked', 'Title', 'IsAlone']
    )

    surv_rate = df.groupby(cat_choice)['Survived'].mean().reset_index()
    surv_rate.columns = [cat_choice, 'Survival Rate']
    surv_rate['Survival Rate (%)'] = (surv_rate['Survival Rate'] * 100).round(1)
    surv_rate = surv_rate.sort_values('Survival Rate (%)', ascending=False)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = px.bar(
            surv_rate, x=cat_choice, y='Survival Rate (%)',
            color='Survival Rate (%)',
            color_continuous_scale='RdYlGn',
            range_color=[0, 100],
            title=f'Survival rate by {cat_choice}',
            text='Survival Rate (%)'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown(f"**{cat_choice} — survival rates**")
        st.dataframe(surv_rate[[cat_choice, 'Survival Rate (%)']],
                     hide_index=True, use_container_width=True)

    st.markdown("---")

    # ── Numerical distributions ───────────────────────────────────────────────
    st.markdown("### Numerical Feature Distributions")

    num_choice = st.selectbox("Select numerical feature", ['Age', 'Fare', 'FamilySize'])

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            df, x=num_choice, color='Survived',
            color_discrete_map={0: '#EF5350', 1: '#42A5F5'},
            barmode='overlay', opacity=0.7,
            nbins=30, title=f'{num_choice} distribution by Survived',
            labels={'Survived': 'Survived'}
        )
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df, x='Survived', y=num_choice,
            color='Survived',
            color_discrete_map={0: '#EF5350', 1: '#42A5F5'},
            title=f'{num_choice} — boxplot by Survived',
            labels={'Survived': 'Survived (0=died, 1=survived)'}
        )
        fig.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Correlation heatmap ───────────────────────────────────────────────────
    st.markdown("### Correlation Heatmap (Numerical Features)")

    potential_corr_cols = ['Survived', 'Age', 'Fare', 'FamilySize', 'IsAlone', 'SibSp', 'Parch']
    corr_cols = [c for c in potential_corr_cols if c in df.columns]
    corr_df   = df[corr_cols].copy()
    corr_df['Pclass'] = df['Pclass'].astype(int)
    corr = corr_df.corr().round(2)

    fig = px.imshow(
        corr, text_auto=True, aspect='auto',
        color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
        title='Feature correlation matrix'
    )
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Sex × Pclass heatmap ──────────────────────────────────────────────────
    st.markdown("### Survival Rate: Sex × Pclass")
    pivot = df.pivot_table(values='Survived', index='Sex', columns='Pclass', aggfunc='mean')
    fig = px.imshow(
        pivot, text_auto='.0%', color_continuous_scale='RdYlGn',
        zmin=0, zmax=1, title='Survival rate by Sex and Pclass'
    )
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Age distribution ──────────────────────────────────────────────────────
    st.markdown("### Age Distribution by Survival")
    fig = px.violin(
        df, y='Age', x='Survived', color='Survived',
        box=True, points='outliers',
        color_discrete_map={0: '#EF5350', 1: '#42A5F5'},
        title='Age distribution — violin plot',
        labels={'Survived': 'Survived (0=died, 1=survived)'}
    )
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODELING
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Modeling":
    st.title("🤖 Linear Regression Modeling")
    st.markdown(
        "Applied **OLS Linear Regression** as a Linear Probability Model on `Survived`. "
        "Compared with **Ridge (L2)** and **Lasso (L1)** regularization."
    )

    with st.spinner("Training models..."):
        m = train_models(df_clean)

    FEATURES = m['features']
    y_test   = m['y_test']
    preds    = m['preds']
    coefs    = m['coefs']
    cv       = m['cv']

    # ── KPIs ─────────────────────────────────────────────────────────────────
    st.markdown("### Model Performance — Test Set")
    c1, c2, c3, c4 = st.columns(4)
    ols_pred = preds['OLS']
    metric_card(c1, "OLS R²",   f"{r2_score(y_test, ols_pred):.4f}", accent="#4a9eff")
    metric_card(c2, "OLS MAE",  f"{mean_absolute_error(y_test, ols_pred):.4f}", accent="#ffa726")
    metric_card(c3, "OLS RMSE", f"{np.sqrt(mean_squared_error(y_test, ols_pred)):.4f}", accent="#ffa726")
    metric_card(c4, "CV Mean R² (5-fold)", f"{cv.mean():.4f}", delta=f"±{cv.std():.4f}", accent="#ab47bc")

    st.markdown("---")

    # ── Coefficients ──────────────────────────────────────────────────────────
    st.markdown("### OLS Feature Coefficients")
    st.caption("Each coefficient = change in survival probability per 1 std deviation increase in that feature")

    model_choice = st.selectbox("Select model to inspect coefficients", ['OLS', 'Ridge', 'Lasso'])
    coef_series  = pd.Series(coefs[model_choice]).sort_values()

    colors_bar = ['#EF5350' if v < 0 else '#42A5F5' for v in coef_series.values]
    fig = go.Figure(go.Bar(
        y=coef_series.index,
        x=coef_series.values,
        orientation='h',
        marker_color=colors_bar,
        text=[f'{v:.3f}' for v in coef_series.values],
        textposition='outside'
    ))
    fig.add_vline(x=0, line_dash='dash', line_color='black', line_width=1)
    fig.update_layout(
        title=f'{model_choice} — Feature Coefficients',
        xaxis_title='Coefficient (change in survival probability)',
        height=420, margin=dict(l=150)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Interpretation:**")
    col1, col2 = st.columns(2)
    col1.success("🔵 Positive → increases survival probability")
    col2.error("🔴 Negative → decreases survival probability")

    st.markdown("---")

    # ── Actual vs Predicted + Residuals ───────────────────────────────────────
    st.markdown("### Predictions & Residuals")

    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Residual Plot", "Residual Distribution"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_test, y=ols_pred, mode='markers',
            marker=dict(color='#42A5F5', opacity=0.5, size=6),
            name='Predictions'
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines',
            line=dict(color='red', dash='dash', width=2),
            name='Perfect prediction'
        ))
        fig.update_layout(
            title='Actual vs Predicted (OLS)',
            xaxis_title='Actual Survived',
            yaxis_title='Predicted probability',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Points cluster around y=0 and y=1 (binary target). "
            "A linear model will predict some values outside [0,1] — this is expected with LPM."
        )

    with tab2:
        residuals = y_test.values - ols_pred
        fig = go.Figure(go.Scatter(
            x=ols_pred, y=residuals, mode='markers',
            marker=dict(color='#FFA726', opacity=0.5, size=6)
        ))
        fig.add_hline(y=0, line_dash='dash', line_color='red', line_width=2)
        fig.update_layout(
            title='Residual Plot (OLS)',
            xaxis_title='Predicted probability',
            yaxis_title='Residual',
            height=380
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Two-cluster pattern (top and bottom) is expected with a binary target. "
            "No systematic curve → linear assumption is reasonable."
        )

    with tab3:
        residuals = y_test.values - ols_pred
        fig = px.histogram(
            x=residuals, nbins=30,
            title='Residual distribution (should be centered at 0)',
            labels={'x': 'Residual'},
            color_discrete_sequence=['#42A5F5']
        )
        fig.add_vline(x=0, line_dash='dash', line_color='red', line_width=2)
        fig.add_vline(x=residuals.mean(), line_dash='solid', line_color='orange', line_width=2,
                      annotation_text=f'mean={residuals.mean():.4f}')
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)
        col1, col2 = st.columns(2)
        metric_card(col1, "Residual mean", f"{residuals.mean():.6f}", accent="#4a9eff")
        metric_card(col2, "Residual std",  f"{residuals.std():.4f}", accent="#ffa726")

    st.markdown("---")

    # ── Cross-validation ──────────────────────────────────────────────────────
    st.markdown("### 5-Fold Cross-Validation (OLS)")
    cv_df = pd.DataFrame({'Fold': [f'Fold {i+1}' for i in range(5)], 'R²': cv.round(4)})
    col1, col2 = st.columns([1, 2])

    with col1:
        st.dataframe(cv_df, hide_index=True, use_container_width=True)
        metric_card(st, "Mean R²", f"{cv.mean():.4f}", accent="#4a9eff")
        metric_card(st, "Std", f"{cv.std():.4f}", accent="#ffa726")

    with col2:
        fig = px.bar(
            cv_df, x='Fold', y='R²',
            color='R²', color_continuous_scale='Blues',
            title='Cross-validation R² per fold',
            text='R²'
        )
        fig.add_hline(y=cv.mean(), line_dash='dash', line_color='red',
                      annotation_text=f'Mean={cv.mean():.4f}')
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Model comparison ──────────────────────────────────────────────────────
    st.markdown("### Model Comparison — OLS vs Ridge vs Lasso")

    results = []
    for name, ypred in preds.items():
        results.append({
            'Model': name,
            'MAE':  round(mean_absolute_error(y_test, ypred), 4),
            'RMSE': round(np.sqrt(mean_squared_error(y_test, ypred)), 4),
            'R²':   round(r2_score(y_test, ypred), 4)
        })
    results_df = pd.DataFrame(results)
    st.dataframe(results_df, hide_index=True, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    for col, metric in zip([col1, col2, col3], ['MAE', 'RMSE', 'R²']):
        with col:
            fig = px.bar(
                results_df, x='Model', y=metric,
                color='Model',
                color_discrete_sequence=['#42A5F5', '#66BB6A', '#EF5350'],
                title=metric, text=metric
            )
            fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig.update_layout(height=300, showlegend=False)
            col.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Lasso regularization path ─────────────────────────────────────────────
    st.markdown("### Lasso Regularization Path")
    st.caption("Shows how Lasso shrinks coefficients to 0 as lambda increases")

    alphas = m['alphas']
    paths  = m['paths']

    fig = go.Figure()
    for i, feat in enumerate(FEATURES):
        fig.add_trace(go.Scatter(
            x=alphas, y=paths[:, i],
            mode='lines', name=feat,
            line=dict(width=1.8)
        ))

    fig.add_hline(y=0, line_dash='dash', line_color='black', line_width=0.8)
    fig.update_xaxes(type='log', title='Lambda (alpha) — log scale')
    fig.update_yaxes(title='Coefficient value')
    fig.update_layout(
        title='Lasso regularization path',
        height=450,
        legend=dict(font=dict(size=10), orientation='h', yanchor='bottom', y=-0.4)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Interpretation ────────────────────────────────────────────────────────
    st.markdown("### Interpretation")
    st.info(
        "**Sex_male** has the most negative coefficient — being male dramatically reduced survival "
        "probability, consistent with the 'women and children first' evacuation protocol.\n\n"
        "**Pclass** is negative — a higher class number (lower class) reduced survival odds. "
        "**Fare** is positive — higher-paying passengers (mostly 1st class) had better survival odds.\n\n"
        "**IsAlone** is negative — passengers traveling alone fared worse than those with family.\n\n"
        "Ridge and Lasso produce very similar results to OLS, indicating the model is **not overfitting** "
        "and all features carry genuine predictive signal.\n\n"
        "**Limitation:** Linear regression on a binary target (LPM) can predict probabilities outside "
        "[0,1]. A logistic regression would be more appropriate for binary classification."
    )
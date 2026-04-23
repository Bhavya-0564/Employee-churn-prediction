import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ---------------- CONFIG ----------------
st.set_page_config(page_title="RetentionHub", layout="wide")

# ---------------- SESSION ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

# ---------------- LOGIN ----------------
def login():
    st.markdown("""
    <style>
    .stApp {
        background-color: #f3f4f6;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1,2,1])

    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)

        st.image("logo.png", width=140)

        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):
            if user == "admin" and pwd == "1234":
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid credentials")

# LOGIN CHECK
if not st.session_state.logged_in:
    login()
    st.stop()

# ---------------- LOAD ----------------
model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")

# ---------------- CSS ----------------
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #020617;
}
section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Sidebar buttons */
.stSidebar button {
    background: transparent !important;
    border: none !important;
    text-align: left !important;
    padding: 12px 18px !important;
}
.stSidebar button:hover {
    background: rgba(99,102,241,0.2) !important;
    border-radius: 8px;
}

/* Cards */
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 12px;
}

/* Topbar */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 15px;
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## RetentionHub")

def nav(label):
    if st.sidebar.button(label):
        st.session_state.page = label

nav("Dashboard")
nav("Predict")
nav("Employees")
nav("Analytics")

menu = st.session_state.page

# ---------------- TOPBAR WITH LOGO RIGHT ----------------
col1, col2 = st.columns([6,1])

with col1:
    st.markdown("<h3 style='margin-top:10px;'>RetentionHub Dashboard</h3>", unsafe_allow_html=True)

with col2:
    st.image("logo.png", width=90)

st.markdown("<p style='color:gray;'>HR Analytics</p>", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------
if menu == "Dashboard":

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown("<div class='card'><h4>Total Employees</h4><h2>1248</h2></div>", unsafe_allow_html=True)
    col2.markdown("<div class='card'><h4>High Risk</h4><h2 style='color:#ef4444'>186</h2></div>", unsafe_allow_html=True)
    col3.markdown("<div class='card'><h4>Churn Rate</h4><h2>14%</h2></div>", unsafe_allow_html=True)
    col4.markdown("<div class='card'><h4>Retention Score</h4><h2>78</h2></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    df = pd.DataFrame({
        "Month": ["Jan", "Feb", "Mar", "Apr"],
        "Churn": [12, 15, 10, 18]
    })

    fig = px.line(df, x="Month", y="Churn", color_discrete_sequence=["#6366f1"])
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)')
    col1.plotly_chart(fig, use_container_width=True)

    df2 = pd.DataFrame({
        "Risk": ["High", "Medium", "Low"],
        "Count": [100, 200, 500]
    })

    fig2 = px.pie(
        df2,
        names="Risk",
        values="Count",
        color="Risk",
        color_discrete_map={
            "High": "#ef4444",
            "Medium": "#f59e0b",
            "Low": "#22c55e"
        }
    )

    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)')
    col2.plotly_chart(fig2, use_container_width=True)

# ---------------- PREDICT ----------------
elif menu == "Predict":

    st.markdown("## Predict Employee Churn")

    col1, col2 = st.columns(2)

    age = col1.slider("Age", 18, 60, 30)
    income = col2.number_input("Income", 1000, 200000, 5000)

    role = col1.selectbox("Job Role", encoders["JobRole"].classes_)
    dept = col2.selectbox("Department", encoders["Department"].classes_)
    overtime = col1.selectbox("OverTime", encoders["OverTime"].classes_)

    input_df = pd.DataFrame([{
        "Age": age,
        "JobRole": encoders["JobRole"].transform([role])[0],
        "Department": encoders["Department"].transform([dept])[0],
        "MonthlyIncome": income,
        "YearsAtCompany": 5,
        "OverTime": encoders["OverTime"].transform([overtime])[0],
        "JobSatisfaction": 3
    }])

    if st.button("Predict Risk"):
        prob = model.predict_proba(input_df)[0][1]

        if prob > 0.5:
            result = "⚠️ Employee Likely to Leave"
            color = "red"
        else:
            result = "✅ Employee Likely to Stay"
            color = "green"

        st.metric("Churn Probability", f"{prob*100:.2f}%")
        st.markdown(f"<h3 style='color:{color}'>{result}</h3>", unsafe_allow_html=True)

# ---------------- EMPLOYEES ----------------
elif menu == "Employees":

    st.markdown("## Employee Dataset")

    file = st.file_uploader("Upload CSV")

    if file:
        df = pd.read_csv(file)
        st.dataframe(df)

# ---------------- ANALYTICS ----------------
elif menu == "Analytics":

    st.markdown("## Analytics")
    st.info("Upload dataset to view insights")

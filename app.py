import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
from io import BytesIO
import warnings, os, datetime, json, hashlib
warnings.filterwarnings('ignore')

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.units import cm
    PDF_OK = True
except ImportError:
    PDF_OK = False

# ══════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="DiabetIQ",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ══════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif !important; }
.stApp { background: #0d0d0f; }
.main .block-container { padding: 2rem 3rem; max-width: 1100px; }

/* HIDE SIDEBAR */
[data-testid="stSidebar"] { display: none !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* ── LOGIN PAGE ── */
.login-wrap {
    max-width: 420px; margin: 6vh auto 0; padding: 48px;
    background: #111114; border: 1px solid #1e1e24; border-radius: 16px;
}
.login-logo {
    font-family: 'Sora', sans-serif; font-size: 2rem; font-weight: 700;
    color: #f0f0f4; letter-spacing: -0.03em; text-align: center; margin-bottom: 4px;
}
.login-logo span { color: #cc785c; }
.login-tagline { text-align:center; color:#55556a; font-size:0.75rem; letter-spacing:0.1em; text-transform:uppercase; margin-bottom:32px; }

/* ── ROLE BADGE ── */
.role-badge-admin {
    display:inline-block; background:#cc785c22; border:1px solid #cc785c;
    color:#cc785c; font-size:0.62rem; font-weight:700; letter-spacing:0.14em;
    text-transform:uppercase; padding:3px 10px; border-radius:20px; margin-left:10px;
}
.role-badge-user {
    display:inline-block; background:#3db87022; border:1px solid #3db870;
    color:#3db870; font-size:0.62rem; font-weight:700; letter-spacing:0.14em;
    text-transform:uppercase; padding:3px 10px; border-radius:20px; margin-left:10px;
}

/* ── TOP BAR ── */
.topbar {
    display:flex; align-items:center; justify-content:space-between;
    padding:0 0 20px; border-bottom:1px solid #1e1e24; margin-bottom:28px;
}
.topbar-logo { font-size:1.5rem; font-weight:700; color:#f0f0f4; letter-spacing:-0.02em; }
.topbar-logo span { color:#cc785c; }
.topbar-user { font-size:0.78rem; color:#55556a; letter-spacing:0.06em; }
.topbar-user strong { color:#c8c8d0; }

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] { background:transparent; gap:0; border-bottom:1px solid #1e1e24; }
.stTabs [data-baseweb="tab"] {
    background:transparent !important; color:#55556a !important;
    font-size:0.75rem !important; font-weight:600 !important;
    letter-spacing:0.1em; text-transform:uppercase;
    border-radius:0 !important; padding:10px 22px !important;
    border-bottom:2px solid transparent !important;
}
.stTabs [aria-selected="true"] { color:#f0f0f4 !important; border-bottom:2px solid #cc785c !important; }

/* ── FORM CARD ── */
.form-card {
    background:#111114; border:1px solid #1e1e24; border-radius:12px; padding:28px 32px; margin-bottom:20px;
}
.form-section-title {
    font-size:0.68rem; color:#cc785c; letter-spacing:0.15em; text-transform:uppercase;
    margin-bottom:20px; padding-bottom:10px; border-bottom:1px solid #1e1e24;
}
.question-label {
    font-size:0.82rem; color:#c8c8d0; margin-bottom:4px; font-weight:500;
}
.question-hint { font-size:0.72rem; color:#55556a; margin-bottom:8px; }

/* ── INPUT FIELDS ── */
.stNumberInput input, .stTextInput input, .stSelectbox select {
    background:#0d0d0f !important; border:1px solid #2e2e38 !important;
    border-radius:7px !important; color:#f0f0f4 !important;
    font-family:'JetBrains Mono',monospace !important; font-size:1rem !important;
}
.stNumberInput input:focus, .stTextInput input:focus {
    border-color:#cc785c !important; box-shadow:0 0 0 2px rgba(204,120,92,0.15) !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background:#cc785c !important; color:#fff !important; border:none !important;
    border-radius:8px !important; font-family:'Sora',sans-serif !important;
    font-weight:600 !important; font-size:0.82rem !important;
    letter-spacing:0.08em !important; text-transform:uppercase !important;
    padding:12px 28px !important; transition:background 0.2s !important;
}
.stButton > button:hover { background:#b86648 !important; }
.stButton > button[kind="secondary"] {
    background:#1e1e24 !important; border:1px solid #2e2e38 !important; color:#8888a0 !important;
}

/* ── RESULT CARDS ── */
.result-high {
    background:#1a0a0a; border:1px solid #5c1a1a; border-left:4px solid #e05555;
    border-radius:10px; padding:20px 24px; color:#e05555;
}
.result-low {
    background:#0a1a12; border:1px solid #1a4a2e; border-left:4px solid #3db870;
    border-radius:10px; padding:20px 24px; color:#3db870;
}
.result-label { font-size:0.62rem; letter-spacing:0.15em; text-transform:uppercase; opacity:0.6; margin-bottom:4px; }
.result-value { font-family:'JetBrains Mono',monospace; font-size:1.4rem; font-weight:700; }
.result-sub { font-size:0.78rem; opacity:0.7; margin-top:6px; color:#c8c8d0; }

/* ── METRIC STRIP ── */
.metric-strip { display:flex; gap:1px; background:#1e1e24; border-radius:10px; overflow:hidden; margin:16px 0; }
.metric-cell { flex:1; background:#111114; padding:18px; text-align:center; }
.m-label { font-size:0.65rem; color:#55556a; letter-spacing:0.1em; text-transform:uppercase; }
.m-value { font-family:'JetBrains Mono',monospace; font-size:1.6rem; color:#f0f0f4; font-weight:600; margin-top:4px; }

/* ── PROB BAR ── */
.prob-track { background:#1e1e24; border-radius:4px; height:8px; width:100%; overflow:hidden; margin:10px 0 4px; }
.prob-fill-low  { background:linear-gradient(90deg,#3db870,#2a9e5f); border-radius:4px; height:8px; }
.prob-fill-high { background:linear-gradient(90deg,#e05555,#b83a3a); border-radius:4px; height:8px; }

/* ── BREAKDOWN ── */
.bd-row { display:flex; align-items:center; gap:12px; padding:11px 0; border-bottom:1px solid #1e1e24; font-size:0.83rem; color:#c8c8d0; }
.dot-g { width:8px;height:8px;border-radius:50%;background:#3db870;flex-shrink:0; }
.dot-y { width:8px;height:8px;border-radius:50%;background:#e0b955;flex-shrink:0; }
.dot-r { width:8px;height:8px;border-radius:50%;background:#e05555;flex-shrink:0; }

/* ── HISTORY ── */
.hist-header { display:grid; grid-template-columns:1.4fr .8fr .8fr .8fr 1fr .8fr; padding:8px 14px; font-size:0.65rem; color:#55556a; letter-spacing:0.1em; text-transform:uppercase; border-bottom:1px solid #2e2e38; }
.hist-row    { display:grid; grid-template-columns:1.4fr .8fr .8fr .8fr 1fr .8fr; padding:10px 14px; font-size:0.79rem; color:#c8c8d0; border-bottom:1px solid #1e1e24; }
.badge-h { color:#e05555; font-weight:700; font-family:'JetBrains Mono',monospace; }
.badge-l { color:#3db870; font-weight:700; font-family:'JetBrains Mono',monospace; }

/* ── SECTION LABEL ── */
.sec-label { font-size:0.65rem; color:#55556a; letter-spacing:0.15em; text-transform:uppercase; margin-bottom:12px; margin-top:20px; }

/* ── ACCESS DENIED ── */
.access-denied {
    background:#111114; border:1px solid #2e2e38; border-radius:12px;
    padding:48px; text-align:center; margin-top:24px;
}
.access-denied-icon { font-size:2.5rem; margin-bottom:12px; }
.access-denied-title { font-size:1rem; font-weight:700; color:#55556a; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:8px; }
.access-denied-sub { font-size:0.8rem; color:#2e2e38; }

/* ── ADMIN PANEL ── */
.admin-user-row { display:grid; grid-template-columns:1.5fr 1fr 0.8fr 1fr; padding:10px 14px; font-size:0.79rem; color:#c8c8d0; border-bottom:1px solid #1e1e24; }
.admin-user-header { display:grid; grid-template-columns:1.5fr 1fr 0.8fr 1fr; padding:8px 14px; font-size:0.65rem; color:#55556a; letter-spacing:0.1em; text-transform:uppercase; border-bottom:1px solid #2e2e38; }

/* ── DOWNLOAD BTN ── */
[data-testid="stDownloadButton"] button {
    background:#1e1e24 !important; color:#8888a0 !important;
    border:1px solid #2e2e38 !important; border-radius:8px !important;
    font-family:'Sora',sans-serif !important; font-size:0.78rem !important;
    text-transform:uppercase !important; letter-spacing:0.06em !important;
    width:100% !important;
}
[data-testid="stDownloadButton"] button:hover { border-color:#cc785c !important; color:#cc785c !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# PLT STYLE
# ══════════════════════════════════════════════════════
plt.rcParams.update({
    'figure.facecolor':'#111114','axes.facecolor':'#111114','axes.edgecolor':'#2e2e38',
    'axes.labelcolor':'#8888a0','text.color':'#c8c8d0','xtick.color':'#55556a',
    'ytick.color':'#55556a','grid.color':'#1e1e24','grid.linestyle':'--','grid.alpha':0.5,
    'axes.spines.top':False,'axes.spines.right':False,
    'axes.titlesize':11,'axes.titlecolor':'#f0f0f4','axes.titleweight':'600',
})

# ══════════════════════════════════════════════════════
# FILES
# ══════════════════════════════════════════════════════
USERS_FILE   = "users.json"
HISTORY_FILE = "patient_history.json"

def hash_pw(pw): return hashlib.sha256(pw.encode()).hexdigest()

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE) as f:
            users = json.load(f)
        # Migration: ensure every user has a 'role' field
        changed = False
        for uname, udata in users.items():
            if "role" not in udata:
                udata["role"] = "admin" if uname == "admin" else "user"
                changed = True
        # Ensure default admin exists
        if "admin" not in users:
            users["admin"] = {
                "name": "Administrator",
                "password": hash_pw("admin123"),
                "role": "admin",
                "created": datetime.datetime.now().isoformat()
            }
            changed = True
        if changed:
            save_users(users)
        return users
    # First run — create default admin
    default = {
        "admin": {
            "name": "Administrator",
            "password": hash_pw("admin123"),
            "role": "admin",
            "created": datetime.datetime.now().isoformat()
        }
    }
    save_users(default)
    return default

def save_users(u):
    with open(USERS_FILE,"w") as f: json.dump(u,f,indent=2)

def get_role(username):
    """Returns 'admin' or 'user'"""
    users = load_users()
    return users.get(username, {}).get("role", "user")

def is_admin(username):
    return get_role(username) == "admin"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            data = json.load(f)
        if isinstance(data, list):
            return {}
        return data
    return {}

def save_record(username, record):
    h = load_history()
    if username not in h: h[username] = []
    h[username].append(record)
    with open(HISTORY_FILE,"w") as f: json.dump(h,f,indent=2)

def get_user_history(username):
    return load_history().get(username, [])

def get_all_history():
    """Admin only — returns all records from all users"""
    h = load_history()
    all_records = []
    for uname, records in h.items():
        for r in records:
            r2 = dict(r)
            r2["_user"] = uname
            all_records.append(r2)
    all_records.sort(key=lambda x: x.get("timestamp",""), reverse=True)
    return all_records

def clear_user_history(username):
    h = load_history()
    h[username] = []
    with open(HISTORY_FILE,"w") as f: json.dump(h,f,indent=2)

# ══════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════
for k,v in [("logged_in",False),("username",""),("lang","en"),("auth_mode","login")]:
    if k not in st.session_state: st.session_state[k] = v

# ══════════════════════════════════════════════════════
# DATA & MODEL
# ══════════════════════════════════════════════════════
@st.cache_data
def load_data():
    if os.path.exists('diabetes.csv'):
        data = pd.read_csv('diabetes.csv')
    else:
        np.random.seed(42); n=768
        data = pd.DataFrame({
            'Pregnancies':np.random.randint(0,17,n),'Glucose':np.random.randint(70,200,n),
            'BloodPressure':np.random.randint(40,122,n),'SkinThickness':np.random.randint(7,99,n),
            'Insulin':np.random.randint(14,846,n),'BMI':np.round(np.random.uniform(18,67,n),1),
            'DiabetesPedigreeFunction':np.round(np.random.uniform(0.07,2.42,n),3),
            'Age':np.random.randint(21,82,n),'Outcome':np.random.randint(0,2,n),
        })
    cols=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    data[cols]=data[cols].replace(0,np.nan).ffill().bfill()
    def risk(r):
        s=0
        if r['Glucose']>=140: s+=2
        elif r['Glucose']>=110: s+=1
        if r['BMI']>=30: s+=1
        if r['BloodPressure']>=80: s+=1
        if r['Age']>=45: s+=1
        return 1 if s>=3 else 0
    data=data.drop(columns=['Outcome'],errors='ignore')
    data['Engineered_Outcome']=data.apply(risk,axis=1)
    return data

@st.cache_resource
def train_model(df):
    feat=[c for c in df.columns if c!='Engineered_Outcome']
    X,y=df[feat],df['Engineered_Outcome']
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
    rf=RandomForestClassifier(n_estimators=150,max_depth=8,random_state=42)
    rf.fit(Xtr,ytr)
    return rf,feat,accuracy_score(yte,rf.predict(Xte)),Xte,yte

data=load_data()
model,feat_cols,acc,X_test,y_test=train_model(data)

# ══════════════════════════════════════════════════════
# PDF
# ══════════════════════════════════════════════════════
def generate_pdf(patient_name, username, params, rb_pred, rb_score, ml_pred, ml_prob, reasons):
    if not PDF_OK: return None
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,topMargin=2.2*cm,bottomMargin=2*cm,leftMargin=2.5*cm,rightMargin=2.5*cm)
    styles=getSampleStyleSheet()
    ACC=colors.HexColor('#cc785c'); FG=colors.HexColor('#f0f0f4')
    MUTED=colors.HexColor('#55556a'); CARD=colors.HexColor('#111114')
    GREEN=colors.HexColor('#3db870'); RED=colors.HexColor('#e05555')
    ts=ParagraphStyle('T',fontName='Helvetica-Bold',fontSize=20,textColor=FG,spaceAfter=4)
    ss=ParagraphStyle('S',fontName='Helvetica',fontSize=9,textColor=MUTED,spaceAfter=18)
    hs=ParagraphStyle('H',fontName='Helvetica-Bold',fontSize=12,textColor=ACC,spaceBefore=16,spaceAfter=8)
    bs=ParagraphStyle('B',fontName='Helvetica',fontSize=10,textColor=FG,spaceAfter=5)
    story=[]
    story.append(Paragraph("DiabetIQ — Risk Analysis Report",ts))
    story.append(Paragraph(f"Patient: {patient_name}  |  Analysed by: {username}  |  {datetime.datetime.now().strftime('%d %B %Y  %I:%M %p')}",ss))
    story.append(HRFlowable(width="100%",thickness=1.5,color=ACC))
    story.append(Spacer(1,0.4*cm))
    story.append(Paragraph("Patient Parameters",hs))
    p_data=[["Parameter","Value"],
            ["Patient Name",patient_name],["Pregnancies",str(params['preg'])],
            ["Glucose Level",str(params['glucose'])],["Blood Pressure",str(params['bp'])],
            ["Skin Thickness",str(params['skin'])],["Insulin",str(params['insulin'])],
            ["BMI",f"{params['bmi']:.1f}"],["Diabetes Pedigree",f"{params['dpf']:.3f}"],["Age",str(params['age'])]]
    t1=Table(p_data,colWidths=[8*cm,8*cm])
    t1.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),10),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),('BACKGROUND',(0,0),(-1,0),ACC),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[CARD,colors.HexColor('#16161a')]),
        ('TEXTCOLOR',(0,1),(-1,-1),FG),('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#2e2e38')),
        ('ALIGN',(0,0),(-1,-1),'CENTER'),('ROWHEIGHT',(0,0),(-1,-1),0.72*cm),
    ]))
    story.append(t1); story.append(Spacer(1,0.5*cm))
    story.append(Paragraph("Assessment Results",hs))
    r_data=[["Method","Prediction","Score / Confidence"],
            ["Rule-Based (WHO/ADA)","HIGH RISK" if rb_pred==1 else "LOW RISK",f"{rb_score}/5"],
            ["Random Forest (ML)","HIGH RISK" if ml_pred==1 else "LOW RISK",f"{ml_prob*100:.1f}%"]]
    t2=Table(r_data,colWidths=[6*cm,5*cm,5*cm])
    t2.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),10),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),('BACKGROUND',(0,0),(-1,0),ACC),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[CARD,colors.HexColor('#16161a')]),
        ('TEXTCOLOR',(1,1),(1,1),RED if rb_pred==1 else GREEN),
        ('TEXTCOLOR',(1,2),(1,2),RED if ml_pred==1 else GREEN),
        ('FONTNAME',(1,1),(-1,-1),'Helvetica-Bold'),
        ('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#2e2e38')),
        ('ALIGN',(0,0),(-1,-1),'CENTER'),('ROWHEIGHT',(0,0),(-1,-1),0.72*cm),
    ]))
    story.append(t2); story.append(Spacer(1,0.4*cm))
    story.append(Paragraph("Parameter Analysis",hs))
    for r in reasons:
        story.append(Paragraph(f"• {r}",bs))
    story.append(Spacer(1,0.4*cm))
    story.append(Paragraph("Final Verdict",hs))
    if rb_pred==1 and ml_pred==1: v="Both models indicate HIGH RISK. Please consult a physician immediately."
    elif rb_pred==0 and ml_pred==0: v="Both models indicate LOW RISK. Maintain a healthy lifestyle."
    else: v="Borderline result. Medical consultation is recommended."
    vc=RED if (rb_pred==1 or ml_pred==1) else GREEN
    story.append(Paragraph(v,ParagraphStyle('V',fontName='Helvetica-Bold',fontSize=11,textColor=vc,spaceAfter=12)))
    story.append(HRFlowable(width="100%",thickness=0.5,color=colors.HexColor('#2e2e38')))
    story.append(Spacer(1,0.3*cm))
    story.append(Paragraph("Disclaimer: For educational purposes only. Not medical advice.",
                ParagraphStyle('D',fontName='Helvetica',fontSize=8,textColor=MUTED)))
    doc.build(story); buf.seek(0); return buf.read()

# ══════════════════════════════════════════════════════
# ── LOGIN / REGISTER PAGE ──
# ══════════════════════════════════════════════════════
def show_auth():
    st.markdown("""
    <div class="login-wrap">
        <div class="login-logo">Diabet<span>IQ</span></div>
        <div class="login-tagline">Clinical Risk Analysis Platform</div>
    </div>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1,2,1])
    with center:
        mode = st.radio("", ["Login","Register"], horizontal=True, key="auth_radio", label_visibility="collapsed")
        st.markdown("---")

        if mode == "Login":
            with st.container():
                st.markdown('<div class="question-label">Username</div>', unsafe_allow_html=True)
                lu = st.text_input("", placeholder="Enter your username", key="l_user", label_visibility="collapsed")
                st.markdown('<div class="question-label" style="margin-top:12px;">Password</div>', unsafe_allow_html=True)
                lp = st.text_input("", placeholder="Enter your password", type="password", key="l_pass", label_visibility="collapsed")
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Sign In", key="login_btn"):
                    users = load_users()
                    if lu in users and users[lu]["password"] == hash_pw(lp):
                        st.session_state.logged_in = True
                        st.session_state.username  = lu
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        else:
            with st.container():
                st.markdown('<div class="question-label">Full Name</div>', unsafe_allow_html=True)
                rn = st.text_input("", placeholder="e.g. Ali Hassan", key="r_name", label_visibility="collapsed")
                st.markdown('<div class="question-label" style="margin-top:12px;">Username</div>', unsafe_allow_html=True)
                ru = st.text_input("", placeholder="Choose a username", key="r_user", label_visibility="collapsed")
                st.markdown('<div class="question-label" style="margin-top:12px;">Password</div>', unsafe_allow_html=True)
                rp = st.text_input("", placeholder="Create a password", type="password", key="r_pass", label_visibility="collapsed")
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Create Account", key="reg_btn"):
                    if not rn or not ru or not rp:
                        st.warning("Please fill all fields.")
                    else:
                        users = load_users()
                        if ru in users:
                            st.error("Username already taken.")
                        else:
                            # New registrations are always "user" role
                            users[ru] = {
                                "name": rn,
                                "password": hash_pw(rp),
                                "role": "user",
                                "created": datetime.datetime.now().isoformat()
                            }
                            save_users(users)
                            st.success("Account created! Please sign in.")

# ══════════════════════════════════════════════════════
# ── SHARED: RISK ANALYSIS FORM ──
# ══════════════════════════════════════════════════════
def show_risk_analysis(username, fullname, admin_mode=False):
    st.markdown('<div class="sec-label">New Patient Assessment</div>', unsafe_allow_html=True)

    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown('<div class="form-section-title">Patient Information</div>', unsafe_allow_html=True)
    fi1, fi2 = st.columns(2)
    with fi1:
        st.markdown('<div class="question-label">Patient Full Name</div><div class="question-hint">Enter the patient\'s full name</div>', unsafe_allow_html=True)
        patient_name = st.text_input("", placeholder="e.g. Sara Ahmed", key="pname", label_visibility="collapsed")
    with fi2:
        st.markdown('<div class="question-label">Gender</div>', unsafe_allow_html=True)
        gender = st.selectbox("", ["Female","Male","Other"], key="pgender", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown('<div class="form-section-title">Clinical Parameters</div>', unsafe_allow_html=True)

    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        st.markdown('<div class="question-label">Patient\'s age?</div><div class="question-hint">Years (21 – 81)</div>', unsafe_allow_html=True)
        age = st.number_input("", min_value=1, max_value=120, value=33, step=1, key="q_age", label_visibility="collapsed")
    with qa2:
        st.markdown('<div class="question-label">Number of pregnancies?</div><div class="question-hint">Enter 0 if none or male</div>', unsafe_allow_html=True)
        preg = st.number_input("", min_value=0, max_value=20, value=1, step=1, key="q_preg", label_visibility="collapsed")
    with qa3:
        st.markdown('<div class="question-label">Glucose level (mg/dL)?</div><div class="question-hint">Normal: below 110 mg/dL</div>', unsafe_allow_html=True)
        glucose = st.number_input("", min_value=44, max_value=300, value=120, step=1, key="q_gluc", label_visibility="collapsed")

    if admin_mode:
        # ADMIN: all 3 fields in second row
        qb1, qb2, qb3 = st.columns(3)
        with qb1:
            st.markdown('<div class="question-label">Blood Pressure (mmHg)?</div><div class="question-hint">Diastolic. Normal: below 80</div>', unsafe_allow_html=True)
            bp = st.number_input("", min_value=20, max_value=150, value=72, step=1, key="q_bp", label_visibility="collapsed")
        with qb2:
            st.markdown('<div class="question-label">BMI?</div><div class="question-hint">Normal: 18.5 – 24.9</div>', unsafe_allow_html=True)
            bmi = st.number_input("", min_value=10.0, max_value=80.0, value=32.0, step=0.1, key="q_bmi", label_visibility="collapsed", format="%.1f")
        with qb3:
            st.markdown('<div class="question-label">Skin Thickness (mm)?</div><div class="question-hint">Triceps skinfold thickness</div>', unsafe_allow_html=True)
            skin = st.number_input("", min_value=0, max_value=120, value=23, step=1, key="q_skin", label_visibility="collapsed")

        qc1, qc2 = st.columns(2)
        with qc1:
            st.markdown('<div class="question-label">Insulin level (μU/mL)?</div><div class="question-hint">2-hour serum insulin</div>', unsafe_allow_html=True)
            insulin = st.number_input("", min_value=0, max_value=1000, value=79, step=1, key="q_ins", label_visibility="collapsed")
        with qc2:
            st.markdown('<div class="question-label">Diabetes Pedigree Function?</div><div class="question-hint">Family history score (0.07 – 2.42)</div>', unsafe_allow_html=True)
            dpf = st.number_input("", min_value=0.0, max_value=3.0, value=0.47, step=0.01, key="q_dpf", label_visibility="collapsed", format="%.2f")

    else:
        # NORMAL USER: only BP and BMI (no insulin, skin thickness, DPF)
        qb1, qb2 = st.columns(2)
        with qb1:
            st.markdown('<div class="question-label">Blood Pressure (mmHg)?</div><div class="question-hint">Diastolic. Normal: below 80</div>', unsafe_allow_html=True)
            bp = st.number_input("", min_value=20, max_value=150, value=72, step=1, key="q_bp", label_visibility="collapsed")
        with qb2:
            st.markdown('<div class="question-label">BMI?</div><div class="question-hint">Normal: 18.5 – 24.9</div>', unsafe_allow_html=True)
            bmi = st.number_input("", min_value=10.0, max_value=80.0, value=32.0, step=0.1, key="q_bmi", label_visibility="collapsed", format="%.1f")
        # Use median/default values for hidden fields
        skin    = 23
        insulin = 79
        dpf     = 0.47

    st.markdown('</div>', unsafe_allow_html=True)

    _, btn_col, _ = st.columns([2,1,2])
    with btn_col:
        run = st.button("Run Risk Analysis", key="run_btn")

    if run:
        if not patient_name.strip():
            st.warning("Please enter the patient name before running analysis.")
        else:
            s=0; reasons=[]
            if glucose>=140:
                s+=2; reasons.append(("r",f"Glucose {glucose} — Diabetic Range (≥140, +2 pts)"))
            elif glucose>=110:
                s+=1; reasons.append(("y",f"Glucose {glucose} — Pre-diabetic Range (110–139, +1 pt)"))
            else:
                reasons.append(("g",f"Glucose {glucose} — Normal (<110, 0 pts)"))

            if bmi>=30:
                s+=1; reasons.append(("r",f"BMI {bmi:.1f} — Obese (≥30, +1 pt)"))
            else:
                reasons.append(("g",f"BMI {bmi:.1f} — Normal (<30, 0 pts)"))

            if bp>=80:
                s+=1; reasons.append(("y",f"Blood Pressure {bp} — Elevated (≥80, +1 pt)"))
            else:
                reasons.append(("g",f"Blood Pressure {bp} — Normal (<80, 0 pts)"))

            if age>=45:
                s+=1; reasons.append(("y",f"Age {age} — Senior Risk Factor (≥45, +1 pt)"))
            else:
                reasons.append(("g",f"Age {age} — Low Age Factor (<45, 0 pts)"))

            rb = 1 if s>=3 else 0

            inp=pd.DataFrame([[preg,glucose,bp,skin,insulin,bmi,dpf,age]],
                columns=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age'])
            ml   = model.predict(inp)[0]
            prob = model.predict_proba(inp)[0][1]

            record={
                "timestamp":datetime.datetime.now().isoformat(),
                "patient_name":patient_name,
                "gender":gender,"age":age,"glucose":glucose,"bp":bp,"bmi":float(bmi),
                "pregnancies":preg,"skin":skin,"insulin":insulin,"dpf":float(dpf),
                "rule_pred":int(rb),"rule_score":s,"ml_pred":int(ml),"ml_prob":round(float(prob),4)
            }
            save_record(username, record)

            st.markdown("---")
            st.markdown(f'<div class="sec-label">Results for {patient_name}</div>', unsafe_allow_html=True)

            rc1, rc2 = st.columns(2)
            with rc1:
                cls="result-high" if rb==1 else "result-low"
                vt ="HIGH RISK" if rb==1 else "LOW RISK"
                st.markdown(f'<div class="{cls}"><div class="result-label">Rule-Based Assessment</div><div class="result-value">{vt}</div><div class="result-sub">Score: {s}/5  ·  Threshold: 3</div></div>', unsafe_allow_html=True)
            with rc2:
                cls="result-high" if ml==1 else "result-low"
                vt ="HIGH RISK" if ml==1 else "LOW RISK"
                st.markdown(f'<div class="{cls}"><div class="result-label">Random Forest Model</div><div class="result-value">{vt}</div><div class="result-sub">Probability: {prob*100:.1f}%  ·  Model Acc: {acc*100:.1f}%</div></div>', unsafe_allow_html=True)

            fill = "prob-fill-high" if prob>0.5 else "prob-fill-low"
            st.markdown(f"""
            <div class="sec-label" style="margin-top:24px;">Diabetes Probability</div>
            <div class="prob-track"><div class="{fill}" style="width:{prob*100:.1f}%"></div></div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;color:#f0f0f4;margin-top:6px;">
                {prob*100:.1f}<span style="font-size:0.85rem;color:#55556a;">%</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="sec-label" style="margin-top:28px;">Parameter Analysis</div>', unsafe_allow_html=True)
            st.markdown('<div style="background:#111114;border:1px solid #1e1e24;border-radius:8px;padding:4px 16px;">', unsafe_allow_html=True)
            for c,tx in reasons:
                dot = "dot-r" if c=="r" else ("dot-y" if c=="y" else "dot-g")
                st.markdown(f'<div class="bd-row"><div class="{dot}"></div><span>{tx}</span></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if rb==1 and ml==1: st.error("Both models indicate HIGH RISK — Please consult a physician immediately.")
            elif rb==0 and ml==0: st.success("Both models indicate LOW RISK — Maintain a healthy lifestyle.")
            else: st.warning("Borderline result — Medical consultation is recommended.")

            ec1, ec2 = st.columns(2)
            with ec1:
                if PDF_OK:
                    rp_txt=[f"{'HIGH' if c=='r' else 'MOD' if c=='y' else 'OK'} — {tx}" for c,tx in reasons]
                    pdf=generate_pdf(patient_name,fullname,
                        dict(preg=preg,glucose=glucose,bp=bp,skin=skin,insulin=insulin,bmi=bmi,dpf=dpf,age=age),
                        rb,s,ml,prob,rp_txt)
                    if pdf:
                        st.download_button("Download PDF Report", pdf,
                            file_name=f"{patient_name.replace(' ','_')}_report.pdf",
                            mime="application/pdf")
            with ec2:
                st.download_button("Export JSON Record", json.dumps(record,indent=2),
                    file_name=f"{patient_name.replace(' ','_')}_record.json",
                    mime="application/json")


# ══════════════════════════════════════════════════════
# ── SHARED: MY HISTORY ──
# ══════════════════════════════════════════════════════
def show_my_history(username):
    history = get_user_history(username)
    hh1, hh2 = st.columns([4,1])
    with hh1:
        st.markdown('<div class="sec-label">My Patient History</div>', unsafe_allow_html=True)
    with hh2:
        if st.button("Clear History", key="clr"):
            clear_user_history(username); st.rerun()

    if not history:
        st.markdown('<div style="color:#55556a;font-size:0.85rem;margin-top:1rem;">No records yet. Run an analysis to see history here.</div>', unsafe_allow_html=True)
    else:
        total_h=len(history); high_h=sum(1 for r in history if r['ml_pred']==1)
        st.markdown(f"""
        <div class="metric-strip">
            <div class="metric-cell"><div class="m-label">Total Records</div><div class="m-value">{total_h}</div></div>
            <div class="metric-cell"><div class="m-label">High Risk</div><div class="m-value" style="color:#e05555">{high_h}</div></div>
            <div class="metric-cell"><div class="m-label">Low Risk</div><div class="m-value" style="color:#3db870">{total_h-high_h}</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="hist-header">
            <span>Patient Name</span><span>Date</span><span>Glucose</span>
            <span>BMI</span><span>Rule</span><span>ML Result</span>
        </div>
        """, unsafe_allow_html=True)

        for rec in reversed(history[-40:]):
            ts=rec['timestamp'][:10]
            pn=rec.get('patient_name','—')
            rc="badge-h" if rec['rule_pred']==1 else "badge-l"
            rt="HIGH" if rec['rule_pred']==1 else "LOW"
            mc="badge-h" if rec['ml_pred']==1 else "badge-l"
            mt=f"{'HIGH' if rec['ml_pred']==1 else 'LOW'} {rec['ml_prob']*100:.0f}%"
            st.markdown(f"""
            <div class="hist-row">
                <span style="color:#f0f0f4;font-weight:500;">{pn}</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#55556a;">{ts}</span>
                <span>{rec['glucose']}</span><span>{rec['bmi']}</span>
                <span class="{rc}">{rt}</span><span class="{mc}">{mt}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.download_button("Download Full History (JSON)", json.dumps(history,indent=2),
            file_name="my_patient_history.json", mime="application/json")


# ══════════════════════════════════════════════════════
# ── ADMIN: ALL HISTORY ──
# ══════════════════════════════════════════════════════
def show_all_history_admin():
    all_h = get_all_history()
    ah1, ah2 = st.columns([4,1])
    with ah1:
        st.markdown('<div class="sec-label">All Users — Patient Records</div>', unsafe_allow_html=True)

    if not all_h:
        st.markdown('<div style="color:#55556a;font-size:0.85rem;margin-top:1rem;">No records in the system yet.</div>', unsafe_allow_html=True)
    else:
        total=len(all_h); high=sum(1 for r in all_h if r['ml_pred']==1)
        users_count = len(set(r.get('_user','') for r in all_h))
        st.markdown(f"""
        <div class="metric-strip">
            <div class="metric-cell"><div class="m-label">Total Records</div><div class="m-value">{total}</div></div>
            <div class="metric-cell"><div class="m-label">High Risk</div><div class="m-value" style="color:#e05555">{high}</div></div>
            <div class="metric-cell"><div class="m-label">Low Risk</div><div class="m-value" style="color:#3db870">{total-high}</div></div>
            <div class="metric-cell"><div class="m-label">Active Users</div><div class="m-value" style="color:#cc785c">{users_count}</div></div>
        </div>
        """, unsafe_allow_html=True)

        # Extended header with "Recorded By"
        st.markdown("""
        <div style="display:grid;grid-template-columns:1.2fr 0.9fr 0.6fr 0.6fr 0.7fr 0.7fr 0.9fr;padding:8px 14px;font-size:0.65rem;color:#55556a;letter-spacing:0.1em;text-transform:uppercase;border-bottom:1px solid #2e2e38;">
            <span>Patient Name</span><span>Recorded By</span><span>Date</span>
            <span>Glucose</span><span>BMI</span><span>Rule</span><span>ML Result</span>
        </div>
        """, unsafe_allow_html=True)

        for rec in all_h[:60]:
            ts=rec['timestamp'][:10]
            pn=rec.get('patient_name','—')
            by=rec.get('_user','—')
            rc="badge-h" if rec['rule_pred']==1 else "badge-l"
            rt="HIGH" if rec['rule_pred']==1 else "LOW"
            mc="badge-h" if rec['ml_pred']==1 else "badge-l"
            mt=f"{'HIGH' if rec['ml_pred']==1 else 'LOW'} {rec['ml_prob']*100:.0f}%"
            st.markdown(f"""
            <div style="display:grid;grid-template-columns:1.2fr 0.9fr 0.6fr 0.6fr 0.7fr 0.7fr 0.9fr;padding:10px 14px;font-size:0.79rem;color:#c8c8d0;border-bottom:1px solid #1e1e24;">
                <span style="color:#f0f0f4;font-weight:500;">{pn}</span>
                <span style="color:#cc785c;">{by}</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#55556a;">{ts}</span>
                <span>{rec['glucose']}</span><span>{rec['bmi']}</span>
                <span class="{rc}">{rt}</span><span class="{mc}">{mt}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        # Strip internal _user key for clean export
        clean = [{k:v for k,v in r.items() if k!='_user'} for r in all_h]
        st.download_button("Download All Records (JSON)", json.dumps(all_h,indent=2),
            file_name="all_patient_history.json", mime="application/json")


# ══════════════════════════════════════════════════════
# ── ADMIN: USER MANAGEMENT ──
# ══════════════════════════════════════════════════════
def show_user_management():
    users = load_users()
    st.markdown('<div class="sec-label">Registered Users</div>', unsafe_allow_html=True)

    total_u = len(users)
    admin_u = sum(1 for u in users.values() if u.get('role','user')=='admin')
    history = load_history()
    st.markdown(f"""
    <div class="metric-strip">
        <div class="metric-cell"><div class="m-label">Total Users</div><div class="m-value">{total_u}</div></div>
        <div class="metric-cell"><div class="m-label">Admins</div><div class="m-value" style="color:#cc785c">{admin_u}</div></div>
        <div class="metric-cell"><div class="m-label">Normal Users</div><div class="m-value" style="color:#3db870">{total_u-admin_u}</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="admin-user-header">
        <span>Username</span><span>Full Name</span><span>Role</span><span>Records</span>
    </div>
    """, unsafe_allow_html=True)

    for uname, udata in users.items():
        role = udata.get('role','user')
        badge = f'<span class="role-badge-admin">ADMIN</span>' if role=='admin' else f'<span class="role-badge-user">USER</span>'
        rec_count = len(history.get(uname,[]))
        st.markdown(f"""
        <div class="admin-user-row">
            <span style="font-family:'JetBrains Mono',monospace;color:#f0f0f4;">{uname}</span>
            <span>{udata.get('name','—')}</span>
            <span>{badge}</span>
            <span style="color:#8888a0;">{rec_count} records</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Promote User to Admin</div>', unsafe_allow_html=True)
    normal_users = [u for u,d in users.items() if d.get('role','user')=='user']
    if normal_users:
        pu1, pu2 = st.columns([2,1])
        with pu1:
            promote_target = st.selectbox("Select user to promote", normal_users, key="promote_sel", label_visibility="collapsed")
        with pu2:
            if st.button("Promote to Admin", key="promote_btn"):
                users[promote_target]['role'] = 'admin'
                save_users(users)
                st.success(f"{promote_target} is now an Admin!")
                st.rerun()
    else:
        st.markdown('<div style="color:#55556a;font-size:0.82rem;">No normal users to promote.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# ── VISUALIZATIONS (ADMIN ONLY) ──
# ══════════════════════════════════════════════════════
def show_visualizations():
    vc1,vc2=st.columns(2)
    with vc1:
        fig,ax=plt.subplots(figsize=(6,5))
        hm=data['Engineered_Outcome']==1
        ax.scatter(data.loc[~hm,'Glucose'],data.loc[~hm,'BMI'],color='#3db870',alpha=0.4,s=16,label='Low Risk')
        ax.scatter(data.loc[hm,'Glucose'],data.loc[hm,'BMI'],color='#e05555',alpha=0.4,s=16,label='High Risk')
        ax.axvline(140,color='#cc785c',linewidth=1,linestyle='--',alpha=0.7,label='Glucose 140')
        ax.axhline(30,color='#e0b955',linewidth=1,linestyle='--',alpha=0.7,label='BMI 30')
        ax.set_xlabel('Glucose'); ax.set_ylabel('BMI')
        ax.set_title('Glucose vs BMI — Risk Distribution')
        ax.legend(fontsize=8,facecolor='#1e1e24',edgecolor='#2e2e38',labelcolor='#c8c8d0')
        ax.grid(True); fig.tight_layout(); st.pyplot(fig); plt.close()

    with vc2:
        fig2,ax2=plt.subplots(figsize=(6,5))
        mask=np.triu(np.ones_like(data.corr(),dtype=bool))
        sns.heatmap(data.corr(),mask=mask,annot=True,fmt='.2f',
                    cmap=sns.diverging_palette(220,20,as_cmap=True),
                    ax=ax2,annot_kws={'size':7.5},linewidths=0.4,
                    linecolor='#1e1e24',cbar_kws={'shrink':0.8})
        ax2.set_title('Feature Correlation Matrix'); fig2.tight_layout(); st.pyplot(fig2); plt.close()

    vc3,vc4=st.columns(2)
    with vc3:
        fig3,ax3=plt.subplots(figsize=(6,4))
        ax3.hist(data.loc[data['Engineered_Outcome']==0,'Age'],bins=22,color='#3db870',alpha=0.65,label='Low Risk',edgecolor='#0d0d0f',linewidth=0.3)
        ax3.hist(data.loc[data['Engineered_Outcome']==1,'Age'],bins=22,color='#e05555',alpha=0.65,label='High Risk',edgecolor='#0d0d0f',linewidth=0.3)
        ax3.axvline(45,color='#cc785c',linestyle='--',linewidth=1,label='Age 45 threshold')
        ax3.set_xlabel('Age'); ax3.set_ylabel('Count'); ax3.set_title('Age Distribution by Risk Level')
        ax3.legend(fontsize=8,facecolor='#1e1e24',edgecolor='#2e2e38',labelcolor='#c8c8d0')
        ax3.grid(True,axis='y'); fig3.tight_layout(); st.pyplot(fig3); plt.close()

    with vc4:
        fig4,ax4=plt.subplots(figsize=(6,4))
        vals=[int((data['Engineered_Outcome']==0).sum()),int(data['Engineered_Outcome'].sum())]
        wedges,texts,autotexts=ax4.pie(vals,labels=['Low Risk','High Risk'],
            colors=['#3db870','#e05555'],autopct='%1.1f%%',
            wedgeprops={'linewidth':2,'edgecolor':'#0d0d0f'},startangle=140,
            textprops={'color':'#c8c8d0','fontsize':9})
        for at in autotexts: at.set_color('#f0f0f4'); at.set_fontweight('bold')
        ax4.set_title('Overall Risk Distribution'); fig4.tight_layout(); st.pyplot(fig4); plt.close()


# ══════════════════════════════════════════════════════
# ── MODEL DIAGNOSTICS (ADMIN ONLY) ──
# ══════════════════════════════════════════════════════
def show_model_diagnostics():
    m1,m2,m3,m4=st.columns(4)
    m1.metric("Accuracy",f"{acc*100:.2f}%")
    m2.metric("Algorithm","Random Forest")
    m3.metric("Trees","150")
    m4.metric("Max Depth","8")

    dc1,dc2=st.columns(2)
    with dc1:
        imp=pd.Series(model.feature_importances_,index=feat_cols).sort_values()
        fig5,ax5=plt.subplots(figsize=(6,5))
        bar_colors=['#cc785c' if v==imp.max() else '#2a3f5f' for v in imp.values]
        bars=ax5.barh(imp.index,imp.values,color=bar_colors,height=0.55,edgecolor='none')
        ax5.set_xlabel('Importance Score'); ax5.set_title('Feature Importance — Random Forest')
        for bar,val in zip(bars,imp.values):
            ax5.text(val+0.002,bar.get_y()+bar.get_height()/2,f'{val:.3f}',va='center',fontsize=8,color='#8888a0')
        ax5.grid(True,axis='x'); fig5.tight_layout(); st.pyplot(fig5); plt.close()

    with dc2:
        y_pred=model.predict(data[feat_cols])
        cm_vals=confusion_matrix(data['Engineered_Outcome'],y_pred)
        fig6,ax6=plt.subplots(figsize=(6,5))
        sns.heatmap(cm_vals,annot=True,fmt='d',cmap='YlOrRd',ax=ax6,
                    annot_kws={'size':16,'fontweight':'bold'},
                    xticklabels=['Low Risk','High Risk'],yticklabels=['Low Risk','High Risk'],
                    linewidths=1,linecolor='#0d0d0f',cbar=False)
        ax6.set_xlabel('Predicted'); ax6.set_ylabel('Actual')
        ax6.set_title('Confusion Matrix'); fig6.tight_layout(); st.pyplot(fig6); plt.close()

    dc3,dc4=st.columns(2)
    with dc3:
        probs_all=model.predict_proba(data[feat_cols])[:,1]
        fpr,tpr,_=roc_curve(data['Engineered_Outcome'],probs_all)
        roc_auc=auc(fpr,tpr)
        fig7,ax7=plt.subplots(figsize=(6,5))
        ax7.plot(fpr,tpr,color='#cc785c',linewidth=2,label=f'AUC = {roc_auc:.3f}')
        ax7.plot([0,1],[0,1],'--',color='#2e2e38',linewidth=1,label='Random')
        ax7.fill_between(fpr,tpr,alpha=0.08,color='#cc785c')
        ax7.set_xlabel('False Positive Rate'); ax7.set_ylabel('True Positive Rate')
        ax7.set_title('ROC Curve')
        ax7.legend(fontsize=9,facecolor='#1e1e24',edgecolor='#2e2e38',labelcolor='#c8c8d0')
        ax7.grid(True); fig7.tight_layout(); st.pyplot(fig7); plt.close()

    with dc4:
        fig8,ax8=plt.subplots(figsize=(6,5))
        feature_means=data.groupby('Engineered_Outcome')[feat_cols].mean().T
        x=np.arange(len(feat_cols)); w=0.35
        ax8.bar(x-w/2,feature_means[0],width=w,color='#3db870',alpha=0.8,label='Low Risk',edgecolor='none')
        ax8.bar(x+w/2,feature_means[1],width=w,color='#e05555',alpha=0.8,label='High Risk',edgecolor='none')
        ax8.set_xticks(x); ax8.set_xticklabels(feat_cols,rotation=35,ha='right',fontsize=8)
        ax8.set_title('Mean Feature Values by Risk Group')
        ax8.legend(fontsize=8,facecolor='#1e1e24',edgecolor='#2e2e38',labelcolor='#c8c8d0')
        ax8.grid(True,axis='y'); fig8.tight_layout(); st.pyplot(fig8); plt.close()

    st.markdown('<div class="sec-label" style="margin-top:24px;">WHO/ADA Risk Scoring Rules</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({
        'Parameter':['Glucose','Glucose','BMI','Blood Pressure','Age'],
        'Condition':['≥ 140','110 – 139','≥ 30','≥ 80','≥ 45'],
        'Points':['+2','+1','+1','+1','+1'],
        'Category':['Diabetic Range','Pre-diabetic','Obese','Hypertensive','Senior']
    }), use_container_width=True, hide_index=True)
    st.caption("Score threshold: 3 or above = HIGH RISK")


# ══════════════════════════════════════════════════════
# ── MAIN APP ROUTER ──
# ══════════════════════════════════════════════════════
def show_app():
    users    = load_users()
    username = st.session_state.username
    fullname = users.get(username, {}).get("name", username)
    admin    = is_admin(username)

    role_badge = '<span class="role-badge-admin">ADMIN</span>' if admin else '<span class="role-badge-user">USER</span>'

    # TOP BAR
    tc1, tc2 = st.columns([5,1])
    with tc1:
        st.markdown(f"""
        <div class="topbar">
            <div class="topbar-logo">Diabet<span>IQ</span></div>
            <div class="topbar-user">
                Signed in as &nbsp;<strong>{fullname}</strong>&nbsp;{role_badge}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with tc2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Sign Out", key="logout"):
            st.session_state.logged_in = False
            st.session_state.username  = ""
            st.rerun()

    # ── ADMIN: Full access ──────────────────────────
    if admin:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Risk Analysis", "Visualizations", "Model Diagnostics",
            "Patient History", "User Management"
        ])
        with tab1:
            show_risk_analysis(username, fullname, admin_mode=True)
        with tab2:
            show_visualizations()
        with tab3:
            show_model_diagnostics()
        with tab4:
            show_all_history_admin()
        with tab5:
            show_user_management()

    # ── NORMAL USER: Restricted ─────────────────────
    else:
        tab1, tab2 = st.tabs(["Risk Analysis", "My History"])
        with tab1:
            show_risk_analysis(username, fullname, admin_mode=False)
        with tab2:
            show_my_history(username)

    st.markdown("""
    <div style="margin-top:3rem;padding-top:1.5rem;border-top:1px solid #1e1e24;
        color:#2e2e38;font-size:0.7rem;text-align:center;letter-spacing:0.08em;">
    DIABETIQ  ·  EDUCATIONAL PURPOSES ONLY  ·  NOT MEDICAL ADVICE
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════════════
if st.session_state.logged_in:
    show_app()
else:
    show_auth()

import html
import hashlib
import io
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

from core.database import (
    initialize_database,
    register_user,
    authenticate_user,
    get_all_documents,
    save_processed_document,
    delete_document,
    update_document,
    add_search_history,
    get_search_history,
    clear_search_history,
    get_chunk_count,
    get_corpus_fingerprint,
    save_search_result,
    get_saved_results,
    delete_saved_result,
    get_duplicate_document,
    save_search_feedback,
    get_search_feedback_stats,
    get_search_feedback_for_query,

    # Analytics functions
    get_analytics_overview,
    get_search_method_distribution,
    get_popular_search_queries,
    get_daily_search_activity,
)
from core.evaluation import calculate_metrics

from core.document_processor import process_document
from core.search_engine import (
    load_document_chunks, build_bm25_index, load_semantic_model,
    build_semantic_index, bm25_search, semantic_search, hybrid_search,
)

# ---------------------------------------------------------------------
# PAGE CONFIG + BRAND
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="DocSearch | Business Document Intelligence",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
initialize_database()

PAGES = [
    "Dashboard",
    "Upload Documents",
    "Document Search",
    "Document Library",
    "Saved Results",
    "Evaluation",
]

# ---------------------------------------------------------------------
# PROFESSIONAL, LOW-WEIGHT TYPOGRAPHY + UI
# ---------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#0b1424;--navy2:#101f35;--panel:#14263d;--panel2:#192f49;--teal:#19c6b4;--teal2:#0fa99d;--ink:#eaf2fb;--muted:#9aacc2;--line:#29415b;--soft:#1b344d;--white:#f4f8fc;--green:#34d399}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink);font-weight:400}
.stApp{background:radial-gradient(ellipse at 75% 0%,#17314a 0%,#0d1a2c 42%,#091321 100%);color:var(--ink)}
.block-container{max-width:1600px;padding:1.55rem 2rem 3rem}
[data-testid="stHeader"]{background:rgba(9,19,33,.88)}
[data-testid="stToolbar"]{right:1rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#10233b 0%,#0b192b 100%);border-right:1px solid #203952;box-shadow:8px 0 28px rgba(0,0,0,.18)}
[data-testid="stSidebar"] *{color:#dce8f5}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#829bb5}
[data-testid="stSidebar"] .brand{font-family:'Manrope',sans-serif;font-size:1.42rem;font-weight:800;color:#f4f8fc;padding:9px 0 2px;letter-spacing:-.04em}
.brand-sub{font-size:.65rem;letter-spacing:.15em;color:#86a0bb;margin-bottom:20px;font-weight:600}
[data-testid="stSidebar"] [data-testid="stButton"]{margin:.18rem 0}
[data-testid="stSidebar"] .stButton>button{background:transparent!important;border:1px solid transparent!important;color:#c2d1e2!important;text-align:left;border-radius:12px;min-height:43px;font-weight:500!important;padding-left:13px;transition:all .15s ease}
[data-testid="stSidebar"] .stButton>button:hover{background:#19344d!important;border-color:#28506a!important;color:#62e5d7!important}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(100deg,#0c817f,#12a99d)!important;border:1px solid #22c9b8!important;color:#fff!important;box-shadow:0 6px 18px rgba(12,169,157,.2)}
.hero{background:linear-gradient(115deg,rgba(21,49,73,.96),rgba(15,35,55,.78));padding:23px 26px;border-radius:20px;color:var(--ink);margin:0 0 20px;box-shadow:0 12px 34px rgba(0,0,0,.16);border:1px solid #29465f;position:relative;overflow:hidden}
.hero:after{content:'';position:absolute;width:220px;height:220px;border-radius:50%;right:-65px;top:-120px;background:radial-gradient(circle,rgba(25,198,180,.22),transparent 70%)}
.hero-kicker{font-size:.65rem;letter-spacing:.14em;color:#55d9cd;font-weight:700;margin-bottom:7px}
.hero h1{font-family:'Manrope',sans-serif;color:#f4f8fc!important;font-size:1.8rem;font-weight:700!important;letter-spacing:-.045em;line-height:1.2;margin:0 0 6px}
.hero p{color:#a9bbce!important;font-size:.91rem;line-height:1.55;margin:0;max-width:850px;font-weight:400}
h1,h2,h3,h4{font-family:'Manrope',sans-serif;color:#edf5fc!important;font-weight:650!important;letter-spacing:-.025em}
h1{font-size:1.8rem}h2{font-size:1.4rem}h3{font-size:1.08rem}h4{font-size:.98rem}
p,li,.stMarkdown,.stText,.stCaption{font-weight:400;color:#d8e4f0}
.section-note{color:#9aacc2;font-size:.86rem;line-height:1.6}
[data-testid="stMetric"]{background:linear-gradient(145deg,#172d45,#12243a);border:1px solid #29445e;border-radius:17px;padding:17px 19px;box-shadow:0 9px 25px rgba(0,0,0,.16);min-height:112px}
[data-testid="stMetricLabel"]{color:#9db1c7!important;font-weight:500!important;font-size:.82rem}
[data-testid="stMetricValue"]{color:#f3f8fd!important;font-family:'Manrope',sans-serif;font-weight:700!important}
[data-testid="stMetricDelta"]{font-weight:500!important}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{border-radius:11px;min-height:41px;font-weight:600!important;transition:all .16s ease}
.stButton>button,.stDownloadButton>button{background:#1a3048;color:#dce8f5;border:1px solid #35516b}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#25cbbb;color:#65e6d9;background:#203c55}
[class*="st-key-relevant_"] button,[class*="st-key-not_relevant_"] button{color:#ffffff!important}
.retrieved-information{color:#ffffff!important;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:linear-gradient(100deg,#0b8f88,#16b8a9)!important;color:#fff!important;border:1px solid #22cabb!important;box-shadow:0 7px 18px rgba(14,177,164,.18)}
.stButton>button[kind="primary"]:hover,.stFormSubmitButton>button[kind="primary"]:hover{background:#0d9f97!important}
.stTextInput label,.stTextArea label,.stSelectbox label,.stMultiSelect label,.stSlider label,.stNumberInput label,.stFileUploader label,.stRadio label,.stCheckbox label{color:#c4d3e2!important;font-weight:600!important}
.stTextInput input,.stTextArea textarea,.stNumberInput input,[data-baseweb="select"]>div{background:#10243a!important;color:#edf5fc!important;border:1px solid #35516b!important;border-radius:11px!important}
.stTextInput input,.stNumberInput input{min-height:43px}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"]{background:#142a41!important;border:1px solid #35516b!important}
[data-baseweb="popover"] [role="option"]{color:#e6eff8!important}
[data-testid="stFileUploader"]{background:#132940;border:1px dashed #3c7182;border-radius:16px;padding:15px}
[data-testid="stFileUploader"] section{background:transparent!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(145deg,rgba(23,45,68,.97),rgba(17,35,54,.97));border:1px solid #29445e!important;border-radius:16px!important;box-shadow:0 8px 24px rgba(0,0,0,.13)}
[data-testid="stExpander"]{background:#142940;border:1px solid #29445e;border-radius:13px;overflow:hidden}
[data-testid="stExpander"] summary{font-weight:600!important;color:#dce8f5}
[data-testid="stDataFrame"]{border:1px solid #29445e;border-radius:13px;overflow:hidden;background:#142940}
[data-testid="stAlert"]{border-radius:12px;background:#17334b;color:#e4eef8}
hr{border-color:#29445e}
.result-card{background:linear-gradient(145deg,#172d45,#12243a);border:1px solid #2b4962;border-radius:16px;padding:18px 20px;margin:0 0 13px;box-shadow:0 7px 22px rgba(0,0,0,.15)}
.result-title{font-family:'Manrope',sans-serif;font-size:1.03rem;color:#f0f6fc;font-weight:700}
.result-meta{color:#9aafc5;font-size:.8rem;margin:5px 0 12px}
.result-snippet{background:#10253a;border-left:3px solid #19c6b4;border-radius:0 10px 10px 0;padding:13px 15px;color:#d3e1ee;line-height:1.7;font-size:.92rem;overflow-wrap:anywhere}
.score-pill{display:inline-block;background:#123c49;border:1px solid #1c746f;color:#72e6d9;padding:4px 9px;border-radius:20px;font-size:.75rem;font-weight:600}
.info-panel{background:#15354a;border:1px solid #27616a;border-radius:14px;padding:15px 17px;color:#c9e9e8;line-height:1.65}
.small-muted{font-size:.8rem;color:#91a7bd}.footer{border-top:1px solid #29445e;margin-top:34px;padding-top:15px;color:#829bb5;font-size:.77rem}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,#0d9f97,#42d6c6)}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid #29445e}
[data-testid="stTabs"] button[role="tab"]{border-radius:10px 10px 0 0;color:#9eb2c8}
[data-testid="stTabs"] button[aria-selected="true"]{color:#5de0d3;border-bottom-color:#19c6b4}
[data-testid="stRadio"] label,[data-testid="stCheckbox"] label{color:#dce8f5!important}
[data-testid="stSlider"] [role="slider"]{background:#19c6b4;border-color:#19c6b4}
@media(max-width:850px){.block-container{padding:1rem .9rem 2rem}.hero{padding:18px}.hero h1{font-size:1.55rem}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# INDEX CACHING: BM25 DOES NOT LOAD THE SEMANTIC MODEL.
# Semantic embeddings are persisted per user + corpus fingerprint on disk.
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False, max_entries=12)
def get_bm25_resources(user_id, corpus_version):
    frame = load_document_chunks(user_id)
    index = build_bm25_index(frame["text"].tolist()) if not frame.empty else None
    return frame, index


def semantic_cache_path(user_id, corpus_version):
    """Stable, user-isolated cache path; corpus changes produce a new cache."""
    import hashlib
    fingerprint = hashlib.sha256(repr(corpus_version).encode("utf-8")).hexdigest()
    project_dir = Path(__file__).resolve().parent
    return project_dir / "data" / "semantic_cache" / f"user_{int(user_id)}" / f"{fingerprint}.npy"


@st.cache_resource(show_spinner=False, max_entries=8)
def get_semantic_resources(user_id, corpus_version):
    frame = load_document_chunks(user_id)
    if frame.empty:
        return None, None
    model = load_semantic_model()
    cache_path = semantic_cache_path(user_id, corpus_version)
    vectors = build_semantic_index(frame["text"].tolist(), model, cache_path=cache_path)
    return model, vectors


@st.cache_resource(show_spinner=False, max_entries=24)
def get_filtered_bm25_resources(user_id, corpus_version, allowed_ids):
    frame = load_document_chunks(user_id)
    frame = frame[frame["document_id"].isin(allowed_ids)].reset_index(drop=True)
    index = build_bm25_index(frame["text"].tolist()) if not frame.empty else None
    return frame, index


@st.cache_resource(show_spinner=False, max_entries=24)
def get_filtered_semantic_resources(user_id, corpus_version, allowed_ids):
    full_frame = load_document_chunks(user_id)
    if full_frame.empty:
        return None, None, None
    model, full_vectors = get_semantic_resources(user_id, corpus_version)
    positions = full_frame.index[full_frame["document_id"].isin(allowed_ids)].to_numpy()
    sub_frame = full_frame.iloc[positions].reset_index(drop=True)
    sub_vectors = full_vectors[positions] if len(positions) else None
    return sub_frame, model, sub_vectors


def export_excel(frame):
    try:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            frame.to_excel(writer, index=False, sheet_name="DocSearch")
        return buffer.getvalue()
    except Exception:
        return None


def add_exports(frame, stem, key_prefix):
    csv_bytes = frame.to_csv(index=False).encode("utf-8-sig")
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", csv_bytes, f"{stem}.csv", "text/csv", key=f"{key_prefix}_csv")
    xlsx = export_excel(frame)
    if xlsx:
        c2.download_button(
            "Download Excel", xlsx, f"{stem}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key_prefix}_xlsx",
        )


def format_bytes(value):
    value = int(value or 0)
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.2f} MB"


def safe_highlight(text, query):
    safe = html.escape(str(text))
    words = [w for w in str(query).split() if len(w) > 2]
    if not words:
        return safe
    import re
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True)) + r")(?!\w)", re.I)
    return pattern.sub(
        lambda m: '<mark style="background:#fff0bd;color:#604b16;border-radius:3px;padding:1px 2px;">'
        + m.group(0) + "</mark>",
        safe,
    )


def run_search(query, method, frame, bm25, top_k, model=None, vectors=None):
    if method == "BM25 Search":
        return bm25_search(query, frame, bm25, top_k)
    if method == "Semantic Search":
        return semantic_search(query, frame, model, vectors, top_k)
    return hybrid_search(query, frame, bm25, model, vectors, top_k)


def diversify_results(results, per_document=2):
    """Avoid filling the result list with near-duplicate chunks from one file."""
    if results.empty or "document_id" not in results.columns:
        return results
    kept, counts = [], {}
    for idx, row in results.iterrows():
        doc_id = row["document_id"]
        if counts.get(doc_id, 0) >= per_document:
            continue
        kept.append(idx)
        counts[doc_id] = counts.get(doc_id, 0) + 1
    return results.loc[kept].reset_index(drop=True)


def expected_filename(value):
    return Path(str(value).replace("\\", "/")).name.casefold().strip()


def render_result_cards(results, query, method, user_id):

    query_key = hashlib.sha256(
        query.encode("utf-8")
    ).hexdigest()[:12]

    for rank, (_, row) in enumerate(results.iterrows(), start=1):

        score = float(row.get("relevance_score", 0))

        title = str(
            row.get("document_name", "Document")
        )

        page = row.get("page_number")

        page_text = (
            f"Page {int(page)}"
            if pd.notna(page)
            else "Page not available"
        )

        file_type = str(
            row.get("file_type", "")
        ).upper()

        chunk_no = row.get("chunk_number", "—")

        document_id = int(row.get("document_id", 0))

        chunk_id = (
            int(chunk_no)
            if pd.notna(chunk_no)
            else 0
        )

        result = row.to_dict()

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(f"### {rank}. {title}")

            with col2:
                st.metric(
                    "Relevance signal",
                    f"{score:.2f}"
                )

            st.caption(
                f"{file_type}  ·  {page_text}  ·  Passage {chunk_no}"
            )

            st.markdown("**Retrieved information**")

            passage_text = str(row.get("text", ""))

            st.markdown(
                f'<div class="retrieved-information">{html.escape(passage_text)}</div>',
                unsafe_allow_html=True,
            )

            st.divider()

            
        # SAVE RESULT AND FEEDBACK BUTTONS

        col1, col2, col3 = st.columns([1.5, 1.5, 3])

        with col1:

            if st.button(
                "☆ Save result",
                key=f"save_{user_id}_{query_key}_{document_id}_{chunk_id}"
            ):

                try:

                    save_search_result(
                        user_id,
                        query,
                        method,
                        result
                    )

                    st.success("Result saved successfully.")

                except Exception as exc:

                    st.error(f"Could not save result: {exc}")

        with col2:

            if st.button(
                "👍 Relevant",
                key=f"relevant_{user_id}_{query_key}_{document_id}_{chunk_id}"
            ):

                try:

                    save_search_feedback(
                        user_id,
                        query,
                        method,
                        result,
                        True
                    )

                    st.success("Thank you! Feedback recorded as Relevant.")

                except Exception as exc:

                    st.error(f"Could not save feedback: {exc}")

        with col3:

            if st.button(
                "👎 Not Relevant",
                key=f"not_relevant_{user_id}_{query_key}_{document_id}_{chunk_id}"
            ):

                try:

                    save_search_feedback(
                        user_id,
                        query,
                        method,
                        result,
                        False
                    )

                    st.success("Thank you! Feedback recorded as Not Relevant.")

                except Exception as exc:

                    st.error(f"Could not save feedback: {exc}")

        # RETRIEVAL DETAILS

        with st.expander("View retrieval details", expanded=False):

            a, b = st.columns(2)

            a.metric(
                "Raw ranking score",
                f'{float(row.get("score", 0)):.4f}'
            )

            b.metric(
                "Normalized display signal",
                f"{score:.3f}"
            )

            st.caption(
                "These are ranking signals, not confidence probabilities."
            )

# ---------------------------------------------------------------------
# AUTHENTICATION
# ---------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    st.markdown(
        '<div class="hero"><div class="hero-kicker">YOUR PRIVATE KNOWLEDGE WORKSPACE</div>'
        '<h1>DocSearch</h1><p>Find useful answers hidden inside your business documents. '
        'Search policies, reports and operating documents from one workspace.</p></div>',
        unsafe_allow_html=True,
    )
    _, center, _ = st.columns([1, 1.15, 1])
    with center:
        sign_in, create_account = st.tabs(["Sign in", "Create workspace"])
        with sign_in:
            st.subheader("Welcome back")
            with st.form("login_form"):
                identifier = st.text_input("Username or email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
            if submitted:
                account = authenticate_user(identifier, password)
                if account:
                    st.session_state.user = account
                    st.session_state.page = PAGES[0]
                    st.rerun()
                else:
                    st.error("The username/email or password is incorrect.")
        with create_account:
            st.subheader("Create your private workspace")
            with st.form("register_form"):
                username = st.text_input("Username")
                email = st.text_input("Email")
                password_1 = st.text_input("Password (minimum 8 characters)", type="password")
                password_2 = st.text_input("Confirm password", type="password")
                created = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if created:
                if password_1 != password_2:
                    st.error("The passwords do not match.")
                else:
                    try:
                        register_user(username, email, password_1)
                        st.success("Workspace created. Sign in to continue.")
                    except ValueError as exc:
                        st.error(str(exc))
    st.stop()

user = st.session_state.user
uid = user["id"]
if "page" not in st.session_state or st.session_state.page not in PAGES:
    st.session_state.page = PAGES[0]

# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION + USER WORKSPACE
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">✦ DocSearch</div><div class="brand-sub">BUSINESS DOCUMENT INTELLIGENCE</div>', unsafe_allow_html=True)
    st.divider()
    nav_icons = {
        "Dashboard": "▦", "Upload Documents": "＋", "Document Search": "⌕",
        "Document Library": "▤", "Saved Results": "☆", "Evaluation": "◫",
    }
    for page_name in PAGES:
        selected = st.session_state.page == page_name
        if st.button(
            f"{nav_icons.get(page_name, '•')}   {page_name}",
            key="nav_" + page_name,
            type="primary" if selected else "secondary",
            use_container_width=True,
        ):
            st.session_state.page = page_name
            st.rerun()
    st.divider()
    st.caption(f"Signed in as {user['username']}")
    if st.button("Sign out", use_container_width=True, key="sign_out"):
        st.session_state.user = None
        st.session_state.pop("last_search", None)
        st.rerun()
    st.caption("Private workspace · PDF · DOCX · TXT")

page = st.session_state.page
docs = get_all_documents(uid)
chunk_count = get_chunk_count(uid)
corpus_version = get_corpus_fingerprint(uid)

page_descriptions = {
    "Dashboard": "A clear view of your business document workspace.",
    "Upload Documents": "Add company documents and make their contents searchable.",
    "Document Library": "Find and manage the documents in your workspace.",
    "Document Search": "Find relevant information across your uploaded business documents.",
    "Saved Results": "Keep important passages together and revisit them whenever you need.",
    "Evaluation": "View retrieval metrics calculated from existing search feedback.",
}
st.markdown(
    f'<div class="hero"><div class="hero-kicker">DOCUMENT INTELLIGENCE WORKSPACE</div>'
    f'<h1>{html.escape(page)}</h1><p>{page_descriptions[page]}</p></div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# DASHBOARD + SEARCH ANALYTICS
# ---------------------------------------------------------------------

if page == "Dashboard":
    analytics = get_analytics_overview(uid)
    history = get_search_history(uid, 1000)
    total_size = sum(d[3] or 0 for d in docs)
    method_data = get_search_method_distribution(uid)
    popular_queries = get_popular_search_queries(uid, 10)
    feedback = get_search_feedback_stats(uid)

    st.markdown(
        '<div class="section-note">A live overview of your documents, retrieval activity and user feedback.</div>',
        unsafe_allow_html=True,
    )

    # Top-level workspace cards
    st.subheader("Workspace Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Documents", f'{analytics["total_documents"]:,}')
    c2.metric("Indexed Passages", f'{analytics["total_passages"]:,}')
    c3.metric("Total Searches", f'{analytics["total_searches"]:,}')
    c4.metric("Average Search Time", f'{analytics["average_latency"]:.0f} ms')
    st.caption(f"Storage used: {format_bytes(total_size)}")

    # Interactive dashboard controls
    st.divider()
    st.subheader("Search Analytics")
    ctl1, ctl2, ctl3 = st.columns([1, 1, 2])
    with ctl1:
        period_label = st.selectbox(
            "Time period", ["Last 7 days", "Last 30 days", "Last 90 days", "All available"],
            index=1, key="dash_period",
        )
    with ctl2:
        trend_metric = st.selectbox(
            "Trend metric", ["Searches", "Average latency", "Average results"],
            index=0, key="dash_trend_metric",
        )
    with ctl3:
        st.caption("Tip: hover over chart points for details. Use the toolbar to zoom, pan, reset or download a chart.")

    period_days = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "All available": None}[period_label]
    hist_df = pd.DataFrame(history, columns=["Query", "Method", "Results", "Latency (ms)", "Created At"])
    if not hist_df.empty:
        hist_df["Created At"] = pd.to_datetime(hist_df["Created At"], errors="coerce")
        hist_df = hist_df.dropna(subset=["Created At"])
        if period_days is not None and not hist_df.empty:
            cutoff = pd.Timestamp.now() - pd.Timedelta(days=period_days)
            hist_df = hist_df[hist_df["Created At"] >= cutoff]
        hist_df["Date"] = hist_df["Created At"].dt.date

    # Build the daily series from actual search history, so the selected period is respected.
    if not hist_df.empty:
        daily_frame = (
            hist_df.groupby("Date", as_index=False)
            .agg(Searches=("Query", "size"), **{"Average latency": ("Latency (ms)", "mean"), "Average results": ("Results", "mean")})
            .sort_values("Date")
        )
    else:
        daily_frame = pd.DataFrame(columns=["Date", "Searches", "Average latency", "Average results"])

    chart_left, chart_right = st.columns([1.55, 1])
    with chart_left:
        st.markdown("### Search activity")
        if not daily_frame.empty:
            y_col = {"Searches": "Searches", "Average latency": "Average latency", "Average results": "Average results"}[trend_metric]
            if PLOTLY_AVAILABLE:
                fig = px.area(
                    daily_frame, x="Date", y=y_col, markers=True,
                    color_discrete_sequence=["#3478EE"],
                    template="plotly_dark",
                    labels={"Date": "Date", y_col: trend_metric},
                )
                fig.update_traces(
                    line=dict(width=3, color="#19c6b4"),
                    fillcolor="rgba(25,198,180,0.16)",
                    marker=dict(size=7, color="#ffffff", line=dict(width=2, color="#19c6b4")),
                    hovertemplate="<b>%{x|%d %b %Y}</b><br>" + trend_metric + ": %{y:.2f}<extra></extra>",
                )
                fig.update_layout(
                    height=340, margin=dict(l=12, r=16, t=18, b=10),
                    hovermode="x unified", showlegend=False,
                    xaxis=dict(showgrid=False, title=None),
                    yaxis=dict(gridcolor="#29445e", zeroline=False, title=trend_metric),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dce8f5", family="DM Sans"),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False}, key="dash_activity_plot")
            else:
                st.line_chart(daily_frame.set_index("Date")[[y_col]], use_container_width=True)
        else:
            st.info("Search activity will appear here after you run a few searches.")

    with chart_right:
        st.markdown("### Search methods")
        if method_data:
            method_frame = pd.DataFrame(method_data, columns=["Search Method", "Search Count"])
            if PLOTLY_AVAILABLE:
                fig = px.pie(
                    method_frame, names="Search Method", values="Search Count", hole=0.68,
                    color_discrete_sequence=["#19c6b4", "#4c8de8", "#9b83ee"],
                    template="plotly_dark",
                )
                fig.update_traces(
                    textposition="inside", textinfo="percent",
                    hovertemplate="<b>%{label}</b><br>Searches: %{value}<br>Share: %{percent}<extra></extra>",
                    marker=dict(line=dict(color="#ffffff", width=4)),
                )
                fig.update_layout(
                    height=340, margin=dict(l=8, r=8, t=18, b=8),
                    legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dce8f5", family="DM Sans"),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "displaylogo": False}, key="dash_methods_plot")
            else:
                st.bar_chart(method_frame.set_index("Search Method"), use_container_width=True)
        else:
            st.info("Method distribution will appear after your first search.")

    # Feedback overview
    st.divider()
    st.subheader("Search Result Feedback")
    st.markdown('<div class="section-note">A summary of the relevance feedback users have already submitted.</div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Total Feedback", f'{feedback["total"]:,}')
    f2.metric("Relevant", f'{feedback["relevant"]:,}')
    f3.metric("Not Relevant", f'{feedback["not_relevant"]:,}')
    f4.metric("Relevance Rate", f'{feedback["relevance_percentage"]:.1f}%')
    if feedback["total"] > 0:
        feedback_frame = pd.DataFrame({"Feedback": ["Relevant", "Not Relevant"], "Count": [feedback["relevant"], feedback["not_relevant"]]})
        if PLOTLY_AVAILABLE:
            fig = px.pie(
                feedback_frame, names="Feedback", values="Count", hole=0.68,
                color="Feedback", color_discrete_map={"Relevant": "#19c6b4", "Not Relevant": "#ef9a68"},
                template="plotly_dark",
            )
            fig.update_traces(
                textposition="inside", textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Feedback: %{value}<br>Share: %{percent}<extra></extra>",
                marker=dict(line=dict(color="#ffffff", width=4)),
            )
            fig.update_layout(
                height=290, margin=dict(l=8, r=8, t=10, b=10),
                legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dce8f5", family="DM Sans"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "displaylogo": False}, key="dash_feedback_plot")
        else:
            st.bar_chart(feedback_frame.set_index("Feedback"), use_container_width=True)
    else:
        st.info("Relevant / Not Relevant feedback will appear here after users rate search results.")

    # Popular searches as a readable, interactive horizontal bar chart
    st.divider()
    st.subheader("Most Searched Queries")
    if popular_queries:
        query_frame = pd.DataFrame(popular_queries, columns=["Search Query", "Search Count"])
        if PLOTLY_AVAILABLE:
            query_frame = query_frame.sort_values("Search Count", ascending=True)
            fig = px.bar(
                query_frame, x="Search Count", y="Search Query", orientation="h",
                color="Search Count", color_continuous_scale=["#24566a", "#19c6b4"],
                template="plotly_dark",
            )
            fig.update_layout(
                height=max(260, min(440, 48 * len(query_frame))),
                margin=dict(l=10, r=12, t=15, b=10), coloraxis_showscale=False,
                xaxis=dict(title="Search count", gridcolor="#29445e", zeroline=False),
                yaxis=dict(title=None, showgrid=False),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dce8f5", family="DM Sans"),
            )
            fig.update_traces(hovertemplate="<b>%{y}</b><br>Searches: %{x}<extra></extra>", marker_line_width=0, opacity=0.92)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "displaylogo": False}, key="dash_queries_plot")
        else:
            st.dataframe(query_frame, use_container_width=True, hide_index=True)
    else:
        st.info("Search queries will appear here after you use Document Search.")

    # Recent workspace activity
    st.divider()
    st.subheader("Workspace Activity")
    left, right = st.columns(2)
    with left:
        st.markdown("### Recently Added Documents")
        if docs:
            for doc in docs[:5]:
                st.write(f"📄 {doc[1]}")
                st.caption(f"{str(doc[2]).upper()} · {doc[5] or 'General'} · {format_bytes(doc[3])}")
        else:
            st.info("Your document library is empty. Start by uploading a PDF, DOCX or TXT file.")
    with right:
        st.markdown("### Latest Search")
        if history:
            latest = history[0]
            st.write(latest[0])
            st.caption(f"{latest[1]} · {latest[3]:.2f} ms")
            st.caption(f"Retrieved passages: {latest[2]}")
        else:
            st.info("No searches performed yet.")

    st.divider()
    st.subheader("How DocSearch Works")
    st.markdown(
        '<div class="info-panel">Upload policies, reports, guidelines and operating documents. '
        'Ask a question in everyday language and DocSearch ranks the passages that are most relevant. '
        'Each result points back to its source document and page when page information is available.</div>',
        unsafe_allow_html=True,
    )
    for title, detail in [
        ("Keyword Retrieval · BM25", "Fast matching for names, policy terms, codes and exact phrases."),
        ("Meaning-Based Retrieval · Semantic", "Finds passages that express a similar meaning, even when wording differs."),
        ("Balanced Retrieval · Hybrid", "Combines keyword and semantic rankings to balance exact matches and meaning."),
    ]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(f'<div class="section-note">{detail}</div>', unsafe_allow_html=True)
    st.caption("Privacy: documents, indexed passages, feedback and search history are scoped to the signed-in account.")

# ---------------------------------------------------------------------
# UPLOAD
# ---------------------------------------------------------------------
elif page == "Upload Documents":
    st.subheader("Add documents to your workspace")
    st.markdown('<div class="section-note">Supported formats: searchable PDF, Word DOCX and plain-text TXT. '
                'Documents are extracted and indexed for retrieval. Identical files already in your workspace are detected and skipped.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.5])
    with c1:
        category = st.selectbox("Document category", ["General", "HR", "Finance", "Legal", "IT", "Operations", "Research", "Other"])
    with c2:
        description = st.text_input("Description (optional)", placeholder="e.g. Employee leave and attendance guidelines")
    uploads = st.file_uploader(
        "Choose documents", type=["pdf", "docx", "txt"], accept_multiple_files=True,
        help="You can upload multiple files at once.",
    )
    if uploads:
        st.info(f"{len(uploads)} file(s) selected.")
        if st.button("Process and add documents", type="primary", use_container_width=True):
            progress = st.progress(0)
            successful, failed, duplicates = 0, [], []
            for index, uploaded in enumerate(uploads):
                try:
                    file_bytes = uploaded.getvalue()
                    file_hash = hashlib.sha256(file_bytes).hexdigest()
                    duplicate = get_duplicate_document(uid, file_hash)
                    if duplicate:
                        duplicates.append(
                            f"{uploaded.name}: identical to '{duplicate[1]}' already in your workspace."
                        )
                        progress.progress((index + 1) / len(uploads))
                        continue

                    with tempfile.TemporaryDirectory() as temp_dir:
                        file_path = Path(temp_dir) / Path(uploaded.name).name
                        file_path.write_bytes(file_bytes)
                        processed = process_document(file_path, chunk_size=350, overlap=60)
                        if not processed:
                            failed.append(f"{uploaded.name}: no readable text found")
                        else:
                            save_processed_document(file_path, processed, uid, category, description)
                            successful += 1
                except Exception as exc:
                    failed.append(f"{uploaded.name}: {exc}")
                progress.progress((index + 1) / len(uploads))
            st.session_state.pop("last_search", None)
            if successful:
                st.success(f"{successful} document(s) added successfully.")
            if duplicates:
                st.warning("Duplicate files were skipped:")
                for message in duplicates:
                    st.write(f"• {message}")
            for message in failed:
                st.error(message)
            if not successful and not duplicates and not failed:
                st.info("No documents were processed.")
            st.info("The search index will refresh automatically when you next search.")
    st.markdown(
        '<div class="small-muted">Note: image-only/scanned PDFs may not contain extractable text. '
        'They need OCR before their contents can be searched.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# DOCUMENT LIBRARY
# ---------------------------------------------------------------------
elif page == "Document Library":
    st.subheader("Your document library")
    if not docs:
        st.info("No documents uploaded yet.")
    else:
        st.caption(f"{len(docs)} document(s) · {chunk_count} indexed passages")
        name_filter = st.text_input("Find a document", placeholder="Search by filename...")
        filtered_docs = [d for d in docs if name_filter.casefold() in d[1].casefold()]
        table = pd.DataFrame([
            {
                "Document": d[1], "Type": str(d[2]).upper(),
                "Category": d[5] or "General", "Size": format_bytes(d[3]),
                "Uploaded": str(d[4]), "Passages": None,
            }
            for d in filtered_docs
        ])
        st.dataframe(table.drop(columns=["Passages"]), use_container_width=True, hide_index=True)
        with st.expander("Export document list"):
            add_exports(table, "documind_document_library", "library")
        if filtered_docs:
            st.divider()
            st.markdown("### Manage document details")
            options = {f"{d[1]} · ID {d[0]}": d for d in filtered_docs}
            selected_label = st.selectbox("Select a document", list(options))
            selected_doc = options[selected_label]
            categories = ["General", "HR", "Finance", "Legal", "IT", "Operations", "Research", "Other"]
            current_category = selected_doc[5] if selected_doc[5] in categories else "Other"
            with st.form("edit_document_form"):
                display_name = st.text_input("Document name", value=selected_doc[1])
                new_category = st.selectbox("Category", categories, index=categories.index(current_category))
                new_description = st.text_input("Description", value=selected_doc[6] or "")
                save_details = st.form_submit_button("Save changes", type="primary")
            if save_details:
                if not display_name.strip():
                    st.error("Document name cannot be empty.")
                else:
                    update_document(selected_doc[0], uid, display_name.strip(), new_category, new_description.strip())
                    st.success("Document details updated.")
                    st.rerun()
            st.divider()
            if st.button("Delete selected document", key="delete_doc"):
                st.session_state.confirm_delete = selected_doc[0]
            if st.session_state.get("confirm_delete") == selected_doc[0]:
                st.warning("This permanently removes the document and its indexed passages.")
                yes, no = st.columns(2)
                if yes.button("Confirm delete", type="primary"):
                    delete_document(selected_doc[0], uid)
                    st.session_state.pop("confirm_delete", None)
                    st.session_state.pop("last_search", None)
                    st.success("Document deleted.")
                    st.rerun()
                if no.button("Cancel"):
                    st.session_state.pop("confirm_delete", None)
                    st.rerun()

# ---------------------------------------------------------------------
# INTELLIGENT SEARCH
# ---------------------------------------------------------------------
elif page == "Document Search":
    st.subheader("Search across your business documents")
    st.markdown(
        '<div class="section-note">Ask a direct question. Results show the most relevant text passages '
        'with their source document and page information.</div>',
        unsafe_allow_html=True,
    )
    if not docs:
        st.info("Upload business documents before searching.")
    else:
        query = st.text_input(
            "Your question",
            placeholder="e.g. What approvals are required before purchasing new equipment?",
            key="search_query_input",
        )
        c1, c2 = st.columns([1.2, 1])
        with c1:
            method = st.selectbox("Retrieval approach", ["Hybrid Search", "BM25 Search", "Semantic Search"],
                                  help="Hybrid balances exact keyword matches and meaning. BM25 is usually the fastest.")
        with c2:
            top_k = st.selectbox("Number of passages", [3, 5, 10], index=1)
        c3, c4 = st.columns(2)
        available_categories = sorted({d[5] or "General" for d in docs})
        available_types = sorted({str(d[2]).lower() for d in docs})
        with c3:
            category_filter = st.selectbox("Category", ["All categories"] + available_categories)
        with c4:
            type_filter = st.selectbox("File type", ["All types"] + available_types)
        if st.button("Search documents", type="primary", use_container_width=True):
            if not query.strip():
                st.warning("Enter a question to search.")
            else:
                allowed_ids = tuple(sorted(
                    d[0] for d in docs
                    if (category_filter == "All categories" or (d[5] or "General") == category_filter)
                    and (type_filter == "All types" or str(d[2]).lower() == type_filter)
                ))
                if not allowed_ids:
                    st.warning("No documents match the selected filters.")
                else:
                    started = time.perf_counter()
                    try:
                        with st.spinner("Searching and ranking relevant passages..."):
                            frame, bm25 = get_filtered_bm25_resources(uid, corpus_version, allowed_ids)
                            if frame.empty:
                                results = pd.DataFrame()
                            elif method == "BM25 Search":
                                results = run_search(query, method, frame, bm25, top_k)
                            else:
                                semantic_frame, model, vectors = get_filtered_semantic_resources(uid, corpus_version, allowed_ids)
                                if semantic_frame is None or semantic_frame.empty:
                                    results = pd.DataFrame()
                                else:
                                    results = run_search(query, method, semantic_frame, bm25, top_k, model, vectors)
                            results = diversify_results(results, per_document=2)
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        add_search_history(uid, query.strip(), method, len(results), elapsed_ms)
                        st.session_state.last_search = {
                            "query": query.strip(), "method": method, "results": results,
                            "elapsed_ms": elapsed_ms, "chunks_searched": len(frame),
                        }
                    except Exception as exc:
                        st.error(f"Search could not be completed: {exc}")
                        st.session_state.pop("last_search", None)

        last = st.session_state.get("last_search")
        if last:
            st.divider()
            st.markdown("### Retrieved information")
            st.caption(
                f'{len(last["results"])} passage(s) · {last["method"]} · '
                f'{last["elapsed_ms"]:.0f} ms · {last["chunks_searched"]:,} passages searched'
            )
            if last["results"].empty:
                st.info("No matching passages were found. Try different keywords or use Hybrid/Semantic Search.")
            else:
                export_frame = last["results"].copy()
                export_frame.insert(0, "Search query", last["query"])
                export_frame.insert(1, "Retrieval method", last["method"])
                add_exports(export_frame, "documind_search_results", "search_results")
                render_result_cards(last["results"], last["query"], last["method"], uid)

# ---------------------------------------------------------------------
# SAVED RESULTS
# ---------------------------------------------------------------------
elif page == "Saved Results":
    st.subheader("Your saved business information")
    st.markdown(
        '<div class="section-note">Save useful passages from Document Search and return to them later. '
        'Each saved item keeps its original query, source document and page reference.</div>',
        unsafe_allow_html=True,
    )
    saved = get_saved_results(uid, 1000)
    search_saved = st.text_input("Find a saved result", placeholder="Search query, document name or saved passage...")
    if not saved:
        st.info("You have not saved any results yet. Open Document Search and select ‘Save result’ on a useful passage.")
    else:
        filtered = [r for r in saved if search_saved.casefold() in " ".join([str(r[1]), str(r[4]), str(r[8])]).casefold()]
        st.caption(f"{len(filtered)} saved result(s)")
        if not filtered:
            st.info("No saved results match your search.")
        for item in filtered:
            (saved_id, query_text, saved_method, document_id, document_name, file_type,
             page_number, chunk_number, passage_text, saved_at, source_available) = item
            with st.container(border=True):
                st.markdown(f"**{html.escape(document_name)}**")
                meta = f"{str(file_type or '').upper()} · {('Page ' + str(page_number)) if page_number is not None else 'Page unavailable'} · Passage {chunk_number if chunk_number is not None else '—'}"
                st.caption(meta)
                st.markdown(f"**Original query:** {html.escape(query_text)}")
                st.write(passage_text)
                st.caption(f"Saved {saved_at} · {saved_method}")
                if not source_available:
                    st.warning("The original document is no longer in your library. This saved text is retained for reference, but its source cannot be opened.")
                left, right = st.columns([1, 5])
                with left:
                    if st.button("Remove", key=f"remove_saved_{saved_id}"):
                        delete_saved_result(saved_id, uid)
                        st.success("Saved result removed.")
                        st.rerun()
                with right:
                    if source_available:
                        st.caption("Source document is still available in Document Library.")

# ---------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------
elif page == "Evaluation":
    from core.evaluation import RELEVANT, NOT_RELEVANT, UNJUDGED

    st.subheader("Evaluation")
    st.caption(
        "Retrieval metrics are calculated automatically from the Relevant / Not Relevant "
        "feedback already given on search results. No extra judging or evaluation history."
    )

    last = st.session_state.get("last_search")
    if not last or last.get("results") is None or last["results"].empty:
        st.info("Run a search in Document Search first. Then return here to view its evaluation.")
    else:
        results = last["results"].copy().reset_index(drop=True)
        query_text = str(last["query"])
        method_text = str(last["method"])
        feedback_map = get_search_feedback_for_query(uid, query_text, method_text)
        result_records = results.to_dict(orient="records")
        judgments = []
        rows = []

        for rank, result in enumerate(result_records, start=1):
            key = (int(result.get("document_id", -1)), int(result.get("chunk_number", -1)))
            feedback = feedback_map.get(key)
            if feedback is None:
                judgment = UNJUDGED
            else:
                judgment = RELEVANT if feedback["is_relevant"] else NOT_RELEVANT
            judgments.append(judgment)
            rows.append({
                "Rank": rank,
                "Document": str(result.get("document_name", "Document")),
                "Passage": result.get("chunk_number", "—"),
                "Existing feedback": judgment,
            })

        st.markdown(f'**Query:** "{query_text}"  ·  **Method:** {method_text}')
        max_k = len(result_records)
        k_options = sorted(set([v for v in (1, 3, 5, 10) if v <= max_k] + [max_k]))
        default_k = 5 if 5 in k_options else max_k
        k_value = st.selectbox(
            "Evaluate top-K results", k_options,
            index=k_options.index(default_k), key=f"evaluation_k_{uid}",
        )

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        judged_count = sum(value != UNJUDGED for value in judgments)
        relevant_in_current_results = sum(value == RELEVANT for value in judgments)
        known_relevant_total = sum(1 for value in feedback_map.values() if value["is_relevant"])

        first, second = st.columns(2)
        first.metric("Results with feedback", f"{judged_count}/{len(result_records)}")
        second.metric("Relevant results in this ranking", relevant_in_current_results)

        # Recall uses only relevant passages already labeled for this exact query
        # and method. It is not full-corpus recall unless all relevant passages
        # in the corpus have been labeled by the user.
        metrics = calculate_metrics(judgments, known_relevant_total or None, int(k_value))
        st.markdown("### Retrieval Metrics")
        metric_cols = st.columns(4)
        for col, metric_name, metric_value in zip(metric_cols, metrics.keys(), metrics.values()):
            shown = f"{metric_value:.4f}" if isinstance(metric_value, (int, float)) else metric_value
            col.metric(metric_name, shown)

        if judged_count == 0:
            st.warning(
                "No existing feedback matches this query and search method yet. "
                "Use the existing Relevant / Not Relevant feedback on the search results."
            )
        elif judged_count < len(result_records):
            st.info(
                "Some results have no feedback yet. Metrics that need those missing judgments "
                "will show 'Not enough judgments'."
            )

        st.caption(
            "Recall@K uses relevant passages already labeled for this query and search method; "
            "it is not a full-corpus recall score unless all relevant passages have been labeled."
        )


# ---------------------------------------------------------------------
# SIMPLE GUIDED NAVIGATION
# ---------------------------------------------------------------------
st.divider()
page_index = PAGES.index(st.session_state.page)
back, next_col = st.columns(2)
with back:
    if st.button("← Back", disabled=page_index == 0, use_container_width=True, key="guided_back"):
        st.session_state.page = PAGES[page_index - 1]
        st.rerun()
with next_col:
    if st.button("Next →", disabled=page_index == len(PAGES) - 1, type="primary", use_container_width=True, key="guided_next"):
        st.session_state.page = PAGES[page_index + 1]
        st.rerun()
st.caption(f"Workspace guide · Step {page_index + 1} of {len(PAGES)}")

st.markdown(
    '<div class="footer">DOCSEARCH · BUSINESS DOCUMENT RETRIEVAL &nbsp; | &nbsp; '
    'Private workspace · BM25 · Semantic Search · Hybrid Retrieval</div>',
    unsafe_allow_html=True,
)

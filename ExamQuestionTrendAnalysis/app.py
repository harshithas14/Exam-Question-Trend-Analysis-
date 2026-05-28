from typing import Optional

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF

from finds import load_dataset, learn_find_s, predict_find_s, hypothesis_to_string

st.set_page_config(
    page_title="VTU Exam Question Trend Analysis",
    page_icon="🧠",
    layout="wide",
)

DATA_PATH = "dataset.csv"


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


def inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
        body, [data-testid='stAppViewContainer'] { background: radial-gradient(circle at top left, #1b2838, #090a0f); }
        .stApp { color: #f5f6fa; }
        .stButton>button { background: linear-gradient(135deg, #1abc9c, #16a085); color: white; }
        .metric-card { padding: 18px; border-radius: 18px; background: linear-gradient(135deg, #0f1926, #162334); box-shadow: 0 18px 30px rgba(0, 0, 0, 0.35); border: 1px solid rgba(255, 255, 255, 0.08); }
        .animated-card { animation: float 3s ease-in-out infinite; }
        .card-headers { font-size: 14px; color: #7f8c8d; margin-bottom: 6px; }
        .card-value { font-size: 26px; font-weight: 700; color: #ffffff; }
        .section-title { color: #dcdfe6; }
        @keyframes float { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(-6px); } }
        .footer-box { padding: 18px; border-radius: 16px; background: rgba(255,255,255,0.04); color: #dfe6e9; }
        .pdf-button>button { background: #ff6b6b; border-color: #ff4757; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def filter_dataset(df: pd.DataFrame, search_term: str) -> pd.DataFrame:
    if not search_term:
        return df
    mask = (
        df["Module"].str.contains(search_term, case=False, na=False)
        | df["Topic"].str.contains(search_term, case=False, na=False)
        | df["Difficulty"].str.contains(search_term, case=False, na=False)
        | df["Important"].str.contains(search_term, case=False, na=False)
    )
    return df[mask]


def summary_metrics(df: pd.DataFrame) -> dict:
    total = len(df)
    important = len(df[df["Important"] == "Yes"])
    repeated = len(df[df["Repeated"] == "Yes"])
    frequent = len(df[df["Frequent"] == "Yes"])
    top_module = df[df["Important"] == "Yes"]["Module"].mode().iloc[0]
    top_topic = df[df["Repeated"] == "Yes"]["Topic"].value_counts().head(1).index[0]
    return {
        "total": total,
        "important": important,
        "repeated": repeated,
        "frequent": frequent,
        "important_pct": round(important / total * 100, 1),
        "top_module": top_module,
        "top_topic": top_topic,
    }


def create_pdf_report(df: pd.DataFrame, hypothesis: dict, summary: dict, prediction: Optional[dict] = None) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "VTU Exam Question Trend Report", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 8, "Generated from the Find-S algorithm analysis", ln=True)
    pdf.ln(6)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Summary Metrics", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 7, f"Total questions: {summary['total']}", ln=True)
    pdf.cell(0, 7, f"Important questions: {summary['important']} ({summary['important_pct']}%)", ln=True)
    pdf.cell(0, 7, f"Repeated questions: {summary['repeated']}", ln=True)
    pdf.cell(0, 7, f"Frequent questions: {summary['frequent']}", ln=True)
    pdf.cell(0, 7, f"Top important module: {summary['top_module']}", ln=True)
    pdf.cell(0, 7, f"Most repeated topic: {summary['top_topic']}", ln=True)
    pdf.ln(8)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Find-S Hypothesis", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 7, hypothesis_to_string(hypothesis))
    if prediction:
        pdf.ln(6)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Latest Prediction", ln=True)
        pdf.set_font("Arial", size=11)
        pdf.multi_cell(0, 7, f"Prediction: {prediction['result']}")
        pdf.multi_cell(0, 7, f"Confidence: {prediction['confidence']}%")
        pdf.multi_cell(0, 7, f"AI recommendation: {prediction['recommendation']}")
    pdf_bytes = pdf.output(dest="S").encode("latin-1")
    return pdf_bytes


def styled_card(title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class='metric-card animated-card'>
            <div class='card-headers'>{title}</div>
            <div class='card-value'>{value}</div>
            <div style='color:#95a5a6; margin-top:8px; font-size:13px;'>{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_header() -> None:
    st.markdown(
        """
        <div style='background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); padding: 26px 30px; border-radius: 24px; margin-bottom: 24px;'>
            <h1 style='color: #f5f6fa; margin: 0; font-size: 2.5rem;'>🧠 VTU Exam Question Trend Analysis</h1>
            <p style='color: #dfe6e9; font-size: 1rem; margin-top: 12px;'>Modern student-friendly dashboard for syllabus review, prediction, and Find-S algorithm insights.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_sidebar() -> str:
    st.sidebar.markdown("# 📘 VTU AI & ML Lab")
    st.sidebar.markdown("---")
    nav = st.sidebar.radio(
        "Navigate",
        [
            "🏠 Overview",
            "📄 Dataset Explorer",
            "🧩 Hypothesis",
            "🔮 Prediction",
            "📊 Analytics",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<div style='color:#c8d6e5;'>VTU-styled trend analysis tool for exam-focused learning and smart revision planning.</div>",
        unsafe_allow_html=True,
    )
    return nav


def show_overview(df: pd.DataFrame, hypothesis: dict) -> None:
    st.markdown("## Overview")
    summary = summary_metrics(df)
    st.write(
        "Explore AI & ML exam trends with VTU-targeted analytics. This tool helps learners focus on repeated, frequent, and important questions using a simple Find-S model."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        styled_card("Total Questions", str(summary["total"]), "Complete syllabus snapshot")
    with c2:
        styled_card("Important Questions", f"{summary['important']}", f"{summary['important_pct']}% of dataset")
    with c3:
        styled_card("Repeated Topics", str(summary["repeated"]), "High priority revision")
    with c4:
        styled_card("Frequent Questions", str(summary["frequent"]), "Exam trend strength")

    st.markdown("### VTU Trend Highlights")
    st.info(
        f"Top important module: {summary['top_module']}  ·  Most repeated topic: {summary['top_topic']}"
    )

    st.markdown("### What this tool offers")
    st.markdown(
        "- Interactive question importance prediction, trained on VTU question patterns.\n"
        "- Modular analytics with charts, trend comparison, and repeated topic insights.\n"
        "- Downloadable PDF report for exam preparation summaries."
    )

    with st.expander("View generated Find-S hypothesis"): 
        show_hypothesis_section(hypothesis)


def render_dataset_table(df: pd.DataFrame) -> None:
    st.markdown("## Dataset Explorer")
    st.markdown(
        "Search, filter, and download the exam dataset. You can use search terms like module, topic, difficulty or importance."
    )
    search_term = st.text_input("Search dataset")
    filtered = filter_dataset(df, search_term)

    st.markdown(f"**Displaying {len(filtered)} rows**")
    st.dataframe(filtered.reset_index(drop=True), height=460)

    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Dataset",
        data=csv,
        file_name="vtu_question_trend_dataset.csv",
        mime="text/csv",
    )


def render_hypothesis_summary(hypothesis: dict) -> None:
    st.markdown("## Find-S Hypothesis")
    if not hypothesis:
        st.error("No positive examples found to create a hypothesis.")
        return

    st.markdown(
        "<div style='background: linear-gradient(135deg, #12232e, #1c2833); padding: 20px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.08);'>"
        f"<h4 style='color:#a5b1c2; margin:0 0 8px 0;'>Final hypothesis derived from positive examples</h4>"
        f"<p style='color:#f5f6fa; margin:0; font-size:1rem;'>{hypothesis_to_string(hypothesis)}</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.write(
        "The Find-S algorithm treats only important questions as positive examples and generalizes attributes only when necessary."
    )


def calculate_confidence(hypothesis: dict, example: dict) -> float:
    if not hypothesis:
        return 0.0
    specific_attrs = [attr for attr, val in hypothesis.items() if val != "?"]
    if not specific_attrs:
        return 50.0
    match_count = sum(1 for attr in specific_attrs if hypothesis[attr] == example[attr])
    confidence = match_count / len(specific_attrs) * 100
    return round(confidence, 1)


def build_recommendation(result: str, confidence: float) -> str:
    if result == "Important":
        return (
            "Prioritize this question in your VTU revision plan. It aligns with repeated and high-impact question trends. "
            f"Confidence: {confidence}%"
        )
    if result == "Not Important":
        return (
            "Review this topic after high-priority questions. The current VTU trend does not strongly support it. "
            f"Confidence: {confidence}%"
        )
    return "Prediction is not available due to an incomplete hypothesis."


def show_prediction_section(hypothesis: dict, df: pd.DataFrame) -> None:
    st.markdown("## Prediction Lab")
    st.markdown("Use the form below to predict whether a VTU AI & ML question is likely IMPORTANT.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            selected_module = st.selectbox("Module", sorted(df["Module"].unique()))
            selected_marks = st.selectbox("Marks", [10, 5])
        with col2:
            selected_repeated = st.selectbox("Repeated", ["Yes", "No"])
            selected_frequent = st.selectbox("Frequent", ["Yes", "No"])
            selected_difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
        submitted = st.form_submit_button("🔍 Predict Importance")

    if submitted:
        example = {
            "Module": selected_module,
            "Marks": selected_marks,
            "Repeated": selected_repeated,
            "Frequent": selected_frequent,
            "Difficulty": selected_difficulty,
        }
        with st.spinner("Analyzing question attributes..."):
            result = predict_find_s(hypothesis, example)
            confidence = calculate_confidence(hypothesis, example)
            recommendation = build_recommendation(result, confidence)

        if result == "Important":
            st.success(f"✅ IMPORTANT QUESTION — Confidence {confidence}%")
        elif result == "Not Important":
            st.error(f"❌ NOT IMPORTANT QUESTION — Confidence {confidence}%")
        else:
            st.warning("⚠️ Prediction unavailable: incomplete hypothesis.")

        st.markdown("---")
        st.markdown("### Selected Question Attributes")
        st.write(example)
        st.markdown("### AI Recommendation")
        st.info(recommendation)

        report_data = {
            "result": result,
            "confidence": confidence,
            "recommendation": recommendation,
        }
        report_bytes = create_pdf_report(df, hypothesis, summary_metrics(df), report_data)
        st.download_button(
            label="📄 Download Report as PDF",
            data=report_bytes,
            file_name="vtu_find_s_report.pdf",
            mime="application/pdf",
            key="report_pdf",
        )

def show_hypothesis_section(hypothesis):
    import streamlit as st
    st.subheader("Generated Find-S Hypothesis")
    st.success("Hypothesis generated successfully!")
    if isinstance(hypothesis, dict):
        for key, value in hypothesis.items():
            st.write(f"**{key}** : {value}")
    else:
        st.write(hypothesis)


def show_analytics(df: pd.DataFrame, hypothesis: dict) -> None:
    st.markdown("## Analytics Dashboard")
    st.markdown("Explore exam trends, module comparison, repeated topics, and how the Find-S hypothesis performs.")

    summary = summary_metrics(df)
    st.markdown("### Accuracy Analysis")

    important_rows = df[df["Important"] == "Yes"]
    predicted_important = df.apply(
        lambda row: predict_find_s(hypothesis, {
            "Module": row["Module"],
            "Marks": row["Marks"],
            "Repeated": row["Repeated"],
            "Frequent": row["Frequent"],
            "Difficulty": row["Difficulty"],
        }) == "Important",
        axis=1,
    )
    matched_positive = np.sum(predicted_important & (df["Important"] == "Yes"))
    coverage = np.sum(predicted_important) / len(df) * 100
    precision = matched_positive / max(1, len(important_rows)) * 100

    st.metric("Hypothesis Coverage", f"{coverage:.1f}%")
    st.metric("Important Match", f"{precision:.1f}%")
    st.metric("Important Questions", str(summary["important"]))

    st.markdown("### Module-wise Trend Comparison")
    module_counts = df.groupby(["Module", "Important"]).size().unstack(fill_value=0)
    fig_module, ax_module = plt.subplots(figsize=(10, 5))
    module_counts.plot(kind="bar", ax=ax_module, color=["#00a8ff", "#ff4757"])
    ax_module.set_title("Important vs Not Important by Module")
    ax_module.set_ylabel("Question Count")
    ax_module.legend(title="Important")
    ax_module.tick_params(axis="x", rotation=45)
    st.pyplot(fig_module)

    col1, col2 = st.columns((2, 1))
    with col1:
        st.markdown("### Most Repeated Topics")
        repeated_topics = df[df["Repeated"] == "Yes"]["Topic"].value_counts().head(6)
        fig_repeat, ax_repeat = plt.subplots(figsize=(8, 4))
        repeated_topics.plot(kind="barh", color="#1abc9c", ax=ax_repeat)
        ax_repeat.invert_yaxis()
        ax_repeat.set_title("Top Repeated Topics")
        st.pyplot(fig_repeat)

    with col2:
        st.markdown("### Top Important Questions")
        important_table = df[df["Important"] == "Yes"].sort_values(["Marks", "Repeated"], ascending=[False, True])
        st.table(important_table[["Module", "Topic", "Marks", "Repeated", "Difficulty"]].head(6))

    st.markdown("### Visual Trend Summary")
    col3, col4 = st.columns(2)
    with col3:
        counts = df["Important"].value_counts()
        fig_pie, ax_pie = plt.subplots(figsize=(5, 4))
        ax_pie.pie(
            counts,
            labels=[f"{label} ({value})" for label, value in zip(counts.index, counts.values)],
            autopct="%1.1f%%",
            startangle=140,
            colors=["#00b894", "#ff7675"],
            wedgeprops={"edgecolor": "black", "linewidth": 0.4},
        )
        ax_pie.set_title("Important vs Not Important")
        ax_pie.axis("equal")
        st.pyplot(fig_pie)

    with col4:
        fig_diff, ax_diff = plt.subplots(figsize=(5, 4))
        sns.countplot(data=df, x="Difficulty", hue="Important", palette=["#00a8ff", "#ff6b6b"], ax=ax_diff)
        ax_diff.set_title("Difficulty vs Importance")
        st.pyplot(fig_diff)

    st.markdown("### Correlation Insights")
    encoded = df.copy()
    encoded["Marks"] = encoded["Marks"].astype(int)
    encoded["Repeated"] = encoded["Repeated"].map({"Yes": 1, "No": 0})
    encoded["Frequent"] = encoded["Frequent"].map({"Yes": 1, "No": 0})
    encoded["Difficulty"] = encoded["Difficulty"].map({"Easy": 1, "Medium": 2, "Hard": 3})
    encoded["Important"] = encoded["Important"].map({"Yes": 1, "No": 0})
    corr = encoded[["Marks", "Repeated", "Frequent", "Difficulty", "Important"]].corr()
    fig_heat, ax_heat = plt.subplots(figsize=(6, 4))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax_heat)
    ax_heat.set_title("Attribute Correlation Heatmap")
    st.pyplot(fig_heat)

    st.markdown("---")
    st.success(
        "The analytics above help VTU students identify which modules and topics are gaining exam importance. Use this to plan focused revision."
    )


def show_footer() -> None:
    st.markdown("---")
    st.markdown(
        "<div class='footer-box'>"
        "<strong>Exam Question Trend Analysis</strong> | VTU AI & ML revision assistant built with Streamlit, Pandas, Seaborn, and Find-S algorithm logic. "
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_styles()
    with st.spinner("Loading VTU dataset and UI experience..."):
        df = load_data()
        hypothesis = learn_find_s(df)

    page = show_sidebar()
    show_header()

    if page == "🏠 Overview":
        show_overview(df, hypothesis)
    elif page == "📄 Dataset Explorer":
        render_dataset_table(df)
    elif page == "🧩 Hypothesis":
        render_hypothesis_summary(hypothesis)
    elif page == "🔮 Prediction":
        render_hypothesis_summary(hypothesis)
        show_prediction_section(hypothesis, df)
    elif page == "📊 Analytics":
        show_analytics(df, hypothesis)

    show_footer()


if __name__ == "__main__":
    main()

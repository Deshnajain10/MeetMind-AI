
import streamlit as st
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="MeetMind AI",
    page_icon="🧠",
    layout="wide"
)

# Professional dashboard design
st.markdown("""
<style>
.stApp {
    background: #F5F6FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #172554, #4338CA, #7C3AED);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #E0E7FF;
    font-size: 16px;
}

.section-title {
    color: #1E2B55;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

.info-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E2E5F0;
    min-height: 110px;
}

.info-card h3 {
    color: #64748B;
    font-size: 14px;
    margin: 0;
}

.info-card h2 {
    color: #312E81;
    font-size: 28px;
    margin-top: 10px;
}

.stButton > button {
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
}

.stButton > button:hover {
    background: #3730A3;
    color: white;
    border: none;
}

.result-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E5F0;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #64748B;
    padding: 20px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# Text summarization
def summarize_text(text, sentence_count=3):

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) <= sentence_count:
        return sentences

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(sentences)

    scores = cosine_similarity(matrix, matrix).sum(axis=1)

    ranked = sorted(
        range(len(sentences)),
        key=lambda i: scores[i],
        reverse=True
    )

    selected = sorted(ranked[:sentence_count])

    return [sentences[i] for i in selected]


# Action item extraction
def extract_action_items(text):

    keywords = [
        "will", "must", "need to", "should",
        "assigned", "responsible", "deadline",
        "complete", "prepare", "send", "submit",
        "review", "create", "finish"
    ]

    sentences = re.split(r'(?<=[.!?])\s+', text)

    actions = []

    for sentence in sentences:
        sentence = sentence.strip()

        if sentence and any(
            word in sentence.lower() for word in keywords
        ):
            actions.append(sentence)

    return actions


# Main header
st.markdown("""
<div class="hero">
    <h1>🧠 MeetMind AI</h1>
    <p>Intelligent Meeting Management & Productivity Assistant</p>
    <p>Turn meeting discussions into meaningful summaries and actionable tasks.</p>
</div>
""", unsafe_allow_html=True)


# Dashboard overview
st.markdown(
    '<div class="section-title">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <h3>AI Capabilities</h3>
        <h2>02</h2>
        <p>Summary & Action Extraction</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <h3>Output Formats</h3>
        <h2>03</h2>
        <p>Summary, Tasks & Report</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <h3>System Status</h3>
        <h2>Ready</h2>
        <p>Waiting for meeting notes</p>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# Meeting input section
st.markdown(
    '<div class="section-title">📝 Meeting Workspace</div>',
    unsafe_allow_html=True
)

st.write("Enter your meeting information below.")

meeting_title = st.text_input(
    "Meeting Title",
    placeholder="Example: Weekly Team Meeting"
)

meeting_notes = st.text_area(
    "Meeting Discussion / Notes",
    height=230,
    placeholder="Paste your meeting discussion here..."
)

st.write("")

generate = st.button(
    "✨ Generate Meeting Summary",
    use_container_width=True
)


# Generate results
if generate:

    if not meeting_title.strip():
        st.warning("Please enter a meeting title.")

    elif not meeting_notes.strip():
        st.warning("Please enter meeting notes.")

    else:

        summary = summarize_text(meeting_notes)
        actions = extract_action_items(meeting_notes)

        total_sentences = len([
            s for s in re.split(r'(?<=[.!?])\s+', meeting_notes)
            if s.strip()
        ])

        st.divider()

        st.markdown(
            '<div class="section-title">📋 Meeting Results</div>',
            unsafe_allow_html=True
        )

        st.subheader("📌 Meeting Summary")

        with st.container(border=True):
            st.write("**Meeting:**", meeting_title)

            for point in summary:
                st.write("• " + point)

        st.subheader("✅ Action Items")

        with st.container(border=True):

            if actions:
                for action in actions:
                    st.write("☐ " + action)
            else:
                st.info("No clear action items were detected.")

        st.subheader("📊 Meeting Statistics")

        a, b, c = st.columns(3)

        a.metric("Total Sentences", total_sentences)
        b.metric("Summary Points", len(summary))
        c.metric("Action Items", len(actions))

        report = "\n".join([
            "MEETING: " + meeting_title,
            "",
            "MEETING SUMMARY",
            *summary,
            "",
            "ACTION ITEMS",
            *["- " + item for item in actions]
        ])

        st.download_button(
            "📥 Download Meeting Report",
            report,
            file_name="meeting_summary.txt",
            mime="text/plain",
            use_container_width=True
        )

        st.success("Meeting report generated successfully!")


# Footer
st.markdown("""
<div class="footer">
    MeetMind AI | Python • NLP • TF-IDF • Streamlit
    <br>
    AI-Powered Meeting Summarization & Productivity
</div>
""", unsafe_allow_html=True)

"""Streamlit frontend — clean minimal design."""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from nlp_processor import preprocess

# ── Matplotlib 全局样式 ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": "#333333",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#333333",
    "grid.color": "#eeeeee",
    "font.family": "sans-serif",
})

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="NLP Preprocessor", page_icon=":material/text_snippet:", layout="wide")

# ── 极简 CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    h1, h2, h3 { color: #1a1a1a !important; }
    .stMetric label { color: #666 !important; font-size: 0.85rem !important; }
    .stMetric [data-testid="stMetricValue"] { color: #1a1a1a !important; font-size: 1.8rem !important; }
    div[data-testid="stExpander"] { border: 1px solid #e5e5e5; border-radius: 8px; }
    hr { border-color: #e5e5e5 !important; }
    .stTabs [data-baseweb="tab"] { font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# ── Title ────────────────────────────────────────────────────────────────────
st.title("NLP Text Preprocessor")
st.caption("NLTK + spaCy · English text cleaning pipeline")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    source = st.radio("Text source", ["Upload .txt file", "Sample: Alice in Wonderland"])
    uploaded = None
    if source == "Upload .txt file":
        uploaded = st.file_uploader("Upload .txt", type=["txt"])
    top_n = st.slider("Top N words", 5, 50, 20)

# ── Load text ────────────────────────────────────────────────────────────────
text = None
if source == "Upload .txt file" and uploaded:
    text = uploaded.read().decode("utf-8")
elif source == "Sample: Alice in Wonderland":
    from pathlib import Path
    sample = Path(__file__).parent / "alice.txt"
    if sample.exists():
        text = sample.read_text(encoding="utf-8")

if not text:
    st.info("Upload a .txt file or select the sample to begin.")
    st.stop()

# ── Process ──────────────────────────────────────────────────────────────────
with st.spinner("Processing..."):
    result = preprocess(text, top_n)

# ── Metrics ──────────────────────────────────────────────────────────────────
m1, m2, m3 = st.columns(3)
m1.metric("Original Tokens", f"{result['original_token_count']:,}")
m2.metric("Cleaned Tokens", f"{result['cleaned_token_count']:,}")
reduction = 1 - result["cleaned_token_count"] / max(result["original_token_count"], 1)
m3.metric("Reduction", f"{reduction:.1%}")

st.divider()

# ── Pipeline ─────────────────────────────────────────────────────────────────
st.subheader("Preprocessing Pipeline")

steps = [
    ("Original Text", result["original_text"]),
    ("Lowercase", result["lowercase"]),
    ("Digits Removed", result["no_digits"]),
    ("Punctuation Removed", result["no_punctuation"]),
]
for label, content in steps:
    with st.expander(label):
        st.code(content[:3000], language=None)

col_a, col_b = st.columns(2)
with col_a:
    with st.expander("Tokens (first 80)"):
        st.write(result["tokens"][:80])
    with st.expander("Lemmatized (first 80)"):
        st.write(result["lemmas"][:80])
with col_b:
    with st.expander("Stopwords Removed (first 80)"):
        st.write(result["tokens_no_stop"][:80])

st.divider()

# ── Top N ────────────────────────────────────────────────────────────────────
st.subheader(f"Top {top_n} Words")

df = pd.DataFrame(result["top_words"], columns=["Word", "Frequency"])
df.index = range(1, len(df) + 1)

fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.32)))
bars = ax.barh(df["Word"][::-1], df["Frequency"][::-1], color="#4a6fa5", edgecolor="white", height=0.65)
ax.set_xlabel("Frequency", fontsize=11)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.dataframe(df, use_container_width=True)

st.divider()

# ── Word Cloud ───────────────────────────────────────────────────────────────
st.subheader("Word Cloud")
wc = WordCloud(
    width=900, height=400,
    background_color="white",
    colormap="Blues",
    max_words=120,
    contour_width=0,
).generate(" ".join(result["lemmas"]))

fig_wc, ax_wc = plt.subplots(figsize=(12, 5))
ax_wc.imshow(wc, interpolation="bilinear")
ax_wc.axis("off")
fig_wc.tight_layout()
st.pyplot(fig_wc)
plt.close(fig_wc)

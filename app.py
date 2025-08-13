import streamlit as st
from transformers import pipeline

# Set page config
st.set_page_config(page_title="AI Text Summarizer", page_icon="📝", layout="centered")

# Title
st.title("📝 AI Text Summarizer")
st.write("Enter a long piece of text and I'll summarize it for you using AI.")

# Input text
text_input = st.text_area("✍️ Paste your text here:", height=200)

# Slider for summary length
max_length = st.slider("📏 Maximum summary length:", 20, 200, 100)
min_length = st.slider("📏 Minimum summary length:", 10, max_length, 30)

# Summarizer
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# Summarize button
if st.button("🔍 Summarize"):
    if text_input.strip():
        with st.spinner("Summarizing..."):
            summary = summarizer(text_input, max_length=max_length, min_length=min_length, do_sample=False)
            st.subheader("📄 Summary")
            st.success(summary[0]['summary_text'])
    else:
        st.warning("Please enter some text first.")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using [Streamlit](https://streamlit.io/) and 🤗 Transformers")

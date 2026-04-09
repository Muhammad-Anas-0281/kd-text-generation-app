import streamlit as st
from model import load_models, generate_text

# Page config
st.set_page_config(page_title="KD vs GPT-2", layout="centered")

st.title("⚔️ KD vs GPT-2 (Small) Comparison")
st.markdown("Compare distilled model with GPT-2 baseline")

# Load models once
@st.cache_resource
def get_models():
    return load_models()

(kd_tokenizer, kd_model), (gpt2_tokenizer, gpt2_model) = get_models()

# Sidebar settings
st.sidebar.header("⚙️ Settings")
temperature = st.sidebar.slider("Temperature", 0.1, 1.5, 0.8)
max_length = st.sidebar.slider("Max Length", 20, 200, 100)
top_k = st.sidebar.slider("Top-K", 10, 100, 50)

# Input
prompt = st.text_area("Enter your prompt:", height=150)

# Generate button
if st.button("Generate"):
    if prompt.strip() == "":
        st.warning("Please enter some text")
    else:

        # ===== KD MODEL OUTPUT =====
        st.subheader("🧠 KD Model")
        st.caption("⚡ Distilled, efficient model")

        with st.spinner("Generating KD output..."):
            kd_output = generate_text(
                kd_tokenizer, kd_model,
                prompt, max_length, temperature, top_k
            )

        st.markdown("### 📄 KD Output")
        st.text_area("KD Output", kd_output, height=450)

        st.divider()

        # ===== GPT-2 OUTPUT =====
        st.subheader("🤖 GPT-2 (Small)")
        st.caption("📊 Baseline model")

        with st.spinner("Generating GPT-2 output..."):
            gpt2_output = generate_text(
                gpt2_tokenizer, gpt2_model,
                prompt, max_length, temperature, top_k
            )

        st.markdown("### 📄 GPT-2 Output")
        st.text_area("GPT-2 Output", gpt2_output, height=450)
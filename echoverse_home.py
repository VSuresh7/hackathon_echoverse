import streamlit as st
import io
import os
from huggingface_hub import InferenceClient

st.set_page_config(page_title="EchoVerse", layout="centered", page_icon="🎙")

def add_custom_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #800080, #ADD8E6); /* Lavender to Light Blue */
            background-size: cover;
            animation: gradient-animation 10s ease infinite; /* Optional: add subtle animation */
        }
        @keyframes gradient-animation {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        /* Style for the logo in the sidebar */
        .sidebar .sidebar-content {
            padding-top: 0; /* Adjust padding if needed */
        }
        .logo-container {
            position: fixed; /* Fix the position */
            top: 50px; /* Distance from top */
            left: 30px; /* Distance from left */
            z-index: 1000; /* Ensure it's above other content */
        }
        .logo-img {
            width: 180px; /* Adjust logo size as needed */
            height: auto;
        }

        .st-key-genaud button{
            background-color: #800080;
        }

        /* Set specific text to white */
        h1, h2, label {
            color: white;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )

add_custom_styles()

# --- Get API Token from Environment Variable for Direct Execution ---
HF_API_KEY = os.getenv("HF_TOKEN")
if not HF_API_KEY:
    st.error("Please set your Hugging Face API key in the HF_TOKEN environment variable.")
    st.stop()

# Cache the InferenceClient to improve performance
@st.cache_resource
def get_inference_client(api_key):
    return InferenceClient(
        provider="fal-ai",
        api_key=api_key,
    )

client = get_inference_client(HF_API_KEY)

st.markdown(
    "<h1 style='margin-top: 0px;'>EchoVerse - AI Audiobook Creator</h1>",
    unsafe_allow_html=True,
)

# ---------------- Streamlit Inputs ----------------
text_input = st.text_area("Enter text manually:", "Type your text")

uploaded_file = st.file_uploader("Or upload a TXT file:", type=["txt"])
if uploaded_file is not None:
    text_input = uploaded_file.read().decode("utf-8")
    st.success("TXT file loaded successfully!")

# Add Tone selection widget
st.subheader("Select Voice Parameters")

selected_tone = st.selectbox(
    "Choose a tone:",
    ("neutral", "suspence", "inspiring")
)

# ---------------- TTS Generation ----------------
if st.button("Generate Speech", key="genaud"):
    if text_input.strip() == "":
        st.warning("Please enter some text or upload a TXT file!")
    else:
        with st.spinner("Generating speech..."):
            try:
                # Use the ResembleAI/chatterbox model as requested
                audio_bytes = client.text_to_speech(
                    text_input,
                    model="ResembleAI/chatterbox"
                )

                audio_file = io.BytesIO(audio_bytes)

                st.success("Audio generated successfully!")
                st.audio(audio_file, format="audio/wav")
                st.download_button(
                    "⬇ Download Audio",
                    audio_file,
                    file_name="speech.wav",
                    mime="audio/wav"
                )
            except Exception as e:
                st.error(f"Failed to generate audio: {e}")
                st.info("Please check your API token and try again. You may also be experiencing a network issue.")
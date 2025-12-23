import streamlit as st
import sys
import os


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.pipeline import TextGenerationPipeline

st.set_page_config(layout="wide")
st.title("The Psychoanalysis Duel")
st.write("Enter a prompt and let Freud and Jung finish the thought.")


@st.cache_resource
def load_models():
    jung = TextGenerationPipeline(5000, 50)
    freud = TextGenerationPipeline(5000, 50)
    jung.load_pipeline("jung_2layer_50cap")
    freud.load_pipeline("freud_2layer_50cap")
    return jung, freud

try:
    jung_pipe, freud_pipe = load_models()
    
    prompt = st.text_input("Starting Phrase:", "The unconscious mind is")
    words_to_gen = st.slider("Words to generate", 10, 100, 30)

    if st.button("Analyze"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.header("C.G. Jung")
            result_j = jung_pipe.generate(prompt, next_words=words_to_gen)
            st.info(result_j)
            
        with col2:
            st.header("Sigmund Freud")
            result_f = freud_pipe.generate(prompt, next_words=words_to_gen)
            st.success(result_f)
except Exception as e:
    st.error(f"Models not found. Please run scripts/train.py first! Error: {e}")
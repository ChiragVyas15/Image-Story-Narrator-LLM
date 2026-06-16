"""
Image-to-Story Converter (100% Free Version)
---------------------------------------------
A Streamlit app that turns an uploaded image into a short story with
narrated audio — using only FREE models, no paid API needed.

Pipeline:
    Image (.jpg/.png)
        -> BLIP (local, free)          : describes what's in the image
        -> Flan-T5-Large (local, free) : writes a short story from that description
        -> HF TTS API (free token)     : narrates the story as audio

Only ONE key needed (free):
    HUGGINGFACE_API_TOKEN -> get at https://huggingface.co/settings/tokens

Run locally:
    streamlit run app.py

Deploy:
    Hugging Face Spaces -> Streamlit SDK
    Add HUGGINGFACE_API_TOKEN as a Secret in Space Settings
"""

import os
import time
from typing import Any

import requests
import streamlit as st
from PIL import Image
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    BlipForConditionalGeneration,
    BlipProcessor,
)

# ---------------------------------------------------------------------------
# API Key (only one free key needed - for TTS only)
# ---------------------------------------------------------------------------
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN", "")

TTS_API_URL = (
    "https://api-inference.huggingface.co/models/espnet/kan-bayashi_ljspeech_vits"
)

# ---------------------------------------------------------------------------
# Custom CSS (inline - no external file needed for deployment)
# ---------------------------------------------------------------------------
css_code = """
<style>
[data-testid="stAppViewContainer"] { background-color: #0e1117; }
[data-testid="stHeader"]           { background-color: rgba(0,0,0,0); }
h1, h2, h3                         { color: #f5f5f5; }
.stButton > button {
    border-radius: 8px;
    border: 1px solid #4a4a4a;
}
</style>
"""

# ---------------------------------------------------------------------------
# Streamlit page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Image-to-Story Converter", page_icon="🖼️")
st.markdown(css_code, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def progress_bar(amount_of_time: int) -> None:
    """
    A cosmetic progress bar that fills over time, then disappears.
    Gives the user visual feedback while models run.
    :param amount_of_time: number of steps (each ~0.04 s)
    """
    progress_text = "Please wait, Generative models hard at work..."
    my_bar = st.progress(0, text=progress_text)
    for percent_complete in range(amount_of_time):
        time.sleep(0.04)
        my_bar.progress(percent_complete + 1, text=progress_text)
    time.sleep(1)
    my_bar.empty()


# ---------------------------------------------------------------------------
# Stage 1 - Image -> Caption   (BLIP, local, FREE)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading image captioning model (BLIP)...")
def load_blip_model():
    """
    Load BLIP image-captioning model once and cache it for the session.
    BLIP by Salesforce is a vision-language model that generates a
    text description of any image.
    """
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    return processor, model


def generate_text_from_image(image_path: str) -> str:
    """
    Stage 1: Feed an image into BLIP and get a one-sentence caption back.

    Steps:
        1. Open the image and convert it to RGB
        2. Pass it through the BLIP processor (resize, normalize, tokenize)
        3. Run model.generate() to predict the most likely caption tokens
        4. Decode the token IDs back into a readable string

    :param image_path: path to the uploaded image on disk
    :return: generated caption, e.g. "a dog running on a sunny beach"
    """
    processor, model = load_blip_model()

    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    output_ids = model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(output_ids[0], skip_special_tokens=True)

    print(f"[BLIP] Caption: {caption}")
    return caption


# ---------------------------------------------------------------------------
# Stage 2 - Caption -> Story   (Flan-T5-Large, local, FREE - replaces OpenAI)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading story generation model (Flan-T5-Large)...")
def load_story_model():
    """
    Load Google's Flan-T5-Large model once and cache it.

    WHY Flan-T5-Large instead of OpenAI GPT?
    -----------------------------------------
    - 100% FREE - no API key, no credit card, runs locally
    - Instruction-tuned - follows prompts like 'write a story about X'
    - Small enough (~800MB) to run on CPU in a free Hugging Face Space
    - Direct model loading avoids pipeline() task-name errors
    """
    model_name = "google/flan-t5-large"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def generate_story_from_text(scenario: str) -> str:
    """
    Stage 2: Turn a one-line image caption into a short story using Flan-T5.

    Steps:
        1. Build a prompt instructing the model to write a 50-word story
        2. Tokenize the prompt (convert text -> token IDs, truncate to 512)
        3. Run model.generate() with beam search
        4. Decode the output token IDs back into readable text

    :param scenario: caption generated by BLIP in Stage 1
    :return: short story (approx 50 words)
    """
    tokenizer, model = load_story_model()

    prompt = (
        f"Write a creative and engaging story in under 50 words "
        f"based on this scene: {scenario}"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    output_ids = model.generate(
        **inputs,
        max_length=200,
        num_beams=4,
        early_stopping=True,
    )

    story = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"[Flan-T5] Story: {story}")
    return story


# ---------------------------------------------------------------------------
# Stage 3 - Story -> Speech   (HF Inference API, FREE with HF token)
# ---------------------------------------------------------------------------
def generate_speech_from_text(
    message: str,
    output_path: str = "generated_audio.flac",
) -> str:
    """
    Stage 3: Convert the story into narrated audio using ESPnet TTS
    via Hugging Face's Inference API.

    Steps:
        1. Send a POST request with the story text and HF token as auth
        2. The API returns raw audio bytes (FLAC format)
        3. Write the bytes to a local file
        4. Streamlit reads and plays the file

    :param message: story text to narrate
    :param output_path: file path to save the audio
    :return: path to the saved .flac file
    """
    headers: dict = {"Authorization": f"Bearer {HUGGINGFACE_API_TOKEN}"}
    payload: dict = {"inputs": message}

    response = requests.post(TTS_API_URL, headers=headers, json=payload)

    if response.status_code != 200:
        raise RuntimeError(
            f"TTS API error {response.status_code}: {response.text[:200]}"
        )

    with open(output_path, "wb") as file:
        file.write(response.content)

    return output_path


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.title("🖼️ Image to Story")
        st.write("---")
        st.markdown(
            "**Pipeline**\n"
            "1. BLIP captions the image\n"
            "2. Flan-T5 writes a story\n"
            "3. TTS narrates the story\n\n"
            "**Models (all free)**\n"
            "- `blip-image-captioning-base`\n"
            "- `google/flan-t5-large`\n"
            "- `espnet/kan-bayashi_ljspeech_vits`\n\n"
            "No OpenAI key needed!"
        )
        st.write("---")

        if not HUGGINGFACE_API_TOKEN:
            st.error(
                "HUGGINGFACE_API_TOKEN not set.\n\n"
                "Add it in Space Settings -> Secrets (for deployment) "
                "or run export HUGGINGFACE_API_TOKEN=hf_... locally."
            )

    st.header("Image-to-Story Converter")
    st.caption(
        "Upload an image -> AI describes it -> AI writes a short story -> "
        "AI narrates the story as audio."
    )

    uploaded_file: Any = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image_path = uploaded_file.name
        with open(image_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        if st.button("Generate Story"):
            with st.spinner(""):
                progress_bar(100)

            with st.spinner("Captioning image with BLIP..."):
                scenario = generate_text_from_image(image_path)

            with st.spinner("Writing story with Flan-T5-Large..."):
                story = generate_story_from_text(scenario)

            with st.spinner("Generating audio with TTS..."):
                try:
                    generate_speech_from_text(story)
                    audio_ready = True
                except RuntimeError as e:
                    st.warning(f"TTS failed (model may be loading): {e}")
                    audio_ready = False

            st.success("Done!")

            with st.expander("Generated Image Caption", expanded=True):
                st.write(scenario)

            with st.expander("Generated Short Story", expanded=True):
                st.write(story)

            if audio_ready:
                st.subheader("Narrated Story")
                st.audio("generated_audio.flac")


if __name__ == "__main__":
    main()

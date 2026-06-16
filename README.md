# Image-Story-Narrator-LLM
🖼️ A multimodal AI pipeline that turns any image into a narrated short story — BLIP captions the image, Flan-T5-Large writes a creative story, and ESPnet TTS narrates it as audio. Built with Transformers and Streamlit. 100% free, no OpenAI key needed.


# 🖼️ PicToTale — AI Image-to-Story Converter

> Upload any image → AI describes it → AI writes a story → AI narrates it as audio.

A multimodal AI pipeline that transforms images into narrated short stories using three free, open-source models — no OpenAI key, no paid API required.

---

## 🚀 Live Demo
[**Try it on Hugging Face Spaces →**](https://huggingface.co/spaces/chira123/image-to-story-converter)

---

## 🧠 How It Works

```
Image (.jpg / .png)
        │
        ▼  Stage 1 — BLIP (local, free)
   "a dog running on a sunny beach"
        │
        ▼  Stage 2 — Flan-T5-Large (local, free)
   "Max raced across golden sands, the waves..."
        │
        ▼  Stage 3 — ESPnet TTS (HuggingFace API, free)
   🔊 Narrated Audio (.flac)
```

---

## ✨ Features

- 📷 **Image Captioning** — BLIP vision-language model describes any uploaded image
- ✍️ **Story Generation** — Flan-T5-Large writes a creative short story from the caption
- 🔊 **Text-to-Speech** — ESPnet VITS model narrates the story as audio
- 🌐 **Streamlit Web App** — clean, interactive UI with progress feedback
- 💸 **100% Free** — no OpenAI key, only a free HuggingFace token needed

---

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| Image Captioning | `Salesforce/blip-image-captioning-base` |
| Story Generation | `google/flan-t5-large` |
| Text-to-Speech | `espnet/kan-bayashi_ljspeech_vits` (HF Inference API) |
| Web Framework | Streamlit |
| Deep Learning | PyTorch + HuggingFace Transformers |

---

## 📁 Project Structure

```
PicToTale/
├── app.py                        ← Streamlit web app
├── Image_to_Story_FREE.ipynb     ← Step-by-step notebook
├── requirements.txt              ← Dependencies
└── README.md
```

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/ChiragVyas15/PicToTale.git
cd PicToTale
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your free HuggingFace token
Get a free token at https://huggingface.co/settings/tokens
```bash
export HUGGINGFACE_API_TOKEN=hf_your_token_here
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## 🔑 API Keys

| Key | Required For | Cost | Get It |
|-----|-------------|------|--------|
| `HUGGINGFACE_API_TOKEN` | TTS (Stage 3) only | Free | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

> Stages 1 and 2 (BLIP + Flan-T5) run fully offline — no internet or API key needed after the first model download.

---

## 📊 Model Details

| Stage | Model | Size | Runs |
|-------|-------|------|------|
| Image Captioning | `blip-image-captioning-base` | ~450MB | Local (CPU) |
| Story Generation | `google/flan-t5-large` | ~800MB | Local (CPU) |
| Text-to-Speech | `espnet/kan-bayashi_ljspeech_vits` | — | HF API (free) |

---

## 🚀 Deploy on Hugging Face Spaces

1. Create a new Space at https://huggingface.co/new-space (SDK: Streamlit)
2. Upload `app.py` and `requirements.txt`
3. Go to **Settings → Secrets** → add `HUGGINGFACE_API_TOKEN`
4. Update `README.md` header:
```yaml
---
sdk: streamlit
app_file: app.py
---
```

---

## 📌 Dataset / Pretrained Models

All models are loaded directly from HuggingFace Hub — no dataset download required.

---

## 🙌 Acknowledgements

- [BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base) by Salesforce Research
- [Flan-T5](https://huggingface.co/google/flan-t5-large) by Google
- [ESPnet VITS](https://huggingface.co/espnet/kan-bayashi_ljspeech_vits) by ESPnet
- Built with [Streamlit](https://streamlit.io) and [HuggingFace Transformers](https://huggingface.co/transformers)

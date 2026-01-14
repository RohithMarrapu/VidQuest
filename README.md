# 🎥 Multimodal Video Intelligence Chatbot

An AI-powered system that allows users to ask questions about any video by understanding its visual content, audio, and context using state-of-the-art multimodal models.

## 🚀 Features
- 🎯 Object detection using YOLO  
- 🖼️ Visual captioning with BLIP  
- 🔊 Speech-to-text transcription via Whisper  
- 🧠 Semantic search using Gemini embeddings + FAISS  
- 💬 Natural language Q&A powered by Gemini Pro  
- ⏱️ Time-based queries (e.g., "What was said at 2:10?")  
- 🌐 Interactive UI built with Gradio  

## 🛠 Tech Stack
- Python  
- YOLOv8 – Object Detection  
- BLIP – Image Captioning  
- Whisper – Audio Transcription  
- Gemini API – Embeddings & LLM  
- FAISS – Vector Search  
- OpenCV, MoviePy  
- Gradio – Web Interface  

## ⚙️ How It Works
1. Upload a video  
2. System extracts:
   - Visual frames → objects + captions  
   - Audio → transcript with timestamps  
3. Content is embedded and indexed using FAISS  
4. User questions are answered using relevant visual + audio context  

## ▶️ Run Locally
```bash
pip install -r requirements.txt
export GENAI_API_KEY=your_api_key
python app.py

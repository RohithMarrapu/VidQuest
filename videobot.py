import os
import re
import cv2
import numpy as np
import torch
import faiss
import gradio as gr
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration
import google.generativeai as genai
from moviepy.editor import VideoFileClip
from faster_whisper import WhisperModel

# ==============================
# CONFIG 
# ==============================
FRAME_SKIP = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WHISPER_MODEL_SIZE = "small"
WHISPER_COMPUTE_TYPE = "int8_float32"  

BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
CAPTION_DEVICE = "cpu"  

GENAI_API_KEY = os.getenv("GENAI_API_KEY", "AIzaSyBpH4axfoq68Uzuhn2Gpki2GGteCWyRTyo")
genai.configure(api_key=GENAI_API_KEY)

# ==============================
# GLOBAL STATE
# ==============================
STATE = {
    "video_path": None,
    "vision_ready": False,
    "audio_ready": False,

    "knowledge_texts": [],
    "knowledge_embeddings": None,
    "vector_index": None,

    "transcript_segments": [],
    "transcript_embeddings": None,
    "transcript_index": None,
    "transcript_language": None,
}

# ==============================
# LOAD MODELS
# ==============================
print("Loading YOLOv8n...")
yolo = YOLO("yolov8n.pt")

print("Loading BLIP captioning model (CPU)...")
blip_processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
blip_model = BlipForConditionalGeneration.from_pretrained(
    BLIP_MODEL_NAME,
    torch_dtype=torch.float32
).to(CAPTION_DEVICE)

print("Loading Whisper (small, int8_float32)...")
whisper = WhisperModel(
    WHISPER_MODEL_SIZE,
    device=DEVICE,
    compute_type=WHISPER_COMPUTE_TYPE
)

print("✅ All models loaded successfully.")

# ==============================
# GEMINI HELPERS
# ==============================
def get_gemini_embeddings(texts):
    vectors = []
    for text in texts:
        try:
            r = genai.embed_content(model="models/embedding-001", content=text)
            vectors.append(r["embedding"])
        except:
            vectors.append(np.zeros(768, dtype="float32"))
    return np.array(vectors, dtype="float32")

def gemini_generate(prompt):
    model = genai.GenerativeModel("models/gemini-2.5-pro")
    try:
        r = model.generate_content(prompt)
        return r.text.strip()
    except Exception as e:
        return f"Error generating answer: {e}"

def gemini_translate(text):
    return gemini_generate(f"Translate this to English:\n\n{text}")


# ==============================
# UTILS
# ==============================
TIME_RE = re.compile(r"\b(?:(\d{1,2}):)?([0-5]?\d):([0-5]?\d)\b")

def seconds_to_hhmmss(t):
    h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def hhmmss_to_seconds(s):
    parts = s.split(":")
    parts = [float(p) for p in parts]
    if len(parts) == 3: return parts[0]*3600 + parts[1]*60 + parts[2]
    if len(parts) == 2: return parts[0]*60 + parts[1]
    return None

def extract_first_timecode(text):
    match = TIME_RE.search(text)
    if match:
        h, m, s = match.groups()
        if h:
            return hhmmss_to_seconds(f"{h}:{m}:{s}"), f"{h}:{m}:{s}"
        return hhmmss_to_seconds(f"{m}:{s}"), f"{m}:{s}"

    m2 = re.search(r"after\s+(\d+)\s*seconds?", text, re.I)
    if m2:
        sec = float(m2.group(1))
        return sec, f"{sec}s"

    return None, None


# ==============================
# VISION PROCESSING
# ==============================
def build_vision_kb(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_number = 0
    knowledge = []

    print("🔍 Running object & caption analysis...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        if frame_number % FRAME_SKIP != 0:
            continue

        results = yolo(frame, imgsz=640, conf=0.3, verbose=False)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls.cpu().numpy()[0])
                label = yolo.model.names.get(cls, str(cls))
                x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])

                crop = rgb[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                inputs = blip_processor(images=crop, return_tensors="pt").to(CAPTION_DEVICE)
                out = blip_model.generate(**inputs, max_new_tokens=30)
                caption = blip_processor.decode(out[0], skip_special_tokens=True)

                knowledge.append(
                    f"At {frame_number/fps:.2f}s: {caption} (Object: {label})"
                )

    cap.release()

    STATE["knowledge_texts"] = knowledge

    if knowledge:
        emb = get_gemini_embeddings(knowledge)
        STATE["knowledge_embeddings"] = emb
        idx = faiss.IndexFlatL2(emb.shape[1])
        idx.add(emb)
        STATE["vector_index"] = idx
        STATE["vision_ready"] = True

    return len(knowledge)


# ==============================
# AUDIO TRANSCRIPTION
# ==============================
def extract_audio(video_path, out_path):
    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        raise ValueError("No audio track found.")
    clip.audio.write_audiofile(out_path, fps=16000, codec="pcm_s16le", verbose=False)
    clip.close()

def build_audio_kb(video_path):
    wav = video_path + "_audio.wav"
    try:
        extract_audio(video_path, wav)
    except Exception as e:
        return f"Audio error: {e}"

    print("🔊 Transcribing audio...")

    segs, info = whisper.transcribe(
        wav, vad_filter=True, task="transcribe"
    )

    transcript = []
    for s in segs:
        transcript.append({
            "start": float(s.start),
            "end": float(s.end),
            "text": s.text.strip()
        })

    STATE["transcript_segments"] = transcript
    STATE["transcript_language"] = info.language

    if transcript:
        lines = [f"[{seconds_to_hhmmss(s['start'])}-{seconds_to_hhmmss(s['end'])}] {s['text']}" for s in transcript]
        emb = get_gemini_embeddings(lines)
        STATE["transcript_embeddings"] = emb
        tindex = faiss.IndexFlatL2(emb.shape[1])
        tindex.add(emb)
        STATE["transcript_index"] = tindex
        STATE["audio_ready"] = True

    os.remove(wav)
    return f"Transcribed {len(transcript)} segments."


# ==============================
# ANSWERING LOGIC
# ==============================
def lookup_transcript(seconds, translate=False):
    seg = min(
        STATE["transcript_segments"],
        key=lambda s: min(abs(s["start"] - seconds), abs(s["end"] - seconds))
    )

    base = f"[{seconds_to_hhmmss(seg['start'])}-{seconds_to_hhmmss(seg['end'])}] {seg['text']}"

    if translate:
        tr = gemini_translate(seg["text"])
        return base + "\n\nEnglish:\n" + tr

    return base

def unified_answer(query):
    translate_intent = bool(re.search(r"translate|english", query, re.I))
    summary_intent   = bool(re.search(r"summarize|summary|tl;dr", query, re.I))

    # Step 1: Time-based question
    seconds, _ = extract_first_timecode(query)
    if seconds and STATE["audio_ready"]:
        return lookup_transcript(seconds, translate_intent)

    # Step 2: Transcript summary
    if summary_intent and STATE["audio_ready"]:
        full = "\n".join([s["text"] for s in STATE["transcript_segments"]])
        return gemini_generate("Summarize the following:\n" + full)

    # Step 3: Combine transcript + vision retrieval
    contexts = []

    # transcript retrieval
    if STATE["audio_ready"]:
        lines = [f"[{seconds_to_hhmmss(s['start'])}-{seconds_to_hhmmss(s['end'])}] {s['text']}"
                 for s in STATE["transcript_segments"]]
        qemb = get_gemini_embeddings([query])
        D, I = STATE["transcript_index"].search(qemb, k=min(3, len(lines)))
        contexts += [lines[i] for i in I[0]]

    # vision retrieval
    if STATE["vision_ready"]:
        qembv = get_gemini_embeddings([query])
        Dv, Iv = STATE["vector_index"].search(qembv, k=min(3, len(STATE["knowledge_texts"])))
        contexts += [STATE["knowledge_texts"][i] for i in Iv[0]]

    if contexts:
        ctx = "\n".join(contexts)
        prompt = f"""
Use the following video transcript & visual observations to answer naturally.
If referring to speech, cite timecodes.

EVIDENCE:
{ctx}

QUESTION: {query}
"""
        return gemini_generate(prompt)

    return "I don't have enough context yet. Try asking again."


# ==============================
# INTENT ROUTING
# ==============================
VISION_TRIGGER_RE = re.compile(
    r"\b("
    r"object|see|show|looks|look like|appearance|visual|frame|scene|"
    r"person|people|man|woman|boy|girl|male|female|speaker|talker|"
    r"gender|describe|identify|face|clothes|"
    r"holding|car|logo|who is|what is he|what is she"
    r")\b",
    re.I
)

AUDIO_TRIGGER_RE = re.compile(
    r"\b("
    r"say|says|saying|speech|voice|audio|dialog|conversation|talking|"
    r"translate|english|summarize|what did|what is he saying|what is she saying"
    r")\b",
    re.I
)


# ==============================
# CHAT HANDLER
# ==============================
def set_video(v):
    if v is None:
        STATE.update({
            "video_path": None,
            "vision_ready": False,
            "audio_ready": False,
            "knowledge_texts": [],
            "transcript_segments": []
        })
        return "Upload a video to start."
    STATE["video_path"] = v
    STATE["vision_ready"] = False
    STATE["audio_ready"] = False
    STATE["knowledge_texts"].clear()
    STATE["transcript_segments"].clear()
    return "✅ Video loaded. Ask anything."

def chat_handler(query, history):
    history = history or []

    if not STATE["video_path"]:
        history.append((query, "⚠️ Upload a video first."))
        return history

    # DETECT INTENT
    needs_audio = bool(AUDIO_TRIGGER_RE.search(query)) or (extract_first_timecode(query)[0] is not None)
    needs_vision = bool(VISION_TRIGGER_RE.search(query))

    # Lazy loading / first-time activation
    if needs_audio and not STATE["audio_ready"]:
        msg = build_audio_kb(STATE["video_path"])
        print(msg)

    if needs_vision and not STATE["vision_ready"]:
        n = build_vision_kb(STATE["video_path"])
        print("Vision objects:", n)

    # If neither detected, default to both
    if not needs_audio and not needs_vision:
        if not STATE["audio_ready"]:
            build_audio_kb(STATE["video_path"])
        if not STATE["vision_ready"]:
            build_vision_kb(STATE["video_path"])

    # Produce final answer
    answer = unified_answer(query)

    history.append((query, answer))
    return history


# ==============================
# UI
# ==============================
with gr.Blocks() as demo:
    gr.Markdown("# 🎥 One-Box Multimodal Video Assistant (Auto Vision + Auto Audio)")

    video_input = gr.File(label="Upload Video", file_types=[".mp4", ".mov", ".avi", ".mkv"])
    status = gr.Textbox(label="Status", interactive=False)

    chatbot = gr.Chatbot(label="Conversation")
    query_box = gr.Textbox(label="Ask Anything About the Video")
    send_button = gr.Button("Send")

    video_input.change(set_video, inputs=video_input, outputs=status)
    send_button.click(chat_handler, inputs=[query_box, chatbot], outputs=chatbot)

demo.launch()

from dotenv import load_dotenv
import os
import gradio as gr
import google.generativeai as genai

load_dotenv()

# Never hardcode keys; read from env
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("❌ GOOGLE_API_KEY not found! Please add it to your .env or HF Secrets.")

genai.configure(api_key=api_key)

# Prefer enums when available (SDK >=0.7)
try:
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
    safety_settings = [
        {"category": HarmCategory.HARM_CATEGORY_HARASSMENT, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE},
        {"category": HarmCategory.HARM_CATEGORY_HATE_SPEECH, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE},
        {"category": HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE},
        {"category": HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE},
    ]
except Exception:
    # Fallback to string-based config if enums aren't present
    safety_settings = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    ]

generation_config = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 0,
    "max_output_tokens": 8192,
}

system_instruction = (
    "you are a general chatbot. "
    "Your job is to answer the questions and build conversation. "
    "when the user gives you a task, event, or question."
)

def pick_supported_model(preferences=("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash")):
    """
    Ask the API which models this key can actually use, then pick the first
    preferred one that appears. This avoids 404s like 'model not found for v1beta'.
    """
    try:
        names = {m.name for m in genai.list_models()}
        # Some SDK builds return names without 'models/' prefix; normalize both
        normalized = names | {n.replace("models/", "") for n in names}
        for pref in preferences:
            if pref in normalized:
                return pref
    except Exception as e:
        # If listing fails, fall back to a sensible default
        print("Warning: list_models failed:", e)
    return preferences[-1]  # default to the last (1.5-flash) if unsure

model_name = pick_supported_model()
model = genai.GenerativeModel(
    model_name=model_name,   # no "models/" prefix
    generation_config=generation_config,
    system_instruction=system_instruction,
    safety_settings=safety_settings,
)

def stream_response(message, history):
    """
    Streams a Gemini response via Gradio ChatInterface.
    """
    gemini_history = []
    for human, ai in history:
        if human:
            gemini_history.append({"role": "user", "parts": [human]})
        if ai:
            gemini_history.append({"role": "model", "parts": [ai]})

    try:
        chat = model.start_chat(history=gemini_history)
        response = chat.send_message(message, stream=True)
        full = ""
        for chunk in response:
            full += getattr(chunk, "text", "") or ""
            if full:
                yield full
    except Exception as e:
        yield f"❌ Error: {e}"

demo_interface = gr.ChatInterface(
    fn=stream_response,
    textbox=gr.Textbox(
        placeholder="Ask for an excuse (e.g., Why are you late?)",
        container=False,
        autoscroll=True,
        scale=7
    ),
    title="AI CHATBOT",
    theme="soft"
)

if __name__ == "__main__":
    demo_interface.launch(debug=True, share=True)

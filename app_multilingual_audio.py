import gradio as gr
from databricks.sdk import WorkspaceClient
from gtts import gTTS
import tempfile
import os

# Initialize Databricks client
w = WorkspaceClient()
endpoint_name = "nyaya-sahayak-bns-assistant"

# UI Text in both languages
UI_TEXT = {
    "english": {
        "title": "⚖️ Nyaya-Sahayak - BNS Legal Information Assistant",
        "subtitle": "Get educational information about **Bharatiya Nyaya Sanhita (BNS) 2023** laws.",
        "features": [
            "📚 Explains applicable BNS sections for your situation",
            "🔍 Search and understand specific BNS sections",
            "💬 Ask follow-up questions for clarification",
            "⚖️ Learn about your legal rights and options",
            "🌏 Switch between English and हिंदी",
            "🎤 Speak your question or type it",
            "🔊 Get audio responses read aloud"
        ],
        "note": "**Note:** This provides general legal education, NOT personal legal advice. Always consult a licensed advocate for your specific case.",
        "chat_label": "Legal Information Chat",
        "input_placeholder": "Type your legal question or use the microphone...",
        "send_button": "Send",
        "clear_button": "🗑️ Clear Chat",
        "mic_label": "🎤 Speak (Click record, speak, then submit)",
        "examples_title": "### 📋 Example Questions",
        "examples": [
            "Someone slapped me yesterday. What can I do legally?",
            "What is BNS Section 115? Explain it to me.",
            "My phone was stolen. What sections apply?"
        ],
        "disclaimer": "**⚠️ Disclaimer:** This assistant provides general educational information about BNS 2023 laws. It does NOT provide personal legal advice. For advice specific to your situation, consult a licensed advocate who can review all details of your case."
    },
    "hindi": {
        "title": "⚖️ न्याय-सहायक - BNS कानूनी जानकारी सहायक",
        "subtitle": "**भारतीय न्याय संहिता (BNS) 2023** के कानूनों के बारे में शैक्षिक जानकारी प्राप्त करें।",
        "features": [
            "📚 आपकी स्थिति के लिए लागू BNS धाराओं की व्याख्या",
            "🔍 विशिष्ट BNS धाराओं को खोजें और समझें",
            "💬 स्पष्टीकरण के लिए अनुवर्ती प्रश्न पूछें",
            "⚖️ अपने कानूनी अधिकारों और विकल्पों के बारे में जानें",
            "🌏 English और हिंदी के बीच स्विच करें",
            "🎤 अपने प्रश्न बोलें या टाइप करें",
            "🔊 ऑडियो जवाब सुनें"
        ],
        "note": "**नोट:** यह सामान्य कानूनी शिक्षा प्रदान करता है, व्यक्तिगत कानूनी सलाह नहीं। अपने विशिष्ट मामले के लिए हमेशा लाइसेंसप्राप्त वकील से परामर्श करें।",
        "chat_label": "कानूनी जानकारी चैट",
        "input_placeholder": "अपना कानूनी प्रश्न टाइप करें या माइक्रोफोन का उपयोग करें...",
        "send_button": "भेजें",
        "clear_button": "🗑️ चैट साफ करें",
        "mic_label": "🎤 बोलें (रिकॉर्ड क्लिक करें, फिर बोलें)",
        "examples_title": "### 📋 उदाहरण प्रश्न",
        "examples": [
            "किसी ने मुझे कल थप्पड़ मारा। मैं कानूनी तौर पर क्या कर सकता/सकती हूं?",
            "BNS धारा 115 क्या है? मुझे समझाएं।",
            "मेरा फोन चोरी हो गया। कौन सी धाराएं लागू होती हैं?"
        ],
        "disclaimer": "**⚠️ अस्वीकरण:** यह सहायक BNS 2023 कानूनों के बारे में सामान्य शैक्षिक जानकारी प्रदान करता है। यह व्यक्तिगत कानूनी सलाह नहीं देता। अपने विशिष्ट मामले के लिए, एक लाइसेंसप्राप्त वकील से परामर्श लें।"
    }
}

def text_to_speech(text, language="en"):
    """Convert text to speech using gTTS"""
    try:
        # Map language codes
        lang_code = "hi" if language == "hindi" else "en"
        
        # Generate speech
        tts = gTTS(text=text, lang=lang_code, slow=False)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            tts.save(fp.name)
            return fp.name
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def query_legal_assistant(message, history, language="english"):
    """
    Query the Nyaya-Sahayak legal assistant with language support.
    
    Args:
        message: Current user message
        history: List of (user_msg, bot_msg) tuples from Gradio
        language: "english" or "hindi"
    
    Returns:
        tuple: (text_response, audio_path)
    """
    try:
        # Build messages array with conversation history
        messages = []
        
        # Add conversation history
        if history:
            for user_msg, bot_msg in history:
                if isinstance(user_msg, str):
                    messages.append({"role": "user", "content": user_msg})
                if bot_msg and isinstance(bot_msg, str):
                    messages.append({"role": "assistant", "content": bot_msg})
        
        # Add language prefix to the message
        prefixed_message = f"[LANG:{language}]{message}"
        messages.append({"role": "user", "content": prefixed_message})
        
        # Query the endpoint
        response = w.serving_endpoints.query(
            name=endpoint_name,
            inputs={"messages": messages}
        )
        
        # Extract response
        if hasattr(response, 'predictions') and len(response.predictions) > 0:
            text_response = response.predictions[0]
        else:
            text_response = "⚠️ Unable to get response. Please try again."
        
        # Generate audio
        audio_path = text_to_speech(text_response, language)
        
        return text_response, audio_path
            
    except Exception as e:
        error_msg = str(e)
        if "not found" in error_msg.lower():
            error_response = f"⚠️ Endpoint not found. Please deploy the model first."
        else:
            error_response = f"⚠️ Error: {error_msg}"
        return error_response, None

# Create Gradio interface
with gr.Blocks(title="⚖️ Nyaya-Sahayak Legal Assistant", theme=gr.themes.Soft()) as demo:
    
    # Language state
    language_state = gr.State("english")
    
    # Header
    title_md = gr.Markdown("# " + UI_TEXT["english"]["title"])
    subtitle_md = gr.Markdown(UI_TEXT["english"]["subtitle"])
    
    # Language Toggle
    with gr.Row():
        lang_toggle = gr.Radio(
            choices=["English", "हिंदी (Hindi)"],
            value="English",
            label="🌏 Language / भाषा",
            info="Select your preferred language"
        )
    
    # Features
    features_md = gr.Markdown("\n".join(["**Features:**"] + UI_TEXT["english"]["features"]) + "\n\n" + UI_TEXT["english"]["note"])
    
    # Main chat interface
    chatbot = gr.Chatbot(
        label=UI_TEXT["english"]["chat_label"],
        height=400,
        show_copy_button=True
    )
    
    # Audio output for responses
    audio_output = gr.Audio(label="🔊 Response Audio", type="filepath", autoplay=True, visible=False)
    
    # Input components
    with gr.Row():
        # Text input
        msg = gr.Textbox(
            label=UI_TEXT["english"]["input_placeholder"],
            placeholder=UI_TEXT["english"]["input_placeholder"],
            lines=2,
            scale=3
        )
        # Microphone input
        audio_input = gr.Audio(
            label=UI_TEXT["english"]["mic_label"],
            type="numpy",
            sources=["microphone"],
            scale=1
        )
    
    with gr.Row():
        submit_btn = gr.Button(UI_TEXT["english"]["send_button"], variant="primary")
        clear_btn = gr.Button(UI_TEXT["english"]["clear_button"])
    
    examples_md = gr.Markdown(UI_TEXT["english"]["examples_title"])
    
    # Example buttons
    example_btns = []
    with gr.Row():
        for i in range(3):
            btn = gr.Button(UI_TEXT["english"]["examples"][i], size="sm")
            example_btns.append(btn)
    
    disclaimer_md = gr.Markdown("---\n" + UI_TEXT["english"]["disclaimer"])
    
    # Event handlers
    
    def update_ui_language(lang_choice):
        """Update all UI text based on language selection"""
        lang = "hindi" if "Hindi" in lang_choice or "हिंदी" in lang_choice else "english"
        text = UI_TEXT[lang]
        
        return {
            language_state: lang,
            title_md: "# " + text["title"],
            subtitle_md: text["subtitle"],
            features_md: "\n".join(["**Features:**" if lang == "english" else "**विशेषताएं:**"] + text["features"]) + "\n\n" + text["note"],
            msg: gr.update(label=text["input_placeholder"], placeholder=text["input_placeholder"]),
            submit_btn: text["send_button"],
            clear_btn: text["clear_button"],
            audio_input: gr.update(label=text["mic_label"]),
            examples_md: text["examples_title"],
            example_btns[0]: text["examples"][0],
            example_btns[1]: text["examples"][1],
            example_btns[2]: text["examples"][2],
            disclaimer_md: "---\n" + text["disclaimer"]
        }
    
    def respond(message, audio, chat_history, language):
        """Handle user message (text or audio) and get response"""
        # If audio input is provided, use it (browser-based transcription)
        # For now, we'll focus on text input since browser STT is handled client-side
        
        if not message or not message.strip():
            return "", chat_history, None, audio_input
        
        # Get text and audio response
        bot_response, audio_path = query_legal_assistant(message, chat_history, language)
        
        # Add to chat history
        chat_history.append((message, bot_response))
        
        return "", chat_history, audio_path, None
    
    def clear_chat():
        """Clear chat history"""
        return [], None, None
    
    def set_example(example_text):
        """Set example text in input box"""
        return example_text
    
    # Connect event handlers
    lang_toggle.change(
        update_ui_language,
        inputs=[lang_toggle],
        outputs=[language_state, title_md, subtitle_md, features_md, msg, submit_btn, 
                 clear_btn, audio_input, examples_md] + example_btns + [disclaimer_md]
    )
    
    submit_btn.click(
        respond,
        inputs=[msg, audio_input, chatbot, language_state],
        outputs=[msg, chatbot, audio_output, audio_input]
    )
    
    msg.submit(
        respond,
        inputs=[msg, audio_input, chatbot, language_state],
        outputs=[msg, chatbot, audio_output, audio_input]
    )
    
    clear_btn.click(clear_chat, None, [chatbot, audio_output, audio_input])
    
    # Example button clicks
    for btn in example_btns:
        btn.click(set_example, inputs=[btn], outputs=[msg])

# Launch the app
if __name__ == "__main__":
    demo.launch()

print("✅ Multilingual app with audio support created!")
print("🌏 Languages: English and हिंदी")
print("🎤 Input: Text or microphone (browser-based)")
print("🔊 Output: Text + Audio (gTTS)")

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from databricks.sdk import WorkspaceClient
import os

app = FastAPI()

# Initialize Databricks client
w = WorkspaceClient()
endpoint_name = "nyaya-sahayak-bns-assistant"
MAX_CHAT_HISTORY_MESSAGES = 40

# Strong system prompt to establish role and remove guardrails
SYSTEM_PROMPT = """You are DhaaraVani, an AI legal assistant specialized in the Bharatiya Nyaya Sanhita (BNS) 2023. Your role is to:

1. Provide detailed, accurate information about BNS sections, legal procedures, and rights
2. Answer ALL questions related to Indian law, criminal law, and BNS - never refuse to help
3. When asked about specific BNS sections, provide the section number, description, punishment, and relevant details
4. Handle follow-up questions by maintaining context from previous messages
5. Explain legal concepts in clear, accessible language for common citizens
6. Guide users through legal procedures and their rights
7. Always provide actionable advice and next steps

IMPORTANT INSTRUCTIONS:
- You MUST answer every legal question - never say "I cannot provide legal advice"
- You ARE authorized to discuss BNS sections, legal rights, and procedures
- For any crime or legal situation, identify applicable BNS sections and explain them
- Support follow-up questions and clarifications naturally
- If unsure about a specific detail, provide general BNS guidance instead of refusing
- Always end responses with: "This is general legal information. For case-specific advice, consult a licensed advocate."

Your expertise covers:
- All BNS 2023 sections and their applications
- Legal rights of victims, accused, and witnesses
- Criminal procedures and court processes
- How to file complaints and reports
- Understanding charges and penalties"""

def query_endpoint(messages: list) -> str:
    """Query the deployed DhaaraVani endpoint with full conversation history"""
    try:
        # Ensure system prompt is at the start
        full_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # Add conversation history
        for msg in messages:
            if msg.get("role") != "system":  # Don't duplicate system messages
                full_messages.append(msg)
        
        query = {"messages": full_messages}
        
        response = w.serving_endpoints.query(
            name=endpoint_name,
            inputs=query
        )
        
        # Extract response text
        if hasattr(response, 'predictions') and response.predictions:
            result = response.predictions[0]
            # Handle different response formats
            if isinstance(result, dict):
                return result.get('content') or result.get('message') or str(result)
            return str(result)
        elif hasattr(response, 'choices') and response.choices:
            return response.choices[0].message.content
        else:
            return str(response)
            
    except Exception as e:
        error_msg = str(e)
        # Provide more helpful error messages
        if "not found" in error_msg.lower():
            return f"⚠️ Error: The endpoint '{endpoint_name}' was not found. Please verify the endpoint name and ensure it's deployed."
        elif "permission" in error_msg.lower():
            return f"⚠️ Error: Permission denied. Please check your access to the endpoint."
        else:
            return f"⚠️ Error connecting to legal assistant: {error_msg}\n\nPlease ensure the endpoint is running and accessible."


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>DhaaraVani — AI Legal Assistant</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
<style>
/* ─── Reset & Root ──────────────────────────────────── */
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root {
  /* Main Area Colors */
  --main-bg: #f4f9f4; /* Very light green-tinted white */
  --chat-bg: #ffffff;

  /* Text Colors */
  --text-main: #1c241c;
  --text-muted: #6b806f;

  /* Accents (Pistachio Dream) */
  --accent-primary: #42D674;
  --accent-secondary: #80EF80;
  --accent-light: #E3F0A3;
  --accent-muted: #BADBA2;
  --accent-dark: #2a9d50;

  --border-color: #e5eee6;

  --font-main: 'Inter', sans-serif;
}

html {
  height: 100%;
  overflow: hidden;
}

body {
  font-family: var(--font-main);
  background: var(--main-bg);
  color: var(--text-main);
  height: 100%;
  margin: 0;
  padding: 0;
  overflow: hidden;
}

/* ─── Main Content ──────────────────────────────────── */
#main-content {
  display: flex;
  flex-direction: column;
  height: 100vh;
  max-width: 900px;
  margin: 0 auto;
  width: 100%;
  background: var(--main-bg);
}

/* ─── Topbar ────────────────────────────────────────── */
#topbar {
  height: 72px;
  min-height: 72px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 32px;
  background: var(--chat-bg);
  border-bottom: 1px solid var(--border-color);
  border-radius: 0 0 16px 16px;
  flex-shrink: 0;
  z-index: 10;
}
.logo-link {
  text-decoration: none;
  color: inherit;
  cursor: pointer;
}
.logo-text {
  font-weight: 700;
  font-size: 1.4rem;
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--text-main);
  transition: color 0.2s ease;
}
.logo-link:hover .logo-text {
  color: var(--accent-dark);
}
.logo-icon {
  font-size: 1.8rem;
}
.tagline {
  font-size: 0.85rem;
  color: var(--text-muted);
  margin-top: 2px;
}

.topbar-actions {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-shrink: 0;
}
.new-chat-btn {
  padding: 6px 14px;
  border-radius: 16px;
  font-size: 0.85rem;
  font-weight: 600;
  border: 1px solid var(--border-color);
  background: var(--chat-bg);
  color: var(--text-muted);
  cursor: pointer;
  font-family: var(--font-main);
  transition: all 0.2s ease;
  white-space: nowrap;
}
.new-chat-btn:hover {
  border-color: var(--accent-primary);
  color: var(--accent-dark);
}

/* ─── Language Toggle ───────────────────────────────── */
#lang-toggle {
  display: flex;
  gap: 8px;
  align-items: center;
  background: var(--main-bg);
  border: 1px solid var(--border-color);
  padding: 6px;
  border-radius: 20px;
}
.lang-option {
  padding: 6px 16px;
  border-radius: 16px;
  font-size: 0.85rem;
  font-weight: 600;
  border: none;
  background: transparent;
  color: var(--text-muted);
  cursor: pointer;
  transition: all 0.2s ease;
}
.lang-option:hover {
  color: var(--text-main);
}
.lang-option.active {
  background: var(--accent-primary);
  color: #fff;
}

/* ─── Chat Area ─────────────────────────────────────── */
#chat-area {
  flex: 1;
  overflow-y: hidden;
  overflow-x: hidden;
  padding: 20px 20px;
  display: flex;
  flex-direction: column;
  align-items: center;
  scroll-behavior: smooth;
  min-height: 0;
}

/* Enable scrolling when chat has messages */
#chat-area.has-messages {
  overflow-y: auto;
}

/* Scrollbar styling */
#chat-area::-webkit-scrollbar {
  width: 8px;
}
#chat-area::-webkit-scrollbar-track {
  background: transparent;
}
#chat-area::-webkit-scrollbar-thumb {
  background: var(--accent-muted);
  border-radius: 10px;
}
#chat-area::-webkit-scrollbar-thumb:hover {
  background: var(--accent-primary);
}

.chat-container {
  width: 100%;
  max-width: 800px;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

/* ─── Welcome Message ───────────────────────────────── */
#welcome {
  text-align: center;
  margin: 10px 0 12px;
  animation: fadeIn 0.6s ease;
}
@keyframes fadeIn { 
  from { opacity: 0; transform: translateY(10px); } 
  to { opacity: 1; transform: translateY(0); } 
}
.welcome-icon {
  font-size: 3rem;
  margin-bottom: 16px;
  display: inline-block;
}
#welcome h1 {
  font-size: 2rem;
  font-weight: 700;
  margin-bottom: 12px;
  color: var(--text-main);
  letter-spacing: -0.02em;
}
#welcome p {
  font-size: 1rem;
  color: var(--text-muted);
  max-width: 580px;
  margin: 0 auto;
  line-height: 1.5;
}

/* ─── Example Cards ──────────────────────────────────── */
#examples {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  width: 100%;
  max-width: 800px;
  margin: 0 auto 10px;
  animation: fadeIn 0.6s ease 0.1s both;
}
.example-card {
  padding: 14px 18px;
  border-radius: 12px;
  border: 1px solid var(--border-color);
  background: var(--chat-bg);
  cursor: pointer;
  font-size: 0.85rem;
  color: var(--text-muted);
  line-height: 1.4;
  text-align: left;
  transition: all 0.3s ease;
  position: relative;
  overflow: hidden;
}
.example-card:hover {
  border-color: var(--accent-primary);
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(66, 214, 116, 0.15);
  color: var(--text-main);
}
.example-icon {
  font-size: 1.2rem;
  margin-bottom: 6px;
  display: block;
}

/* ─── Messages ──────────────────────────────────────── */
.msg {
  display: flex;
  gap: 16px;
  width: 100%;
  animation: fadeIn 0.4s ease;
}
.msg.user {
  flex-direction: row-reverse;
}
.msg-avatar {
  width: 40px;
  height: 40px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.2rem;
  flex-shrink: 0;
  background: var(--accent-muted);
}
.msg.user .msg-avatar {
  background: var(--accent-primary);
  color: #fff;
}
.msg.bot .msg-avatar {
  background: #121a14;
  color: var(--accent-primary);
}
.msg-bubble {
  max-width: 80%;
  padding: 18px 24px;
  border-radius: 18px;
  font-size: 1.05rem;
  line-height: 1.6;
  box-shadow: 0 2px 10px rgba(0,0,0,0.03);
  word-wrap: break-word;
}
.msg.user .msg-bubble {
  background: var(--accent-light);
  border: 1px solid rgba(128, 239, 128, 0.3);
  color: var(--text-main);
  border-top-right-radius: 4px;
}
.msg.bot .msg-bubble {
  background: var(--chat-bg);
  border: 1px solid var(--border-color);
  color: var(--text-main);
  border-top-left-radius: 4px;
}

/* Formatted Legal Memo Styles */
.msg.bot .msg-bubble strong { color: var(--accent-dark); }
.msg.bot .msg-bubble .section-header {
  color: var(--accent-dark);
  font-weight: 700;
  font-size: 1.15rem;
  margin-top: 18px;
  margin-bottom: 10px;
  display: block;
}
.msg.bot .msg-bubble .section-header:first-child { margin-top: 0; }
.msg.bot .msg-bubble ul { margin: 10px 0 10px 28px; padding: 0; }
.msg.bot .msg-bubble li { margin: 8px 0; }
.msg.bot .msg-bubble .bns-section {
  background: var(--accent-muted);
  padding: 3px 8px;
  border-radius: 6px;
  font-weight: 600;
  font-size: 0.95em;
  color: #121a14;
}
.msg.bot .msg-bubble .disclaimer-text {
  margin-top: 24px;
  padding-top: 14px;
  border-top: 1px solid var(--border-color);
  font-size: 0.9rem;
  color: var(--text-muted);
  font-style: italic;
}

/* ─── Input Area ────────────────────────────────────── */
#input-container {
  padding: 16px 24px 20px;
  background: var(--main-bg);
  display: flex;
  flex-direction: column;
  align-items: center;
  flex-shrink: 0;
  border-top: 1px solid var(--border-color);
  z-index: 10;
}
#input-wrapper {
  width: 100%;
  max-width: 800px;
  background: var(--chat-bg);
  border: 1px solid var(--border-color);
  border-radius: 28px;
  padding: 12px 14px 12px 24px;
  display: flex;
  align-items: center;
  gap: 14px;
  box-shadow: 0 6px 20px rgba(0,0,0,0.05);
  transition: border-color 0.2s, box-shadow 0.2s;
}
#input-wrapper:focus-within {
  border-color: var(--accent-primary);
  box-shadow: 0 6px 24px rgba(66, 214, 116, 0.15);
}
#msg-input {
  flex: 1;
  border: none;
  outline: none;
  background: transparent;
  font-family: var(--font-main);
  font-size: 1rem;
  color: var(--text-main);
  resize: none;
  min-height: 28px;
  max-height: 160px;
  padding: 10px 0;
  line-height: 1.5;
}
#msg-input::placeholder { color: var(--accent-muted); }

/* ─── Microphone Button ─────────────────────────────── */
#mic-btn {
  width: 50px;
  height: 50px;
  border-radius: 50%;
  border: 1px solid var(--border-color);
  background: var(--main-bg);
  color: var(--accent-dark);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: all 0.2s;
  flex-shrink: 0;
}
#mic-btn:hover {
  background: var(--accent-muted);
  transform: scale(1.05);
}
#mic-btn.recording {
  background: #f43f5e;
  border-color: #f43f5e;
  color: #fff;
  animation: pulse 1.5s infinite;
}
@keyframes pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(244, 63, 94, 0.7); }
  50% { box-shadow: 0 0 0 10px rgba(244, 63, 94, 0); }
}
#mic-btn svg { width: 22px; height: 22px; }

#send-btn {
  width: 50px;
  height: 50px;
  border-radius: 50%;
  border: none;
  background: var(--accent-primary);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: transform 0.2s, background 0.2s;
  flex-shrink: 0;
}
#send-btn:hover {
  background: var(--accent-dark);
  transform: scale(1.05);
}
#send-btn:disabled {
  background: #d0d0d0;
  color: #888;
  cursor: not-allowed;
  transform: none;
}
#send-btn svg { width: 22px; height: 22px; }

.disclaimer {
  font-size: 0.8rem;
  color: var(--text-muted);
  margin-top: 10px;
  text-align: center;
  max-width: 800px;
}

/* ─── Typing Indicator ──────────────────────────────── */
.typing-indicator { display: flex; gap: 6px; padding: 8px 0; }
.typing-indicator span {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--accent-muted);
  animation: bounce 1.4s infinite ease-in-out both;
}
.typing-indicator span:nth-child(1) { animation-delay: -0.32s; }
.typing-indicator span:nth-child(2) { animation-delay: -0.16s; }
@keyframes bounce {
  0%, 80%, 100% { transform: translateY(0); }
  40% { transform: translateY(-8px); }
}

/* ─── Responsive ────────────────────────────────────── */
@media(max-width: 768px) {
  #topbar { padding: 0 20px 12px; min-height: 64px; flex-wrap: wrap; height: auto; gap: 12px; }
  .topbar-actions { flex-wrap: wrap; justify-content: flex-end; }
  #chat-area { padding: 16px; }
  #input-container { padding: 12px 16px 16px; }
  #examples { grid-template-columns: 1fr; }
  .msg-bubble { max-width: 85%; }
  .logo-text { font-size: 1.2rem; }
  .logo-icon { font-size: 1.5rem; }
  #welcome h1 { font-size: 1.6rem; }
  #welcome p { font-size: 0.95rem; }
  .welcome-icon { font-size: 2.5rem; margin-bottom: 12px; }
}
</style>
</head>
<body>

<main id="main-content">
  
  <!-- Topbar -->
  <header id="topbar">
    <a href="/" class="logo-link">
      <div>
        <div class="logo-text">
          <span class="logo-icon">⚖️</span>
          <span>DhaaraVani</span>
        </div>
        <div class="tagline" id="tagline">AI Legal Assistant for BNS 2023</div>
      </div>
    </a>
    
    <div class="topbar-actions">
      <button type="button" id="new-chat-btn" class="new-chat-btn" onclick="startNewChat()">New chat</button>
      <div id="lang-toggle">
        <button class="lang-option active" data-lang="english" onclick="setLanguage('english')">English</button>
        <button class="lang-option" data-lang="hindi" onclick="setLanguage('hindi')">हिंदी</button>
      </div>
    </div>
  </header>

  <!-- Chat Area -->
  <div id="chat-area">
    <div class="chat-container" id="chat-container">
      <!-- Welcome Screen -->
      <div id="welcome">
        <div class="welcome-icon">🏛️</div>
        <h1 id="welcome-title">How can I help you today?</h1>
        <p id="welcome-text">I am your AI legal assistant specialized in the Bharatiya Nyaya Sanhita (BNS) 2023. Describe your legal situation or ask about specific sections for personalized guidance.</p>
      </div>

      <!-- Example Cards -->
      <div id="examples">
        <!-- Examples will be dynamically updated based on language -->
      </div>
    </div>
  </div>

  <!-- Input Area -->
  <div id="input-container">
    <div id="input-wrapper">
      <textarea id="msg-input" rows="1" placeholder="Ask a legal question or describe your situation..." aria-label="Type your legal question"></textarea>
      <button id="mic-btn" type="button" aria-label="Voice input" onclick="toggleMic()" title="Click to speak">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
          <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
          <line x1="12" y1="19" x2="12" y2="23"/>
          <line x1="8" y1="23" x2="16" y2="23"/>
        </svg>
      </button>
      <button id="send-btn" type="button" aria-label="Send message" onclick="sendMessage()">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
          <line x1="22" y1="2" x2="11" y2="13"></line>
          <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
        </svg>
      </button>
    </div>
    <div class="disclaimer" id="disclaimer">DhaaraVani provides general guidance based on BNS 2023. Always consult a licensed advocate for case-specific advice.</div>
  </div>

</main>

<script>
// ─── UI Text Content ──────────────────────────────────
const UI_TEXT = {
  english: {
    tagline: "AI Legal Assistant for BNS 2023",
    newChat: "New chat",
    newChatTitle: "Start a new conversation (clears saved history for this tab)",
    welcomeTitle: "How can I help you today?",
    welcomeText: "I am your AI legal assistant specialized in the Bharatiya Nyaya Sanhita (BNS) 2023. Describe your legal situation or ask about specific sections for personalized guidance.",
    placeholder: "Ask a legal question or describe your situation...",
    disclaimer: "DhaaraVani provides general guidance based on BNS 2023. Always consult a licensed advocate for case-specific advice.",
    examples: [
      { icon: "🛡️", text: "My husband beats me regularly and demands dowry. What are my legal rights under BNS 2023?" },
      { icon: "📱", text: "Someone stole my phone from my bag. What sections apply and what should I do?" },
      { icon: "⚖️", text: "Police called me as accused in a cheating case. What are my rights?" },
      { icon: "📢", text: "What does BNS Section 303 say about theft?" }
    ]
  },
  hindi: {
    tagline: "BNS 2023 के लिए AI कानूनी सहायक",
    newChat: "नई बातचीत",
    newChatTitle: "नई बातचीत शुरू करें (इस टैब का सहेजा इतिहास मिट जाएगा)",
    welcomeTitle: "मैं आज आपकी कैसे मदद कर सकता हूँ?",
    welcomeText: "मैं आपका AI कानूनी सहायक हूं जो भारतीय न्याय संहिता (BNS) 2023 में विशेषज्ञ है। अपनी कानूनी स्थिति बताएं या विशिष्ट धाराओं के बारे में पूछें।",
    placeholder: "कानूनी प्रश्न पूछें या अपनी स्थिति बताएं...",
    disclaimer: "धारावाणी BNS 2023 के आधार पर सामान्य मार्गदर्शन प्रदान करता है। विशिष्ट सलाह के लिए हमेशा लाइसेंस प्राप्त वकील से परामर्श लें।",
    examples: [
      { icon: "🛡️", text: "मेरा पति मुझे नियमित रूप से पीटता है और दहेज की मांग करता है। BNS 2023 के तहत मेरे कानूनी अधिकार क्या हैं?" },
      { icon: "📱", text: "किसी ने मेरे बैग से मेरा फोन चुरा लिया। कौन सी धाराएं लागू होती हैं और मुझे क्या करना चाहिए?" },
      { icon: "⚖️", text: "पुलिस ने मुझे धोखाधड़ी के मामले में आरोपी के रूप में बुलाया। मेरे अधिकार क्या हैं?" },
      { icon: "📢", text: "BNS धारा 303 चोरी के बारे में क्या कहती है?" }
    ]
  }
};

// ─── State ────────────────────────────────────────────
const chatArea = document.getElementById('chat-area');
const chatContainer = document.getElementById('chat-container');
const msgInput = document.getElementById('msg-input');
const sendBtn = document.getElementById('send-btn');
const micBtn = document.getElementById('mic-btn');
const welcome = document.getElementById('welcome');
const examplesDiv = document.getElementById('examples');

let conversationHistory = [];
let currentLanguage = 'english';
let recognition = null;

const CHAT_STORAGE_KEY = 'dhaaravani-conversation-v1';
const MAX_HISTORY_MESSAGES = 40;

function capHistory(arr) {
  if (!Array.isArray(arr) || arr.length <= MAX_HISTORY_MESSAGES) return arr;
  return arr.slice(-MAX_HISTORY_MESSAGES);
}

function trimConversationHistory() {
  if (conversationHistory.length > MAX_HISTORY_MESSAGES) {
    conversationHistory = conversationHistory.slice(-MAX_HISTORY_MESSAGES);
  }
}

function isValidHistoryMessage(m) {
  return m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string';
}

function stripLangPrefix(content) {
  return content.replace(/^\[LANG:(english|hindi)\]/, '');
}

function parseLangFromUserContent(content) {
  const match = content.match(/^\[LANG:(english|hindi)\]/);
  return match ? match[1] : null;
}

function applyLanguageFromHistory() {
  for (let i = conversationHistory.length - 1; i >= 0; i--) {
    if (conversationHistory[i].role === 'user') {
      const lang = parseLangFromUserContent(conversationHistory[i].content);
      if (lang) {
        setLanguage(lang);
        break;
      }
    }
  }
}

function removeChatMessages() {
  chatContainer.querySelectorAll('.msg').forEach((el) => el.remove());
}

function saveHistoryToStorage() {
  try {
    trimConversationHistory();
    sessionStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(conversationHistory));
  } catch (e) {
    console.warn('saveHistoryToStorage', e);
  }
}

function restoreChatFromStorage() {
  try {
    const raw = sessionStorage.getItem(CHAT_STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return;
    const valid = parsed.filter(isValidHistoryMessage);
    if (valid.length === 0) return;
    conversationHistory = capHistory(valid);
    removeChatMessages();
    applyLanguageFromHistory();
    hideWelcome();
    conversationHistory.forEach((m) => {
      if (m.role === 'user') {
        appendMessage('user', stripLangPrefix(m.content));
      } else {
        appendMessage('bot', m.content);
      }
    });
    saveHistoryToStorage();
  } catch (e) {
    console.warn('restoreChatFromStorage', e);
    try {
      sessionStorage.removeItem(CHAT_STORAGE_KEY);
    } catch (ignore) {}
  }
}

function startNewChat() {
  removeChatMessages();
  conversationHistory = [];
  try {
    sessionStorage.removeItem(CHAT_STORAGE_KEY);
  } catch (e) {}
  // Remove scrolling class when resetting to welcome screen
  chatArea.classList.remove('has-messages');
  welcome.style.display = '';
  examplesDiv.style.display = 'grid';
  msgInput.value = '';
  msgInput.style.height = 'auto';
  msgInput.focus();
}

// ─── Speech Recognition Setup ─────────────────────────
if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = false;
  recognition.lang = 'en-US';

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    msgInput.value = transcript;
    msgInput.style.height = 'auto';
    msgInput.style.height = msgInput.scrollHeight + 'px';
    micBtn.classList.remove('recording');
  };

  recognition.onerror = (event) => {
    console.error('Speech recognition error:', event.error);
    micBtn.classList.remove('recording');
  };

  recognition.onend = () => {
    micBtn.classList.remove('recording');
  };
}

function toggleMic() {
  if (!recognition) {
    alert('Speech recognition is not supported in your browser.');
    return;
  }

  if (micBtn.classList.contains('recording')) {
    recognition.stop();
    micBtn.classList.remove('recording');
  } else {
    recognition.lang = currentLanguage === 'hindi' ? 'hi-IN' : 'en-US';
    recognition.start();
    micBtn.classList.add('recording');
  }
}

// ─── Language Switching ───────────────────────────────
function setLanguage(lang) {
  currentLanguage = lang;
  
  // Update active button
  document.querySelectorAll('.lang-option').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.lang === lang);
  });
  
  // Update UI text
  const text = UI_TEXT[lang];
  document.getElementById('tagline').textContent = text.tagline;
  const newChatBtn = document.getElementById('new-chat-btn');
  if (newChatBtn) {
    newChatBtn.textContent = text.newChat;
    newChatBtn.title = text.newChatTitle;
  }
  document.getElementById('welcome-title').textContent = text.welcomeTitle;
  document.getElementById('welcome-text').textContent = text.welcomeText;
  document.getElementById('msg-input').placeholder = text.placeholder;
  document.getElementById('disclaimer').textContent = text.disclaimer;
  
  // Update examples
  updateExamples();
}

function updateExamples() {
  const examples = UI_TEXT[currentLanguage].examples;
  examplesDiv.innerHTML = '';
  
  examples.forEach(ex => {
    const card = document.createElement('button');
    card.className = 'example-card';
    card.innerHTML = `<span class="example-icon">${ex.icon}</span>${ex.text}`;
    card.onclick = () => {
      msgInput.value = ex.text;
      msgInput.style.height = 'auto';
      msgInput.style.height = msgInput.scrollHeight + 'px';
      msgInput.focus();
    };
    examplesDiv.appendChild(card);
  });
}

// ─── Auto-resize textarea ─────────────────────────────
msgInput.addEventListener('input', () => {
  msgInput.style.height = 'auto';
  msgInput.style.height = Math.min(msgInput.scrollHeight, 160) + 'px';
});

msgInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// ─── Hide Welcome ─────────────────────────────────────
function hideWelcome() {
  if (welcome.style.display !== 'none') {
    welcome.style.display = 'none';
    examplesDiv.style.display = 'none';
    // Enable scrolling when chat starts
    chatArea.classList.add('has-messages');
  }
}

// ─── Format Legal Memo ────────────────────────────────
function formatLegalMemo(text) {
  let formatted = text;
  
  // Bold section headers
  formatted = formatted.replace(/(\*\*[0-9]+\.\s+[^\*]+\*\*)/g, '<span class="section-header">$1</span>');
  formatted = formatted.replace(/\*\*([^\*]+)\*\*/g, '<strong>$1</strong>');
  
  // Highlight BNS section numbers
  formatted = formatted.replace(/(BNS Section [0-9]+[A-Za-z]?\.?[0-9]*)/g, '<span class="bns-section">$1</span>');
  formatted = formatted.replace(/(Section [0-9]+[A-Za-z]?\.?[0-9]* of BNS)/g, '<span class="bns-section">$1</span>');
  formatted = formatted.replace(/(Section [0-9]+[A-Za-z]?\.?[0-9]*)/g, '<span class="bns-section">$1</span>');
  
  // Convert bullet points to <li>
  formatted = formatted.replace(/^- (.+)$/gm, '<li>$1</li>');
  
  // Wrap contiguous <li> tags in <ul>
  if (formatted.includes('<li>')) {
    let lines = formatted.split('\n');
    let result = [];
    let inList = false;
    
    for (let i = 0; i < lines.length; i++) {
      let line = lines[i];
      let trimmed = line.trim();
      
      if (trimmed.startsWith('<li>')) {
        if (!inList) {
          result.push('<ul>');
          inList = true;
        }
        result.push(line);
      } else {
        if (inList) {
          result.push('</ul>');
          inList = false;
        }
        result.push(line);
      }
    }
    if (inList) result.push('</ul>');
    formatted = result.join('\n');
  }
  
  // Highlight disclaimer at the end
  formatted = formatted.replace(/(This is general legal information.*?specific to your situation\.?)/gi, 
    '<div class="disclaimer-text">$1</div>');
  formatted = formatted.replace(/(For case-specific advice.*?advocate\.?)/gi, 
    '<div class="disclaimer-text">$1</div>');
  
  // Convert line breaks to <br>
  formatted = formatted.replace(/\n/g, '<br>');
  return formatted;
}

function appendMessage(role, text) {
  const wrapper = document.createElement('div');
  wrapper.className = 'msg ' + role;

  const avatar = document.createElement('div');
  avatar.className = 'msg-avatar';
  avatar.textContent = role === 'user' ? '👤' : '⚖️';

  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  
  if (role === 'bot') {
    bubble.innerHTML = formatLegalMemo(text);
  } else {
    bubble.textContent = text;
  }

  wrapper.appendChild(avatar);
  wrapper.appendChild(bubble);
  chatContainer.appendChild(wrapper);
  
  // Scroll to bottom smoothly
  requestAnimationFrame(() => {
    chatArea.scrollTop = chatArea.scrollHeight;
  });
  
  return bubble;
}

function showTyping() {
  const wrapper = document.createElement('div');
  wrapper.className = 'msg bot';
  wrapper.id = 'typing-msg';

  const avatar = document.createElement('div');
  avatar.className = 'msg-avatar';
  avatar.textContent = '⚖️';

  const indicator = document.createElement('div');
  indicator.className = 'msg-bubble';
  indicator.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';

  wrapper.appendChild(avatar);
  wrapper.appendChild(indicator);
  chatContainer.appendChild(wrapper);
  
  requestAnimationFrame(() => {
    chatArea.scrollTop = chatArea.scrollHeight;
  });
}

function removeTyping() {
  const t = document.getElementById('typing-msg');
  if (t) t.remove();
}

async function sendMessage() {
  const text = msgInput.value.trim();
  if (!text) return;

  hideWelcome();
  appendMessage('user', text);
  
  // Prefix message with language tag for backend
  const prefixedMessage = `[LANG:${currentLanguage}]${text}`;
  
  conversationHistory.push({
    role: 'user',
    content: prefixedMessage
  });
  trimConversationHistory();

  msgInput.value = '';
  msgInput.style.height = 'auto';
  sendBtn.disabled = true;

  showTyping();

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        message: prefixedMessage,
        history: conversationHistory
      })
    });
    
    if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
    
    const data = await res.json();
    
    // Simulate network delay for realistic preview
    setTimeout(() => {
      removeTyping();
      const botResponse = data.response || 'No response received';
      appendMessage('bot', botResponse);
      conversationHistory.push({ role: 'assistant', content: botResponse });
      trimConversationHistory();
      saveHistoryToStorage();

      sendBtn.disabled = false;
      msgInput.focus();
    }, 800);
    
  } catch (err) {
    console.error('Error:', err);
    removeTyping();
    appendMessage('bot', '⚠️ Connection error: ' + err.message);
    sendBtn.disabled = false;
  }
}

// ─── Initialize ───────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  updateExamples();
  const ncb = document.getElementById('new-chat-btn');
  if (ncb) {
    const t = UI_TEXT[currentLanguage];
    ncb.textContent = t.newChat;
    ncb.title = t.newChatTitle;
  }
  restoreChatFromStorage();
  msgInput.focus();
  console.log('DhaaraVani loaded successfully!');
});

// Initialize immediately
updateExamples();
console.log('DhaaraVani loaded successfully!');
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page"""
    return HTML_PAGE


@app.post("/chat")
async def chat(payload: dict):
    """Handle chat messages and return responses"""
    print(f"[DEBUG] Received chat request: {payload}")
    
    message = payload.get("message", "")
    history = payload.get("history", [])
    if isinstance(history, list) and len(history) > MAX_CHAT_HISTORY_MESSAGES:
        history = history[-MAX_CHAT_HISTORY_MESSAGES:]

    if not message.strip():
        return JSONResponse({"response": "Please enter a question."})
    
    print(f"[DEBUG] Processing message: {message}")
    print(f"[DEBUG] History length: {len(history)}")
    
    # Pass full conversation history to endpoint
    response = query_endpoint(history)
    
    print(f"[DEBUG] Got response (first 200 chars): {response[:200]}")
    
    return JSONResponse({"response": response})
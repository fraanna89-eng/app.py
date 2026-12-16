import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)

FAST_MODEL = os.getenv("FAST_MODEL", "gpt-4o-mini")
SMART_MODEL = os.getenv("SMART_MODEL", "gpt-4o")

chat_history = []
long_term_memory = []


class UserMessage(BaseModel):
    text: str


def orchestrator_route(user_text: str) -> str:
    """Decide quale agente IA attivare."""
    prompt = (
        "Sei il router di un assistente vocale. Classifica la richiesta "
        "rispondendo SOLO con una parola: 'RAPIDO' (saluti, chiacchiere, "
        "domande semplici, risposte veloci) oppure 'ANALISTA' (spiegazioni complesse, "
        "pianificazione, brainstorming, problemi tecnici o decisioni)."
    )
    res = client.chat.completions.create(
        model=FAST_MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_text},
        ],
        max_tokens=10,
        temperature=0,
    )
    decision = res.choices[0].message.content.strip().upper()
    return "ANALISTA" if "ANALISTA" in decision else "RAPIDO"


def update_memory(user_text: str, assistant_text: str):
    """Agente in background che salva fatti importanti sull'utente."""
    prompt = (
        "Estrai solo eventuali fatti nuovi, preferenze o obiettivi dell'utente "
        "da ricordare in futuro (es. nome, lavoro, gusti, progetti). "
        "Se non c'è nulla di nuovo da ricordare, rispondi esattamente: NESSUNO. "
        "Altrimenti scrivi una singola frase breve."
    )
    res = client.chat.completions.create(
        model=FAST_MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Utente: {user_text}\nAssistente: {assistant_text}"},
        ],
        max_tokens=60,
        temperature=0.2,
    )
    fact = res.choices[0].message.content.strip()
    if fact != "NESSUNO" and fact not in long_term_memory:
        long_term_memory.append(fact)


HTML_PAGE = """<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Assistente Multi-IA</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      margin: 0;
      padding: 16px;
      display: flex;
      flex-direction: column;
      height: 100dvh;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
    }
    .badge {
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      background: #1e293b;
      color: #38bdf8;
      border: 1px solid #334155;
    }
    .log {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding: 12px;
      background: #1e293b;
      border-radius: 16px;
      margin-bottom: 14px;
    }
    .msg {
      padding: 12px 15px;
      border-radius: 14px;
      line-height: 1.45;
      max-width: 85%;
      font-size: 0.98rem;
    }
    .user { background: #2563eb; color: white; align-self: flex-end; border-bottom-right-radius: 4px; }
    .bot { background: #0f172a; border: 1px solid #334155; align-self: flex-start; border-bottom-left-radius: 4px; }
    .status {
      text-align: center;
      font-size: 0.9rem;
      color: #94a3b8;
      margin-bottom: 12px;
      min-height: 20px;
    }
    button {
      width: 100%;
      padding: 18px;
      font-size: 1.1rem;
      font-weight: 700;
      border: none;
      border-radius: 16px;
      cursor: pointer;
      background: #3b82f6;
      color: white;
      box-shadow: 0 4px 14px rgba(59, 130, 246, 0.4);
    }
    button.listening {
      background: #ef4444;
      box-shadow: 0 4px 14px rgba(239, 68, 68, 0.4);
    }
  </style>
</head>
<body>
  <div class="header">
    <div class="badge" id="agentBadge">Agente: Pronto</div>
  </div>
  <div class="log" id="log"></div>
  <div class="status" id="status">Tocca il pulsante per iniziare a parlare</div>
  <button id="talkBtn">Avvia Conversazione</button>

  <script>
    const talkBtn = document.getElementById("talkBtn");
    const statusEl = document.getElementById("status");
    const logEl = document.getElementById("log");
    const agentBadge = document.getElementById("agentBadge");

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      statusEl.textContent = "Browser non compatibile con la voce: usa Chrome su Android o Safari su iPhone.";
    }

    const recognition = new SpeechRecognition();
    recognition.lang = "it-IT";
    recognition.interimResults = false;
    recognition.continuous = false;

    let isConversing = false;

    function addLog(text, cls) {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      div.textContent = text;
      logEl.appendChild(div);
      logEl.scrollTop = logEl.scrollHeight;
    }

    function speak(text) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = "it-IT";
      utterance.rate = 1.05;

      utterance.onend = () => {
        if (isConversing) {
          statusEl.textContent = "Ti ascolto...";
          try { recognition.start(); } catch(e) {}
        }
      };
      statusEl.textContent = "Sta parlando...";
      window.speechSynthesis.speak(utterance);
    }

    talkBtn.onclick = () => {
      if (!isConversing) {
        isConversing = true;
        // Sblocca audio su iOS/Android al primo tocco
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(""));
        talkBtn.textContent = "Ferma Conversazione";
        talkBtn.classList.add("listening");
        statusEl.textContent = "Ti ascolto...";
        try { recognition.start(); } catch(e) {}
      } else {
        isConversing = false;
        window.speechSynthesis.cancel();
        try { recognition.stop(); } catch(e) {}
        talkBtn.textContent = "Avvia Conversazione";
        talkBtn.classList.remove("listening");
        statusEl.textContent = "Conversazione in pausa";
      }
    };

    recognition.onresult = async (event) => {
      const transcript = event.results[0][0].transcript;
      addLog(transcript, "user");
      statusEl.textContent = "Gli agenti stanno ragionando...";

      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: transcript }),
        });
        const data = await res.json();
        agentBadge.textContent = "Agente: " + data.agent;
        addLog(data.reply, "bot");
        speak(data.reply);
      } catch (err) {
        statusEl.textContent = "Errore di connessione. Riprova.";
      }
    };

    recognition.onerror = () => {
      if (isConversing) {
        setTimeout(() => { try { recognition.start(); } catch(e) {} }, 600);
      }
    };
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return HTML_PAGE


@app.post("/chat")
def chat(msg: UserMessage):
    user_text = msg.text.strip()
    agent_type = orchestrator_route(user_text)

    memory_context = (
        "Cosa ricordi dell'utente: " + "; ".join(long_term_memory)
        if long_term_memory
        else "Nessun ricordo salvato finora."
    )

    voice_style = (
        "Stai parlando a voce in una conversazione reale. Usa un tono naturale, caldo, "
        "spontaneo e diretto. Niente elenchi puntati, niente asterischi, niente markdown. "
        "Fai frasi brevi e scorrevoli. " + memory_context
    )

    if agent_type == "ANALISTA":
        model_to_use = SMART_MODEL
        system_prompt = (
            "Sei l'agente Analista del team: dai risposte profonde, chiare e ben ragionate, "
            "spiegandole come un amico esperto, massimo 3-4 frasi ben costruite. "
            + voice_style
        )
    else:
        model_to_use = FAST_MODEL
        system_prompt = (
            "Sei l'agente Conversazionale del team: rispondi con rapidità, empatia e naturalezza, "
            "in 1-2 frasi brevi, tenendo vivo il dialogo. " + voice_style
        )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history[-8:])
    messages.append({"role": "user", "content": user_text})

    response = client.chat.completions.create(
        model=model_to_use,
        messages=messages,
        temperature=0.7,
    )
    reply = response.choices[0].message.content.strip()

    chat_history.append({"role": "user", "content": user_text})
    chat_history.append({"role": "assistant", "content": reply})
    update_memory(user_text, reply)

    return {
        "reply": reply,
        "agent": agent_type,
  }
  

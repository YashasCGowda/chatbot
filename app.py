"""
app.py – Multi-Company Chatbot with ML Intent Recognition
==========================================================
Run:  python app.py
Open: http://localhost:5000
"""

import os, sys, json, pickle, random, re
from datetime import datetime
from flask import Flask, render_template_string, request, jsonify

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR  = os.path.join(BASE_DIR, 'data')
sys.path.insert(0, DATA_DIR)

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────────────────────────
model, metadata, labels = None, {}, []

def load_model():
    global model, metadata, labels
    try:
        with open(os.path.join(MODEL_DIR, 'intent_model.pkl'), 'rb') as f:
            model = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'intent_metadata.json')) as f:
            metadata = json.load(f)
        with open(os.path.join(MODEL_DIR, 'labels.json')) as f:
            labels = json.load(f)
        print("[OK] Model loaded.")
        return True
    except:
        print("[WARN] Model not found. Run train.py first.")
        return False

load_model()

# ── Company configs ────────────────────────────────────────────────────────────
COMPANIES = {
    "ecommerce": {
        "name": "ShopEasy",
        "tagline": "Your Shopping Assistant",
        "emoji": "🛒",
        "color": "#f97316",
        "gradient": "linear-gradient(135deg,#ea580c,#f97316)",
        "domain_filter": ["ecommerce", "general"],
        "welcome": "Welcome to **ShopEasy**! 🛍️ I can help you with orders, returns, payments, and more. What do you need help with?",
        "suggestions": ["Track my order", "Return an item", "Payment issue", "Cancel order"]
    },
    "banking": {
        "name": "SecureBank",
        "tagline": "Your Banking Assistant",
        "emoji": "🏦",
        "color": "#3b82f6",
        "gradient": "linear-gradient(135deg,#1d4ed8,#3b82f6)",
        "domain_filter": ["banking", "general"],
        "welcome": "Welcome to **SecureBank**! 🏦 I'm here to help with your banking needs. How can I assist you today?",
        "suggestions": ["Check balance", "Transfer money", "Apply for loan", "Block card"]
    },
    "telecom": {
        "name": "ConnectX",
        "tagline": "Your Telecom Assistant",
        "emoji": "📱",
        "color": "#8b5cf6",
        "gradient": "linear-gradient(135deg,#6d28d9,#8b5cf6)",
        "domain_filter": ["telecom", "general"],
        "welcome": "Welcome to **ConnectX**! 📱 Need help with recharge, plans, or network issues? I've got you covered!",
        "suggestions": ["Recharge now", "Check data balance", "Network issue", "Pay bill"]
    },
    "healthcare": {
        "name": "MediCare+",
        "tagline": "Your Health Assistant",
        "emoji": "🏥",
        "color": "#22c55e",
        "gradient": "linear-gradient(135deg,#15803d,#22c55e)",
        "domain_filter": ["healthcare", "general"],
        "welcome": "Welcome to **MediCare+**! 🏥 Your health is our priority. How can I assist you today? (For emergencies, call 108)",
        "suggestions": ["Book appointment", "Get test reports", "Order medicine", "Insurance query"]
    },
}

# ── Intent prediction ─────────────────────────────────────────────────────────
def predict_intent(text, company_key):
    if model is None:
        return "greeting", 0.5

    proba   = model.predict_proba([text.lower()])[0]
    classes = model.classes_
    top_idx = proba.argsort()[::-1]

    company = COMPANIES.get(company_key, COMPANIES["ecommerce"])
    allowed_domains = company["domain_filter"]

    # Pick highest-confidence intent within allowed domain
    for idx in top_idx:
        tag = classes[idx]
        if tag in metadata:
            domain = metadata[tag]['domain']
            if domain in allowed_domains:
                return tag, float(proba[idx])

    return classes[top_idx[0]], float(proba[top_idx[0]])


def get_response(tag, confidence):
    if confidence < 0.15:
        return {
            "text": "I'm not sure I understood that. Could you rephrase, or choose from the options below?",
            "quick_replies": ["Talk to Agent", "Main Menu", "Help"],
            "intent": "unknown",
            "confidence": confidence,
        }

    info = metadata.get(tag, {})
    return {
        "text":          random.choice(info.get('responses', ["I can help with that!"])),
        "quick_replies": info.get('quick_replies', []),
        "intent":        tag,
        "confidence":    round(confidence, 3),
        "domain":        info.get('domain', 'general'),
    }


# ── HTML ───────────────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AI Chatbot – Multi Company</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#0e1117;--surface:#161b25;--surface2:#1e2535;--border:#252f42;
  --text:#e8edf5;--muted:#6b7a9a;--accent:#4f8ef7;
  --green:#22c55e;--red:#ef4444;--yellow:#f59e0b;
  --company:#4f8ef7;--company-grad:linear-gradient(135deg,#1d4ed8,#4f8ef7);
  --radius:.75rem;--chat-width:780px;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;
     height:100vh;display:flex;flex-direction:column;overflow:hidden}

/* ── Company selector overlay ── */
#company-select{position:fixed;inset:0;background:rgba(10,13,20,.97);
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  z-index:100;padding:2rem;backdrop-filter:blur(4px)}
#company-select h1{font-size:2.2rem;font-weight:700;margin-bottom:.4rem;letter-spacing:-1px}
#company-select h1 span{background:linear-gradient(135deg,#4f8ef7,#a78bfa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
#company-select p{color:var(--muted);margin-bottom:2.5rem;font-size:.95rem}
.company-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem;
              max-width:560px;width:100%}
.company-card{background:var(--surface);border:1px solid var(--border);
  border-radius:1.2rem;padding:1.5rem 1.2rem;cursor:pointer;transition:all .25s;
  display:flex;flex-direction:column;align-items:center;gap:.6rem;text-align:center}
.company-card:hover{transform:translateY(-3px);box-shadow:0 12px 32px rgba(0,0,0,.4)}
.company-card .icon{font-size:2.2rem}
.company-card .cname{font-weight:700;font-size:1rem}
.company-card .ctag{font-size:.75rem;color:var(--muted)}

/* ── Header ── */
#chat-header{display:flex;align-items:center;gap:1rem;padding:.9rem 1.2rem;
  background:var(--surface);border-bottom:1px solid var(--border);flex-shrink:0}
.header-avatar{width:40px;height:40px;border-radius:50%;display:flex;
  align-items:center;justify-content:center;font-size:1.2rem;flex-shrink:0}
.header-info h2{font-size:.95rem;font-weight:700}
.header-info p{font-size:.72rem;color:var(--muted)}
.status-dot{width:8px;height:8px;background:var(--green);border-radius:50%;
            margin-left:auto;box-shadow:0 0 6px var(--green)}
#switch-btn{background:var(--surface2);border:1px solid var(--border);color:var(--muted);
  padding:.35rem .8rem;border-radius:9999px;font-size:.75rem;cursor:pointer;
  transition:all .2s;font-family:'DM Sans',sans-serif}
#switch-btn:hover{border-color:var(--accent);color:var(--accent)}

/* ── Chat window ── */
#chat-window{flex:1;overflow-y:auto;padding:1.2rem;
  scroll-behavior:smooth;display:flex;flex-direction:column;gap:.8rem}
#chat-window::-webkit-scrollbar{width:4px}
#chat-window::-webkit-scrollbar-track{background:transparent}
#chat-window::-webkit-scrollbar-thumb{background:var(--border);border-radius:4px}

/* ── Messages ── */
.msg-row{display:flex;gap:.6rem;align-items:flex-end;max-width:var(--chat-width);
         margin:0 auto;width:100%}
.msg-row.user{flex-direction:row-reverse}
.msg-avatar{width:30px;height:30px;border-radius:50%;flex-shrink:0;display:flex;
            align-items:center;justify-content:center;font-size:.85rem}
.msg-avatar.bot{background:var(--company-grad)}
.msg-avatar.user-av{background:var(--surface2);border:1px solid var(--border);color:var(--muted)}
.bubble{padding:.7rem 1rem;border-radius:1.1rem;max-width:68%;font-size:.88rem;
        line-height:1.55;word-break:break-word;position:relative}
.bubble.bot{background:var(--surface2);border:1px solid var(--border);
            border-bottom-left-radius:.2rem}
.bubble.user{background:var(--company-grad);color:#fff;border-bottom-right-radius:.2rem}
.bubble b{font-weight:600}
.bubble code{font-family:'DM Mono',monospace;font-size:.8rem;
             background:rgba(0,0,0,.3);padding:.1rem .35rem;border-radius:.25rem}
.msg-time{font-size:.63rem;color:var(--muted);margin-top:.25rem;
          display:block;text-align:right}
.msg-row.bot .msg-time{text-align:left}

/* Intent badge */
.intent-badge{font-size:.62rem;background:rgba(79,142,247,.12);color:#93c5fd;
              border:1px solid rgba(79,142,247,.2);border-radius:9999px;
              padding:.1rem .55rem;margin-top:.35rem;display:inline-block;
              font-family:'DM Mono',monospace}

/* Typing indicator */
.typing-row{display:flex;gap:.6rem;align-items:flex-end;max-width:var(--chat-width);
            margin:0 auto;width:100%}
.typing-dots{display:flex;gap:4px;padding:.7rem 1rem;background:var(--surface2);
             border:1px solid var(--border);border-radius:1.1rem;border-bottom-left-radius:.2rem}
.typing-dots span{width:7px;height:7px;background:var(--muted);border-radius:50%;
                  animation:bounce .8s infinite}
.typing-dots span:nth-child(2){animation-delay:.15s}
.typing-dots span:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-6px)}}

/* Quick replies */
.qr-wrap{display:flex;flex-wrap:wrap;gap:.45rem;max-width:var(--chat-width);
         margin:0 auto;width:100%;padding-left:2.4rem}
.qr-btn{background:var(--surface);border:1px solid var(--border);color:var(--text);
        padding:.38rem .85rem;border-radius:9999px;font-size:.78rem;cursor:pointer;
        transition:all .18s;font-family:'DM Sans',sans-serif;white-space:nowrap}
.qr-btn:hover{background:var(--company-grad);border-color:transparent;color:#fff}

/* ── Input area ── */
#input-area{padding:.9rem 1.1rem;background:var(--surface);border-top:1px solid var(--border);
            display:flex;gap:.7rem;align-items:flex-end;flex-shrink:0}
#msg-input{flex:1;background:var(--surface2);border:1px solid var(--border);color:var(--text);
           padding:.65rem 1rem;border-radius:.65rem;font-size:.9rem;outline:none;
           font-family:'DM Sans',sans-serif;resize:none;max-height:110px;
           line-height:1.45;transition:border .2s}
#msg-input:focus{border-color:var(--company)}
#send-btn{width:42px;height:42px;border-radius:.65rem;border:none;cursor:pointer;
          display:flex;align-items:center;justify-content:center;flex-shrink:0;
          font-size:1.1rem;transition:opacity .2s;background:var(--company-grad)}
#send-btn:hover{opacity:.85}
#send-btn:disabled{opacity:.4;cursor:default}

/* ── Confidence bar ── */
.conf-bar{height:3px;border-radius:2px;margin-top:.45rem;overflow:hidden;
          background:rgba(255,255,255,.08)}
.conf-fill{height:100%;border-radius:2px;transition:width .6s ease}

/* Domain chip */
.domain-chip{display:inline-block;font-size:.63rem;padding:.1rem .5rem;
             border-radius:9999px;font-weight:600;margin-top:.3rem}

/* Animations */
.msg-row{animation:msgIn .25s ease}
@keyframes msgIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

@media(max-width:600px){.bubble{max-width:82%}.company-grid{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>

<!-- Company Selector -->
<div id="company-select">
  <h1>🤖 <span>AI Assistant</span></h1>
  <p>Powered by ML Intent Recognition · Select a company to begin</p>
  <div class="company-grid">
    <div class="company-card" onclick="selectCompany('ecommerce')"
         style="border-color:#f9731644">
      <div class="icon">🛒</div>
      <div class="cname" style="color:#f97316">ShopEasy</div>
      <div class="ctag">Orders · Returns · Payments</div>
    </div>
    <div class="company-card" onclick="selectCompany('banking')"
         style="border-color:#3b82f644">
      <div class="icon">🏦</div>
      <div class="cname" style="color:#3b82f6">SecureBank</div>
      <div class="ctag">Accounts · Loans · Transfers</div>
    </div>
    <div class="company-card" onclick="selectCompany('telecom')"
         style="border-color:#8b5cf644">
      <div class="icon">📱</div>
      <div class="cname" style="color:#8b5cf6">ConnectX</div>
      <div class="ctag">Recharge · Plans · Network</div>
    </div>
    <div class="company-card" onclick="selectCompany('healthcare')"
         style="border-color:#22c55e44">
      <div class="icon">🏥</div>
      <div class="cname" style="color:#22c55e">MediCare+</div>
      <div class="ctag">Doctors · Reports · Medicine</div>
    </div>
  </div>
</div>

<!-- Chat Header -->
<div id="chat-header">
  <div class="header-avatar" id="hdr-avatar">🤖</div>
  <div class="header-info">
    <h2 id="hdr-name">AI Assistant</h2>
    <p id="hdr-tag">Select a company to begin</p>
  </div>
  <div class="status-dot"></div>
  <button id="switch-btn" onclick="switchCompany()">⇄ Switch Company</button>
</div>

<!-- Chat Window -->
<div id="chat-window"></div>

<!-- Input -->
<div id="input-area">
  <textarea id="msg-input" rows="1" placeholder="Type a message..."
    onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMsg()}"></textarea>
  <button id="send-btn" onclick="sendMsg()">➤</button>
</div>

<script>
const COMPANIES = {{ companies_json|safe }};
let currentCompany = null;

// ── Company select ────────────────────────────────────────────────────────────
function selectCompany(key) {
  currentCompany = key;
  const c = COMPANIES[key];

  // Update CSS variable
  document.documentElement.style.setProperty('--company', c.color);
  document.documentElement.style.setProperty('--company-grad', c.gradient);

  // Update header
  document.getElementById('hdr-avatar').textContent  = c.emoji;
  document.getElementById('hdr-avatar').style.background = c.gradient;
  document.getElementById('hdr-name').textContent   = c.name;
  document.getElementById('hdr-tag').textContent    = c.tagline;

  // Hide selector
  document.getElementById('company-select').style.display = 'none';

  // Clear chat
  document.getElementById('chat-window').innerHTML = '';

  // Welcome message
  setTimeout(() => {
    addBotMsg(c.welcome.replace(/\*\*(.*?)\*\*/g, '<b>$1</b>'),
              [], 'greeting', 1.0, 'general');
    setTimeout(() => addQuickReplies(c.suggestions), 400);
  }, 200);
}

function switchCompany() {
  document.getElementById('company-select').style.display = 'flex';
  document.getElementById('chat-window').innerHTML = '';
}

// ── Chat logic ────────────────────────────────────────────────────────────────
function now() {
  return new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

function addBotMsg(text, quickReplies=[], intent='', confidence=1, domain='') {
  const win = document.getElementById('chat-window');

  // Remove old quick replies
  document.querySelectorAll('.qr-wrap').forEach(el => el.remove());

  const c = COMPANIES[currentCompany];

  // Confidence bar color
  const confColor = confidence > 0.7 ? '#22c55e'
                  : confidence > 0.4 ? '#f59e0b' : '#ef4444';

  // Domain chip color
  const domainColors = {ecommerce:'#f97316',banking:'#3b82f6',
                        telecom:'#8b5cf6',healthcare:'#22c55e',general:'#64748b'};
  const dc = domainColors[domain] || '#64748b';

  const row = document.createElement('div');
  row.className = 'msg-row';
  row.innerHTML = `
    <div class="msg-avatar bot">${c.emoji}</div>
    <div>
      <div class="bubble bot">${text}
        ${intent && intent !== 'greeting' && intent !== 'unknown' ? `
        <div style="margin-top:.4rem">
          <span class="intent-badge">🎯 ${intent}</span>
          <span class="domain-chip" style="background:${dc}22;color:${dc};border:1px solid ${dc}44">${domain}</span>
        </div>
        <div class="conf-bar">
          <div class="conf-fill" style="width:${Math.round(confidence*100)}%;background:${confColor}"></div>
        </div>` : ''}
      </div>
      <span class="msg-time">${now()}</span>
    </div>`;
  win.appendChild(row);
  win.scrollTop = win.scrollHeight;

  if (quickReplies && quickReplies.length > 0) {
    setTimeout(() => addQuickReplies(quickReplies), 200);
  }
}

function addUserMsg(text) {
  const win = document.getElementById('chat-window');
  document.querySelectorAll('.qr-wrap').forEach(el => el.remove());
  const row = document.createElement('div');
  row.className = 'msg-row user';
  row.innerHTML = `
    <div class="msg-avatar user-av">👤</div>
    <div>
      <div class="bubble user">${escHtml(text)}</div>
      <span class="msg-time">${now()}</span>
    </div>`;
  win.appendChild(row);
  win.scrollTop = win.scrollHeight;
}

function addTyping() {
  const win = document.getElementById('chat-window');
  const row = document.createElement('div');
  row.className = 'typing-row'; row.id = 'typing';
  const c = COMPANIES[currentCompany];
  row.innerHTML = `
    <div class="msg-avatar bot" style="background:${c.gradient}">${c.emoji}</div>
    <div class="typing-dots"><span></span><span></span><span></span></div>`;
  win.appendChild(row);
  win.scrollTop = win.scrollHeight;
}

function removeTyping() {
  const t = document.getElementById('typing');
  if (t) t.remove();
}

function addQuickReplies(replies) {
  if (!replies || replies.length === 0) return;
  const win = document.getElementById('chat-window');
  const wrap = document.createElement('div');
  wrap.className = 'qr-wrap';
  wrap.innerHTML = replies.map(r =>
    `<button class="qr-btn" onclick="sendQuick('${escAttr(r)}')">${r}</button>`
  ).join('');
  win.appendChild(wrap);
  win.scrollTop = win.scrollHeight;
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function escAttr(s) {
  return s.replace(/'/g,"\\'");
}

function sendQuick(text) {
  addUserMsg(text);
  processMsg(text);
}

async function sendMsg() {
  const inp = document.getElementById('msg-input');
  const text = inp.value.trim();
  if (!text || !currentCompany) return;
  inp.value = ''; inp.style.height = 'auto';
  addUserMsg(text);
  processMsg(text);
}

async function processMsg(text) {
  addTyping();
  document.getElementById('send-btn').disabled = true;

  // Simulate thinking delay (100-400ms)
  await new Promise(r => setTimeout(r, 100 + Math.random() * 300));

  try {
    const res  = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, company: currentCompany})
    });
    const data = await res.json();
    removeTyping();

    // Format text (bold markdown)
    const formatted = data.text.replace(/\*\*(.*?)\*\*/g, '<b>$1</b>');
    addBotMsg(formatted, data.quick_replies, data.intent,
              data.confidence, data.domain);
  } catch(e) {
    removeTyping();
    addBotMsg("Sorry, something went wrong. Please try again.", ["Retry", "Talk to Agent"]);
  } finally {
    document.getElementById('send-btn').disabled = false;
    document.getElementById('msg-input').focus();
  }
}

// Auto-resize textarea
document.getElementById('msg-input').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 110) + 'px';
});
</script>
</body>
</html>
"""

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    companies_json = json.dumps({k: {
        "name":     v["name"],
        "tagline":  v["tagline"],
        "emoji":    v["emoji"],
        "color":    v["color"],
        "gradient": v["gradient"],
        "welcome":  v["welcome"],
        "suggestions": v["suggestions"],
    } for k, v in COMPANIES.items()})
    return render_template_string(HTML, companies_json=companies_json)


@app.route('/chat', methods=['POST'])
def chat():
    body    = request.get_json()
    message = body.get('message', '').strip()
    company = body.get('company', 'ecommerce')

    if not message:
        return jsonify({"text": "Please type something!", "quick_replies": [], "intent": "", "confidence": 0})

    if model is None:
        return jsonify({
            "text": "⚠️ ML model not loaded. Please run **python train.py** first, then restart the server.",
            "quick_replies": ["OK"],
            "intent": "error",
            "confidence": 0,
            "domain": "error",
        })

    tag, confidence = predict_intent(message, company)
    response = get_response(tag, confidence)
    return jsonify(response)


@app.route('/status')
def status():
    return jsonify({
        "model_loaded": model is not None,
        "intents": len(labels),
        "domains": list(set(v['domain'] for v in metadata.values())),
    })


if __name__ == '__main__':
    print("\n" + "="*55)
    print("  🤖 Multi-Company AI Chatbot")
    print("="*55)
    if model is None:
        print("  ⚠️  Run 'python train.py' first!")
    else:
        print(f"  ✅ Model loaded · {len(labels)} intents")
    print("  Open → http://localhost:5000")
    print("  Ctrl+C to stop\n")
    app.run(debug=False, port=5000)

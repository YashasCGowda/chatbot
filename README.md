# 🤖 Multi-Company AI Chatbot with ML Intent Recognition

A production-grade chatbot covering **4 real-world companies** with
ML-powered intent recognition using TF-IDF + Logistic Regression / SVM.

---

## 🏢 Companies Supported

| Company | Domain | Intents |
|---|---|---|
| 🛒 ShopEasy | E-Commerce | Track order, Return/Refund, Cancel, Payment, Product |
| 🏦 SecureBank | Banking | Balance, Transfer, Loan, Block Card, Fixed Deposit |
| 📱 ConnectX | Telecom | Recharge, Network Issue, Data Balance, Port, Bill |
| 🏥 MediCare+ | Healthcare | Appointment, Reports, Insurance, Medicine, Emergency |

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the ML model
```bash
python train.py
```

### 3. Start the chatbot server
```bash
python app.py
```

### 4. Open browser
```
http://localhost:5000
```

---

## 🤖 How ML Works

1. **Training Data** (`data/intents.py`) — 200+ real utterances across 20+ intents
2. **TF-IDF Vectorizer** — Converts text to character + word n-gram features
3. **Logistic Regression / LinearSVC** — Trained with cross-validation
4. **Best model selected** automatically based on CV accuracy
5. **Confidence thresholding** — Low confidence → fallback response

### Intent Recognition Pipeline:
```
User Input
    ↓
Preprocessing (lowercase, clean)
    ↓
TF-IDF Vectorization (char n-grams 2-4, word n-grams 1-2)
    ↓
Classifier (LR or SVM, auto-selected)
    ↓
Intent + Confidence Score
    ↓
Domain Filter (only show intents for selected company)
    ↓
Response + Quick Replies
```

---

## 📁 Project Structure

```
chatbot/
├── app.py              ← Flask web server + chat UI
├── train.py            ← ML training pipeline
├── requirements.txt
├── data/
│   └── intents.py      ← Training data (all companies)
└── models/
    ├── intent_model.pkl        ← Trained ML model
    ├── intent_metadata.json    ← Responses + quick replies
    └── labels.json             ← Intent labels
```

---

## 💬 Example Conversations

**ShopEasy:**
- "Where is my order?" → Track Order intent
- "I want to return this product" → Return/Refund intent
- "My payment failed" → Payment Issue intent

**SecureBank:**
- "Check my balance" → Account Balance intent
- "Block my card immediately" → Card Block intent (urgent)
- "Apply for home loan" → Loan intent

**ConnectX:**
- "Recharge my number" → Recharge intent
- "No network signal" → Network Issue intent
- "How to port my number?" → MNP intent

**MediCare+:**
- "Book appointment with doctor" → Appointment intent
- "Emergency ambulance needed" → Emergency intent (critical)
- "Order my medicines" → Medicine intent

---

## ⚙️ Add More Intents

Edit `data/intents.py` and add a new block:
```python
{
    "tag": "your_intent_name",
    "domain": "ecommerce",  # or banking/telecom/healthcare/general
    "patterns": [
        "phrase 1", "phrase 2", "phrase 3", ...
    ],
    "responses": [
        "Response option 1",
        "Response option 2",
    ],
    "quick_replies": ["Option A", "Option B"]
},
```
Then re-run `python train.py` to retrain.

---

## 📝 License
MIT – Free to use and modify.

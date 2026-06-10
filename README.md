<div align="center">

# 🧠 SafeHaven

### Your AI-Powered Mental Health Companion

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![Groq](https://img.shields.io/badge/Groq_LLM-F55036?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com)
[![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)

*A compassionate AI chatbot that combines the power of Large Language Models with curated mental health resources to provide evidence-based support for anxiety, depression, stress, and more.*

---

</div>

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **Intelligent Conversations** | Powered by Llama 3.1 via Groq for fast, empathetic responses |
| 📚 **RAG Pipeline** | Retrieves information from curated PDFs and authoritative health websites |
| 🔍 **Document Similarity Search** | Shows the most relevant source documents with similarity scores |
| 🚨 **Crisis Detection** | Automatically detects crisis keywords and displays emergency helpline numbers |
| 💬 **Conversation History** | Maintains chat context within a session for natural conversations |
| 🎨 **Premium Dark UI** | Glassmorphism design with gradient accents and smooth animations |
| ⚡ **Quick Topic Buttons** | One-click access to common mental health topics |
| 🌍 **Helpline Directory** | Always-visible crisis helpline numbers (India, USA, International) |

---

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  User Query  │────▶│  FAISS Retriever  │────▶│  LLM (Llama 3.1) │
└─────────────┘     └──────────────────┘     └────────┬────────┘
                           ▲                          │
                           │                          ▼
                    ┌──────┴──────┐           ┌──────────────┐
                    │ Vector Store │           │   Response   │
                    │  (Embeddings)│           │  + Sources   │
                    └──────┬──────┘           └──────────────┘
                           ▲
                    ┌──────┴──────┐
                    │  Knowledge   │
                    │    Base      │
                    ├─────────────┤
                    │ • PDFs      │
                    │ • Web Pages │
                    └─────────────┘
```

**How it works:**
1. **Document Ingestion** — PDFs and web content are loaded, split into chunks, and converted to vector embeddings using `all-MiniLM-L6-v2`
2. **Vector Storage** — Embeddings are stored in a FAISS index for fast similarity search
3. **Retrieval** — When a user asks a question, the most relevant document chunks are retrieved
4. **Generation** — The retrieved context is passed to Llama 3.1 (via Groq) to generate a compassionate, informed response
5. **Similarity Display** — Retrieved documents are ranked by semantic similarity and shown to the user

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **LLM** | Llama 3.1 8B (via [Groq API](https://groq.com)) |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace / Sentence Transformers) |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **Framework** | LangChain (RAG pipeline orchestration) |
| **Frontend** | Streamlit with custom CSS |
| **Web Scraping** | BeautifulSoup4 |
| **Similarity** | Sentence Transformers + Cosine Similarity |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or later
- A free [Groq API key](https://console.groq.com)

### Installation

**1. Clone the repository:**

```bash
git clone https://github.com/chiragshirsath/SafeHaven-Mental_health_chatbot.git
cd SafeHaven-Mental_health_chatbot
```

**2. Create and activate a virtual environment:**

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Configure your API key:**

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> 💡 Get a free Groq API key at [console.groq.com](https://console.groq.com)

**5. Run the app:**

```bash
cd agents
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
SafeHaven-Mental_health_chatbot/
├── agents/
│   ├── app.py                                                  # Main Streamlit application
│   ├── Depression__The_Importance_Of_Mental_Health_Awareness.pdf
│   ├── Mindfulness_for_Accepting_Depression_&_Anxiety_Symptoms.pdf
│   ├── how to stay happy.pdf
│   └── overthinking.pdf
├── .env                                                        # API key (not tracked by git)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 💬 Usage Examples

Once the app is running, try asking:

- *"How can I manage my anxiety?"*
- *"What are the signs of depression?"*
- *"Can you suggest techniques to overcome stress?"*
- *"How do I stop overthinking?"*
- *"What are some mindfulness exercises I can try?"*

You can also use the **Quick Topic** buttons in the sidebar for instant access to common topics.

---

## ⚠️ Disclaimer

SafeHaven is an **AI assistant** and is **not a substitute for professional mental health care**. If you or someone you know is experiencing a mental health crisis, please contact:

- 🇮🇳 **India:** iCall — 9152987821 | Vandrevala Foundation — 1860-2662-345
- 🇺🇸 **USA:** 988 Suicide & Crisis Lifeline — **988**
- 🌍 **International:** [findahelpline.com](https://findahelpline.com)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

**Built with 💜 by [Chirag Shirsath](https://github.com/chiragshirsath)**

*If this project helped you, consider giving it a ⭐*

</div>

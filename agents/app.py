import streamlit as st
import os
import time
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import langchain
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Load .env from project root
from dotenv import find_dotenv
_env_path = find_dotenv(usecwd=True) or find_dotenv()
load_dotenv(_env_path)

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="SafeHaven — Mental Health Companion",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS — Premium Dark Theme
# ──────────────────────────────────────────────
st.markdown("""
<style>
/* ── Import Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary: #0f1117;
    --bg-card: rgba(30, 33, 48, 0.65);
    --border-card: rgba(99, 102, 241, 0.15);
    --accent: #818cf8;
    --accent-light: #a5b4fc;
    --accent-glow: rgba(129, 140, 248, 0.25);
    --text-primary: #e2e8f0;
    --text-muted: #94a3b8;
    --success: #34d399;
    --warning: #fbbf24;
    --danger: #f87171;
}

/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #0f1117 0%, #1a1b2e 50%, #0f1117 100%);
}

/* ── Header ── */
h1 {
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700 !important;
    font-size: 2.5rem !important;
    letter-spacing: -0.02em;
    padding-bottom: 0.2rem;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #13141f 0%, #1a1b2e 100%) !important;
    border-right: 1px solid rgba(99, 102, 241, 0.1);
}

[data-testid="stSidebar"] h2 {
    color: #a5b4fc !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Chat Input ── */
[data-testid="stTextInput"] input {
    background: rgba(30, 33, 48, 0.7) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-size: 1rem !important;
    padding: 0.8rem 1rem !important;
    transition: all 0.3s ease;
}

[data-testid="stTextInput"] input:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 3px rgba(129, 140, 248, 0.15) !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: #64748b !important;
}

/* ── Chat Bubbles ── */
.user-msg {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(129, 140, 248, 0.1));
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 18px 18px 4px 18px;
    padding: 1rem 1.25rem;
    margin: 0.5rem 0;
    color: #e2e8f0;
    font-size: 0.95rem;
    line-height: 1.6;
    max-width: 85%;
    margin-left: auto;
    animation: slideInRight 0.3s ease-out;
}

.bot-msg {
    background: rgba(30, 33, 48, 0.65);
    border: 1px solid rgba(99, 102, 241, 0.1);
    border-radius: 18px 18px 18px 4px;
    padding: 1rem 1.25rem;
    margin: 0.5rem 0;
    color: #e2e8f0;
    font-size: 0.95rem;
    line-height: 1.6;
    max-width: 85%;
    animation: slideInLeft 0.3s ease-out;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(30, 33, 48, 0.5) !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
    border-radius: 12px !important;
}

/* ── Crisis Banner ── */
.crisis-banner {
    background: linear-gradient(135deg, rgba(248, 113, 113, 0.15), rgba(251, 113, 133, 0.1));
    border: 1px solid rgba(248, 113, 113, 0.3);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin: 1rem 0;
    animation: pulse-border 2s ease-in-out infinite;
}

@keyframes pulse-border {
    0%, 100% { border-color: rgba(248, 113, 113, 0.3); }
    50% { border-color: rgba(248, 113, 113, 0.6); }
}

/* ── Info Cards ── */
.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border-card);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin: 0.5rem 0;
    transition: all 0.3s ease;
}

.info-card:hover {
    border-color: var(--accent);
    box-shadow: 0 0 20px var(--accent-glow);
}

/* ── Animations ── */
@keyframes slideInRight {
    from { opacity: 0; transform: translateX(20px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes slideInLeft {
    from { opacity: 0; transform: translateX(-20px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.fade-in {
    animation: fadeIn 0.5s ease-out;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #818cf8) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 500 !important;
    transition: all 0.3s ease !important;
    font-size: 0.85rem !important;
}

.stButton > button:hover {
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
    transform: translateY(-1px) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: rgba(30, 33, 48, 0.5);
    border: 1px solid rgba(99, 102, 241, 0.1);
    border-radius: 10px;
    padding: 0.8rem;
}

/* ── Divider ── */
hr {
    border-color: rgba(99, 102, 241, 0.15) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99, 102, 241, 0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(99, 102, 241, 0.5); }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Crisis Keywords Detection
# ──────────────────────────────────────────────
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "self harm",
    "self-harm", "hurt myself", "don't want to live", "want to die",
    "no reason to live", "cutting myself", "overdose"
]

def check_crisis(text):
    """Check if the user's message contains crisis-related keywords."""
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in CRISIS_KEYWORDS)

def show_crisis_banner():
    """Display emergency helpline information."""
    st.markdown("""
    <div class="crisis-banner">
        <h4 style="color: #f87171; margin: 0 0 0.5rem 0;">🚨 If you're in crisis, please reach out now</h4>
        <p style="color: #fca5a5; margin: 0; font-size: 0.9rem;">
            <strong>🇮🇳 India:</strong> iCall — 9152987821 &nbsp;|&nbsp; Vandrevala Foundation — 1860-2662-345<br>
            <strong>🇺🇸 USA:</strong> 988 Suicide & Crisis Lifeline — <strong>988</strong><br>
            <strong>🌍 International:</strong> <a href="https://findahelpline.com/" target="_blank" style="color: #fca5a5;">findahelpline.com</a><br><br>
            <em>You are not alone. Help is available 24/7.</em>
        </p>
    </div>
    """, unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Web Content Fetcher
# ──────────────────────────────────────────────
def fetch_web_content(url):
    """Fetch and extract text content from a URL."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, "html.parser")
            # Remove script and style elements
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            page_text = soup.get_text(separator=" ", strip=True)
            return page_text
        else:
            return None
    except Exception:
        return None

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 SafeHaven")
    st.markdown(
        '<p style="color: #94a3b8; font-size: 0.85rem; margin-top: -10px;">'
        'Your AI-powered mental health companion</p>',
        unsafe_allow_html=True
    )
    st.divider()

    # Quick topic buttons
    st.markdown("## 💬 Quick Topics")
    quick_topics = {
        "😰 Managing Anxiety": "What are effective techniques to manage anxiety?",
        "😔 Understanding Depression": "What are the signs and symptoms of depression and how can I cope?",
        "🧘 Mindfulness Tips": "Can you suggest mindfulness techniques for mental well-being?",
        "😤 Stress Relief": "What are some practical ways to reduce daily stress?",
        "💤 Better Sleep": "How can I improve my sleep quality for better mental health?",
        "🤔 Overthinking": "How do I stop overthinking and ruminating on negative thoughts?",
    }

    for label, query in quick_topics.items():
        if st.button(label, use_container_width=True, key=f"qt_{label}"):
            st.session_state.quick_topic_query = query

    st.divider()

    # Helpline info (always visible)
    st.markdown("## 🆘 Crisis Helplines")
    st.markdown("""
    <div class="info-card">
        <p style="color: #94a3b8; font-size: 0.8rem; margin: 0; line-height: 1.7;">
            🇮🇳 <strong style="color:#a5b4fc;">iCall:</strong> 9152987821<br>
            🇮🇳 <strong style="color:#a5b4fc;">Vandrevala:</strong> 1860-2662-345<br>
            🇺🇸 <strong style="color:#a5b4fc;">988 Lifeline:</strong> Dial 988<br>
            🌍 <a href="https://findahelpline.com/" target="_blank" style="color:#a5b4fc;">findahelpline.com</a>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # About section
    st.markdown("## ℹ️ About")
    st.markdown("""
    <div class="info-card">
        <p style="color: #94a3b8; font-size: 0.8rem; margin: 0; line-height: 1.6;">
            SafeHaven uses a <strong style="color:#a5b4fc;">RAG pipeline</strong> combining
            LLM intelligence with curated mental health resources to provide
            informed, compassionate responses.<br><br>
            <em>⚠️ Not a substitute for professional help.</em>
        </p>
    </div>
    """, unsafe_allow_html=True)

# ──────────────────────────────────────────────
# API Key Validation
# ──────────────────────────────────────────────
groq_api_key = os.environ.get('GROQ_API_KEY', '')

if not groq_api_key or groq_api_key == 'your_groq_api_key_here':
    st.error("⚠️ **GROQ API key not configured.** Please add your key to the `.env` file.")
    st.markdown(
        "Get a free key at [console.groq.com](https://console.groq.com) → "
        "Add it to `.env` as `GROQ_API_KEY=your_key`"
    )
    st.stop()

# ──────────────────────────────────────────────
# Initialize Vector Store (runs once per session)
# ──────────────────────────────────────────────
if "vectors" not in st.session_state:
    with st.spinner("🔄 Loading knowledge base — this may take a moment on first run..."):
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        # Resolve paths relative to this script
        current_dir = os.path.dirname(os.path.abspath(__file__))

        # Load PDF documents
        pdf_paths = [
            os.path.join(current_dir, "Depression__The_Importance_Of_Mental_Health_Awareness.pdf"),
            os.path.join(current_dir, "how to stay happy.pdf"),
            os.path.join(current_dir, "overthinking.pdf"),
            os.path.join(current_dir, "Mindfulness_for_Accepting_Depression_&_Anxiety_Symptoms.pdf"),
        ]

        st.session_state.docs = []
        for pdf_path in pdf_paths:
            if os.path.exists(pdf_path):
                loader = PyPDFLoader(pdf_path)
                st.session_state.docs.extend(loader.load())

        # Fetch content from curated mental health websites
        websites = [
            "https://www.nimh.nih.gov/health/topics/depression",
            "https://www.nhs.uk/mental-health/self-help/tips-and-support/how-to-be-happier/",
            "https://www.nimh.nih.gov/health/topics/suicide-prevention",
            "https://www.nimh.nih.gov/health/topics/anxiety-disorders",
        ]

        for url in websites:
            content = fetch_web_content(url)
            if content:
                st.session_state.docs.append(
                    Document(page_content=content, metadata={"source": url})
                )

        # Split and vectorize
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.final_documents = text_splitter.split_documents(st.session_state.docs)
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents, st.session_state.embeddings
        )

# ──────────────────────────────────────────────
# Initialize Chat History
# ──────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown("# 🧠 SafeHaven")
st.markdown(
    '<p class="fade-in" style="color: #94a3b8; margin-top: -15px; font-size: 1rem;">'
    'Your compassionate AI companion for mental health support</p>',
    unsafe_allow_html=True
)
st.divider()

# ──────────────────────────────────────────────
# LLM & Chain Setup
# ──────────────────────────────────────────────
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")

prompt = ChatPromptTemplate.from_template(
"""You are SafeHaven, a compassionate and knowledgeable mental health support companion.

Your role:
- Provide empathetic, warm, and non-judgmental responses
- Offer evidence-based coping strategies and practical suggestions
- Draw from the provided context to give accurate information
- Use a conversational, supportive tone — like a caring friend who also happens to be well-informed
- Include actionable tips when appropriate (breathing exercises, journaling prompts, grounding techniques)
- If someone appears to be in crisis, gently encourage them to reach out to a professional or helpline
- Always remind users that you are an AI and not a substitute for professional mental health care when giving advice

Context from knowledge base:
<context>
{context}
</context>

User's question: {input}

Respond thoughtfully and compassionately:"""
)

document_chain = create_stuff_documents_chain(llm, prompt)
retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 4})
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# Semantic similarity model
semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

def compute_semantic_similarity(query, documents):
    """Compute cosine similarity between query and retrieved documents."""
    if not documents:
        return []
    query_embedding = semantic_model.encode([query])
    doc_embeddings = semantic_model.encode([doc.page_content for doc in documents])
    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]
    return similarities

# ──────────────────────────────────────────────
# Display Chat History
# ──────────────────────────────────────────────
for message in st.session_state.chat_history:
    if message["role"] == "user":
        st.markdown(
            f'<div class="user-msg">🧑 &nbsp; {message["content"]}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="bot-msg">🤖 &nbsp; {message["content"]}</div>',
            unsafe_allow_html=True
        )

# ──────────────────────────────────────────────
# Handle Quick Topic Selection
# ──────────────────────────────────────────────
if "quick_topic_query" in st.session_state:
    prompt_input = st.session_state.quick_topic_query
    del st.session_state.quick_topic_query
    st.session_state.trigger_query = prompt_input
else:
    prompt_input = None

# ──────────────────────────────────────────────
# Chat Input
# ──────────────────────────────────────────────
user_input = st.text_input(
    "💬 How are you feeling? Ask me anything about mental health...",
    key="user_input",
    label_visibility="collapsed",
    placeholder="How are you feeling? Ask me anything about mental health..."
)

# Use either typed input or quick topic
active_query = user_input or st.session_state.get("trigger_query", None)

if "trigger_query" in st.session_state:
    del st.session_state.trigger_query

if active_query:
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": active_query})
    st.markdown(
        f'<div class="user-msg">🧑 &nbsp; {active_query}</div>',
        unsafe_allow_html=True
    )

    # Crisis detection
    if check_crisis(active_query):
        show_crisis_banner()

    # Generate response
    encouraging_messages = [
        "🌿 Taking a moment to find the best response for you...",
        "💜 Searching through our knowledge base...",
        "🌟 Crafting a thoughtful response...",
    ]

    with st.spinner(encouraging_messages[len(st.session_state.chat_history) % len(encouraging_messages)]):
        start = time.process_time()
        try:
            response = retrieval_chain.invoke({"input": active_query})
            elapsed = time.process_time() - start

            answer = response['answer']
            context_docs = response.get("context", [])

            # Add bot response to chat history
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

            # Display bot response
            st.markdown(
                f'<div class="bot-msg">🤖 &nbsp; {answer}</div>',
                unsafe_allow_html=True
            )

            # Response time
            st.markdown(
                f'<p style="color: #475569; font-size: 0.75rem; text-align: right;">'
                f'⚡ Response generated in {elapsed:.2f}s</p>',
                unsafe_allow_html=True
            )

            # Document Similarity Search (expandable)
            if context_docs:
                similarities = compute_semantic_similarity(active_query, context_docs)
                sorted_docs = sorted(
                    zip(context_docs, similarities), key=lambda x: x[1], reverse=True
                )

                with st.expander("📄 Document Similarity Search"):
                    for i, (doc, sim) in enumerate(sorted_docs):
                        # Color code by similarity
                        if sim >= 0.7:
                            color = "#34d399"  # green
                        elif sim >= 0.4:
                            color = "#fbbf24"  # yellow
                        else:
                            color = "#94a3b8"  # grey

                        source = doc.metadata.get("source", "PDF Document")
                        st.markdown(
                            f'<div class="info-card">'
                            f'<p style="margin: 0 0 0.3rem 0;">'
                            f'<strong style="color: {color};">Document {i+1}</strong> '
                            f'<span style="color: {color}; font-size: 0.85rem;">— Similarity: {sim:.0%}</span>'
                            f'</p>'
                            f'<p style="color: #64748b; font-size: 0.75rem; margin: 0 0 0.5rem 0;">Source: {source}</p>'
                            f'<p style="color: #94a3b8; font-size: 0.85rem; margin: 0; line-height: 1.5;">'
                            f'{doc.page_content[:300]}{"..." if len(doc.page_content) > 300 else ""}</p>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
        except Exception as e:
            st.error(f"❌ Something went wrong: {str(e)}")
            st.markdown(
                '<p style="color: #94a3b8; font-size: 0.85rem;">'
                'Please try again or check your API key configuration.</p>',
                unsafe_allow_html=True
            )

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.divider()
st.markdown(
    '<p style="color: #475569; font-size: 0.75rem; text-align: center;">'
    '⚠️ SafeHaven is an AI assistant and is <strong>not a substitute for professional mental health care</strong>. '
    'If you are experiencing a mental health emergency, please contact your local emergency services or a crisis helpline.'
    '</p>',
    unsafe_allow_html=True
)
"""
app.py
======
Space Intelligence Assistant - interface (Streamlit).

Tela unica: sobe documentos, pergunta por TEXTO ou VOZ,
recebe resposta escrita e lida em voz alta.

Global Solution 2026 - FIAP - Inteligencia Artificial Generativa
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline

# Carrega a chave da OpenAI do arquivo .env (interna, nao aparece na tela)
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY", "")

st.set_page_config(
    page_title="Space Intelligence Assistant",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------
# Estilo (tema escuro espacial)
# ---------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(1200px 600px at 70% -10%, #1b2552 0%, #0a0e27 55%); }
    h1,h2,h3,h4,h5,h6 { color:#e8eaf6 !important; }
    .hero-title {
        font-size:2.6rem; font-weight:800; letter-spacing:-1px;
        background:linear-gradient(90deg,#6c8cff,#b388ff,#80d8ff);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        margin:0;
    }
    .hero-sub { color:#9fa8da; font-size:1.02rem; margin:.2rem 0 0; }
    .card {
        background:rgba(255,255,255,.04); border:1px solid rgba(108,140,255,.18);
        border-radius:14px; padding:1.4rem 1.6rem; margin:.6rem 0;
    }
    .empty-state {
        text-align:center; color:#9fa8da; padding:2.5rem 1rem;
        border:1px dashed rgba(108,140,255,.35); border-radius:14px;
        background:rgba(108,140,255,.04);
    }
    .empty-state h3 { color:#c5cae9 !important; margin-bottom:.4rem; }
    .source-box {
        background:rgba(108,140,255,.08); border-left:3px solid #6c8cff;
        padding:.7rem 1rem; border-radius:8px; margin:.4rem 0;
        font-size:.85rem; color:#c5cae9;
    }
    .stChatMessage { background:rgba(255,255,255,.03); border-radius:12px; }
    .stButton>button {
        border-radius:10px; border:1px solid rgba(108,140,255,.4);
        background:rgba(108,140,255,.12); color:#e8eaf6; font-weight:600;
    }
    .stButton>button:hover { background:rgba(108,140,255,.25); border-color:#6c8cff; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Cabecalho
# ---------------------------------------------------------------
st.markdown('<p class="hero-title">🚀 Space Intelligence Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Assistente com RAG para documentos da nova economia espacial</p>',
    unsafe_allow_html=True,
)
st.write("")

# ---------------------------------------------------------------
# Barra lateral - documentos
# ---------------------------------------------------------------
with st.sidebar:
    st.header("📄 Documentos")
    uploaded_files = st.file_uploader(
        "Carregar (PDF, TXT, DOCX)",
        accept_multiple_files=True,
        type=["pdf", "txt", "docx"],
    )

    if st.button("🔄 Processar Documentos", use_container_width=True,
                 disabled=not uploaded_files):
        if not API_KEY:
            st.error("Chave da OpenAI nao configurada. Crie o arquivo .env.")
        else:
            with st.spinner("Gerando embeddings e indexando no FAISS..."):
                try:
                    pipe = RAGPipeline(api_key=API_KEY)
                    n = pipe.load_documents(uploaded_files)
                    st.session_state["rag"] = pipe
                    st.success(f"✅ {len(uploaded_files)} arquivo(s) -> {n} chunks")
                except Exception as e:
                    st.error(f"Erro: {e}")

    st.divider()
    if "rag" in st.session_state:
        st.success("🟢 Base ativa")
        read_aloud = st.toggle("🔊 Ler respostas em voz", value=True)
        if st.button("🗑️ Resetar conversa", use_container_width=True):
            for k in ["rag", "messages"]:
                st.session_state.pop(k, None)
            st.rerun()
    else:
        st.info("🔴 Carregue documentos para comecar")
        read_aloud = False

    st.divider()
    st.caption("Global Solution 2026 - FIAP")

# ---------------------------------------------------------------
# Estado das mensagens + funcoes
# ---------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []


def render_history():
    for msg in st.session_state["messages"]:
        avatar = "🧑" if msg["role"] == "user" else "🛰️"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/mp3")
            if msg.get("sources"):
                with st.expander("📚 Trechos recuperados dos documentos"):
                    for s in msg["sources"]:
                        st.markdown(f'<div class="source-box">{s}</div>',
                                    unsafe_allow_html=True)


def handle_question(question: str):
    st.session_state["messages"].append({"role": "user", "content": question})
    result = st.session_state["rag"].query(question)
    answer = result["answer"]
    audio = None
    if read_aloud:
        try:
            audio = st.session_state["rag"].text_to_speech(answer)
        except Exception as e:
            st.warning(f"Nao foi possivel gerar audio: {e}")
    st.session_state["messages"].append({
        "role": "assistant", "content": answer,
        "sources": result["sources"], "audio": audio,
    })


# ---------------------------------------------------------------
# Area principal
# ---------------------------------------------------------------
rag_ready = "rag" in st.session_state

# Estado vazio: instrucoes
if not rag_ready and not st.session_state["messages"]:
    st.markdown(
        """
        <div class="empty-state">
            <h3>Comece em 3 passos</h3>
            <p>1. Carregue documentos na barra lateral (PDF, TXT ou DOCX)<br>
            2. Clique em <b>Processar Documentos</b><br>
            3. Pergunte por <b>texto</b> ou por <b>voz</b> abaixo</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Bloco de voz
with st.expander("🎙️ Perguntar por voz", expanded=False):
    audio_value = st.audio_input("Grave sua pergunta")
    if audio_value is not None and st.button("📨 Enviar pergunta de voz",
                                             use_container_width=True):
        if not rag_ready:
            st.warning("Carregue e processe documentos primeiro.")
        else:
            with st.spinner("Transcrevendo o audio (Whisper)..."):
                question = st.session_state["rag"].transcribe_audio(audio_value.read())
            st.info(f"📝 Voce perguntou: **{question}**")
            with st.spinner("Consultando documentos e gerando resposta..."):
                handle_question(question)
            st.rerun()

# Historico
render_history()

# Pergunta por texto
if prompt := st.chat_input("Digite sua pergunta sobre os documentos..."):
    if not rag_ready:
        st.warning("Carregue e processe documentos primeiro.")
    else:
        with st.spinner("Consultando documentos..."):
            handle_question(prompt)
        st.rerun()

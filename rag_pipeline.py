"""
rag_pipeline.py
===============
Nucleo do assistente RAG (Retrieval-Augmented Generation).

Fluxo completo:
  1. Le documentos (PDF, TXT, DOCX)
  2. Divide o texto em pedacos menores (chunks)
  3. Gera embeddings (OpenAI) para cada chunk
  4. Armazena e busca os vetores (FAISS)
  5. Gera respostas com o modelo generativo (GPT)
  6. Transcreve audio em texto (Whisper)
  7. Converte texto em audio (TTS)

Global Solution 2026 - FIAP - Inteligencia Artificial Generativa
"""

import os
import tempfile
from typing import Dict, List

from openai import OpenAI
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# Prompt que orienta o modelo a responder SO com base nos documentos
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""Voce e um assistente especializado na nova economia espacial
(clima, satelites, agricultura inteligente, monitoramento ambiental,
desastres naturais e exploracao espacial).

Responda a pergunta usando APENAS as informacoes dos trechos abaixo.
Se a resposta nao estiver nos trechos, diga claramente que nao encontrou
essa informacao nos documentos. Responda em portugues, de forma clara.

TRECHOS DOS DOCUMENTOS:
{context}

PERGUNTA: {question}

RESPOSTA:""",
)


class RAGPipeline:
    """Encapsula todo o fluxo RAG + recursos de audio (Whisper e TTS)."""

    def __init__(self, api_key: str):
        # Cliente direto da OpenAI (usado para Whisper e TTS)
        self.client = OpenAI(api_key=api_key)

        # Modelo que transforma texto em vetores numericos (embeddings)
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=api_key,
        )

        # Modelo generativo que escreve as respostas
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            openai_api_key=api_key,
        )

        # Divisor de texto em pedacos menores
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ".", " ", ""],
        )

        self.vectorstore = None
        self.qa_chain = None

    # ----- 1. LEITURA DE DOCUMENTOS -----
    def _load_single(self, file) -> List:
        """Salva o arquivo enviado em disco temporario e o carrega."""
        ext = file.name.rsplit(".", 1)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name
        try:
            if ext == "pdf":
                loader = PyPDFLoader(tmp_path)
            elif ext == "txt":
                loader = TextLoader(tmp_path, encoding="utf-8")
            elif ext == "docx":
                loader = Docx2txtLoader(tmp_path)
            else:
                raise ValueError(f"Formato nao suportado: .{ext}")
            docs = loader.load()
            for d in docs:
                d.metadata["source"] = file.name
        finally:
            os.unlink(tmp_path)
        return docs

    def load_documents(self, uploaded_files) -> int:
        """Le, divide, gera embeddings e indexa no FAISS. Retorna num de chunks."""
        all_docs = []
        for file in uploaded_files:
            all_docs.extend(self._load_single(file))
        if not all_docs:
            raise ValueError("Nenhum documento valido foi carregado.")

        chunks = self.splitter.split_documents(all_docs)
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4},
            ),
            chain_type_kwargs={"prompt": RAG_PROMPT},
            return_source_documents=True,
        )
        return len(chunks)

    # ----- 2. CONSULTA (RETRIEVAL + GERACAO) -----
    def query(self, question: str) -> Dict:
        if self.qa_chain is None:
            raise RuntimeError("Carregue documentos antes de perguntar.")
        result = self.qa_chain.invoke({"query": question})

        sources, seen = [], set()
        for doc in result.get("source_documents", []):
            key = doc.page_content[:120]
            if key in seen:
                continue
            seen.add(key)
            src = doc.metadata.get("source", "Documento")
            page = doc.metadata.get("page", "")
            trecho = doc.page_content[:220].strip()
            pg = f" - p.{page}" if page != "" else ""
            sources.append(f"**{src}{pg}**\n\n{trecho}...")
        return {"answer": result["result"], "sources": sources}

    # ----- 3. AUDIO -> TEXTO (WHISPER) -----
    def transcribe_audio(self, audio_bytes: bytes) -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            with open(tmp_path, "rb") as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language="pt",
                )
        finally:
            os.unlink(tmp_path)
        return transcript.text

    # ----- 4. TEXTO -> AUDIO (TTS) -----
    def text_to_speech(self, text: str) -> bytes:
        response = self.client.audio.speech.create(
            model="tts-1",
            voice="nova",
            input=text[:4000],
        )
        return response.content

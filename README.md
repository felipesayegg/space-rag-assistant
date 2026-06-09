# 🚀 Space Intelligence Assistant
# https://github.com/felipesayegg/space-rag-assistant.git

Assistente inteligente com arquitetura **RAG** (Retrieval-Augmented Generation)
para responder perguntas sobre documentos da **nova economia espacial** — clima,
satélites, agricultura inteligente, monitoramento ambiental, desastres naturais
e exploração espacial.

**Diferencial:** além do chat por texto, entende **perguntas por voz** (Whisper)
e **responde falando** (Text-to-Speech).

**Global Solution 2026 — FIAP — Inteligência Artificial Generativa**

---

## 🧠 Fluxo RAG

```
1. Documento (PDF/TXT/DOCX)
2. Divisão em pedaços (chunks)
3. Cada chunk vira um vetor numérico (embeddings — OpenAI)
4. Vetores armazenados no FAISS (vector store local)
5. Pergunta (texto OU voz transcrita por Whisper)
6. Busca dos 4 trechos mais relevantes no FAISS
7. Trechos + pergunta -> modelo generativo (GPT-4o-mini)
8. Resposta em texto + leitura em voz (TTS)
```

## 🛠️ Tecnologias

| Componente | Tecnologia |
|---|---|
| Framework RAG | LangChain |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | FAISS (local) |
| Modelo generativo | OpenAI gpt-4o-mini |
| Áudio -> texto | OpenAI whisper-1 |
| Texto -> áudio | OpenAI tts-1 |
| Interface | Streamlit |
| Leitura de docs | pypdf, docx2txt |

## ▶️ Como rodar

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Configurar a chave
Crie um arquivo chamado `.env` na pasta do projeto com:
```
OPENAI_API_KEY=sk-sua-chave
```

### 3. Rodar
```bash
streamlit run app.py
```
Abre em `http://localhost:8501`

### 4. Usar
1. Carregue documentos na barra lateral
2. Clique em **Processar Documentos**
3. Pergunte por texto ou por voz

## 📂 Estrutura

```
space-rag-assistant/
├── app.py              # Interface (Streamlit)
├── rag_pipeline.py     # Núcleo RAG + Whisper + TTS
├── requirements.txt    # Dependências
├── .env.example        # Modelo da chave (o .env real fica local)
├── .gitignore          # Protege o .env
├── README.md
└── documents/          # Documento de exemplo
```

## 📑 Documentos sugeridos
- NASA Technical Reports — https://ntrs.nasa.gov
- IPCC Climate Reports — https://www.ipcc.ch/reports
- INPE — https://www.gov.br/inpe
- ESA Earth Observation — https://www.esa.int

## ⚠️ Limitações
- Depende de chave da OpenAI (custo baixo por uso)
- Vector store em memória (não persiste ao fechar)
- Qualidade da resposta depende dos documentos carregados
- 4 trechos por consulta (configurável)

## 🔮 Melhorias futuras
- Persistir o vector store em disco
- Reranking dos trechos recuperados
- Embeddings multilíngues
- Avaliação automática (RAGAS)

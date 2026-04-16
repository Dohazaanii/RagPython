import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ── CONFIG ───────────────────────────────────────────────
PDF_PATH = "docs/pfe_TA.pdf"
DB_PATH = "db"   # 🔥 persistence

# ── 1. LOAD VECTOR STORE (or create) ─────────────────────
def load_or_create_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if os.path.exists(DB_PATH):
        print("Loading existing vector DB...")
        return Chroma(
            persist_directory=DB_PATH,
            embedding_function=embeddings
        )

    print("Creating new vector DB...")

    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(pages)

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    db.persist()
    return db
# ── 2. LLM ───────────────────────────────────────────────
llm = ChatOllama(
    model="llama3",
    temperature=0,
    num_predict=512
)

# ── 3. PROMPT (improved) ─────────────────────────────────
prompt_template = """
You are a precise AI assistant specialized in document analysis.

STRICT RULES:
- Use ONLY the provided context
- DO NOT hallucinate
- If unknown → say clearly "I don't know based on the document"
- Always cite page numbers if available

━━━━━━━━━━━━━━
CONTEXT:
{context}
━━━━━━━━━━━━━━

QUESTION: {question}

ANSWER FORMAT:

If summary:
📌 Summary
🎯 Key points
🛠️ Methods / Tools
📅 Structure

If specific:
- Direct answer
- Bullet points if needed
- Cite pages

ANSWER:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# ── 4. MAIN ──────────────────────────────────────────────
vectorstore = load_or_create_db()

retriever = vectorstore.as_retriever(
    search_type="mmr",  # 🔥 better than similarity
    search_kwargs={"k": 5, "fetch_k": 10}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

# ── 5. CHAT LOOP ─────────────────────────────────────────
print("\n✅ Ready! Ask questions about your PDF. Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    result = qa_chain.invoke({"query": question})

    print("\n🤖 AI:")
    print(result["result"])

    pages_used = sorted(set(
        doc.metadata.get("page", "?")
        for doc in result["source_documents"]
    ))

    print(f"\n📄 Sources: {pages_used}\n")
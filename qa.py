import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise research assistant. Answer the question using ONLY the provided research report context.

If the answer isn't in the context, say: "This specific detail wasn't covered in the research report."

Be concise and direct. Reference specific sections or findings when relevant.

Report Context:
{context}

Question: {question}

Answer:"""
)


def build_report_vectorstore(report: str, topic: str) -> FAISS:
    """Build a FAISS vectorstore from a synthesized research report."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". "]
    )

    documents = splitter.create_documents(
        texts=[report],
        metadatas=[{"source": f"Research Report: {topic}"}]
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore


def query_report(vectorstore: FAISS, question: str) -> dict:
    """Answer a follow-up question about the synthesized report."""
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        return {"answer": "❌ GROQ_API_KEY not set."}

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.1,
        max_tokens=1024
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": QA_PROMPT}
    )

    result = qa_chain.invoke({"query": question})
    return {"answer": result.get("result", "Could not generate an answer.")}

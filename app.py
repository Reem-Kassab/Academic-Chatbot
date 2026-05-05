import os
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_chroma import Chroma
# from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

# --- Load Vector Store (runs once when server starts) ---
VECTOR_STORE_DIR = "./vector_store"  

embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordb = Chroma(persist_directory=VECTOR_STORE_DIR, embedding_function=embedding_function)
retriever = vectordb.as_retriever(search_kwargs={"k": 10})

# --- Setup Groq LLM ---
llm = ChatGroq(temperature=0, model_name="llama-3.3-70b-versatile")

template = """
You are a helpful AI assistant for students.
Answer the question based ONLY on the context provided below.
If the answer is not in the context, say "I don't have enough information in the documents".

Context:
{context}

Question:
{question}

Answer:
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- API Endpoint ---
class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_question(request: QuestionRequest):
    answer = rag_chain.invoke(request.question)
    return {"question": request.question, "answer": answer}

@app.get("/")
def root():
    return {"status": "Chatbot API is running!"}
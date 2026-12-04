import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Offline Document Intelligence System", layout="wide")
st.title("📄 Offline Edge-AI Document Assistant")
st.caption("Secure, On-Device Retrieval-Augmented Generation (RAG) Architecture")

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

uploaded_file = st.file_uploader("Upload PDF Document:", type=["pdf"])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

if uploaded_file is not None and st.session_state.rag_chain is None:
    with st.spinner("Processing document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        os.remove(tmp_path)

        # Check if text is extracted
        full_text = " ".join([d.page_content for d in docs]).strip()

        if not full_text:
            st.error("Text extraction failed: No selectable text found. Scanned images are not supported.")
        else:
            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            
            # Since certificates are 1-2 pages, passing full docs ensures no critical entity (name) is dropped
            vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
            
            # k=10 ensures the model gets all lines/chunks of the certificate
            retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

            llm = OllamaLLM(model="llama3.2")

            template = """You are an accurate enterprise document assistant.
Analyze the following context carefully to answer the question.

Context:
{context}

Question: {question}

Instructions:
1. Identify the full human name of the recipient/student/candidate clearly.
2. Do not confuse alphanumeric codes or Certificate IDs with the person's name.
3. If the recipient's name is in the context, extract and provide it directly.

Answer:"""

            prompt = ChatPromptTemplate.from_template(template)

            st.session_state.rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            st.success("Document successfully processed!")

if st.session_state.rag_chain is not None:
    user_query = st.text_input("Enter your query:")
    if user_query:
        with st.spinner("Extracting answer..."):
            response = st.session_state.rag_chain.invoke(user_query)
            st.markdown("### Response:")
            st.write(response)
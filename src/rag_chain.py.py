import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

DB_FAISS_PATH = os.path.join(os.path.dirname(__file__), '..', 'vectorstore', 'db_faiss')

def load_rag_chain():
    # 1. Load the existing local vector database
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if not os.path.exists(DB_FAISS_PATH):
        raise FileNotFoundError("Vector database files missing. Please run embedder.py first.")
        
    vector_store = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # 2. Configure Llama 3.2 via Ollama
    llm = OllamaLLM(model="llama3.2", temperature=0.2)

    # 3. Define a precise prompt template to prevent hallucinations
    custom_prompt_template = """Use the following pieces of retail information to answer the customer's question. 
If you do not know the answer or if it's not mentioned in the text context below, say clearly that you do not know. Do not make up information.

Context: {context}
Question: {question}

Helpful and Concise Answer:"""

    prompt = PromptTemplate(
        template=custom_prompt_template, 
        input_variables=["context", "question"]
    )

    # 4. Construct the RAG chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return qa_chain
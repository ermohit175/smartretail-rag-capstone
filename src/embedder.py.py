import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = os.path.join(os.path.dirname(__file__), '..', 'vectorstore', 'db_faiss')

def build_vector_store():
    # 1. Load the retail data text file
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'retail_policies.txt')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Knowledge base file not found at: {data_path}")
        
    loader = TextLoader(data_path)
    documents = loader.load()

    # 2. Split text into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    # 3. Download an open-source embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Create and save the vector store locally
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(DB_FAISS_PATH)
    print(f"Vector database successfully built and saved to {DB_FAISS_PATH}")

if __name__ == "__main__":
    build_vector_store()
# \# 🛍️ SmartRetail AI – Automated Product \& Policy Inquiry Assistant

# 

# A local, private Retrieval-Augmented Generation (RAG) system built to handle retail customer support inquiries. This project leverages \*\*Llama 3.2\*\*, \*\*LangChain\*\*, and \*\*FAISS\*\* to accurately answer customer questions based strictly on a store's internal policy documents, eliminating AI hallucinations.

# 

# \## 🌟 Features

# \* \*\*100% Local and Private:\*\* Runs entirely on your local machine using Ollama. No data is sent to OpenAI or third-party APIs.

# \* \*\*Anti-Hallucination Design:\*\* The RAG pipeline forces the LLM to ground its answers exclusively in the provided text (`retail\\\_policies.txt`).

# \* \*\*Interactive UI:\*\* Built with Streamlit for a clean, user-friendly chat interface.

# \* \*\*Source Transparency:\*\* Users can view the exact document chunks the AI used to generate its response.

# 

# \## 🛠️ Tech Stack

# \* \*\*Language:\*\* Python

# \* \*\*LLM:\*\* Llama 3.2 (via Ollama)

# \* \*\*Framework:\*\* LangChain

# \* \*\*Vector Database:\*\* FAISS (Facebook AI Similarity Search)

# \* \*\*Embeddings:\*\* HuggingFace (`all-MiniLM-L6-v2`)

# \* \*\*Frontend:\*\* Streamlit

# 

# \---

# 

# \## 🚀 Prerequisites

# 

# Before you begin, ensure you have the following installed on your system:

# 1\. \*\*Python 3.8+\*\*

# 2\. \*\*Ollama:\*\* Download and install from \[ollama.com](https://ollama.com/)

# 

# \---

# 

# \## ⚙️ Installation \& Setup

# 

# \*\*1. Clone the repository (or create the project folder)\*\*

# ```bash

# git clone \[https://github.com/yourusername/smartretail-rag-capstone.git](https://github.com/yourusername/smartretail-rag-capstone.git)

# cd smartretail-rag-capstone


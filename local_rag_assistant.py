import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

DOCS_DIR = "./knowledge_base"
DB_DIR = "./vector_db_local"

def run_local_ai_system():
    # 1. Verify document directory and sample file exist
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        with open(os.path.join(DOCS_DIR, "company_info.txt"), "w") as f:
            f.write("Our company policy dictates that all remote employees must work on Pacific Standard Time hours. Employees receive unlimited premium coffee while working in the physical office.")
        print(f"Created folder. Dropped sample file in: {DOCS_DIR}")

    # 2. Read local text documents
    loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    
    # 3. Chunk text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    
    # 4. Generate local embeddings using Hugging Face (Sentence Transformers)
    # This downloads a tiny, highly efficient 22MB model to run on your local CPU
    print("Initializing free local embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # 5. Index data inside local ChromaDB
    vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    print("Database indexing complete.")
    
    # 6. Initialize local Ollama model
    # ChatOllama connects directly to the server running on your computer
    llm = ChatOllama(model="phi3", temperature=0)

    # 7. Structure the prompt
    system_prompt = (
        "You are an advanced corporate AI assistant. Answer the user's question "
        "using only the provided context. If you do not know the answer, state "
        "that you cannot find it in the knowledge base.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 8. Assemble RAG pipeline
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    qa_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)
    
    # 9. Run query
    query = "What is our corporate policy regarding remote work hours?"
    print(f"\n[Question]: {query}")
    
    response = rag_chain.invoke({"input": query})
    print(f"[AI Answer]: {response['answer']}\n")

if __name__ == "__main__":
    run_local_ai_system()
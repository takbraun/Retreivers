import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.")

from dotenv import load_dotenv
load_dotenv() # Carga las variables de entorno desde .env

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# 1. Definir la ruta y el nombre del archivo
folder_path = os.path.expanduser("./PDF/")
file_name = "DTF_DynamicFinancing_Brochure_LoRes.pdf"
full_path = os.path.join(folder_path, file_name)

# 2. Verificación de seguridad
if not os.path.exists(full_path):
    print(f"❌ No se encontró el archivo en: {full_path}")
    print("Revisa que el nombre y la carpeta sean correctos en tu Mac.")
else:
    print(f"✅ Archivo localizado exitosamente.")
    
    # 3. Cargar y validar contenido
    loader = PyPDFLoader(full_path)
    docs = loader.load()
    
    print(f"📄 Total de páginas leídas: {len(docs)}")
    print(f"🔍 Fragmento detectado: '{docs[0].page_content[:100]}...'")

    # Initialize OpenAI Embeddings and LLM
    embeddings = OpenAIEmbeddings()
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)

    print(f"📄 Total de chunks creados: {len(splits)}")

    # Create Vector Store Retriever
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    vectorstore_retriever = vectorstore.as_retriever()
    print("✅ Vector Store Retriever creado.")

    # Create BM25 Retriever
    bm25_retriever = BM25Retriever.from_documents(documents=splits)
    print("✅ BM25 Retriever creado.")

    # Create Ensemble Retriever (RRF)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vectorstore_retriever, bm25_retriever], weights=[0.5, 0.5], c=100, k=5
    )
    print("✅ Ensemble Retriever (RRF) creado.")

    # Create Multi-Query Retriever
    multiquery_retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore_retriever, llm=llm
    )
    print("✅ Multi-Query Retriever creado.")

    print("\n--- Laboratorio Interactivo de RAG ---")
    print("Escribe 'salir' para terminar.")

    # Define el template del prompt
    template = """Responde la pregunta basándote únicamente en el siguiente contexto:
    {context}

    Pregunta: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # Función para formatear los documentos
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Función para ejecutar una cadena RAG
    def run_rag_chain(retriever):
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
        )
        return rag_chain

    # Cadenas RAG para cada retriever
    rag_chain_vectorstore = run_rag_chain(vectorstore_retriever)
    rag_chain_bm25 = run_rag_chain(bm25_retriever)
    rag_chain_ensemble = run_rag_chain(ensemble_retriever)
    rag_chain_multiquery = run_rag_chain(multiquery_retriever)

    while True:
        query = input("\nIngresa tu pregunta: ")
        if query.lower() == 'salir':
            break

        print("\n--- Respuesta del Vector Store Retriever ---")
        answer = rag_chain_vectorstore.invoke(query)
        print(answer.content)

        print("\n--- Respuesta del BM25 Retriever ---")
        answer = rag_chain_bm25.invoke(query)
        print(answer.content)

        print("\n--- Respuesta del Ensemble Retriever (RRF) ---")
        answer = rag_chain_ensemble.invoke(query)
        print(answer.content)

        print("\n--- Respuesta del Multi-Query Retriever ---")
        answer = rag_chain_multiquery.invoke(query)
        print(answer.content)
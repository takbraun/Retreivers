import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from dotenv import load_dotenv
import os

# --- 1. Carga de Entorno y API Key ---
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    print("❌ Error: La variable de entorno OPENAI_API_KEY no está configurada.")
    exit()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough, RunnableParallel

# --- 2. Configuración Inicial y Carga del Documento ---
print("🚀 Iniciando Laboratorio Avanzado de RAG...")

# La ruta ahora apunta al home del usuario con ~
file_path = os.path.expanduser("~/Developer/Retreivers/PDF/DTF_DynamicFinancing_Brochure_LoRes.pdf")

if not os.path.exists(file_path):
    print(f"❌ Error: No se encontró el archivo en la ruta: {file_path}")
    exit()

print(f"✅ Documento localizado en: {file_path}")
loader = PyPDFLoader(file_path)
docs = loader.load()
print(f"📄 Documento cargado. Número de páginas detectadas: {len(docs)}")

# --- 3. Segmentación y Creación de Retrievers Base ---
text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
splits = text_splitter.split_documents(docs)

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model_name="gpt-4-turbo-preview", temperature=0)

# FAISS Vector Store Retriever
vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# BM25 Retriever
bm25_retriever = BM25Retriever.from_documents(documents=splits)
bm25_retriever.k = 5

print("✅ Retrievers base (FAISS y BM25) creados.")

# --- Shared RAG Prompt Template ---
# Define el template del prompt para las cadenas RAG
rag_template = """Responde la pregunta del usuario de forma clara y concisa, basándote únicamente en el siguiente contexto. Si el contexto no contiene la respuesta, indica que no tienes información suficiente.
Contexto: {context}
Pregunta: {question}
Respuesta:"""
rag_prompt = ChatPromptTemplate.from_template(rag_template)

# --- 4. Implementación de Ensemble Retriever (RRF) ---
ensemble_retriever = EnsembleRetriever(
    retrievers=[faiss_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)
print("✅ Ensemble Retriever (RRF) creado.")

# --- 4. Implementación de Ensemble Retriever (RRF) ---
ensemble_retriever = EnsembleRetriever(
    retrievers=[faiss_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)
print("✅ Ensemble Retriever (RRF) creado.")

# --- 5. Implementación de Router Retriever ---
# Prompt para clasificar la pregunta
router_template = """Dada la siguiente pregunta de un usuario, clasifícala como 'tecnica' o 'estrategica'.
'tecnica' se refiere a preguntas sobre modelos de camiones (Cascadia, Western Star), hardware (Detroit, Cummins, CTP) o términos de contrato muy específicos.
'estrategica' se refiere a preguntas sobre beneficios, estrategia de negocio, flujo de caja (cash flow), negocio estacional (seasonal) o conceptos como 'pago por uso' (pay-as-you-go).

Pregunta: {question}
Clasificación:"""
router_prompt = ChatPromptTemplate.from_template(router_template)

# Cadena de clasificación
classification_chain = router_prompt | llm

def route(info):
    classification_content = info["topic"].content.lower()
    question = info["question"] # Get the question here
    if "tecnica" in classification_content:
        return bm25_retriever.invoke(question) # Invoke the retriever
    elif "estrategica" in classification_content:
        return faiss_retriever.invoke(question) # Invoke the retriever
    else:
        return ensemble_retriever.invoke(question) # Invoke the retriever

# Cadena completa del router
router_chain_with_question = RunnableParallel(
    topic=classification_chain,
    question=RunnablePassthrough()
) | RunnableLambda(route)

print("✅ Router Retriever creado.")

# --- 6. Interfaz de Consola Interactiva ---
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def create_rag_chain(retriever):
    """Crea una cadena RAG para un retriever específico."""
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
    )
    return rag_chain

# Creamos las cadenas para los retrievers que no son el router
rag_chain_vector = create_rag_chain(faiss_retriever)
rag_chain_bm25 = create_rag_chain(bm25_retriever)
rag_chain_ensemble = create_rag_chain(ensemble_retriever)

# La cadena para el router es un poco diferente porque ya devuelve un retriever
rag_chain_router = (
    {"context": router_chain_with_question | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
)


print("\n--- Laboratorio Interactivo de Retrievers Avanzados ---")

while True:
    print("\nElige un método de retrieval:")
    print("1. Vector Store (FAISS)")
    print("2. Keyword (BM25)")
    print("3. Híbrido (Ensemble RRF)")
    print("4. Inteligente (Router)")
    print("5. Comparar Todos")
    print("6. Salir")
    
    choice = input("Opción: ")
    
    if choice == '6':
        break
    if choice not in ['1', '2', '3', '4', '5']:
        print("Opción no válida. Inténtalo de nuevo.")
        continue
        
    question = input("Ingresa tu pregunta: ")

    if choice == '1' or choice == '5':
        print("\n--- Respuesta con Vector Store ---")
        response = rag_chain_vector.invoke(question)
        print(response.content)
        
    if choice == '2' or choice == '5':
        print("\n--- Respuesta con BM25 ---")
        response = rag_chain_bm25.invoke(question)
        print(response.content)

    if choice == '3' or choice == '5':
        print("\n--- Respuesta con Ensemble (RRF) ---")
        response = rag_chain_ensemble.invoke(question)
        print(response.content)
        
    if choice == '4' or choice == '5':
        print("\n--- Respuesta con Router ---")
        response = rag_chain_router.invoke(question)
        print(response.content)
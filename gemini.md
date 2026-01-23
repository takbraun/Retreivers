# 🚀 Laboratorio Avanzado de RAG con Enrutamiento Inteligente

Este documento describe la arquitectura y el uso de `advanced_retriever_lab.py`, un script avanzado para experimentar con arquitecturas de **Recuperación y Generación Aumentada (RAG)**. El laboratorio se centra en procesar documentación de **Daimler Truck Financial Services (DTFS)** y utiliza **LangChain** para orquestar los componentes.

A diferencia de un RAG simple, este laboratorio implementa un **enrutador inteligente (Router Retriever)** que selecciona dinámicamente el mejor método de recuperación de información según la naturaleza de la pregunta del usuario.

---

## 🧠 Conceptos Clave Implementados

### 1. Retrievers Base

*   **Vector Store Retriever (FAISS)**: Ideal para la búsqueda semántica. Entiende el *significado* de la pregunta y busca fragmentos de texto que sean conceptualmente similares, incluso si no usan las mismas palabras. Es perfecto para preguntas sobre beneficios, estrategias o conceptos abstractos.
*   **BM25 Retriever**: Un método robusto basado en palabras clave (keywords). Es extremadamente eficaz para encontrar documentos que contienen términos específicos, como nombres de modelos (`Cascadia`), hardware (`CTP`), o acrónimos.

### 2. Retrievers Compuestos

*   **Ensemble Retriever (RRF)**: Un retriever híbrido que combina los resultados de FAISS y BM25. Utiliza **Reciprocal Rank Fusion (RRF)** para re-clasificar los documentos, dando prioridad a aquellos que aparecen en las primeras posiciones de *ambas* listas de resultados. Esto proporciona un balance entre la búsqueda semántica y la de palabras clave.

### 3. Retriever Inteligente (¡El Núcleo del Laboratorio!)

*   **Router Retriever**: Este es el componente más avanzado. Funciona como un "cerebro" que dirige la pregunta al retriever más adecuado:
    1.  **Analiza la Pregunta**: Primero, un LLM (GPT-4 Turbo) clasifica la pregunta del usuario como "técnica" o "estratégica".
    2.  **Enruta la Petición**:
        *   Si es **técnica** (contiene modelos, hardware, etc.), la enruta al **BM25 Retriever**.
        *   Si es **estratégica** (sobre beneficios, cash flow, etc.), la enruta al **Vector Store Retriever**.
    3.  **Genera la Respuesta**: Finalmente, otro LLM genera una respuesta concisa basada en los documentos recuperados por el retriever seleccionado.

---

## 🚛 Caso de Uso: Dynamic Financing (DTFS)

Se utiliza el folleto de **Dynamic Financing**, un producto de "pago por uso" basado en telemetría. Este documento es ideal porque mezcla:
*   **Lenguaje comercial y estratégico**: "Alinear el flujo de caja", "beneficios para negocios estacionales".
*   **Términos técnicos y específicos**: "Freightliner Cascadia", "motores Detroit", "Common Telematics Platform (CTP)".

---

## 🛠️ Implementación y Uso del Laboratorio

### Preparación del Entorno

1.  **Activa el Entorno Virtual**:
    ```bash
    source venv/bin/activate
    ```
2.  **Crea el Archivo de Entorno**: En la raíz del proyecto, crea un archivo llamado `.env` y añade tu API Key de OpenAI:
    ```
    OPENAI_API_KEY="tu_api_key_aqui"
    ```
3.  **Verifica la Ruta del Documento**: El script espera encontrar el PDF en `~/Developer/Retreivers/PDF/DTF_DynamicFinancing_Brochure_LoRes.pdf`. Asegúrate de que el archivo exista en esa ruta.

### Ejecución del Script Interactivo

Ejecuta el laboratorio con el siguiente comando:
```bash
python advanced_retriever_lab.py
```

El script te presentará un menú interactivo:
```
Elige un método de retrieval:
1. Vector Store (FAISS)
2. Keyword (BM25)
3. Híbrido (Ensemble RRF)
4. Inteligente (Router)
5. Comparar Todos
6. Salir
Opción:
```

Puedes elegir un número para probar un retriever específico o `5` para ver cómo todos responden a la misma pregunta.

---

## 🧪 Pruebas de Benchmarking y Resultados Esperados

Usa las siguientes preguntas para ver el comportamiento de cada retriever:

| Pregunta del Usuario                               | Retriever Ideal y Por Qué                                                                                                                              |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `que modelos de camiones son compatibles?`         | **Router** debería elegir **BM25**. La pregunta contiene "modelos", un término técnico. BM25 encontrará `Freightliner Cascadia`, etc., con alta precisión. |
| `como ayuda a un negocio con picos de ingreso?`    | **Router** debería elegir **Vector Store**. La pregunta es sobre una estrategia de negocio ("picos de ingreso"). El Vector Store entenderá la semántica de "seasonal business". |
| `que hardware de motor se necesita?`               | **Router** debería elegir **BM25**. La pregunta es sobre "hardware" y "motor". BM25 encontrará `Detroit`, `Cummins` y `CTP`.                               |
| `explica que es dynamic financing`                 | **Ensemble (RRF)** o **Comparar Todos**. Esta es una pregunta general. El método híbrido (Ensemble) o comparar todos los resultados te dará la visión más completa. |

Este laboratorio te permite no solo obtener respuestas, sino también entender *cómo* diferentes arquitecturas RAG "piensan" y cuál es más adecuada para cada tipo de consulta.

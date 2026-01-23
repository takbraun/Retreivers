# Retreivers
Aquí tienes una propuesta de **README.md** profesional y estructurada para tu repositorio. Está diseñada para comunicar tanto la capacidad técnica del proyecto como su valor estratégico dentro de la visión digital de **Daimler Truck Financial Services (DTFS)**.

---

# 🚛 RAG Laboratory: Dynamic Financing Insights

Este repositorio contiene un entorno de pruebas avanzado para sistemas de **Generación Aumentada por Recuperación (RAG)**, aplicado específicamente al análisis del producto **Dynamic Financing** de **DTFS**. El objetivo es optimizar la forma en que los clientes y colaboradores acceden a información técnica y comercial compleja mediante Inteligencia Artificial.

---

## 🎯 Objetivo Estratégico

Como parte de la evolución hacia un ecosistema digital unificado (2026-2030), este laboratorio evalúa diferentes estrategias de recuperación para garantizar que las respuestas de la IA sean precisas, confiables y contextuales.

**Dynamic Financing** es una solución de financiamiento "pay-as-you-go" basada en telemetría que alinea los pagos mensuales con el millaje real recorrido. Este proyecto asegura que la IA comprenda tanto los beneficios financieros como los requisitos técnicos de hardware (motores **Detroit** o **Cummins**) necesarios para su implementación.

---

## 🛠️ Arquitectura de Recuperación (Retrieval)

El laboratorio implementa y compara tres arquitecturas principales:

### 1. Búsqueda Semántica (Vector Store)

Utiliza **OpenAI Embeddings** y **FAISS** para identificar la intención detrás de la consulta del usuario. Es ideal para preguntas conceptuales como *"¿Cómo ayuda este producto a mi flujo de caja?"*.

### 2. Búsqueda de Palabras Clave (BM25)

Un método de ranking que destaca en la identificación de términos técnicos específicos y modelos de unidades, como el **Freightliner Cascadia** o la **Western Star X series**.

### 3. Recuperación Híbrida (Ensemble Retriever)

Combina ambos métodos utilizando **Reciprocal Rank Fusion (RRF)** para ofrecer el conjunto de resultados más robusto posible.

La puntuación de relevancia se calcula mediante la fórmula:


---

## 🧪 Casos de Uso Evaluados

| Categoría | Consulta de Ejemplo | Estrategia Ganadora |
| --- | --- | --- |
| **Financiero** | "Alineación de pagos con ingresos variables" 

 | **Vector Store** |
| **Técnico** | "Requisitos de Common Telematics Platform (CTP)" 

 | **BM25** |
| **Modelos** | "Disponibilidad en eCascadia y M2Plus" 

 | **BM25** |
| **Estratégico** | "Beneficios para flotas estacionales" 

 | **Hybrid (RRF)** |

---

## 🚀 Instalación y Uso

1. **Clonar el repositorio:**
```bash
git clone https://github.com/takbraun/Retreivers.git
cd Retreivers

```


2. **Configurar el entorno virtual:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

```


3. **Variables de entorno:**
Crea un archivo `.env` y añade tu clave:
```text
OPENAI_API_KEY=tu_clave_aqui

```


4. **Ejecutar el laboratorio:**
```bash
python advanced_retriever_lab.py

```



---

## 👥 Contacto

**Leopoldo "Polo" Rebolledo Ochoa** Especialista en Estrategia Digital | Daimler Truck Financial Services

---

¿Te gustaría que te ayude a crear una sección de "Hoja de Ruta" (Roadmap) detallando cómo integraremos este laboratorio con tu proyecto de **CashFlowOptimizer** o **Aiccountant**?

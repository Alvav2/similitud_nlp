# SimilitudNLP — Detector de Similitud entre Documentos

Aplicación web desarrollada en **Python (Flask)** para comparar múltiples documentos (`.txt`, `.pdf` y `.docx`) de forma local y visualizar su grado de similitud mediante **seis técnicas de Procesamiento de Lenguaje Natural (NLP)**, desde enfoques léxicos clásicos hasta embeddings semánticos densos.

## Características

- **Soporte multiformato:** extracción de texto de archivos `.txt`, `.pdf` (con PyMuPDF y respaldo en `pypdf`) y `.docx` (incluyendo párrafos y tablas).
- **Comparación por pares y matriz completa:** visualización interactiva de todos los pares de documentos, palabras clave compartidas más relevantes por TF-IDF y matriz de calor por técnica.
- **Embeddings sobre documento completo sin truncamiento:** divide el texto completo en ventanas de ~120 tokens con 15 % de solapamiento y promedia los vectores ponderados por longitud.
- **Exportación a CSV** de los resultados por pares.
- **Interfaz ligera con tema claro/oscuro** y arrastrar y soltar (*drag & drop*).
- **Privacidad local:** los archivos se procesan en memoria en el equipo local y no se almacenan en disco.

## Técnicas de Similitud Implementadas

| # | Técnica | Descripción |
| :--- | :--- | :--- |
| 1 | **Jaccard (bruto)** | Similitud de conjuntos sobre todas las palabras del documento sin filtrado. |
| 2 | **Jaccard (filtrado)** | Similitud de conjuntos eliminando *stopwords* en español, números y palabras de una letra. |
| 3 | **Coseno (Count / BoW)** | Similitud del coseno sobre bolsa de palabras (*CountVectorizer*) filtrada. |
| 4 | **Coseno (TF-IDF unigramas)** | Similitud del coseno con ponderación TF-IDF sobre tokens filtrados. |
| 5 | **Coseno (TF-IDF bigramas)** | Similitud del coseno sobre pares de palabras consecutivas (conservando *stopwords* y orden de frase). |
| 6 | **Coseno (Embeddings SBERT)** | Similitud semántica con `paraphrase-multilingual-MiniLM-L12-v2` mediante ventanas deslizantes con solapamiento. |

## Estructura del Proyecto

```text
Similitud_NLP/
├── app.py                  # Servidor Flask y endpoints HTTP
├── requirements.txt        # Dependencias de Python
├── servicios/
│   ├── lector.py           # Extracción y limpieza de texto (.txt, .pdf, .docx)
│   └── metricas.py         # Cálculo de las 6 métricas y palabras clave compartidas
├── templates/
│   └── index.html          # Plantilla HTML principal
└── static/
    ├── css/style.css       # Estilos y soporte de tema claro/oscuro
    └── js/app.js           # Lógica de carga, matrices, pestañas y exportación CSV
```

## Requisitos Previos

- Python 3.10 o superior.
- Conexión a internet en la **primera ejecución** para descargar el modelo de embeddings `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB).

## Instalación y Ejecución

```bash
# 1. Clonar el repositorio
git clone https://github.com/Alvav2/similitud_nlp.git
cd similitud_nlp

# 2. Crear y activar entorno virtual (recomendado)
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar el servidor
python app.py
```

Abre tu navegador en `http://127.0.0.1:5000`.

## Límites Configurados

- **Mínimo de documentos:** 2
- **Máximo de documentos por análisis:** 40
- **Peso máximo total por solicitud:** 50 MB
- **Mínimo de palabras legibles por documento:** 5 (PDFs escaneados sin capa de texto requieren OCR previo)

## Endpoints

- `GET /` — Interfaz web principal.
- `POST /analizar` — Recibe archivos en `multipart/form-data` bajo el campo `files` y devuelve un JSON con las seis matrices de similitud, conteo de palabras, cantidad de fragmentos y palabras compartidas por par.

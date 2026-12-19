"""
Detector de similitud entre documentos (NLP)
============================================
Estructura del proyecto:

    app.py                  rutas de Flask (este archivo)
    servicios/lector.py     lectura de .txt, .pdf y .docx
    servicios/metricas.py   Jaccard, Count, TF-IDF (uni/bigramas) y embeddings
    templates/index.html    pagina HTML
    static/css/style.css    estilos
    static/js/app.js        logica de la interfaz

Ejecucion:
    pip install -r requirements.txt
    python app.py
    Abrir http://127.0.0.1:5000

La primera vez se descarga el modelo de embeddings (~470 MB), requiere internet.
"""

from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from servicios import metricas
from servicios.lector import EXTENSIONES, LecturaError, extraer_texto, limpiar

MAX_DOCUMENTOS = 40
MAX_MB_TOTAL = 50
MIN_PALABRAS = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB_TOTAL * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # evita cache de css/js durante el desarrollo


@app.errorhandler(413)
def archivo_muy_grande(_e):
    return jsonify(error=f"El total de archivos supera el limite de {MAX_MB_TOTAL} MB."), 413


@app.get("/")
def index():
    return render_template(
        "index.html",
        extensiones=sorted(EXTENSIONES),
        max_documentos=MAX_DOCUMENTOS,
        modelo=metricas.MODEL_NAME,
    )


@app.post("/analizar")
def analizar():
    archivos = request.files.getlist("files")
    if len(archivos) > MAX_DOCUMENTOS:
        return jsonify(error=f"Maximo {MAX_DOCUMENTOS} documentos por analisis."), 400

    nombres, textos, avisos = [], [], []
    for f in archivos:
        nombre = Path(f.filename or "sin_nombre").name
        if Path(nombre).suffix.lower() not in EXTENSIONES:
            avisos.append(f"{nombre}: formato no soportado (usa .txt, .pdf o .docx).")
            continue
        try:
            texto = limpiar(extraer_texto(nombre, f.read()))
        except LecturaError as e:
            avisos.append(f"{nombre}: {e}")
            continue
        except Exception as e:  # archivo corrupto u otro error inesperado
            avisos.append(f"{nombre}: no se pudo leer ({type(e).__name__}: {e}).")
            continue
        if len(texto.split()) < MIN_PALABRAS:
            avisos.append(
                f"{nombre}: no contiene texto suficiente "
                "(si es un PDF escaneado, necesita OCR previo)."
            )
            continue
        nombres.append(nombre)
        textos.append(texto)

    if len(textos) < 2:
        return jsonify(error="Se necesitan al menos 2 documentos con texto legible.", avisos=avisos), 400

    try:
        emb, n_frag = metricas.matriz_embeddings(textos)
    except Exception as e:
        return jsonify(error=f"No se pudo cargar/usar el modelo de embeddings: {e}", avisos=avisos), 500

    return jsonify(
        nombres=nombres,
        palabras=[len(t.split()) for t in textos],
        fragmentos=n_frag,
        avisos=avisos,
        modelo=metricas.MODEL_NAME,
        matrices={
            "embeddings": np.round(emb, 4).tolist(),
            "tfidf": np.round(metricas.matriz_tfidf(textos), 4).tolist(),
            "jaccard": np.round(metricas.matriz_jaccard_filtrado(textos), 4).tolist(),
            "jaccard_bruto": np.round(metricas.matriz_jaccard_bruto(textos), 4).tolist(),
            "count": np.round(metricas.matriz_count(textos), 4).tolist(),
            "tfidf_bigramas": np.round(metricas.matriz_tfidf_bigramas(textos), 4).tolist(),
        },
        compartidas=metricas.palabras_compartidas(textos),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

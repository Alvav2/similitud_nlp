"""
Metricas de similitud entre documentos (un solo modo de calculo).

Tecnicas de similitud implementadas:

  1. Jaccard (bruto)        conjuntos de palabras del texto completo (sin filtro)
  2. Jaccard (filtrado)     conjuntos sin stopwords ni numeros
  3. Coseno (Count)         bolsa de palabras, sin stopwords ni numeros
  4. Coseno (TF-IDF)        unigramas ponderados, sin stopwords ni numeros
  5. Coseno (TF-IDF bigr.)  pares de palabras consecutivas, sobre el texto completo
                            (se conserva el orden y la estructura de la frase)
  6. Coseno (Embeddings)    SBERT sobre el DOCUMENTO COMPLETO, sin truncar:
                            el texto se tokeniza entero, se parte en ventanas de
                            ~120 tokens con 15 % de solapamiento, se codifica cada
                            ventana y se promedian los vectores (ponderado por
                            longitud). Se usa el texto original, con stopwords,
                            porque los modelos SBERT las necesitan para entender
                            la frase.

Las tecnicas lexicas 3 y 4 quitan stopwords porque con pocos documentos el IDF no
alcanza a restar peso a los conectores; la 5 las conserva porque su objetivo es
medir la estructura de la frase.
"""

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
VENTANA_TOKENS = 120   # el modelo admite 128 tokens, 2 son especiales ([CLS]/[SEP])
SOLAPE = 0.15          # 15 %: dentro del rango 10-20 % recomendado en la guia
MAX_PALABRAS_CLAVE = 15

# Se comparan sin tildes (ver _sin_tilde), por eso aqui van sin ellas.
STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "lo", "al", "del", "de",
    "y", "e", "o", "u", "ni", "que", "a", "ante", "bajo", "con", "contra", "desde",
    "durante", "en", "entre", "hacia", "hasta", "mediante", "para", "por", "segun",
    "sin", "sobre", "tras", "es", "son", "fue", "fueron", "ser", "sea", "seran",
    "era", "eran", "esta", "estan", "estar", "estoy", "estaba", "han", "ha", "he",
    "hay", "habia", "haber", "tiene", "tienen", "tener", "tuvo", "como", "mas",
    "menos", "muy", "ya", "no", "si", "se", "su", "sus", "mi", "mis", "tu", "tus",
    "nos", "le", "les", "me", "te", "este", "estos", "estas", "ese", "esa", "esos",
    "esas", "aquel", "aquella", "aquellos", "aquellas", "esto", "eso", "aquello",
    "pero", "sino", "aunque", "porque", "pues", "cuando", "donde", "quien",
    "quienes", "cual", "cuales", "cada", "otro", "otra", "otros", "otras", "mismo",
    "misma", "mismos", "mismas", "todo", "toda", "todos", "todas", "tambien", "tan",
    "tanto", "asi", "entonces", "luego", "solo", "cuyo", "cuya",
}

_modelo = None


def get_modelo():
    """Carga el modelo una sola vez (la primera peticion tarda mas)."""
    global _modelo
    if _modelo is None:
        from sentence_transformers import SentenceTransformer
        _modelo = SentenceTransformer(MODEL_NAME)
    return _modelo


# ------------------------- preprocesamiento -------------------------
def _sin_tilde(p: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", p) if unicodedata.category(c) != "Mn")


def tokens_brutos(texto: str):
    """Minusculas y solo letras/digitos (sin signos de puntuacion)."""
    return re.findall(r"[a-záéíóúüñ0-9]+", texto.lower())


def tokens_filtrados(texto: str):
    """Sin stopwords, sin numeros y sin palabras de una sola letra."""
    return [
        p for p in tokens_brutos(texto)
        if len(p) > 1 and not any(c.isdigit() for c in p) and _sin_tilde(p) not in STOPWORDS_ES
    ]


# ---------------------------- Jaccard ----------------------------
def _matriz_jaccard(conjuntos):
    n = len(conjuntos)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            union = conjuntos[i] | conjuntos[j]
            m[i, j] = len(conjuntos[i] & conjuntos[j]) / len(union) if union else 0.0
    return m


def matriz_jaccard_bruto(textos):
    return _matriz_jaccard([set(tokens_brutos(t)) for t in textos])


def matriz_jaccard_filtrado(textos):
    return _matriz_jaccard([set(tokens_filtrados(t)) for t in textos])


# ------------------- Coseno disperso (Count / TF-IDF) -------------------
def _coseno(vec, docs):
    try:
        mat = vec.fit_transform(docs)
    except ValueError:  # vocabulario vacio
        return np.zeros((len(docs), len(docs)))
    return cosine_similarity(mat)


def matriz_count(textos):
    docs = [" ".join(tokens_filtrados(t)) for t in textos]
    return _coseno(CountVectorizer(), docs)


def matriz_tfidf(textos):
    docs = [" ".join(tokens_filtrados(t)) for t in textos]
    return _coseno(TfidfVectorizer(), docs)


def matriz_tfidf_bigramas(textos):
    docs = [" ".join(tokens_brutos(t)) for t in textos]
    return _coseno(TfidfVectorizer(ngram_range=(2, 2)), docs)


def palabras_compartidas(textos, top=MAX_PALABRAS_CLAVE):
    """Por cada par (i<j): cuantas palabras clave comparten (interseccion del Jaccard
    filtrado) y las `top` que mas aportan a la similitud TF-IDF."""
    docs = [" ".join(tokens_filtrados(t)) for t in textos]
    vec = TfidfVectorizer()
    try:
        mat = vec.fit_transform(docs).tocsr()
    except ValueError:
        return {}
    vocab = vec.get_feature_names_out()
    salida = {}
    for i in range(len(textos)):
        for j in range(i + 1, len(textos)):
            prod = mat[i].multiply(mat[j]).tocoo()
            orden = np.argsort(-prod.data, kind="stable")[:top]
            salida[f"{i}-{j}"] = {
                "n": int(len(prod.data)),
                "palabras": [str(vocab[prod.col[k]]) for k in orden],
            }
    return salida


# -------------------------- Embeddings ---------------------------
def ventanas_de_tokens(modelo, texto: str):
    """Parte el documento ENTERO en ventanas de tokens con solapamiento.
    Devuelve [(texto_de_la_ventana, n_tokens), ...]."""
    tok = modelo.tokenizer
    ids = tok(texto, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    if not ids:
        return [(texto, 1)]
    limite = (getattr(modelo, "max_seq_length", None) or 128) - 2
    ventana = max(8, min(VENTANA_TOKENS, limite))
    paso = max(1, int(ventana * (1 - SOLAPE)))
    salida = []
    for i in range(0, len(ids), paso):
        trozo = ids[i:i + ventana]
        salida.append((tok.decode(trozo, skip_special_tokens=True), len(trozo)))
        if i + ventana >= len(ids):  # ya se cubrio hasta el final
            break
    return salida


def obtener_embeddings(textos):
    """Un vector (normalizado) por documento, leyendo el documento completo.
    Devuelve (matriz de vectores, numero de fragmentos por documento)."""
    modelo = get_modelo()
    fragmentos, dueno, pesos = [], [], []
    for idx, t in enumerate(textos):
        for f, n in ventanas_de_tokens(modelo, t):
            fragmentos.append(f)
            dueno.append(idx)
            pesos.append(max(n, 1))
    emb = modelo.encode(fragmentos, normalize_embeddings=True, show_progress_bar=False)
    dueno, pesos = np.array(dueno), np.array(pesos, dtype=float)
    docs = np.vstack([
        np.average(emb[dueno == i], axis=0, weights=pesos[dueno == i]) for i in range(len(textos))
    ])
    normas = np.linalg.norm(docs, axis=1, keepdims=True)
    normas[normas == 0] = 1
    n_frag = [int((dueno == i).sum()) for i in range(len(textos))]
    return docs / normas, n_frag


def matriz_embeddings(textos):
    docs, n_frag = obtener_embeddings(textos)
    return cosine_similarity(docs), n_frag

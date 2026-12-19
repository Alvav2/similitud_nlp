"""Extraccion de texto desde .txt, .pdf y .docx."""

import io
import re
from pathlib import Path

EXTENSIONES = {".txt", ".pdf", ".docx"}


class LecturaError(Exception):
    """Error legible para mostrar al usuario."""


def limpiar(texto: str) -> str:
    """Normaliza espacios y elimina caracteres de control."""
    texto = texto.replace("\x00", " ")
    return re.sub(r"\s+", " ", texto).strip()


def _leer_txt(contenido: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return contenido.decode(enc)
        except UnicodeDecodeError:
            continue
    return contenido.decode("utf-8", errors="ignore")


def _leer_docx(contenido: bytes) -> str:
    try:
        from docx import Document
    except ImportError as e:
        raise LecturaError("Falta la libreria python-docx (pip install python-docx).") from e
    doc = Document(io.BytesIO(contenido))
    partes = [p.text for p in doc.paragraphs]
    for tabla in doc.tables:
        for fila in tabla.rows:
            partes.extend(c.text for c in fila.cells)
    return "\n".join(partes)


def _pdf_con_pymupdf(contenido: bytes) -> str:
    try:
        import pymupdf as fitz  # PyMuPDF (nombre actual)
    except ImportError:
        import fitz  # nombre antiguo

    with fitz.open(stream=contenido, filetype="pdf") as doc:
        if doc.needs_pass and not doc.authenticate(""):
            raise LecturaError("El PDF esta protegido con contrasena.")
        return "\n".join(pagina.get_text("text") for pagina in doc)


def _pdf_con_pypdf(contenido: bytes) -> str:
    from pypdf import PdfReader

    lector = PdfReader(io.BytesIO(contenido))
    if lector.is_encrypted:
        try:
            lector.decrypt("")
        except Exception as e:
            raise LecturaError("El PDF esta protegido con contrasena.") from e
    return "\n".join((p.extract_text() or "") for p in lector.pages)


def _leer_pdf(contenido: bytes) -> str:
    """Prueba PyMuPDF primero (mas robusto) y pypdf como respaldo."""
    lectores = [("PyMuPDF", _pdf_con_pymupdf), ("pypdf", _pdf_con_pypdf)]
    errores, instalado = [], False

    for nombre, fn in lectores:
        try:
            texto = fn(contenido)
            instalado = True
            if texto and texto.strip():
                return texto
        except ImportError:
            errores.append(f"{nombre} no esta instalado")
        except LecturaError:
            raise
        except Exception as e:
            instalado = True
            errores.append(f"{nombre}: {e}")

    if not instalado:
        raise LecturaError(
            "No hay ninguna libreria para leer PDF. Ejecuta: pip install pymupdf pypdf"
        )
    if errores:
        raise LecturaError("No se pudo leer el PDF (" + "; ".join(errores) + ").")
    return ""  # PDF valido pero sin capa de texto (escaneado)


def extraer_texto(nombre: str, contenido: bytes) -> str:
    ext = Path(nombre).suffix.lower()
    if ext == ".txt":
        return _leer_txt(contenido)
    if ext == ".pdf":
        return _leer_pdf(contenido)
    if ext == ".docx":
        return _leer_docx(contenido)
    raise LecturaError("Formato no soportado (usa .txt, .pdf o .docx).")

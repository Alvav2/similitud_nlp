/* =====================================================================
   SimilitudNLP · lógica de la interfaz
   ===================================================================== */
"use strict";

const $ = (id) => document.getElementById(id);

const METODOS = {
  jaccard_bruto: {
    nombre: "Jaccard (Bruto)", corto: "Sets de palabras (sin filtro)", clase: "m-jac", sens: "Nula",
    ayuda: "Jaccard bruto: proporción de palabras distintas compartidas en el texto completo, sin filtrar.",
    diag: () => "Sensible a variaciones de longitud y puntuación.",
  },
  jaccard: {
    nombre: "Jaccard (Filtrado)", corto: "Sets de palabras (sin stopwords)", clase: "m-jac2", sens: "Nula",
    ayuda: "Jaccard filtrado (sin stopwords ni números): proporción de palabras distintas compartidas.",
    diag: (v) => "Refleja un " + Math.round(v * 100) + "% de coincidencia exacta en léxico clave.",
  },
  count: {
    nombre: "Coseno (Count)", corto: "Bolsa de palabras (BoW)", clase: "m-cnt", sens: "Baja-Media",
    ayuda: "Coseno sobre bolsa de palabras (Count, sin stopwords ni números): mide superposición de frecuencias.",
    diag: () => "Capta superposición de frecuencia de términos repetidos.",
  },
  tfidf: {
    nombre: "Coseno (TF-IDF)", corto: "Vectores unigramas ponderados", clase: "m-tfidf", sens: "Media",
    ayuda: "Coseno sobre TF-IDF (sin stopwords ni números): da más peso a las palabras poco comunes.",
    diag: (v, c) => "Pondera palabras informativas del dominio" +
      (c.palabras.length ? " (" + c.palabras.slice(0, 2).join(", ") + ")" : "") + ".",
  },
  tfidf_bigramas: {
    nombre: "Coseno (TF-IDF Bigramas)", corto: "Vectores de pares consecutivos", clase: "m-bg", sens: "Media-Alta (Sintaxis)",
    ayuda: "Coseno sobre TF-IDF de bigramas: sensible al orden y la estructura de las frases.",
    diag: () => "Sensible a la estructura de la frase (tablas vs. prosa).",
  },
  embeddings: {
    nombre: "Coseno (Embeddings)", corto: "Vectores densos contextuales", clase: "m-emb", sens: "Alta (Semántica)",
    ayuda: "Coseno sobre embeddings SBERT del documento completo: capta el significado, incluso con sinónimos o paráfrasis.",
    diag: (v) => v >= 0.75 ? "Demuestra alta convergencia conceptual entre ambos documentos."
      : v >= 0.5 ? "Indica convergencia conceptual moderada entre ambos documentos."
      : "Indica baja relación conceptual entre ambos documentos.",
  },
};

let archivos = [];
let datos = null;
let metodo = "embeddings";

/* ---------------------------- utilidades ---------------------------- */
function el(tag, clase, texto) {
  const e = document.createElement(tag);
  if (clase) e.className = clase;
  if (texto !== undefined) e.textContent = texto;
  return e;
}
const pct = (v) => (v * 100).toFixed(1) + "%";
const extDe = (nombre) => (nombre.split(".").pop() || "").toLowerCase();
function tamano(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1048576).toFixed(1) + " MB";
}
function rgbaHeat(v, minA = 0.06, maxA = 0.9) {
  const a = Math.max(0, Math.min(1, v));
  return `rgba(var(--heat), ${(minA + (maxA - minA) * a).toFixed(3)})`;
}

/* ------------------------------ tema ------------------------------- */
$("tema").onclick = () => {
  const actual = document.documentElement.getAttribute("data-theme");
  const nuevo = actual === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", nuevo);
  try { localStorage.setItem("tema", nuevo); } catch (e) { /* sin almacenamiento */ }
};

/* --------------------------- carga de archivos --------------------------- */
const drop = $("drop"), input = $("file");
drop.onclick = () => input.click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
input.onchange = () => { agregar(input.files); input.value = ""; };
["dragenter", "dragover"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => agregar(e.dataTransfer.files));

function agregar(fileList) {
  const permitidas = ["txt", "pdf", "docx"];
  const rechazados = [];
  for (const f of fileList) {
    if (!permitidas.includes(extDe(f.name))) { rechazados.push(f.name); continue; }
    if (!archivos.some((a) => a.name === f.name && a.size === f.size)) archivos.push(f);
  }
  pintarLista();
  if (rechazados.length) {
    mostrarAviso("warn", "Se omitieron archivos con formato no soportado:", rechazados);
  } else {
    limpiarAviso();
  }
}

function pintarLista() {
  const ul = $("lista");
  ul.textContent = "";
  archivos.forEach((f, i) => {
    const li = el("li");
    const ext = extDe(f.name);
    li.append(el("div", "ext " + ext, ext.toUpperCase()));
    const info = el("div", "f-info");
    info.append(el("div", "f-name", f.name), el("div", "f-size", tamano(f.size)));
    const del = el("button", "f-del", "✕");
    del.title = "Quitar";
    del.onclick = () => { archivos.splice(i, 1); pintarLista(); };
    li.append(info, del);
    ul.append(li);
  });
  $("btn").disabled = archivos.length < 2;
  $("contador").textContent = archivos.length
    ? archivos.length + (archivos.length === 1 ? " archivo (falta al menos 1 más)" : " archivos listos")
    : "";
}

$("limpiar").onclick = () => {
  archivos = [];
  datos = null;
  pintarLista();
  limpiarAviso();
  $("resultados").classList.add("hidden");
};

/* ------------------------------ avisos ------------------------------ */
function mostrarAviso(tipo, titulo, items) {
  const box = $("avisos");
  box.className = "avisos " + tipo;
  box.textContent = "";
  box.append(el("strong", null, titulo));
  if (items && items.length) {
    const ul = el("ul");
    items.forEach((t) => ul.append(el("li", null, t)));
    box.append(ul);
  }
}
function limpiarAviso() {
  const box = $("avisos");
  box.className = "avisos hidden";
  box.textContent = "";
}

/* --------------------------- llamada al servidor --------------------------- */
$("btn").onclick = async () => {
  limpiarAviso();
  $("loader").classList.remove("hidden");
  $("btn").disabled = true;

  const fd = new FormData();
  archivos.forEach((f) => fd.append("files", f));

  try {
    const r = await fetch("/analizar", { method: "POST", body: fd });
    let j = null;
    try { j = await r.json(); } catch (e) { /* respuesta no JSON */ }

    if (!r.ok || !j) {
      mostrarAviso("error", (j && j.error) || "El servidor devolvió un error inesperado (código " + r.status + ").",
                   (j && j.avisos) || []);
    } else {
      datos = j;
      if (j.avisos && j.avisos.length) {
        mostrarAviso("warn", "Algunos archivos no se pudieron usar:", j.avisos);
      }
      metodo = "embeddings";
      mostrar();
      $("resultados").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (e) {
    mostrarAviso("error", "No se pudo conectar con el servidor. ¿Sigue ejecutándose app.py?", [String(e)]);
  } finally {
    $("loader").classList.add("hidden");
    $("btn").disabled = archivos.length < 2;
  }
};

/* ------------------------------ resultados ------------------------------ */
function paresOrdenados() {
  const n = datos.nombres.length, M = datos.matrices, filas = [];
  for (let i = 0; i < n; i++) {
    for (let k = i + 1; k < n; k++) {
      const v = {};
      Object.keys(METODOS).forEach((m) => { v[m] = M[m][i][k]; });
      filas.push({ i, j: k, v, sel: v[metodo] });
    }
  }
  filas.sort((a, b) => b.sel - a.sel);
  return filas;
}

function mostrar() {
  $("resultados").classList.remove("hidden");

  const tabs = $("tabs");
  tabs.textContent = "";
  Object.keys(METODOS).forEach((k) => {
    const b = el("button", "tab" + (k === metodo ? " on" : ""), "Ver y ordenar por " + METODOS[k].nombre);
    b.setAttribute("role", "tab");
    b.onclick = () => { metodo = k; mostrar(); };
    tabs.append(b);
  });

  $("ayuda").textContent = METODOS[metodo].ayuda;
  $("modoUsado").textContent = "Modelo: " + datos.modelo + " · embeddings sobre el documento completo";
  $("modeloTxt").textContent = "Los embeddings se calcularon sobre el documento completo: se dividió en fragmentos de unos 120 tokens con 15 % de solapamiento y se promediaron sus vectores. " +
    "Count, TF-IDF y Jaccard (filtrado) quitan stopwords y números; Jaccard (bruto) y TF-IDF de bigramas usan el texto completo.";

  const pares = paresOrdenados();
  $("ordenTxt").textContent = "Ordenados de mayor a menor según " + METODOS[metodo].nombre +
    ". Cada par muestra los seis valores de similitud.";
  pintarResumen(pares);
  pintarPares(pares);
  pintarMatriz();
}

function pintarResumen(pares) {
  const top = pares[0];
  const box = $("resumen");
  box.textContent = "";
  const kpi = (clase, label, val, sub) => {
    const d = el("div", "kpi " + clase);
    d.append(el("div", "k-label", label), el("div", "k-val", val), el("div", "k-sub", sub));
    box.append(d);
    return d;
  };
  const totalPal = datos.palabras.reduce((a, b) => a + b, 0);
  kpi("", "Documentos", String(datos.nombres.length), totalPal.toLocaleString() + " palabras en total");
  kpi("", "Pares comparados", String(pares.length), "combinaciones únicas");
  const d = kpi("top", "Par más similar (" + METODOS[metodo].nombre + ")", pct(top.sel),
                datos.nombres[top.i] + " ↔ " + datos.nombres[top.j]);
  d.title = datos.nombres[top.i] + " ↔ " + datos.nombres[top.j];
}

const SVG_NS = "http://www.w3.org/2000/svg";
const RADIO = 40, CIRC = 2 * Math.PI * RADIO;

function medidor(clave, valor, seleccionado, diag) {
  const m = METODOS[clave];
  const g = el("div", "gauge " + m.clase + (seleccionado ? " sel" : ""));

  const ring = el("div", "ring");
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  const bg = document.createElementNS(SVG_NS, "circle");
  const fg = document.createElementNS(SVG_NS, "circle");
  [bg, fg].forEach((c) => { c.setAttribute("cx", "50"); c.setAttribute("cy", "50"); c.setAttribute("r", String(RADIO)); });
  bg.setAttribute("class", "bg");
  fg.setAttribute("class", "fg");
  fg.setAttribute("stroke-dasharray", "0 " + CIRC);
  svg.append(bg, fg);
  ring.append(svg, el("div", "num", pct(valor)));

  g.append(ring, el("div", "g-name", m.nombre), el("div", "g-desc", m.corto),
    el("div", "g-sens", "Sensibilidad semántica: " + m.sens), el("div", "g-diag", diag));
  /* anima el anillo en el siguiente frame */
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const len = Math.max(0, Math.min(1, valor)) * CIRC;
    fg.setAttribute("stroke-dasharray", len + " " + CIRC);
  }));
  return g;
}

function pintarPares(pares) {
  const cont = $("pares");
  cont.textContent = "";
  pares.forEach((p, idx) => {
    const art = el("article", "pair");
    const head = el("div", "pair-head");
    head.append(el("div", "pair-rank", "#" + (idx + 1)));
    const docs = el("div", "pair-docs");
    const a = el("span", "dn", datos.nombres[p.i]); a.title = datos.nombres[p.i];
    const b = el("span", "dn", datos.nombres[p.j]); b.title = datos.nombres[p.j];
    docs.append(a, el("span", "vs", "↔"), b);
    head.append(docs);

    const comp = (datos.compartidas && datos.compartidas[p.i + "-" + p.j]) || { n: 0, palabras: [] };
    const gs = el("div", "gauges");
    Object.keys(METODOS).forEach((k) =>
      gs.append(medidor(k, p.v[k], metodo === k, METODOS[k].diag(p.v[k], comp))));
    art.append(head, gs);
    const clave = el("p", "muted pair-clave", comp.n
      ? comp.n + (comp.n === 1 ? " palabra clave compartida" : " palabras clave compartidas") + ": " + comp.palabras.join(", ")
      : "Sin palabras clave en común (sin stopwords ni números).");
    art.append(clave);
    cont.append(art);
  });
}

function pintarMatriz() {
  const M = datos.matrices[metodo], nombres = datos.nombres;
  const t = $("matriz");
  t.textContent = "";

  const head = el("tr");
  head.append(el("th"));
  nombres.forEach((_, j) => head.append(el("th", null, "D" + (j + 1))));
  t.append(head);

  nombres.forEach((nm, i) => {
    const tr = el("tr");
    const th = el("th", "rowh", "D" + (i + 1) + " · " + nm);
    th.title = nm;
    tr.append(th);
    M[i].forEach((v, j) => {
      const td = el("td", i === j ? "diag" : "", pct(v));
      td.style.background = rgbaHeat(v);
      td.style.color = v > 0.5 ? "#fff" : "inherit";
      td.title = nombres[i] + "  ↔  " + nombres[j] + ": " + pct(v);
      tr.append(td);
    });
    t.append(tr);
  });
}

/* ------------------------------ exportar CSV ------------------------------ */
$("csv").onclick = () => {
  if (!datos) return;
  const esc = (s) => '"' + String(s).replace(/"/g, '""') + '"';
  const lineas = [["Documento A", "Documento B", "Embeddings (%)", "TF-IDF (%)", "Jaccard filtrado (%)", "Jaccard bruto (%)", "Coseno Count (%)", "TF-IDF bigramas (%)"].map(esc).join(",")];
  const M = datos.matrices;
  paresOrdenados().forEach((p) => {
    lineas.push([
      esc(datos.nombres[p.i]), esc(datos.nombres[p.j]),
      ...[M.embeddings, M.tfidf, M.jaccard, M.jaccard_bruto, M.count, M.tfidf_bigramas]
        .map((m) => (m[p.i][p.j] * 100).toFixed(2)),
    ].join(","));
  });
  const blob = new Blob(["\ufeff" + lineas.join("\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "similitud_documentos.csv";
  a.click();
  URL.revokeObjectURL(a.href);
};

pintarLista();

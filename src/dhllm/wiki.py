"""LLM Wiki (patrón de Andrej Karpathy) para el taller: un wiki en Markdown que un LLM va
construyendo a partir de tus fuentes, con **citas comprobables** en cada afirmación.

Tres capas:  raw/ (fuentes inmutables) · wiki/ (páginas + index.md + log.md) · AGENTS.md (esquema).
Operaciones: ingest(fuente) · query(pregunta) · lint() · muestreo() · exportar_zip().
Teatro:      esqueleto_obra(tei) (sin LLM, desde el TEI y el grafo) · enriquecer_obra(título) (con LLM).

El LLM es una simple función  texto -> texto:
  · llm_gemini(...)  usa la IA integrada de Colab (google.colab.ai, modelos Gemini);
  · llm_falso()      es un «LLM» de juguete, determinista y sin red, para pruebas y ejecución local.
"""
from __future__ import annotations

import datetime as _dt
import os
import random
import re
import shutil
import stat
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

PLANTILLA = Path(__file__).resolve().parents[2] / "plantillas" / "wiki" / "AGENTS.md"
DEMO = Path(__file__).resolve().parents[2] / "data" / "wiki_demo"
TEI_DEMO = Path(__file__).resolve().parents[2] / "data" / "calderon" / "tei" / "EMOTHE0020_LaVidaEsSueno.xml"
NS = "{http://www.tei-c.org/ns/1.0}"

# [fuente: raw/ARCHIVO#L12-14 «fragmento»]   ·   [fuente: raw/ARCHIVO#v1093 «fragmento»]   ·   [fuente: raw/ARCHIVO]
CITA = re.compile(r"\[fuente:\s*raw/([^\]#«]+?)\s*(?:#([Lv])(\d+)(?:-(\d+))?)?\s*(?:«([^»]*)»)?\s*\]")
ENLACE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
BLOQUE = re.compile(r"^=== PÁGINA:\s*(.+?)\s*===\s*$", re.M)
PROHIBIDOS = re.compile(r'[:/\\*?"<>|\[\]#^]')
ESPECIALES = ("index", "log")


# =====================================================================
# 1. Backends (el «cerebro»): Gemini en Colab o un LLM falso sin red
# =====================================================================
def en_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def modelos_disponibles(mostrar: bool = True) -> list[str]:
    """Modelos que ofrece la IA integrada de Colab (vacío fuera de Colab)."""
    try:
        from google.colab import ai
        nombres = list(ai.list_models())
    except Exception as e:
        if mostrar:
            print(f"ℹ️ No hay IA de Colab aquí ({type(e).__name__}). Se usará el LLM falso (sin red).")
        return []
    if mostrar:
        print("Modelos disponibles en Colab:", *[f"  · {m}" for m in nombres], sep="\n")
    return nombres


def _version(nombre: str) -> float:
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", nombre)
    return float(m.group(1)) if m else 0.0


def elegir_modelo(nombres: list[str]) -> str | None:
    """«auto»: el Gemini *flash* (no *lite*) más reciente; si no hay, el primer Gemini."""
    gem = [m for m in nombres if "gemini" in m.lower()]
    flash = [m for m in gem if "flash" in m.lower() and "lite" not in m.lower()]
    for grupo in (flash, gem, nombres):
        if grupo:
            return sorted(grupo, key=_version, reverse=True)[0]
    return None


def llm_gemini(modelo: str | None = "auto"):
    """Devuelve una función prompt -> respuesta que llama a Gemini desde Colab.
    `modelo`: «auto», None (el predeterminado de Colab) o un nombre de ai.list_models(),
    p. ej. "google/gemini-2.5-flash"."""
    from google.colab import ai  # solo existe dentro de Colab
    if modelo == "auto":
        try:
            modelo = elegir_modelo(list(ai.list_models()))
        except Exception:
            modelo = None

    def llm(prompt: str) -> str:
        try:
            r = ai.generate_text(prompt, model_name=modelo) if modelo else ai.generate_text(prompt)
        except Exception as e:
            raise RuntimeError(f"Gemini ({modelo or 'predeterminado'}) ha fallado: {e}. "
                               "Prueba otro modelo de wiki.modelos_disponibles() o espera un minuto.") from e
        return r if isinstance(r, str) else "".join(r)

    llm.nombre = f"Gemini · {modelo or 'modelo predeterminado de Colab'}"
    return llm


def elegir_llm(modelo: str | None = "auto"):
    """Gemini si estamos en Colab; si no, el LLM falso (para probar sin red)."""
    if en_colab():
        try:
            llm = llm_gemini(modelo)
            print(f"🧠 LLM: {llm.nombre}")
            return llm
        except Exception as e:
            print(f"⚠️ No se pudo usar Gemini ({e}).")
    llm = llm_falso()
    print(f"🧠 LLM: {llm.nombre} — respuestas de juguete, pero con citas reales.")
    return llm


def _palabras(s: str, n: int) -> str:
    return " ".join(s.split()[:n])


def llm_falso():
    """LLM de juguete y determinista: copia frases de la fuente con citas correctas.
    Sirve para pruebas, para ejecutar el cuaderno sin Colab y para ver el formato esperado."""

    def llm(prompt: str) -> str:
        tarea = (re.search(r"^TAREA:\s*(\w+)", prompt, re.M) or [None, ""])[1]
        if tarea == "contradicciones":
            return "NINGUNA"
        if tarea == "consulta":
            return _falso_consulta(prompt)
        fuente = (re.search(r"^FUENTE:\s*raw/(\S+)", prompt, re.M) or [None, "fuente"])[1]
        if tarea == "obra":
            return _falso_obra(prompt, fuente)
        return _falso_ingest(prompt, fuente)

    llm.nombre = "LLM falso (sin red)"
    return llm


def _falso_ingest(prompt, fuente):
    lineas = [(int(n), t.strip()) for n, t in re.findall(r"^L(\d+): (.*)$", prompt, re.M) if len(t.split()) >= 5 and not t.startswith(("#", "Texto de ejemplo"))]
    base = Path(fuente).stem
    viñetas = [f"- {t} [fuente: raw/{fuente}#L{n} «{_palabras(t, 6)}»]" for n, t in lineas[:6]]
    nombres = re.findall(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{4,})\b", " ".join(t for _, t in lineas))
    cuenta = {}
    for w in nombres:
        cuenta[w] = cuenta.get(w, 0) + 1
    tema = max(cuenta, key=lambda w: (cuenta[w], w)) if cuenta else "Tema"
    sobre = [(n, t) for n, t in lineas if tema in t][:3]
    out = [f"=== PÁGINA: Fuente - {base} ===", "Tipo: fuente", "",
           f"Tema principal: [[{tema}]].", "", *viñetas, "",
           f"=== PÁGINA: {tema} ===", "Tipo: concepto", "", f"Aparece en [[Fuente - {base}]].", "",
           *[f"- {t} [fuente: raw/{fuente}#L{n} «{_palabras(t, 6)}»]" for n, t in sobre]]
    return "\n".join(out)


def _falso_obra(prompt, fuente):
    versos = [(int(n), h, t.strip()) for n, h, t in re.findall(r"^v(\d+) ([^:\n]+): (.*)$", prompt, re.M)]
    largos = [v for v in versos if len(v[2].split()) >= 5]
    out = ["## Resumen", ""]
    for n, h, t in largos[:: max(1, len(largos) // 4)][:4]:
        out.append(f"- {h.title()} dice: «{t}» [fuente: raw/{fuente}#v{n} «{_palabras(t, 5)}»]")
    out += ["", "## Motivos", ""]
    for clave in ("sueño", "honor", "cielo", "libertad"):
        hit = next((v for v in versos if clave in v[2].lower()), None)
        if hit:
            out.append(f"- Motivo «{clave}»: «{hit[2]}» [fuente: raw/{fuente}#v{hit[0]} «{_palabras(hit[2], 5)}»]")
    return "\n".join(out)


def _falso_consulta(prompt):
    bloques = BLOQUE.split(prompt.split("PREGUNTA:")[0])
    for i in range(1, len(bloques), 2):
        titulo, cuerpo = bloques[i], bloques[i + 1]
        frase = next((l for l in cuerpo.splitlines() if CITA.search(l)), None)
        if frase:
            return f"Según [[{titulo}]]:\n\n{frase.strip()}"
    return "El wiki todavía no contiene información sobre esto."


# =====================================================================
# 2. Utilidades de texto
# =====================================================================
def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join(re.findall(r"[a-zñ0-9]+", s))


def nombre_pagina(titulo: str) -> str:
    t = PROHIBIDOS.sub(" - ", titulo.strip()).strip(" .-")
    return re.sub(r"\s+", " ", re.sub(r"(\s-\s)+", " - ", t))[:120] or "Sin título"


def _hoy():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def _leer_pdf(ruta: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("Para leer PDF instala pypdf (!pip install pypdf) o convierte el PDF a .txt.")
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(ruta)).pages)


# =====================================================================
# 3. El wiki
# =====================================================================
class Wiki:
    """Un wiki en una carpeta: raw/ · wiki/ (index.md, log.md) · AGENTS.md."""

    def __init__(self, carpeta="outputs/mi_wiki", llm=None, plantilla=PLANTILLA):
        self.dir = Path(carpeta)
        self.raw, self.paginas = self.dir / "raw", self.dir / "wiki"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.paginas.mkdir(parents=True, exist_ok=True)
        self.esquema = self.dir / "AGENTS.md"
        if not self.esquema.exists():
            shutil.copy(plantilla, self.esquema)
        if not (self.paginas / "log.md").exists():
            (self.paginas / "log.md").write_text("# Diario del wiki\n\n", encoding="utf-8")
        self.llm = llm or llm_falso()
        self._actualizar_indice()

    # ---------- lectura ----------
    def titulos(self) -> list[str]:
        return sorted(p.stem for p in self.paginas.glob("*.md") if p.stem not in ESPECIALES)

    def leer(self, titulo: str) -> str:
        p = self.paginas / f"{nombre_pagina(titulo)}.md"
        if titulo in ("AGENTS.md", "AGENTS"):
            p = self.esquema
        elif titulo in ESPECIALES or titulo.endswith(".md"):
            p = self.paginas / (titulo if titulo.endswith(".md") else f"{titulo}.md")
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def ver(self, titulo: str, max_chars: int = 3000):
        """Muestra una página (o 'index', 'log', 'AGENTS.md')."""
        texto = self.leer(titulo) or f"(no existe la página «{titulo}»)"
        print(texto[:max_chars] + (" […]" if len(texto) > max_chars else ""))

    def ver_indice(self):
        self.ver("index")

    # ---------- escritura ----------
    def _log(self, operacion: str, titulo: str, detalle: list[str] = ()):
        with open(self.paginas / "log.md", "a", encoding="utf-8") as f:
            f.write(f"## [{_hoy()}] {operacion} | {titulo}\n")
            f.writelines(f"- {d}\n" for d in detalle)
            f.write("\n")

    def _escribir(self, titulo: str, cuerpo: str, origen: str) -> str:
        """Crea la página o, si ya existe, añade una sección nueva (nunca borra lo anterior)."""
        nombre = nombre_pagina(titulo)
        p = self.paginas / f"{nombre}.md"
        cuerpo = re.sub(r"^```\w*\s*$", "", cuerpo.strip(), flags=re.M).strip()  # sin vallas ```
        if p.exists():
            viejo = p.read_text(encoding="utf-8").rstrip()
            cuerpo = re.sub(r"^Tipo:.*\n?", "", cuerpo).strip()
            p.write_text(f"{viejo}\n\n## Añadido desde {origen}\n\n{cuerpo}\n", encoding="utf-8")
        else:
            p.write_text(f"# {nombre}\n\n{cuerpo}\n", encoding="utf-8")
        return nombre

    def _actualizar_indice(self):
        grupos = {}
        for t in self.titulos():
            txt = self.leer(t)
            tipo = (re.search(r"^Tipo:\s*(\w+)", txt, re.M) or [None, "otros"])[1].lower()
            linea = next((l for l in txt.splitlines()[1:] if l.strip() and not l.startswith(("Tipo:", "#"))), "")
            linea = CITA.sub("", linea).strip(" -")[:90]
            grupos.setdefault(tipo, []).append(f"- [[{t}]] — {linea}")
        out = ["# Índice del wiki", "", f"{sum(map(len, grupos.values()))} páginas · actualizado {_hoy()}", ""]
        for tipo in sorted(grupos):
            out += [f"## {tipo.capitalize()}", "", *grupos[tipo], ""]
        (self.paginas / "index.md").write_text("\n".join(out), encoding="utf-8")

    # ---------- fuentes ----------
    def anadir_fuente(self, ruta, nombre: str | None = None) -> str:
        """Copia una fuente a raw/ (txt, md, xml TEI o pdf → txt). raw/ es inmutable: no se sobrescribe."""
        ruta = Path(ruta)
        if ruta.suffix.lower() == ".pdf":
            datos, nombre = _leer_pdf(ruta).encode("utf-8"), nombre or ruta.stem + ".txt"
        else:
            datos, nombre = ruta.read_bytes(), nombre or ruta.name
        destino = self.raw / nombre
        if destino.exists():
            if destino.read_bytes() != datos:
                raise FileExistsError(f"raw/{nombre} ya existe con otro contenido: raw/ es inmutable, usa otro nombre.")
            return nombre
        destino.write_bytes(datos)
        destino.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # solo lectura
        print(f"📥 raw/{nombre} ({len(datos):,} bytes)")
        return nombre

    def anadir_demo(self) -> list[str]:
        """Fuentes de ejemplo del taller (data/wiki_demo/)."""
        return [self.anadir_fuente(p) for p in sorted(DEMO.glob("*.md"))]

    def _numerada(self, nombre: str) -> list[str]:
        texto = (self.raw / nombre).read_text(encoding="utf-8", errors="replace")
        return [f"L{i}: {l.rstrip()}" for i, l in enumerate(texto.splitlines(), 1) if l.strip()]

    # ---------- ingest ----------
    def ingest(self, fuente: str, max_chars: int = 60000) -> list[str]:
        """Lee raw/<fuente> y pide al LLM páginas nuevas o ampliadas (con citas)."""
        fuente = self.anadir_fuente(fuente) if Path(fuente).exists() and not (self.raw / Path(fuente).name).exists() else Path(fuente).name
        lineas, trozos, actual = self._numerada(fuente), [], []
        for l in lineas:
            if sum(map(len, actual)) + len(l) > max_chars and actual:
                trozos.append(actual)
                actual = []
            actual.append(l)
        trozos.append(actual)
        tocadas = []
        for i, trozo in enumerate(trozos, 1):
            prompt = "\n".join([self.esquema.read_text(encoding="utf-8"), "", "TAREA: ingest",
                                f"Páginas que ya existen: {', '.join(self.titulos()) or '(ninguna)'}",
                                "Escribe las páginas en bloques «=== PÁGINA: Título ===». Cita cada afirmación.",
                                f"FUENTE: raw/{fuente}" + (f" (parte {i}/{len(trozos)})" if len(trozos) > 1 else ""),
                                "", *trozo])
            respuesta = self.llm(prompt)
            partes = BLOQUE.split(respuesta)
            for j in range(1, len(partes), 2):
                tocadas.append(self._escribir(partes[j], partes[j + 1], f"raw/{fuente}"))
        self._actualizar_indice()
        self._log("ingest", fuente, [f"[[{t}]]" for t in dict.fromkeys(tocadas)])
        print(f"📝 ingest raw/{fuente}: {len(set(tocadas))} páginas creadas o ampliadas → {', '.join(dict.fromkeys(tocadas))}")
        return list(dict.fromkeys(tocadas))

    # ---------- query ----------
    def _relevantes(self, pregunta: str, k: int) -> list[str]:
        q = set(_fold(pregunta).split()) - _VACIAS
        puntos = []
        for t in self.titulos():
            txt = _fold(t + " " + t + " " + self.leer(t)).split()
            s = sum(min(txt.count(w), 5) for w in q) / (1 + len(txt) / 400)
            if s:
                puntos.append((s, t))
        return [t for _, t in sorted(puntos, reverse=True)[:k]]

    def query(self, pregunta: str, k: int = 5, guardar: bool = False, mostrar: bool = True) -> str:
        """Responde con las páginas más relevantes del wiki. guardar=True la archiva como página."""
        paginas = self._relevantes(pregunta, k)
        contexto = "\n\n".join(f"=== PÁGINA: {t} ===\n{self.leer(t)[:6000]}" for t in paginas)
        prompt = "\n".join([self.esquema.read_text(encoding="utf-8"), "", "TAREA: consulta",
                            "Responde SOLO con lo que dicen estas páginas. Enlaza con [[...]] y conserva las citas "
                            "[fuente: ...] tal cual. Si no lo saben, dilo.", "", contexto or "(wiki vacío)", "",
                            f"PREGUNTA: {pregunta}"])
        respuesta = self.llm(prompt).strip()
        if mostrar:
            print(f"❓ {pregunta}\n📚 páginas usadas: {', '.join(paginas) or '(ninguna)'}\n\n{respuesta}")
        if guardar:
            t = self._escribir(f"Consulta - {pregunta[:80]}", f"Tipo: consulta\n\nPregunta: {pregunta}\n\n{respuesta}",
                               "una consulta")
            self._actualizar_indice()
            self._log("query", pregunta, [f"[[{t}]]"])
        return respuesta

    # ---------- comprobación de citas ----------
    def _texto_fuente(self, nombre: str):
        """(líneas, versos{n: texto}, texto completo plegado) de un archivo de raw/ (con caché)."""
        cache = self.__dict__.setdefault("_cache", {})
        p = self.raw / nombre
        clave = (nombre, p.stat().st_mtime if p.exists() else None)
        if clave in cache:
            return cache[clave]
        if not p.exists():
            return None
        texto = p.read_text(encoding="utf-8", errors="replace")
        lineas, versos, completo = texto.splitlines(), {}, texto
        if p.suffix.lower() == ".xml":
            try:
                root = ET.fromstring(texto.encode("utf-8"))
                completo = " ".join(root.itertext())
                for l in root.iter(NS + "l"):
                    n = l.get("n")
                    if n and n.isdigit():
                        versos[int(n)] = (versos.get(int(n), "") + " " + " ".join(l.itertext())).strip()
            except ET.ParseError:
                pass
        cache[clave] = (lineas, versos, _fold(completo))
        return cache[clave]

    def comprobar_cita(self, m) -> str | None:
        """None si la cita es correcta; si no, el motivo del error."""
        archivo, tipo, a, b, frag = m.group(1).strip(), m.group(2), m.group(3), m.group(4), m.group(5)
        datos = self._texto_fuente(archivo)
        if datos is None:
            return f"no existe raw/{archivo}"
        lineas, versos, completo = datos
        f = _fold(frag or "")
        if not tipo:
            return None if not f or f in completo else f"el fragmento «{frag}» no está en raw/{archivo}"
        a, b = int(a), int(b or a)
        if tipo == "L":
            if not 1 <= a <= b <= len(lineas):
                return f"la línea {a} no existe en raw/{archivo} ({len(lineas)} líneas)"
            zona = " ".join(lineas[max(0, a - 2):b + 1])
        else:
            if a not in versos or b not in versos:
                return f"el verso {a if a not in versos else b} no existe en raw/{archivo}"
            zona = " ".join(versos.get(n, "") for n in range(a - 1, b + 2))
        if not f:
            return "falta el fragmento literal «...»"
        return None if f in _fold(zona) else f"el fragmento «{frag}» no está en {tipo}{a}" + (f"-{b}" if b != a else "")

    # ---------- lint ----------
    def _afirmaciones(self):
        """(página, nº de línea, texto) de cada línea con contenido (no títulos ni listas de enlaces)."""
        for t in self.titulos():
            for i, l in enumerate(self.leer(t).splitlines(), 1):
                s = l.strip()
                if not s or s.startswith(("#", "Tipo:", "|", ">", "Pregunta:")):
                    continue
                yield t, i, s

    def lint(self, contradicciones: bool = False, mostrar: bool = True) -> dict:
        """Revisa el wiki: citas rotas, afirmaciones sin fuente, enlaces rotos, páginas huérfanas
        y (opcional, con el LLM) contradicciones entre páginas."""
        informe = {k: [] for k in ("citas_rotas", "sin_fuente", "enlaces_rotos", "huerfanas", "contradicciones")}
        titulos, entrantes, n_citas = set(self.titulos()), {t: 0 for t in self.titulos()}, 0
        for t, i, s in self._afirmaciones():
            citas = list(CITA.finditer(s))
            n_citas += len(citas)
            for m in citas:
                err = self.comprobar_cita(m)
                if err:
                    informe["citas_rotas"].append(f"[[{t}]] l.{i}: {err}")
            sin_enlaces = ENLACE.sub("", CITA.sub("", s)).strip(" -—–·,.;:()")
            if not citas and len(sin_enlaces.split()) >= 6 and "(dato calculado)" not in s:
                informe["sin_fuente"].append(f"[[{t}]] l.{i}: {s[:100]}")
            for e in ENLACE.findall(s):
                e = nombre_pagina(e)
                if e not in titulos:
                    informe["enlaces_rotos"].append(f"[[{t}]] l.{i}: [[{e}]] no existe")
                elif e != t:
                    entrantes[e] += 1
        informe["huerfanas"] = [f"[[{t}]]" for t, n in entrantes.items()
                                if n == 0 and not t.startswith("Consulta - ")]  # las consultas cuelgan del índice
        if contradicciones and titulos:
            informe["contradicciones"] = self._contradicciones()
        informe["n_paginas"], informe["n_citas"] = len(titulos), n_citas
        self._log("lint", f"{len(titulos)} páginas", [f"{k}: {len(v)}" for k, v in informe.items() if isinstance(v, list)])
        if mostrar:
            print(f"🔎 lint · {len(titulos)} páginas · {n_citas} citas")
            for k, v in informe.items():
                if isinstance(v, list):
                    print(f"{'✅' if not v else '⚠️'} {k.replace('_', ' ')}: {len(v)}")
                    for x in v[:8]:
                        print("     ", x)
                    if len(v) > 8:
                        print(f"      … y {len(v) - 8} más")
        return informe

    def _contradicciones(self, max_chars: int = 80000) -> list[str]:
        texto = "\n\n".join(f"=== PÁGINA: {t} ===\n{self.leer(t)}" for t in self.titulos())[:max_chars]
        prompt = "\n".join([self.esquema.read_text(encoding="utf-8"), "", "TAREA: contradicciones",
                            "Busca afirmaciones que se contradigan entre estas páginas. Una por línea: "
                            "«- [[A]] vs [[B]]: explicación». Si no hay ninguna, responde NINGUNA.", "", texto])
        r = self.llm(prompt).strip()
        return [] if r.upper().startswith("NINGUNA") else [l.strip("- ").strip() for l in r.splitlines() if l.strip()]

    # ---------- muestreo manual ----------
    def muestreo(self, n: int = 5, semilla: int | None = None, mostrar: bool = True) -> list[dict]:
        """Elige n afirmaciones citadas al azar y muestra al lado el pasaje de la fuente, para verificarlas a mano."""
        todas = [(t, s, m) for t, _, s in self._afirmaciones() for m in CITA.finditer(s) if m.group(2)]
        muestra = random.Random(semilla).sample(todas, min(n, len(todas)))
        filas = []
        for k, (t, s, m) in enumerate(muestra, 1):
            archivo, tipo, a, b = m.group(1).strip(), m.group(2), int(m.group(3)), int(m.group(4) or m.group(3))
            datos = self._texto_fuente(archivo)
            if datos is None:
                pasaje = "(archivo inexistente)"
            elif tipo == "L":
                pasaje = "\n".join(f"   L{i}: {datos[0][i - 1]}" for i in range(max(1, a - 1), min(len(datos[0]), b + 1) + 1))
            else:
                pasaje = "\n".join(f"   v{i}: {datos[1][i]}" for i in range(a - 1, b + 2) if i in datos[1])
            filas.append(dict(pagina=t, afirmacion=CITA.sub("", s).strip(), cita=m.group(0), pasaje=pasaje))
            if mostrar:
                print(f"── {k}. [[{t}]]\n   AFIRMACIÓN: {filas[-1]['afirmacion']}\n   CITA: {m.group(0)}\n"
                      f"   FUENTE:\n{pasaje}\n   ¿La fuente dice eso?  ☐ sí   ☐ en parte   ☐ no\n")
        return filas

    # ---------- exportar ----------
    def exportar_zip(self, destino=None, descargar: bool = False) -> Path:
        """Empaqueta wiki/, raw/ y AGENTS.md en un ZIP que se abre como «vault» de Obsidian."""
        destino = Path(destino or self.dir.with_suffix(".zip"))
        with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.rglob("*")):
                if p.is_file():
                    z.write(p, Path(self.dir.name) / p.relative_to(self.dir))
        print(f"📦 {destino} ({destino.stat().st_size / 1024:.0f} KB) · ábrelo en Obsidian: «Open folder as vault»")
        if descargar and en_colab():
            from google.colab import files
            files.download(str(destino))
        return destino

    # ---------- teatro ----------
    def esqueleto_obra(self, tei=TEI_DEMO, min_versos: int = 20) -> list[str]:
        """Páginas deterministas (sin LLM) desde el TEI y el grafo de personajes: una para la obra
        y una por personaje (papel en el reparto, versos, interlocutores, primera intervención)."""
        from .calderon import parse_play, character_graph, clean_name
        archivo = self.anadir_fuente(tei)
        play = parse_play(self.raw / archivo)
        G = character_graph(play, min_verses=min_versos)
        titulo, src = nombre_pagina(play["title"]), f"raw/{archivo}"
        primero = {}
        for r in play["records"]:
            if r["kind"] == "verse" and r["n"] and r["n"].isdigit():
                primero.setdefault(clean_name(r["speaker"]), r)
        def cita(r):
            return f"[fuente: {src}#v{int(r['n'])} «{_palabras(r['text'], 6)}»]"
        reparto = {c["name"]: c for c in play["cast"]}
        orden = sorted(G.nodes, key=lambda n: -G.nodes[n]["versos"])
        obra = [f"Tipo: obra", "", f"- Título: {play['title']} [fuente: {src} «{play['title']}»]"]
        if play["genre"]:
            obra.append(f"- Género: {play['genre']} [fuente: {src} «{play['genre']}»]")
        obra += [f"- Jornadas: {play['n_acts']} · versos: {play['n_verses']} (dato calculado) [fuente: {src}]",
                 "", "## Personajes (por número de versos)", ""]
        for n in orden:
            d = G.nodes[n]
            obra.append(f"- [[{n}]] · {d['versos']} versos (dato calculado) [fuente: {src}]")
        r1 = next((r for r in play["records"] if r["kind"] == "verse" and r["n"]), None)
        if r1:
            obra += ["", "## Comienzo", "", f"- Abre la obra [[{clean_name(r1['speaker'])}]]: «{r1['text']}» {cita(r1)}"
                     if clean_name(r1["speaker"]) in G else f"- Primer verso: «{r1['text']}» {cita(r1)}"]
        hechas = [self._escribir(titulo, "\n".join(obra), f"{src} (esqueleto)")]
        for n in orden:
            d = G.nodes[n]
            p = [f"Tipo: personaje", "", f"- Personaje de [[{titulo}]]."]
            if d["rol"]:
                p.append(f"- En el reparto: {d['nombre_reparto']}, {d['rol']} [fuente: {src} «{d['rol']}»]")
            elif d["nombre_reparto"] in reparto:
                p.append(f"- En el reparto: {d['nombre_reparto']} [fuente: {src} «{d['nombre_reparto']}»]")
            p.append(f"- Dice {d['versos']} versos (dato calculado) [fuente: {src}]")
            vecinos = sorted(G[n].items(), key=lambda x: -x[1]["replicas"])
            if vecinos:
                p += ["", "## Dialoga con", ""]
                p += [f"- [[{v}]] · {e['replicas']} réplicas (dato calculado) [fuente: {src}]" for v, e in vecinos[:8]]
            if n in primero:
                r = primero[n]
                p += ["", "## Primera intervención", "", f"- Jornada {r['act']}: «{r['text']}» {cita(r)}"]
            hechas.append(self._escribir(n, "\n".join(p), f"{src} (esqueleto)"))
        self._actualizar_indice()
        self._log("esqueleto", play["title"], [f"[[{t}]]" for t in hechas])
        print(f"🎭 {play['title']}: 1 página de obra + {len(hechas) - 1} de personajes (sin LLM)")
        return hechas

    def enriquecer_obra(self, titulo: str | None = None, tei=TEI_DEMO, max_chars: int = 400000) -> str:
        """El LLM añade «Resumen» y «Motivos» a la página de la obra, citando versos tras cada frase."""
        from .calderon import parse_play, clean_name
        archivo = self.anadir_fuente(tei)
        play = parse_play(self.raw / archivo)
        titulo = nombre_pagina(titulo or play["title"])
        versos = [f"v{int(r['n'])} {clean_name(r['speaker']).upper()}: {r['text']}"
                  for r in play["records"] if r["kind"] == "verse" and (r["n"] or "").isdigit()]
        prompt = "\n".join([self.esquema.read_text(encoding="utf-8"), "", "TAREA: obra",
                            f"Escribe para la página [[{titulo}]] dos secciones: «## Resumen» (por jornadas) y "
                            "«## Motivos». Viñetas cortas; CADA frase termina con una cita "
                            f"[fuente: raw/{archivo}#vN «fragmento literal del verso»]. Enlaza personajes con [[...]] "
                            f"solo si existen: {', '.join(self.titulos())}.",
                            f"FUENTE: raw/{archivo}", "", *versos])[:max_chars]
        texto = self.llm(prompt).strip()
        self._escribir(titulo, texto, f"raw/{archivo} (LLM: {getattr(self.llm, 'nombre', 'LLM')})")
        self._actualizar_indice()
        self._log("enriquecer", titulo, [getattr(self.llm, "nombre", "LLM")])
        print(f"✨ [[{titulo}]] ampliada con resumen y motivos. Comprueba las citas con w.lint().")
        return texto


_VACIAS = set(_fold("de la que el en y a los se del las un por con no una su para es al lo como mas pero sus le "
                    "ya o este si porque esta entre cuando muy sin sobre me hasta hay donde quien que como cual "
                    "cuales qué quién cómo cuál relación hay").split())


def crear_wiki(carpeta="outputs/mi_wiki", llm=None) -> Wiki:
    """Crea (o abre) un wiki en `carpeta` con raw/, wiki/ y AGENTS.md."""
    w = Wiki(carpeta, llm)
    print(f"📚 Wiki en {w.dir}/ · {len(w.titulos())} páginas · raw/: {len(list(w.raw.iterdir()))} fuentes")
    return w


def subir_fuentes(w: Wiki) -> list[str]:
    """En Colab: abre el diálogo para subir tus archivos (txt, md, pdf) y los copia a raw/."""
    if not en_colab():
        print("ℹ️ Fuera de Colab: copia tus archivos con w.anadir_fuente('ruta/al/archivo.txt').")
        return []
    from google.colab import files
    nombres = []
    for nombre, datos in files.upload().items():
        tmp = Path("/tmp") / nombre
        tmp.write_bytes(datos)
        nombres.append(w.anadir_fuente(tmp))
    return nombres

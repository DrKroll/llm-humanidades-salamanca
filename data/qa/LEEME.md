# Pares de preguntas y respuestas

| Archivo | Contenido |
|---|---|
| `ejemplo_preguntas_respuestas.jsonl` | 30 pares sobre el *Quijote* y el *Lazarillo* (extra E1) |
| `calderon_interpretacion.jsonl` | 565 pares sobre el teatro de Calderón: las 166 obras de `data/calderon/tei`, *El mágico prodigioso* y preguntas generales |
| `soup/train.jsonl`, `soup/test.jsonl` | los mismos pares en formato chat para Soup: 509 para entrenar y 56 reservados |

## Qué preguntan los pares de Calderón

A diferencia de los pares automáticos del cuaderno 04 (quién dice qué verso), piden explicar e interpretar.
El campo `tipo` indica la clase:

`argumento` · `conflicto` · `simbolo` · `personaje` · `verso` (interpretar unos versos dados) · `comparacion` ·
`genero` · `contexto` · `analisis` · `panorama` (preguntas sobre todo Calderón) · `premisa_falsa` (preguntas con un
error que hay que corregir, o sobre datos que no constan).

Los campos `obra` y `archivo` están vacíos en las preguntas generales. `archivo` también lo está en
*El mágico prodigioso*, que no tiene TEI en este repositorio.

**Cómo se hicieron.** Los redactó Claude (IA) a partir de los textos TEI y de estudios críticos, sin copiar
pasajes de los estudios. Una prueba automática comprueba que los versos citados con barra (« … / … ») están en la obra.
La interpretación **no ha sido revisada todavía por un especialista**: conviene leer una muestra antes de usarla en clase.

## Prueba con Soup y Qwen

Hace falta Python 3.11–3.13 y una GPU (por ejemplo, la T4 de Colab). Desde la raíz del repositorio:

```bash
pip install "soup-cli[train]"
```

```bash
soup train --config soup_calderon.yaml --dry-run
```

```bash
soup train --config soup_calderon.yaml
```

```bash
soup chat --model ./outputs/soup_calderon
```

La configuración usa `Qwen/Qwen2.5-1.5B-Instruct` con LoRA. Para una prueba más rápida, cambia `base` a
`Qwen/Qwen2.5-0.5B-Instruct`. Si cambias los pares, regenera los archivos de Soup y pasa la prueba:

```bash
python tools/preparar_soup.py
```

```bash
python -m pytest tests/test_qa_calderon.py
```

## Cómo valorar el resultado

- Haz las 56 preguntas de `soup/test.jsonl` al modelo base y al ajustado, y compara a ciegas.
- Espera sobre todo un cambio de **forma**: respuestas breves, razonadas, en español, que corrigen errores.
  Con unos cientos de pares, un modelo pequeño no aprende de memoria 167 obras y seguirá inventando datos.
  Para los hechos hace falta darle los textos (RAG, cuaderno 04).
- Si la pérdida de validación sube mientras la de entrenamiento baja, hay sobreajuste: reduce `epochs`.

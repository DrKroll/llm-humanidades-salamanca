"""Prepara los datos de data/qa/calderon_interpretacion.jsonl para Soup (https://github.com/MakazhanAlpamys/soup).

Uso (desde la raíz del repositorio):  python tools/preparar_soup.py

Crea en data/qa/soup/:
  train.jsonl  pares de entrenamiento en formato chatml, ya mezclados (Soup separa el 10 % final para validar)
  test.jsonl   pares reservados: NO se entrena con ellos; sirven para comparar el modelo antes y después

El reparto es siempre el mismo (semilla fija). Los argumentos y las obras con pocos pares se quedan en
entrenamiento, de modo que el test hace preguntas nuevas sobre obras que el modelo ya ha visto.
"""

import collections
import json
import random
from pathlib import Path

QA = Path(__file__).resolve().parents[1] / "data" / "qa"
SYSTEM = ("Eres un asistente experto en el teatro de Calderón de la Barca. Respondes en español, de forma breve y "
          "razonada, distingues los hechos de la interpretación y corriges las preguntas que parten de un error.")
TEST = {"premisa_falsa": 5, "panorama": 5, "verso": 5, "comparacion": 6, "simbolo": 12, "personaje": 10,
        "conflicto": 6, "analisis": 3, "contexto": 2, "genero": 2}


def split(rows: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    rnd = random.Random(seed)
    left = collections.Counter(r["obra"] for r in rows)
    test = []
    for tipo, n in TEST.items():
        pool = [r for r in rows if r["tipo"] == tipo]
        rnd.shuffle(pool)
        for r in pool:
            if n == 0:
                break
            if r["obra"] and left[r["obra"]] < 3:  # cada obra conserva al menos dos pares para entrenar
                continue
            left[r["obra"]] -= 1
            test.append(r)
            n -= 1
    chosen = {r["pregunta"] for r in test}
    train = [r for r in rows if r["pregunta"] not in chosen]
    rnd.shuffle(train)
    return train, test


def to_chatml(r: dict) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": r["pregunta"]},
                         {"role": "assistant", "content": r["respuesta"]}]}


def main() -> None:
    lines = (QA / "calderon_interpretacion.jsonl").read_text(encoding="utf-8").splitlines()
    parts = split([json.loads(line) for line in lines if line.strip()])
    (QA / "soup").mkdir(exist_ok=True)
    for name, part in zip(("train", "test"), parts):
        text = "".join(json.dumps(to_chatml(r), ensure_ascii=False) + "\n" for r in part)
        (QA / "soup" / f"{name}.jsonl").write_text(text, encoding="utf-8")
        print(f"{name}.jsonl: {len(part)} pares")


if __name__ == "__main__":
    main()

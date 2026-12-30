"""Comprueba los pares de Calderón: formato, cobertura de obras, citas textuales y reparto para Soup. No necesita torch."""

import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import preparar_soup  # noqa: E402

TEI = ROOT / "data" / "calderon" / "tei"
ROWS = [json.loads(line) for line in
        (ROOT / "data/qa/calderon_interpretacion.jsonl").read_text(encoding="utf-8").splitlines()]


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in s if unicodedata.category(c) != "Mn")))


def play_text(name: str) -> str:
    root = ET.parse(TEI / name).getroot()
    body = next(e for e in root.iter() if e.tag.endswith("}text") or e.tag == "text")
    return f" {fold(' '.join(t for t in body.itertext()))} "


def test_format():
    assert all(set(r) == {"pregunta", "respuesta", "tipo", "obra", "archivo"} for r in ROWS)
    assert all(r["pregunta"] and 25 <= len(r["respuesta"].split()) <= 110 for r in ROWS)
    assert len({r["pregunta"] for r in ROWS}) == len(ROWS)


def test_every_play_has_pairs():
    assert {p.name for p in TEI.glob("*.xml")} == {r["archivo"] for r in ROWS} - {""}


def test_quoted_verses_are_in_the_play():
    """Toda cita con barra de verso (« … / … ») debe estar, palabra por palabra, en la obra."""
    n = 0
    for r in ROWS:
        for q in re.findall(r"«([^»]* / [^»]*)»", r["pregunta"] + " " + r["respuesta"]):
            assert r["archivo"], q
            text = play_text(r["archivo"])
            for verse in re.split(r" / |…", q):
                if fold(verse):
                    n += 1
                    assert f" {fold(verse)} " in text, (r["archivo"], verse)
    assert n > 40


def test_soup_split():
    train, test = preparar_soup.split(ROWS)
    assert len(train) + len(test) == len(ROWS) and 40 <= len(test) <= 80
    assert not {r["pregunta"] for r in train} & {r["pregunta"] for r in test}
    for name, part in (("train", train), ("test", test)):
        lines = (ROOT / f"data/qa/soup/{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(x) for x in lines] == [preparar_soup.to_chatml(r) for r in part], "ejecuta tools/preparar_soup.py"

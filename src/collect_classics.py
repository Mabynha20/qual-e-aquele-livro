"""
Baixa da Wikipédia em inglês o resumo de enredo dos clássicos de lists/classicos.txt.

A coleta principal (collect_wikipedia.py) só cobre romances de 2000 a 2026, e a
coleta da lista do BookTok (collect_extra.py) descarta páginas com categorias de
adaptação para filme, que quase todo clássico tem. Aqui cada livro vem da página
exata indicada na lista.

Gera data/raw/classicos_wikipedia.jsonl (lido por src/add_manual_books.py) e lista os
livros sem seção de enredo, que precisam de um resumo próprio em data/manual/.
    python src/collect_classics.py
"""

import json
import re
from pathlib import Path

import mwparserfromhell
import pandas as pd

from collect_wikipedia import MIN_WORDS, RAW_DIR, clean_wikitext, fetch_batch, parse_page

# Algumas páginas chamam o enredo de "Contents" (ex.: os volumes de O Senhor dos Anéis).
EXTRA_HEADING = re.compile(r"^(contents|plot summary)", re.I)


def parse_with_fallback(page, year):
    book = parse_page(page, year)
    if book:
        return book
    code = mwparserfromhell.parse(page["revisions"][0]["slots"]["main"]["content"])
    for section in code.get_sections(levels=[2]):
        if EXTRA_HEADING.match(section.filter_headings()[0].title.strip_code().strip()):
            plot = clean_wikitext(str(section))
            if len(plot.split()) >= MIN_WORDS:
                return {"title": page["title"], "plot": plot,
                        "url": "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_")}
    return None

ROOT = Path(__file__).resolve().parents[1]
LIST_FILE = ROOT / "lists" / "classicos.txt"
OUT = RAW_DIR / "classicos_wikipedia.jsonl"


def read_list():
    rows = []
    for line in LIST_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        page, author, year, display, lang, genres = (p.strip() for p in line.split("|"))
        rows.append({"page": page, "author": author, "year": int(year), "display": display, "lang": lang,
                     "genres": [g.strip() for g in genres.split(",") if g.strip()]})
    return rows


def main():
    entries = read_list()
    base_urls = set(pd.read_parquet(ROOT / "data" / "processed" / "books.parquet")["url"])
    found, missing = [], []
    for start in range(0, len(entries), 50):
        batch = entries[start:start + 50]
        pages, final = fetch_batch([e["page"] for e in batch])
        by_title = {p["title"]: p for p in pages}
        for e in batch:
            page = by_title.get(final.get(e["page"], e["page"]))
            book = parse_with_fallback(page, e["year"]) if page else None
            if not book:
                missing.append(e)
                continue
            if book["url"] in base_urls:
                print(f"  já na base: {e['display']}")
                continue
            if e["author"].split()[-1].lower() not in page["revisions"][0]["slots"]["main"]["content"].lower():
                print(f"  ATENÇÃO, autor não citado na página: {e['page']}")
            found.append({
                "title": e["display"] if e["lang"] == "pt" else book["title"].split(" (")[0],
                "title_br": None if e["lang"] == "pt" else e["display"],
                "lang": e["lang"],
                "author": e["author"],
                "year": e["year"],
                "series": None,
                "genres": e["genres"],
                "summary": book["plot"],
                "url": book["url"],
            })
    with OUT.open("w", encoding="utf-8") as f:
        for row in found:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n{len(found)} clássicos com enredo na Wikipédia -> {OUT}")
    print(f"{len(missing)} sem seção de enredo (precisam de resumo próprio):")
    for e in missing:
        print(f"  {e['display']} | {e['author']} | {e['year']} | {e['page']}")


if __name__ == "__main__":
    main()

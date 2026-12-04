"""
Tradução livre dos títulos dos livros que não têm edição brasileira conhecida.

A demo mostra sempre o título da edição brasileira quando ele existe (titles_br.parquet).
Para os outros, mostra esta tradução automática (MarianMT EN -> PT-BR), marcada na tela
como "Tradução livre do título", com o título original embaixo.

Guarda as traduções em data/processed/titles_auto.parquet (título original -> tradução)
e só traduz os títulos que ainda não estão lá, então pode rodar de novo depois de
acrescentar livros.

Filtro de ida e volta: a tradução é traduzida de volta para o inglês (PT -> EN) e só
fica se a volta mantiver pelo menos metade das palavras do título original. Isso
descarta erros como "Peak" -> "Pequeno" (volta "Small") e nomes inventados.
    python src/titles_auto.py
"""

import re

import pandas as pd

from search import PROCESSED, load_books
from translate import EN_TO_PT, TRANSLATION_MODEL, Translator

OUT = PROCESSED / "titles_auto.parquet"


def useful(title, translated):
    """Descarta traduções vazias, iguais ao original ou que repetem palavras sem parar."""
    t = translated.strip().strip(".")
    if not t or t.lower() == title.lower():
        return None
    words = t.split()
    if len(words) > 3 * max(1, len(title.split())) or len(set(words)) < len(words) / 2:
        return None
    return t


SKIP = {"the", "a", "an", "of", "and", "in", "on", "to", "for", "with"}


def kept_words(original, back):
    """Fração das palavras do título original que voltaram na tradução de volta."""
    words = lambda t: {w for w in re.findall(r"[a-z0-9]+", str(t).lower()) if w not in SKIP}
    orig = words(original)
    return len(orig & words(back)) / len(orig) if orig else 0.0


def round_trip(done):
    """Preenche a coluna "back" (tradução de volta) que ainda faltar."""
    if "back" not in done.columns:
        done["back"] = None
    todo = done.index[done["title_auto"].notna() & done["back"].isna()]
    if len(todo):
        print(f"{len(todo)} traduções para conferir na volta (PT -> EN)")
        translator = Translator(TRANSLATION_MODEL, num_beams=1)
        done.loc[todo, "back"] = translator.translate(done.loc[todo, "title_auto"].tolist(), batch_size=64)
    return done


def main():
    books = load_books()
    br = pd.read_parquet(PROCESSED / "titles_br.parquet")
    pending = books[~books["book_id"].isin(br["book_id"]) & (books.get("lang", "en") != "pt")]
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["title", "title_auto"])
    titles = sorted(set(pending["title"]) - set(done["title"]))
    print(f"{len(titles)} títulos para traduzir ({len(done)} já traduzidos)")
    if titles:
        translator = Translator(**{**EN_TO_PT, "num_beams": 4})
        out = []
        for start in range(0, len(titles), 256):
            batch = titles[start:start + 256]
            out += translator.translate(batch, batch_size=32)
            print(f"  {min(start + 256, len(titles))}/{len(titles)}", flush=True)
        new = pd.DataFrame({"title": titles, "title_auto": [useful(t, x) for t, x in zip(titles, out)]})
        done = pd.concat([done, new], ignore_index=True)
    done = round_trip(done)
    done["ok"] = [a is not None and kept_words(t, b) >= 0.5 for t, a, b in zip(done["title"], done["title_auto"], done["back"])]
    done.to_parquet(OUT, index=False)
    print(f"{done['ok'].sum()} de {len(done)} traduções aprovadas na volta")
    print("Descartadas (amostra):")
    print(done[done["title_auto"].notna() & ~done["ok"]].sample(15, random_state=1)[["title", "title_auto", "back"]].to_string(index=False))
    print("Aprovadas (amostra):")
    print(done[done["ok"]].sample(25, random_state=1)[["title", "title_auto"]].to_string(index=False))


if __name__ == "__main__":
    main()

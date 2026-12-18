import time
from pathlib import Path

import pandas as pd
import requests

from titles_br import USER_AGENT, article_url, sparql

ROOT = Path(__file__).resolve().parents[1]
BOOKS = ROOT / "data" / "processed" / "books.parquet"
OUT = ROOT / "data" / "processed" / "popularity.parquet"
BATCH = 200


def fetch_sitelinks(urls):
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    rows = []
    for start in range(0, len(urls), BATCH):
        values = " ".join(f"<{u}>" for u in urls[start:start + BATCH])
        query = f"""SELECT ?art ?n WHERE {{
          VALUES ?art {{ {values} }}
          ?art schema:about ?item . ?item wikibase:sitelinks ?n
        }}"""
        r = sparql(session, query)
        rows += [(b["art"]["value"], int(b["n"]["value"])) for b in r.json()["results"]["bindings"]]
        print(f"  Wikidata: {min(start + BATCH, len(urls))}/{len(urls)} artigos", end="\r")
        time.sleep(1)
    print()
    return pd.DataFrame(rows, columns=["wd_url", "sitelinks"]).drop_duplicates("wd_url")


def main():
    books = pd.read_parquet(BOOKS)
    books["wd_url"] = books["url"].map(article_url)
    out = books[["book_id", "title", "wd_url"]].merge(fetch_sitelinks(books["wd_url"].tolist()), how="left", on="wd_url")
    out["sitelinks"] = out["sitelinks"].fillna(1).clip(lower=1).astype(int)
    out[["book_id", "sitelinks"]].to_parquet(OUT, index=False)
    print(f"Páginas por livro: mediana {out.sitelinks.median():.0f}, máximo {out.sitelinks.max()}")
    print("Mais populares: " + ", ".join(f"{r.title} ({r.sitelinks})"
                                          for r in out.nlargest(5, "sitelinks").itertuples()))
    print(f"Salvo em {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

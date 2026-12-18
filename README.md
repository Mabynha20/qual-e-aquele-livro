# Qual é aquele livro?

Busca semântica de livros a partir de uma lembrança vaga do enredo, em português ou inglês.

> *"assassina tirada de uma mina de sal para competir num torneio e virar a campeã do rei"* → *Trono de Vidro*

Sabe quando você lembra da história, mas esqueceu o nome do livro? Este projeto recebe uma descrição solta,
do jeito que a gente lembra, e devolve os livros mais prováveis entre 9.761, de *Memórias Póstumas de Brás
Cubas* aos romances do BookTok, com o título da edição brasileira quando ele existe.

[Testar a demo](https://huggingface.co/spaces/Amabilly/qual-e-aquele-livro): roda inteira no navegador, sem servidor.

![Demo: busca em português encontra Trono de Vidro](docs/demo.gif)

---

## Resultados

Avaliei com 30 descrições vagas escritas à mão (cada uma em português e em inglês), de livros populares
que ficaram fora do treino, sem título nem nomes de personagens:

![Recall@10 por etapa do projeto](results/resultados.png)

| Método | Recall@1 (EN) | Recall@10 (EN) | MRR (EN) | Recall@10 (PT) | MRR (PT) |
|---|---|---|---|---|---|
| BM25 (palavras-chave) | 36,7% | 76,7% | 0,483 | 73,3% | 0,471 |
| MiniLM pré-treinado | 16,7% | 40,0% | 0,232 | 26,7% | 0,180 |
| MiniLM ajustado (fine-tuning) | 33,3% | 56,7% | 0,407 | 43,3% | 0,253 |
| Híbrido (BM25 + MiniLM ajustado) | 40,0% | 86,7% | 0,541 | 80,0% | 0,554 |
| Híbrido + popularidade | 50,0% | 96,7% | 0,644 | 93,3% | 0,635 |
| **+ bge-base + reranker (final)** | **76,7%** | **100%** | **0,861** | **93,3%** | **0,837** |

Na coluna PT, todas as linhas usam a tradução da consulta: os resumos do catálogo estão em inglês, e sem
tradução qualquer método fica perto de 0% em português (os números sem tradução também estão na tabela completa).

- O fine-tuning quase dobrou o MRR do modelo de embeddings (0,232 → 0,407 nas descrições manuais;
  0,594 → 0,902 nas 1.410 consultas automáticas de teste).
- Sozinho, o modelo ajustado ainda perde para o BM25, mas os dois se complementam: o BM25 acerta quando a
  descrição tem palavras marcantes ("vampire", "salt mine"), e o modelo acerta nas paráfrases
  (*A Biblioteca da Meia-Noite*: 412º no BM25 → 1º no modelo ajustado). Por isso o sistema final é híbrido.
- Com a tradução da consulta, as descrições em português funcionam quase tão bem quanto as em inglês. A
  tradução perde um pouco de cada método, mais nos de embeddings (MiniLM ajustado: 56,7% → 43,3%) que no
  BM25 (76,7% → 73,3%); o sistema final sente pouco (100% → 93,3%).
- O reranker quase não mexe no Recall@10, que já era alto. O ganho é na ordem: o livro certo fica em 1º lugar em
  76,7% das buscas nos dois idiomas (antes, 50,0% em inglês e 53,3% em português).
- Tabela completa, com Recall@5 e as consultas automáticas de validação e teste:
  [`results/comparacao.md`](results/comparacao.md). Detalhe por consulta:
  [`results/comparacao_manual_detail.csv`](results/comparacao_manual_detail.csv).

> Cuidado com esses números: 30 consultas é pouco (cada uma vale 3,3 p.p.), e todas são de livros
> populares, o que favorece o bônus de popularidade. Nas 1.410 consultas automáticas de teste (livros
> sorteados da base), o sistema final é pior que o híbrido simples: Recall@1 de 95,5% para 82,8% com o bônus e
> 74,8% com o reranker, e Recall@10 de 99,8% para 98,2%. Essas consultas são frases copiadas do resumo, o caso em
> que a busca por palavras já acerta quase tudo. Preferi o sistema que vai melhor nas lembranças vagas, que são
> o uso real.

---

## Como funciona

```
 consulta (PT ou EN)
        │
        ▼
 1. Tradução PT→EN (MarianMT, só se a consulta estiver em português)
        │
        ├────────────────────┬─────────────────────┐
        ▼                    ▼                     ▼
 2. BM25 nos resumos   3. MiniLM ajustado     3b. bge-base-en-v1.5
    (palavras-chave)      (trechos de ~64 tokens de cada resumo)
        │                    │                     │
        └────────────────────┼─────────────────────┘
                             ▼
 4. Fusão dos três rankings (Reciprocal Rank Fusion, k = 60)
                             │
                             ▼
 5. Reranker (cross-encoder ajustado) relê a consulta junto com o começo
    do resumo dos 30 primeiros e reordena esses 30
                             │
                             ▼
 6. + bônus de popularidade: 0,006 × log(nº de Wikipédias com página do livro)
                             │
                             ▼
 top 10 livros, com título brasileiro e o trecho do resumo que mais combina
```

### 1. Dados (`src/collect_wikipedia.py`, `src/collect_extra.py`, `notebooks/01_eda.ipynb`)
- Base própria coletada pela API da Wikipédia em inglês: romances de 2000 a 2026, pelas categorias
  `Category:{ano} novels` e subcategorias. Guardo a seção de enredo ("Plot"), e não a sinopse de
  contracapa, porque o leitor lembra de detalhes da história toda.
- Uma lista curada de títulos do BookTok (`lists/booktok_titles.txt`) recupera livros que só têm página de
  série (ACOTAR, Throne of Glass, Crescent City...).
- EDA e limpeza: 14.199 romances listados → 10.552 com enredo → 9.522 depois de remover *light novels*,
  duplicados e resumos curtos. Resumo mediano: 220 palavras.
- +83 livros populares sem página na Wikipédia (`src/add_manual_books.py`, `data/manual/`): muitos
  romances do BookTok (*O Acordo*, *Icebreaker*, *O Lado Feio do Amor*, *Haunting Adeline*...) não têm resumo
  de enredo na Wikipédia, então o modelo nunca os encontraria. Para eles, escrevi resumos próprios (com ajuda
  de IA, conferindo os fatos principais em fontes da web, sem copiar texto). Eles ficam fora do treino e do
  teste, e recebem a popularidade mediana dos livros do BookTok que já estavam na base. Com eles, as métricas
  da época não mudaram (R@10 96,7% EN e 93,3% PT).
- +156 clássicos de antes de 2000 (`lists/classicos.txt`, `src/collect_classics.py`): clássicos brasileiros
  de escola e vestibular (Machado de Assis, José de Alencar, Aluísio Azevedo, Graciliano Ramos, Jorge Amado...)
  e clássicos mundiais lidos no Brasil (Austen, Tolkien, García Márquez, Stephen King...). 123 têm o enredo
  baixado da página exata da Wikipédia; os outros 33 (a maioria dos brasileiros, que não têm seção de enredo
  na Wikipédia em inglês) ganharam resumos próprios. Os clássicos da Wikipédia recebem a popularidade real
  (nº de Wikipédias), limitada a 15: sem limite, clássicos muito traduzidos passavam na frente em consultas
  sem relação com eles.

### 2. Avaliação antes dos modelos (`src/split.py`)
- Split 70/15/15 agrupado por autor, para evitar vazamento entre volumes de uma série.
- Consultas automáticas: uma frase sorteada do resumo de cada livro de validação e teste, sem nomes
  próprios, para não ser trivial (~1.400 por parte).
- Consultas manuais: 30 livros × 2 idiomas (`lists/consultas_manuais.csv`), escritas como um leitor lembraria.
- Métricas: Recall@1/5/10 e MRR (`src/evaluate.py`).

### 3. Baselines (`src/search.py`)
- BM25 e all-MiniLM-L6-v2 pré-treinado com similaridade de cosseno.
- Resumos divididos em trechos (*chunks*) de frases inteiras; a nota do livro é a do melhor trecho.
  Trechos de 64 tokens mais que dobraram o Recall@1 dos embeddings em relação a 256 tokens (20% → 53%).

### 4. Fine-tuning contrastivo em PyTorch (`src/train.py`)
- Pares no estilo *Inverse Cloze Task*, só de livros do treino: a consulta é uma frase do resumo sem nomes,
  e o alvo são as frases ao redor, sem a própria frase. Assim o modelo precisa ligar a lembrança ao contexto
  da história, em vez de reconhecer texto copiado.
- Loop de treino escrito à mão: perda InfoNCE com negativos do próprio lote (temperatura 0,05), AdamW,
  aquecimento + decaimento linear, *gradient clipping*, lotes montados para quase nunca terem dois pares do
  mesmo livro (o que criaria um falso negativo).
- Tudo na CPU (Ryzen 5 5600GT, sem GPU dedicada): 17.807 pares, 2 épocas, 43 minutos.
  O melhor checkpoint foi escolhido pelo MRR na validação.

![Curvas de treino](results/train_curves.png)

### 5. Busca em português (`src/translate.py`)
- Comparei duas abordagens: um modelo multilíngue pré-treinado (MRR PT 0,145) e a tradução da consulta
  PT→EN com MarianMT + o buscador híbrido (MRR PT 0,561). A tradução venceu e reaproveita o BM25 e o
  modelo ajustado.
- Um pequeno glossário troca, antes de traduzir, palavras que o tradutor erra de um jeito que atrapalha a busca:
  "bruxo" sairia "witch" (bruxa) e vira "feiticeiro" ("sorcerer"/"wizard"); "hospício" sairia "hospital" e vira
  "manicômio" ("asylum").
- Uma segunda regra corrige o texto depois da tradução: o tradutor transforma "assassina" em "killer" ou
  "murderer" (mesmo recebendo a palavra "assassin"), e com isso *Trono de Vidro* caía para o 240º lugar em
  "Era uma assassina que tiram de uma mina de sal para competir num torneio". Quando a consulta tem
  "assassina" ou "assassino", essas palavras viram "assassin" (menos em "serial killer").

### 6. Re-ranking com um cross-encoder (`src/train_reranker.py`)
- Para decidir sem olhar o teste, escrevi mais duas listas de lembranças vagas de livros de validação
  (`lists/consultas_dev.csv`, 78 consultas, e `lists/consultas_dev_dificil.csv`, 120, com muitas continuações
  de série). As escolhas de modelos e pesos foram feitas nelas, com uma exceção, contada no último item.
- Um segundo modelo de embeddings pronto, o [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5),
  entra na fusão: foi o melhor entre cinco modelos testados no dev.
- Os 30 primeiros da fusão vão para um *cross-encoder*, que lê a consulta e o texto juntos, em vez de comparar
  dois vetores. Parti do `cross-encoder/ms-marco-MiniLM-L-6-v2` e ajustei com 424 lembranças vagas que escrevi
  sobre livros do treino (`lists/consultas_treino_1.csv` e `_2.csv`), com perda *listwise*: para cada
  consulta, o trecho certo contra 7 trechos de livros errados que a busca também trazia.
- O reranker lê trechos de 200 tokens e fica com a nota do melhor. Só os 2 primeiros trechos de cada livro
  (o começo do resumo) deram resultado melhor no dev que o resumo inteiro, e a busca fica 3× mais leve.
- Não ajudaram: uma terceira lista de treino e um reranker multilíngue maior (bge-reranker-base) lendo a consulta
  em português sem tradução.
- A exceção: somar esse reranker maior, também ajustado, ao pequeno dava a melhor média no dev. No teste, o ganho
  não se repetiu em português (MRR 0,800, contra 0,853 só com o pequeno), e ele pesaria uns 280 MB a mais na demo.
  Fiquei com o pequeno depois de ver esse resultado, então os números de teste do sistema final podem estar um
  pouco otimistas.

### 7. Demo no navegador (`demo/`, `src/export_demo.py`)
O Hugging Face passou a cobrar pelos Spaces com servidor (Gradio), então a demo publicada roda inteira no
navegador, num Space estático gratuito, com [transformers.js](https://huggingface.co/docs/transformers.js):
- Os três modelos foram exportados para ONNX e quantizados (uint8 por canal). O MiniLM ajustado foi de 90 para
  23 MB, com cosseno de 0,993 com o original (a quantização simples ficava em 0,96).
- Os embeddings dos 101.702 trechos vão prontos, em int8 com uma escala por trecho (39 MB do MiniLM e 78 MB do
  bge-base). O índice BM25 vai pré-calculado: para cada palavra, os livros e o peso BM25 de cada um.
- O reranker é a parte pesada. Na primeira versão, cada busca levava de 16 a 21 s. Ler só os 2 primeiros trechos de
  cada livro e rodar o modelo na placa de vídeo (WebGPU, em fp16) baixou para 1 a 2 s. Sem WebGPU, a demo usa
  o processador.
- Na primeira visita são cerca de 300 MB de download, que ficam guardados no navegador.
- A busca (BM25, similaridade, RRF, reranker e popularidade) é refeita em JavaScript com as mesmas regras do Python.
- Tradução: o tokenizador de Marian do transformers.js é aproximado e estragava traduções ("oxford" virava
  "bloford", "romance" virava "the expansion"). Escrevi o algoritmo do SentencePiece (Unigram/Viterbi) em JS
  (`demo/sentencepiece.js`), com o vocabulário original: ids idênticos aos do Python em 450 frases de teste.
- Conferência: medi as 60 consultas manuais dentro do navegador, na própria página da demo:

| | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| Python (EN / PT) | 76,7% / 76,7% | 100% / 93,3% | 0,861 / 0,837 |
| Navegador (EN / PT) | 73,3% / 80,0% | 100% / 93,3% | 0,849 / 0,859 |

  O Recall@10 é o mesmo; as pequenas diferenças vêm da compressão dos modelos e da tradução
  gulosa (o navegador não faz *beam search*). Com WebGPU (placa integrada AMD), cada
  busca leva ~1,3 s em inglês e ~2 s em português; sem ela, ~7 s.
- Títulos das edições brasileiras, nunca traduzidos à máquina: lista revisada à mão + rótulo pt-br do Wikidata
  + Wikipédia em português (403 livros, `src/titles_br.py`). Sem título brasileiro conhecido, aparece o original.
- "Por que esse livro?" mostra o trecho do resumo que mais combina com a descrição, com tradução para o português.
- Também há uma versão em Gradio (`app_gradio/`), que roda localmente em Python. Ela ainda usa a busca
  anterior, sem o bge-base e o reranker.

---

## Como rodar

Requisitos: Python 3.13. Tudo roda na CPU.

```bash
git clone https://github.com/Mabynha20/qual-e-aquele-livro.git
cd qual-e-aquele-livro
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Os dados e o modelo não vão para o GitHub (são pesados). Para reproduzir tudo do zero:

```bash
python src/collect_wikipedia.py                 # coleta (~10 min) → data/raw/
python src/collect_extra.py                     # livros do BookTok que só têm página de série
# rode notebooks/01_eda.ipynb                   # limpeza → data/processed/books.parquet
python src/split.py                             # split + consultas de avaliação
python src/evaluate.py                          # baselines → results/baselines.md
python src/train.py                             # fine-tuning (~45 min na CPU) → models/minilm-livros/
python src/titles_br.py                         # títulos brasileiros
python src/popularity.py                        # popularidade (Wikidata)
python src/train_reranker.py                    # ajuste do reranker → models/reranker-livros/
python src/evaluate.py --model models/minilm-livros   # comparação final → results/comparacao.md
python src/plot_results.py                      # gráfico → results/resultados.png
```

Buscar pelo terminal:

```bash
python src/search.py "menina que vira cavaleira de dragão numa escola militar" -k 10
```

Rodar a demo localmente:

```bash
python src/export_demo.py --check        # gera demo/data/ e demo/models/ e confere as métricas
python -m http.server 8000 -d demo       # http://localhost:8000

# ou a versão em Gradio (busca em Python):
python src/export_gradio.py
python app_gradio/app.py                 # http://127.0.0.1:7860
```

## Estrutura

```
src/
  collect_wikipedia.py   coleta dos resumos de enredo pela API da Wikipédia
  collect_extra.py       livros da lista do BookTok (páginas de série)
  split.py               split por autor + consultas automáticas de avaliação
  search.py              BM25, embeddings com chunks, híbrido (RRF), reranker e bônus de popularidade
  train.py               fine-tuning contrastivo (InfoNCE) em PyTorch
  train_reranker.py      ajuste do reranker (cross-encoder) com as lembranças vagas de treino
  evaluate.py            Recall@k e MRR por tipo de consulta
  translate.py           detecção de idioma e tradução PT↔EN (MarianMT)
  titles_br.py           títulos das edições brasileiras
  popularity.py          nº de Wikipédias com página de cada livro
  export_demo.py         prepara (e envia) a demo do navegador: ONNX, int8, índice BM25, vocabulários
  export_gradio.py       prepara a versão em Gradio
  plot_results.py        gráfico de resultados
notebooks/01_eda.ipynb   análise exploratória e limpeza
lists/                   títulos do BookTok, títulos brasileiros e lembranças vagas para teste, dev e treino (à mão)
results/                 tabelas de resultados, log e curvas de treino
demo/                    demo publicada: HTML, CSS e JavaScript (busca, tokenizador SentencePiece e animação da estante)
app_gradio/              versão em Gradio da demo (roda localmente)
docs/                    GIF e imagem da demo
```

## Limitações

- O sistema só conhece o livro pelo resumo da Wikipédia. Se a lembrança fala de algo que não está no
  resumo, o livro cai no ranking. Exemplo: o resumo de *Crepúsculo* não cita lobisomens (Jacob só vira
  lobisomem em *Lua Nova*). Livros com resumo curto, como *Mil Beijos de Garoto* (90 palavras), também sofrem.
- É sensível a como a lembrança é escrita. Diminutivos ("potinho", "bilhetinho") e erros de digitação
  atrapalham a tradução automática.
- O bônus de popularidade favorece livros conhecidos. Em livros pouco conhecidos, o certo sai do 1º lugar
  com mais frequência, embora quase sempre continue no top 10.
- O reranker lê só o começo do resumo (2 trechos de 200 tokens). Uma lembrança do fim da história conta menos na
  ordem final.
- Cobertura: a base vem da Wikipédia em inglês, que cobre mal os romances do BookTok e os clássicos
  brasileiros. 116 livros entraram com resumos próprios, mas certamente ainda faltam livros. Os resumos próprios
  são mais curtos que os da Wikipédia e podem ter imprecisões de detalhe.
- Títulos: só 545 livros têm o título da edição brasileira. Para os outros, a demo mostra uma tradução
  automática marcada como "tradução livre", que só aparece quando, traduzida de volta para o inglês, mantém
  pelo menos metade das palavras do original (6.973 de 9.016 passaram). Mesmo assim, algumas soam estranhas.
- Ruído na base: a coleta por categoria trouxe algumas novelizações de anime e filme sem autor
  (ex.: *FLCL*, *Mobile Suit Gundam SEED*), que às vezes aparecem nos resultados.
- Avaliação manual pequena: 30 livros, todos populares, escritos por uma só pessoa.

## Próximos passos

- Coletar lembranças vagas reais para validação: as consultas de validação atuais são frases tiradas dos resumos,
  em que a busca por palavras (BM25) sempre vai bem, então não servem para calibrar o peso do BM25 na busca híbrida.
- Coletar descrições reais de leitores (ex.: fóruns do tipo "qual é aquele livro") para treinar e avaliar.
- Melhorar a busca em português: a maior parte dos erros que sobram vem da tradução automática
  (erros de digitação e palavras raras).

## Dados e licenças

- Resumos de enredo da [Wikipédia em inglês](https://en.wikipedia.org/), sob a licença
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); cada resultado da demo leva à página original.
- Títulos brasileiros e popularidade: [Wikidata](https://www.wikidata.org/) (CC0) e Wikipédia em português.
- Modelos: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0),
  [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (MIT),
  [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) (Apache 2.0) e
  [Helsinki-NLP/opus-mt](https://huggingface.co/Helsinki-NLP) (CC BY 4.0); no navegador, as versões ONNX do
  [Xenova](https://huggingface.co/Xenova/opus-mt-ROMANCE-en).

---

Feito por Amabilly Riva Dutra, estudante de Ciência de Dados com especialização em IA e leitora.

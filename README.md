# 📚 Qual é aquele livro?

**Busca semântica de livros a partir de uma lembrança vaga do enredo, em português ou inglês.**

> *"aquele livro da assassina que tiram de uma mina de sal para competir num torneio..."* → **Trono de Vidro**

Todo leitor já passou por isso: você lembra da história, mas esqueceu o nome do livro. Este projeto
resolve esse problema com deep learning. Ele recebe uma descrição solta, do jeito que a gente lembra, e devolve os
livros mais prováveis entre **9.761 livros**, de *Memórias Póstumas de Brás Cubas* aos romances do BookTok,
com o título da **edição brasileira** quando ele existe.

**[▶ Testar a demo](https://huggingface.co/spaces/Amabilly/qual-e-aquele-livro)**: roda inteira no seu navegador, sem servidor.

![Demo: busca em português encontra Trono de Vidro](docs/demo.gif)

---

## Resultados

Avaliação com **30 descrições vagas escritas à mão** (cada uma em português e em inglês), de livros
populares que ficaram **fora do treino**, sem título nem nomes de personagens:

![Recall@10 por etapa do projeto](results/resultados.png)

| Método | Recall@1 (EN) | Recall@10 (EN) | MRR (EN) | Recall@10 (PT) | MRR (PT) |
|---|---|---|---|---|---|
| BM25 (palavras-chave) | 36,7% | 76,7% | 0,488 | 0,0% | 0,004 |
| MiniLM pré-treinado | 16,7% | 40,0% | 0,233 | 0,0% | 0,004 |
| MiniLM ajustado (fine-tuning) | 33,3% | 56,7% | 0,407 | 0,0% | 0,008 |
| Híbrido (BM25 + MiniLM ajustado) + tradução | 40,0% | 86,7% | 0,544 | 80,0% | 0,561 |
| **Híbrido + tradução + popularidade (final)** | **50,0%** | **96,7%** | **0,646** | **93,3%** | **0,642** |

- O **fine-tuning** quase dobrou o MRR do modelo de embeddings (0,233 → 0,407 nas descrições manuais;
  0,596 → 0,903 nas 1.410 consultas automáticas de teste).
- Sozinho, o modelo ajustado ainda perde para o BM25. **Os dois se complementam:** o BM25 acerta quando a
  descrição tem palavras marcantes ("vampire", "salt mine"), e o modelo acerta nas paráfrases
  (*A Biblioteca da Meia-Noite*: 412º no BM25 → 1º no modelo ajustado). Por isso o sistema final é híbrido.
- Com a **tradução da consulta**, as descrições em português funcionam quase tão bem quanto as em inglês.
- Tabela completa, com Recall@5 e as consultas automáticas de validação e teste:
  [`results/comparacao.md`](results/comparacao.md). Detalhe por consulta:
  [`results/comparacao_manual_detail.csv`](results/comparacao_manual_detail.csv).

> **Leitura honesta dos números:** 30 consultas é pouco (cada uma vale 3,3 p.p.), e todas são de livros
> populares, o que favorece o bônus de popularidade. Nas 1.410 consultas automáticas de teste (livros
> sorteados da base), o bônus quase não muda o Recall@10 (99,8% → 99,6%), mas o livro certo cai do 1º
> lugar com mais frequência (Recall@1 95,5% → 84,0%). O peso do bônus foi escolhido só com a validação.

---

## Como funciona

```
 consulta (PT ou EN)
        │
        ▼
 1. Tradução PT→EN (MarianMT, só se a consulta estiver em português)
        │
        ├──────────────────────────┐
        ▼                          ▼
 2. BM25 nos resumos         3. MiniLM ajustado: similaridade com
    (palavras-chave)            trechos de ~64 tokens de cada resumo
        │                          │
        └────────────┬─────────────┘
                     ▼
 4. Fusão dos dois rankings (Reciprocal Rank Fusion, k = 60)
                     │
                     ▼
 5. + bônus de popularidade: 0,002 × log(nº de Wikipédias com página do livro)
                     │
                     ▼
 top 10 livros, com título brasileiro e o trecho do resumo que mais combina
```

### 1. Dados (`src/collect_wikipedia.py`, `src/collect_extra.py`, `notebooks/01_eda.ipynb`)
- Base própria coletada pela API da Wikipédia em inglês: romances de 2000 a 2026, pelas categorias
  `Category:{ano} novels` e subcategorias, guardando a seção de **enredo** ("Plot"), e não a sinopse de
  contracapa, porque o leitor lembra de detalhes da história toda.
- Uma lista curada de títulos do BookTok (`lists/booktok_titles.txt`) recupera livros que só têm página de
  série (ACOTAR, Throne of Glass, Crescent City...).
- EDA e limpeza: 14.199 romances listados → 10.552 com enredo → **9.522** depois de remover *light novels*,
  duplicados e resumos curtos. Resumo mediano: 220 palavras.
- **+83 livros populares sem página na Wikipédia** (`src/add_manual_books.py`, `data/manual/`): muitos
  romances do BookTok (*O Acordo*, *Icebreaker*, *O Lado Feio do Amor*, *Haunting Adeline*...) não têm resumo
  de enredo na Wikipédia, então o modelo nunca os encontraria. Para eles, escrevi resumos próprios (com ajuda
  de IA, conferindo os fatos principais em fontes da web, sem copiar texto). Eles ficam fora do treino e do
  teste, e recebem a popularidade mediana dos livros do BookTok que já estavam na base. Com eles, as métricas
  originais não mudaram (R@10 96,7% EN e 93,3% PT).
- **+156 clássicos de antes de 2000** (`lists/classicos.txt`, `src/collect_classics.py`): clássicos brasileiros
  de escola e vestibular (Machado de Assis, José de Alencar, Aluísio Azevedo, Graciliano Ramos, Jorge Amado...)
  e clássicos mundiais lidos no Brasil (Austen, Tolkien, García Márquez, Stephen King...). 123 têm o enredo
  baixado da página exata da Wikipédia; os outros 33 (a maioria dos brasileiros, que não têm seção de enredo
  na Wikipédia em inglês) ganharam resumos próprios. Os clássicos da Wikipédia recebem a popularidade real
  (nº de Wikipédias), limitada ao maior valor da base.

### 2. Avaliação antes dos modelos (`src/split.py`)
- Split 70/15/15 **agrupado por autor**, para evitar vazamento entre volumes de uma série.
- Consultas automáticas: uma frase sorteada do resumo de cada livro de validação e teste, **sem nomes
  próprios**, para não ser trivial (~1.400 por parte).
- Consultas manuais: 30 livros × 2 idiomas (`lists/consultas_manuais.csv`), escritas como um leitor lembraria.
- Métricas: Recall@1/5/10 e MRR (`src/evaluate.py`).

### 3. Baselines (`src/search.py`)
- **BM25** e **all-MiniLM-L6-v2** pré-treinado com similaridade de cosseno.
- Resumos divididos em trechos (*chunks*) de frases inteiras; a nota do livro é a do melhor trecho.
  Trechos de 64 tokens mais que dobraram o Recall@1 dos embeddings em relação a 256 tokens (20% → 53%).

### 4. Fine-tuning contrastivo em PyTorch (`src/train.py`)
- Pares no estilo *Inverse Cloze Task*, só de livros do treino: **consulta** = uma frase do resumo sem nomes;
  **alvo** = as frases ao redor, *sem* a própria frase. Isso obriga o modelo a ligar a lembrança ao contexto
  da história, em vez de reconhecer texto copiado.
- Loop de treino escrito à mão: perda **InfoNCE** com negativos do próprio lote (temperatura 0,05), AdamW,
  aquecimento + decaimento linear, *gradient clipping*, lotes montados para quase nunca terem dois pares do
  mesmo livro (o que criaria um falso negativo).
- **Tudo na CPU** (Ryzen 5 5600GT, sem GPU dedicada): 17.807 pares, 2 épocas, **43 minutos**.
  O melhor checkpoint foi escolhido pelo MRR na validação.

![Curvas de treino](results/train_curves.png)

### 5. Busca em português (`src/translate.py`)
- Comparei duas abordagens: um modelo multilíngue pré-treinado (MRR PT 0,145) e a **tradução da consulta
  PT→EN** com MarianMT + o buscador híbrido (MRR PT 0,561). A tradução venceu e reaproveita o BM25 e o
  modelo ajustado.
- Um pequeno glossário troca, antes de traduzir, palavras que o tradutor erra de um jeito que atrapalha a busca:
  "bruxo" sairia "witch" (bruxa) e vira "feiticeiro" ("sorcerer"/"wizard"); "hospício" sairia "hospital" e vira
  "manicômio" ("asylum").

### 6. Demo no navegador (`demo/`, `src/export_demo.py`)
O Hugging Face passou a cobrar pelos Spaces com servidor (Gradio), então a demo publicada roda **inteira no
navegador**, num Space estático gratuito, com [transformers.js](https://huggingface.co/docs/transformers.js):
- O MiniLM ajustado foi exportado para **ONNX** e quantizado (uint8 por canal: 90 → 23 MB, cosseno de 0,993 com o
  original; a quantização simples ficava em 0,96).
- Os embeddings dos 98.590 trechos vão prontos, em **int8** com uma escala por trecho (38 MB). O índice BM25 vai
  pré-calculado: para cada palavra, os livros e o peso BM25 de cada um.
- A busca (BM25, similaridade, RRF e popularidade) é refeita em JavaScript com as mesmas regras do Python.
- **Tradução:** o tokenizador de Marian do transformers.js é aproximado e estragava traduções ("oxford" virava
  "bloford", "romance" virava "the expansion"). Escrevi o algoritmo do SentencePiece (Unigram/Viterbi) em JS
  (`demo/sentencepiece.js`), com o vocabulário original: ids idênticos aos do Python em 450 frases de teste.
- **Conferência:** as 60 consultas manuais foram medidas **dentro do navegador**, na página publicada:

| | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| Python (EN / PT) | 50,0% / 53,3% | 96,7% / 93,3% | 0,646 / 0,642 |
| Navegador (EN / PT) | 53,3% / 56,7% | 96,7% / 93,3% | 0,653 / 0,685 |

  O Recall@10 é o mesmo; as pequenas diferenças vêm do desempate entre livros com a mesma nota e da tradução
  gulosa (o navegador não faz *beam search*). Cada busca leva ~50 ms em inglês e ~0,8 s em português.
- **Títulos brasileiros** de verdade, nunca traduzidos à máquina: lista revisada à mão + rótulo pt-br do Wikidata
  + Wikipédia em português (403 livros, `src/titles_br.py`). Sem título brasileiro conhecido, aparece o original.
- "Por que esse livro?" mostra o trecho do resumo que mais combina com a descrição, com tradução para o português.
- Também há uma versão em **Gradio** (`app_gradio/`), que faz a busca em Python e roda localmente.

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
  search.py              BM25, embeddings com chunks, híbrido (RRF) e bônus de popularidade
  train.py               fine-tuning contrastivo (InfoNCE) em PyTorch
  evaluate.py            Recall@k e MRR por tipo de consulta
  translate.py           detecção de idioma e tradução PT↔EN (MarianMT)
  titles_br.py           títulos das edições brasileiras
  popularity.py          nº de Wikipédias com página de cada livro
  export_demo.py         prepara (e envia) a demo do navegador: ONNX, int8, índice BM25, vocabulários
  export_gradio.py       prepara a versão em Gradio
  plot_results.py        gráfico de resultados
notebooks/01_eda.ipynb   análise exploratória e limpeza
lists/                   títulos do BookTok, consultas manuais e títulos brasileiros (curados à mão)
results/                 tabelas de resultados, log e curvas de treino
demo/                    demo publicada: HTML, CSS e JavaScript (busca e tokenizador SentencePiece)
app_gradio/              versão em Gradio da demo (roda localmente)
docs/                    GIF e imagem da demo
```

## Limitações

- **O sistema só conhece o livro pelo resumo da Wikipédia.** Se a lembrança fala de algo que não está no
  resumo, o livro cai no ranking. Exemplo: o resumo de *Crepúsculo* não cita lobisomens (Jacob só vira
  lobisomem em *Lua Nova*). Livros com resumo curto, como *Mil Beijos de Garoto* (90 palavras), também sofrem.
- **É sensível a como a lembrança é escrita.** Diminutivos ("potinho", "bilhetinho") e erros de digitação
  atrapalham a tradução automática.
- **O bônus de popularidade favorece livros conhecidos.** Em livros pouco conhecidos, o certo sai do 1º lugar
  com mais frequência, embora quase sempre continue no top 10.
- **Cobertura:** a base vem da Wikipédia em inglês, que cobre mal os romances do BookTok e os clássicos
  brasileiros. 116 livros entraram com resumos próprios, mas certamente ainda faltam livros. Os resumos próprios
  são mais curtos que os da Wikipédia e podem ter imprecisões de detalhe.
- **Títulos:** só 545 livros têm o título da edição brasileira. Para os outros, a demo mostra uma tradução
  automática marcada como "tradução livre", que só aparece quando, traduzida de volta para o inglês, mantém
  pelo menos metade das palavras do original (6.973 de 9.016 passaram). Mesmo assim, algumas soam estranhas.
- **Ruído na base:** a coleta por categoria trouxe algumas novelizações de anime e filme sem autor
  (ex.: *FLCL*, *Mobile Suit Gundam SEED*), que às vezes aparecem nos resultados.
- **Avaliação manual pequena:** 30 livros, todos populares, escritos por uma só pessoa.

## Próximos passos

- Coletar lembranças vagas reais para validação: as consultas de validação atuais são frases tiradas dos resumos,
  em que a busca por palavras (BM25) sempre vai bem, então não servem para calibrar o peso do BM25 na busca híbrida.
- Coletar descrições reais de leitores (ex.: fóruns do tipo "qual é aquele livro") para treinar e avaliar.
- Testar *re-ranking* com um cross-encoder nos 50 primeiros resultados.

## Dados e licenças

- Resumos de enredo da [Wikipédia em inglês](https://en.wikipedia.org/), sob a licença
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); cada resultado da demo leva à página original.
- Títulos brasileiros e popularidade: [Wikidata](https://www.wikidata.org/) (CC0) e Wikipédia em português.
- Modelos: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0) e
  [Helsinki-NLP/opus-mt](https://huggingface.co/Helsinki-NLP) (CC BY 4.0); no navegador, as versões ONNX do
  [Xenova](https://huggingface.co/Xenova/opus-mt-ROMANCE-en).

---

Feito por **Amabilly Riva Dutra**, estudante de Ciência de Dados com especialização em IA e leitora.

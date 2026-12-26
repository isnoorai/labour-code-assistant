# Labour Code Assistant: Multilingual RAG for Kazakhstan (English, Russian, Kazakh)

Ask about your rights at work in Kazakhstan in everyday English, Russian or Kazakh. The system finds the right article of the Labour Code of Kazakhstan, answers in your language and cites the article.

![App: English question, Russian law](assets/app_en.png)

More: [Russian question](assets/app_ru.png), [Kazakh question](assets/app_kk.png), [a question the law does not answer](assets/app_no.png).

## Why it is interesting

People ask *"how much do they pay on holidays?"*, the law says *"remuneration for work on public holidays"*. Keyword search misses this, and Kazakh has far fewer language resources than Russian. I improved the search step by step and measured every step on the same 65 questions in both languages.

![Search quality by version](assets/versions.png)

| Version | Search method | Hit@5 Russian | Hit@5 Kazakh |
|---|---|---|---|
| V1 | TF-IDF, words | 40% | 45% |
| V2 | TF-IDF, character n-grams | 54% | 57% |
| V3 | multilingual-e5-small, pre-trained | 74% | 55% |
| V4 | E5 fine-tuned on other Kazakhstan laws + KazQAD | 80% | 63% |
| **V5** | **average of V3 and V4 weights** | **83%** | **69%** |
| V6 | V5 + V2 (rank fusion) | 69% | 72% |

*Hit@5: the correct article is among the first five.*

**Do the documents help?** The same language model (Qwen3-4B), with and without the articles:

| | Russian | Kazakh | English |
|---|---|---|---|
| Correct fact, no documents | 25% | 23% | 55% |
| Correct fact, RAG | **63%** | **46%** | 57% |
| Cites the correct article, no documents | 0% | 0% | 0% |
| Cites the correct article, RAG | **77%** | **52%** | **63%** |
| Refuses when the Code has no answer, RAG (10 questions) | 100% | 70% | 100% |

Without documents the model invents article numbers: it answered "20 days of leave, Article 123" when the law says 24 days, Article 88. For English, RAG improves the source but hardly the fact score. One likely reason is that many of the English key facts are easy to guess.

**English questions** are searched in the Russian text (cross-lingual search). Hit@5 went from 62% (V3) to 68% (V5), and to 75% with V4, although no English was used in fine-tuning.

Full experiments: https://www.kaggle.com/code/isnoorai/nuraiym-aidaraly-rag-final

**What worked:** fine-tuning on 18,487 articles from *other* laws helped Kazakh most (MRR +0.12 for V5 vs V3, bootstrap 95% interval 0.04 to 0.19). For Russian the MRR gain is too small to be sure.
**What did not:** adding keyword search on top (V6) made Russian worse.

## How it works

```
question → E5 embedding → 5 closest passages of the Code → Qwen3-4B → answer + [Article N] or "not found"
```

## Run the app

```bash
pip install -r requirements.txt
python app.py          # search with the best sentence highlighted, works on a laptop
python app.py --llm    # also writes an answer, needs a GPU
```

| Path | Content |
|---|---|
| `Nuraiym_Aidaraly.ipynb` | full project: data, six search versions, fine-tuning, answer generation, error analysis |
| `app.py` | Gradio app |
| `app_files/` | fine-tuned Transformer layers, passages and their vectors. This demo model comes from a shorter training run (Hit@5: Russian 83%, Kazakh 69%, English 71%) |
| `data/questions.json` | test set: 65 questions in 3 languages with correct articles, 10 without an answer |

## Limitations

- The law text is a snapshot from **March 2023**. This is a study project, **not legal advice**. Check the [current text](https://adilet.zan.kz/rus/docs/K1500000414).
- 65 questions is a small test set, and they were written with the help of AI and checked against the law by a script.
- The app decides "not found" by a similarity threshold. It lets through some questions from other areas of law.

## Data and credits

- Laws: [quyse/kz-laws](https://github.com/quyse/kz-laws) (from official sources)
- [KazQAD](https://github.com/IS2AI/KazQAD), Yeshpanov et al., 2024 (CC BY-SA 4.0), used for fine-tuning
- Models: `intfloat/multilingual-e5-small` (MIT), `Qwen/Qwen3-4B` (Apache 2.0)
- Claude (Anthropic) was used to help design the experiments, write and debug the code, write the test questions, and draft the explanations.

**Author:** Nuraiym Aidaraly · Final project, INF 376 Natural Language Processing, SDU University, 2026

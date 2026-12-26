"""Labour Code Assistant (English / Russian / Kazakh).

python app.py         search: shows the right articles and the best sentence
python app.py --llm   search + generated answer with a citation (needs a GPU)
"""
import glob
import html
import json
import os
import re
import sys

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

DATA = "app_files"
E5, LLM = "intfloat/multilingual-e5-small", "Qwen/Qwen3-4B"
KAZAKH = re.compile("[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")
CYRILLIC = re.compile("[А-Яа-я]")
LAW_TEXT = {"en": "ru", "ru": "ru", "kk": "kk"}      # an English question is searched in the Russian text
MIN_SCORE = {"en": 0.64, "ru": 0.66, "kk": 0.66}      # below this similarity the app says "not found"
NOT_FOUND = {"en": "The Labour Code does not answer this question.", "ru": "В Трудовом кодексе не найден ответ на этот вопрос.",
             "kk": "Бұл сұраққа Еңбек кодексінен жауап табылмады."}
USE_LLM = "--llm" in sys.argv
device = "cuda" if torch.cuda.is_available() else "cpu"

chunks = json.load(open(f"{DATA}/chunks.json", encoding="utf-8"))
index = {k: v.astype("float32") for k, v in np.load(f"{DATA}/index.npz").items()}

tok = AutoTokenizer.from_pretrained(E5)
e5 = AutoModel.from_pretrained(E5).float()
from safetensors.torch import load_file  # noqa: E402
weights = {}
for part in sorted(glob.glob(f"{DATA}/e5_layers_*.safetensors")):
    weights.update(load_file(part))
e5.load_state_dict({k: v.float() for k, v in weights.items()}, strict=False)
e5 = e5.to(device).eval()


def encode(texts):
    e = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        h = e5(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).last_hidden_state
    mask = e["attention_mask"].unsqueeze(-1)
    return F.normalize((h * mask).sum(1) / mask.sum(1), dim=1).cpu().numpy()


def search(question, lang, k=5):
    text = LAW_TEXT[lang]
    vector = encode(["query: " + question])
    scores = (vector @ index[text].T)[0]
    return vector, [(chunks[text][i], float(scores[i])) for i in np.argsort(-scores)[:k]]


def best_sentence(vector, text):
    parts = [s for s in re.split(r"(?<=[.;])\s+(?=[А-ЯӘҒҚҢӨҰҮІ0-9])", text) if len(s.split()) >= 5] or [text]
    return parts[int(np.argmax(vector @ encode(["passage: " + p for p in parts]).T))]


if USE_LLM:
    llm_tok = AutoTokenizer.from_pretrained(LLM)
    llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
RULES = """You are an assistant for the Labour Code of Kazakhstan. Rules:
1. Use ONLY the passages below. Do not use other knowledge.
2. Answer in {lang}, in 1-3 short sentences, with exact numbers from the passages.
3. At the end write the number of the article you used, for example: [Article 150]
4. If the passages do not contain the answer, write only: NOT_FOUND"""


def generate(question, lang, found):
    context = "\n\n".join(f"[Article {c['num']}] {c['title']}. {c['text']}" for c, _ in found)
    prompt = llm_tok.apply_chat_template(
        [{"role": "system", "content": RULES.format(lang={"en": "English", "ru": "Russian", "kk": "Kazakh"}[lang])},
         {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    e = llm_tok([prompt], return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = llm.generate(**e, max_new_tokens=200, do_sample=False)
    answer = llm_tok.decode(out[0][e["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if "NOT_FOUND" in answer:
        return NOT_FOUND[lang]
    return answer


def answer(question):
    question = (question or "").strip()
    if len(question) < 5:
        return "Please write a question"
    lang = "kk" if KAZAKH.search(question) else "ru" if CYRILLIC.search(question) else "en"
    vector, found = search(question, lang)
    if found[0][1] < MIN_SCORE[lang]:
        return NOT_FOUND[lang]
    url = f"https://adilet.zan.kz/{'kaz' if lang == 'kk' else 'rus'}/docs/K1500000414"
    out = f"### {generate(question, lang, found)}\n\n" if USE_LLM else ""
    seen = set()
    for c, score in found:
        if c["num"] in seen or len(seen) == 3:
            continue
        seen.add(c["num"])
        head = {"en": f"Article {c['num']}", "ru": f"Статья {c['num']}", "kk": f"{c['num']}-бап"}[lang]
        s = best_sentence(vector, c["text"])
        text = html.escape(c["text"]).replace(html.escape(s), f"<mark>{html.escape(s)}</mark>")
        text = re.sub(r"^((?:<mark>)?\d+)\.", r"\1\\.", text)      # stop Markdown from making a list
        out += f"**{head}. {c['title']}** ({score:.2f})\n\n{text}\n\n---\n"
    note = {"en": "Text of March 2023, in Russian. Not legal advice. [Current text]",
            "ru": "Текст на март 2023 года. Это не юридическая консультация. [Действующая редакция]",
            "kk": "Мәтін 2023 жылғы наурыздағы нұсқа. Бұл заң кеңесі емес. [Қолданыстағы мәтін]"}[lang]
    return out + f"*{note}({url})*"


EXAMPLES = ["How much is paid for work on a public holiday?", "What is the maximum probation period for a new job?",
            "Беременной вредно выполнять свою работу. Её могут перевести на более лёгкую?", "Мерекеде жұмыс істесем қанша төлейді?",
            "Сколько выходных в неделю при пятидневке?", "What is the weather in Almaty today?"]

with gr.Blocks(title="Labour Code Assistant") as demo:
    gr.Markdown("# Labour Code Assistant\nAsk about your rights at work in Kazakhstan, in your own words: English, Русский, Қазақша")
    box = gr.Textbox(label="Question / Вопрос / Сұрақ", lines=2)
    button = gr.Button("Search", variant="primary")
    gr.Examples(EXAMPLES, box)
    result = gr.Markdown()
    button.click(answer, box, result)
    box.submit(answer, box, result)

if __name__ == "__main__":
    demo.launch()

# AI Medical Chatbot (RAG)

**Live demo:** https://medicalchatbo-fhemgxtuuhobpncgjaot8x.streamlit.app

Ask a health question like *"What are the symptoms of diabetes?"* and the bot answers from a
medical encyclopedia, showing the pages it used. The first answer can take a minute while the app wakes up.

> This is a student project for learning. It isn't medical advice.

## What it is

A chatbot that answers medical questions using only the **Gale Encyclopedia of Medicine**
(the PDF in `data/`). If the answer isn't in the book, it says it doesn't know instead of guessing.

## Why I built it

General AI chatbots can sound confident even when they're wrong, which is risky for health
questions. I wanted to learn how to ground an AI's answers in a trusted source and show where
each answer came from. This approach is called RAG (retrieval-augmented generation).

## How it works

1. **Prepare the book** (`create_memory_for_llm.py`): the PDF is split into small chunks, and each
   chunk is turned into a vector (a list of numbers that captures its meaning) with the
   `all-MiniLM-L6-v2` embedding model. The vectors are saved in a FAISS index in `vectorstore/`.
2. **Find the right pages:** when you ask a question, it's turned into a vector too, and FAISS
   finds the 3 most similar chunks.
3. **Write the answer:** those chunks and your question go to a large language model on Groq
   (`gpt-oss-120b`) with instructions to answer only from that text.
4. **Show it:** Streamlit shows the answer in a chat, with the source pages under **Sources**.

Built with Python, LangChain, Hugging Face sentence-transformers, FAISS, Groq and Streamlit.

## Run it on your computer

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo 'GROQ_API_KEY=your_key_here' > .env   # free key from console.groq.com
streamlit run medibot.py
```

## Deploy it for free

On share.streamlit.io, sign in with GitHub, create an app from this repo with `medibot.py` as the
main file, choose Python 3.12, and add the secret `GROQ_API_KEY = "your_key_here"`.

## Design decisions

- **Answers only from the book:** the prompt tells the model to say "I don't know" instead of guessing, which matters for health questions.
- **Small, fast embeddings:** `all-MiniLM-L6-v2` runs on a CPU, so the app fits on a free host.
- **FAISS index built once:** the encyclopedia is embedded ahead of time and loaded from disk, so questions are answered in seconds.
- **Sources shown with every answer:** each reply lists the encyclopedia pages it used, so answers can be checked.

---
Built by [Kavya Soni](https://github.com/Kavya67s)

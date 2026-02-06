# RAG Web Scraping with LangChain & Hugging Face (Local LLM)

This project demonstrates a **Retrieval-Augmented Generation (RAG)** pipeline using **LangChain**, **Hugging Face**, and **Chroma**, running fully **locally** with an open-source LLM.

The system scrapes web content, converts it into vector embeddings, retrieves relevant context, and generates answers using a Hugging Face model.

---

## Features

- Web scraping using `WebBaseLoader`
- Recursive text splitting
- Embeddings with Sentence Transformers
- Vector search using Chroma
- Local LLM using `google/flan-t5-base`
- Environment variable support with `.env`
- No OpenAI calls for text generation

---

## Project Structure

RAG_2_web_scraping_langchain/
│
├── main.py
├── README.md
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── .gitignore
└── .env # not committed

## How the RAG Pipeline Works

1.Scrapes Wikipedia content on Artificial Intelligence
2.Splits text into overlapping chunks
3.Generates embeddings using Sentence Transformers
4.Stores vectors in Chroma
5.Retrieves relevant context
6.Generates answers using FLAN-T5

## Tech Stack

Python 3.11
LangChain
Hugging Face Transformers
Sentence Transformers
Chroma
dotenv
uv / pip

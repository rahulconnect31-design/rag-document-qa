# Project 1: RAG Document Q&A App

A simple portfolio learning project by Rahul Chava.
It answers questions from documents. This is the basic idea of RAG.

> Truthful note: This is a personal learning project with sample documents.
> It is not a company project. Add it to the resume only after you run it
> yourself and can explain it in your own words.

## What is RAG? (simple words)

RAG means **Retrieval Augmented Generation**.

1. Split documents into small pieces. These pieces are called **chunks**.
2. Store the chunks so the computer can search them fast.
3. When a user asks a question, search and find the best chunks.
4. Give those chunks to the AI model.
5. The AI model writes the answer using those chunks, with the source.

This project does steps 1 to 3, and answers with sentences from the chunks.
The next learning step is step 4 and 5 with a real LLM like ChatGPT API.

## Files in this project

- `rag.py` - the main Python program. No extra packages needed.
- `sample_docs/` - 4 sample documents about RAG, data quality,
  Microsoft Fabric, and ML pipelines.
- `test_rag.py` - simple tests to check the program works.
- `README.md` - this file.

## How to run

Open a terminal in this folder, then run:

```bash
python3 rag.py
```

Then type a question, for example:

```text
Your question: What is RAG?
```

Type `exit` to stop.

You can also ask one question directly:

```bash
python3 rag.py --question "What is Microsoft Fabric?"
```

## How to test

```bash
python3 -m unittest test_rag.py
```

All tests should pass with `OK`.

## Try these questions

- What is RAG and how does it use documents?
- Why is data quality important before machine learning?
- What is Microsoft Fabric and OneLake?
- What are the steps in a machine learning pipeline?

## Add your own document

1. Put a new `.txt` file inside `sample_docs/`.
2. Run `python3 rag.py` again.
3. Ask questions about your new document.

## How to explain this project in an interview (simple answer)

"I built a small RAG document question-answer project to learn how RAG works.
First, my Python program splits documents into small chunks. Then it uses
TF-IDF to find the chunks most similar to the user's question. Finally, it
answers from those chunks and shows the source document name. I know the
next step in a real system is to use embeddings, a vector database, and an
LLM to write the final answer. I built this as a learning project with
sample documents."

## Next steps to make it stronger

1. Use real embeddings instead of TF-IDF.
2. Store chunks in a vector database.
3. Send the found chunks to an LLM API for the final answer.
4. Add a simple web page so anyone can try it.

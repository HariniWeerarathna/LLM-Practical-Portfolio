# PUSL3205 - Large Language Models and Generative AI

## Module

**Module Code:** PUSL3205<br>
**Module Name:** Large Language Models and Generative AI<br>
**Assessment:** Individual Practical Portfolio

## About This Portfolio

This repository contains the individual practical portfolio developed for **PUSL3205 - Large Language Models and Generative AI**.

The portfolio documents the laboratory activities completed throughout the module, including relevant implementation details, notebooks or source code, screenshots, results, observations, and learning outcomes. It demonstrates how prompt engineering, machine learning, transformer models, fine-tuning, Retrieval-Augmented Generation (RAG), and AI agents were applied through practical implementation and experimentation.

This is an individual practical assessment maintained as a single, organised GitHub repository and updated progressively throughout the module.

## Practical Portfolio

The portfolio progresses from traditional and deep-learning sentiment analysis to transformer language modelling, model fine-tuning, retrieval-augmented generation, and tool-using AI agents.

Each laboratory folder contains its implementation, screenshots or generated evidence, source files, and a laboratory README. Lab 6 includes Parts A to D from the laboratory sheet, as instructed.

## Laboratory Index

| Lab | Title | Main technologies | README |
|---|---|---|---|
| 1 | Sentiment Analysis Using Machine Learning | pandas, scikit-learn, Keras, TensorFlow | [Lab 1 README](./Lab-01-Machine-Learning/README.md) |
| 2 | Group Activity: PackWise | Next.js, React, TypeScript, Tailwind CSS | [Lab 2 README](./Lab-02-LLM-Everyday-Life/README.md) |
| 3 | Building a Transformer for TinyStories | PyTorch, Hugging Face, BPE, Gradio | [Lab 3 README](./Lab-03-Tiny-Transformer/README.md) |
| 4 | Fine-Tuning an LLM using LoRA/QLoRA | Transformers, PEFT, LoRA, TRL | [Lab 4 README](./Lab-04-Fine-Tuning-an-LLM/README.md) |
| 5 | Intelligent University Knowledge Retrieval | LangChain, Ollama, ChromaDB, Streamlit, RAG | [Lab 5 README](./Lab-05-Intelligent-University-Knowledge-Retrieval/README.md) |
| 6 | Building a Tool-Using AI Agent | LangChain, Ollama, SQLite, Streamlit, Google Calendar | [Lab 6 README](./Lab-06-AI-Agents/README.md) |

## Portfolio Summary

### Lab 1 - Machine Learning

Lab 1 compared traditional machine-learning and deep-learning approaches for sentiment classification. The traditional implementation cleaned review text, explored labelled examples, created Bag-of-Words features, split the data, trained several classifiers, and compared their evaluation metrics. The deep-learning extension prepared integer token sequences and compared recurrent and hybrid neural architectures.

### Lab 2 - LLM Everyday Life

Lab 2 was a group application-design activity centred on PackWise, a student preparation assistant. The project explored daily checklists, schedules, forgotten-item priorities, and an LLM assistant through a responsive Next.js interface.

### Lab 3 - Tiny Transformer

Lab 3 implemented a decoder-only Transformer from scratch for TinyStories. It covered dataset preparation, BPE tokenization, causal attention, next-token prediction, training and validation, temperature-controlled generation, checkpointing, and a Gradio chat interface.

### Lab 4 - Fine-Tuning an LLM

Lab 4 created a synthetic computer-shop question-and-answer dataset and used LoRA through PEFT and TRL to adapt a pretrained Qwen instruction model. It covered chat formatting, supervised fine-tuning, checkpointing, adapter saving, and qualitative comparison of base and fine-tuned responses.

### Lab 5 - Intelligent University Knowledge-Retrieval

Lab 5 developed an intelligent university knowledge-retrieval system. Its enhancements included hybrid vector and lexical retrieval, reciprocal rank fusion, reranking, corrective retrieval, contextual compression, knowledge graphs, and multilingual query handling.

### Lab 6 - AI Agents

Lab 6 built Nexora AI, a Streamlit-based agent using a local Ollama LLM and LangChain tool calling. The implementation includes safe calculation, desktop actions, persistent SQLite memory, university RAG, and Google Calendar event listing and creation.

## Repository Notes

- Each laboratory is documented in a separate folder.
- Laboratory READMEs describe the tasks, implementation, evidence, observations, and learning outcomes.
- Screenshots show the main practical outputs where applicable.
- Large virtual environments, caches, local databases, and generated runtime files are not reusable source code and should not be submitted unless requested.
- OAuth credentials and access tokens must remain local and must not be committed to GitHub.

## Repository Structure

```text
Lab-01-Machine-Learning/
Lab-02-LLM-Everyday-Life/
Lab-03-Tiny-Transformer/
Lab-04-Fine-Tuning-an-LLM/
Lab-05-Intelligent-University-Knowledge-Retrieval/
Lab-06-AI-Agents/
README.md
Final-Reflection.md
```

## Technologies Used

- Python and Jupyter notebooks
- pandas, NumPy, scikit-learn, TensorFlow and Keras
- PyTorch and Hugging Face libraries
- PEFT and LoRA/QLoRA concepts
- LangChain and Ollama
- ChromaDB and document retrieval
- Cross-encoders, BM25, TF-IDF and knowledge graphs
- SQLite conversation memory
- Streamlit and Gradio interfaces
- Google Calendar OAuth
- Next.js, React, TypeScript and Tailwind CSS

## Privacy and Submission Notes

- OAuth credentials and refresh tokens are not part of the submitted source code.
- `credentials.json` and generated Google OAuth tokens remain local.
- Local virtual environments, cached models, databases, and generated runtime files are excluded unless they are specifically required.
- API keys and environment-specific secrets are not committed to source control.

## Final Reflection

The [final reflection](./Final-Reflection.md) summarises the knowledge and skills gained throughout all six laboratory activities.

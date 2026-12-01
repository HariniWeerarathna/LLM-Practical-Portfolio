# Final Reflection

## Overview

Throughout PUSL 3205 - Large Language Models and Generative AI, I progressed from understanding traditional text classification to implementing modern language models, retrieval systems, fine-tuning workflows, and AI agents. The laboratories connected theory with practical implementation and demonstrated how data, models, interfaces, and external tools can be combined to solve useful problems.

## Knowledge and Skills Gained

### Data processing and traditional machine learning

In Lab 1, I learned how to prepare and inspect labelled text data. Cleaning text, removing duplicate records, creating Bag-of-Words and TF-IDF representations, and performing stratified splits helped me understand the complete machine-learning workflow. I also learned to compare classifiers using accuracy, precision, recall, F1 score, and test-set confusion results instead of relying only on accuracy.

The deep-learning section introduced tokenisation, fixed-length padding, embeddings, recurrent networks, convolutional-recurrent hybrids, validation, early stopping, threshold selection, and separate test evaluation. This demonstrated that representation and split choices can significantly affect model results.

### Product design and everyday AI applications

Lab 2 developed my understanding of applying AI to a realistic student problem. Working on PackWise showed how user needs can be translated into product features such as schedules, preparation checklists, priorities, and an assistant. I learned that a useful prototype must consider usability and responsive design as well as its underlying AI functionality.

I also learned the importance of separating API keys and server-side AI requests from browser-side code. This laboratory highlighted the difference between a local demonstration and a production service with live databases and secure integrations.

### Transformer implementation

Lab 3 explained the inner mechanics of a decoder-only Transformer language model. Training a BPE tokenizer, preparing shifted next-token targets, implementing embeddings, positional information, scaled dot-product attention, causal masking, feed-forward blocks, residual connections, and layer normalisation gave me a much deeper understanding of how generative text models operate.

I also learned to monitor training and validation loss, choose checkpoints, adjust sampling temperature, and evaluate generation quality. Mixed-precision training, gradient clipping, checkpoint persistence, and Gradio deployment demonstrated practical skills needed to move from source code to an interactive application.

### LLM adaptation and fine-tuning

Lab 4 introduced parameter-efficient adaptation with LoRA. I learned how to create an instruction-style dataset, format system, user, and assistant messages, split examples, configure a supervised fine-tuning trainer, freeze the base model, and train low-rank adapter matrices.

This practical improved my understanding of trainable parameters, learning rate, batch size, gradient accumulation, evaluation loss, token accuracy, checkpoint selection, and qualitative response evaluation. It also showed that a small dataset can demonstrate adaptation while not providing sufficient evidence for reliable generalisation or production readiness.

### Retrieval-augmented generation

Lab 5 taught me how to build a document-grounded question-answering system. I learned to extract text from PDFs, split documents into overlapping chunks, create metadata, store embeddings in ChromaDB, and retrieve evidence using vector and lexical methods.

I also implemented more advanced techniques such as Reciprocal Rank Fusion, reranking, corrective retrieval, contextual compression, knowledge graphs, and query translation. I learned that retrieval quality is not the same as answer quality, and that source extraction, Unicode handling, PDF layout, and metadata can affect the whole pipeline before generation begins.

Evaluating retrieval with Recall@5 and MRR helped me use measurable evidence rather than judging a RAG system only through a few generated answers. The project also demonstrated the importance of source names and page numbers for explainable responses.

### AI agents and tool integration

Lab 6 developed my understanding of agents that do more than generate text. I learned to define LangChain tools, bind them to a local LLM, construct a tool-calling loop, validate arguments, execute tool results, and generate an answer based on those results.

The practical covered safe arithmetic parsing, Windows desktop automation, file operations, system-information retrieval, SQLite session memory, RAG tool integration, and Google Calendar OAuth. I also built a Streamlit interface for chat and quick actions.

For the portfolio, I implemented only Parts A to D of the lab sheet. The n8n and Docker section was not included, according to the instructed scope.

## Technical Reflection

Across the module, I observed that every AI system has a difference between a successful demonstration and a reliable application. Model outputs can vary with prompts, decoding settings, retrieved evidence, and available context. Agent actions may also fail because of missing credentials, window states, tool arguments, network services, or local model availability.

I therefore learned to validate inputs, handle exceptions, report tool failures, preserve source information, restrict unsafe operations, and avoid presenting unverified results as facts. Monitoring, logs, metadata, evaluation metrics, and reproducible settings became important aspects of implementation rather than optional extras.

## Challenges and Lessons

Several challenges occurred throughout the laboratories:

- Preparing complete, consistent datasets for training and evaluation.
- Selecting practical model sizes and dataset subsets for limited hardware.
- Distinguishing evidence-based RAG answers from unsupported model claims.
- Handling multilingual text and document extraction accurately.
- Managing local models and virtual environments on Windows.
- Designing tool prompts that select the correct action.
- Protecting API keys, OAuth credentials, and refresh tokens.
- Testing desktop actions without assuming application state or window position.
- Evaluating generated content using both quantitative metrics and qualitative review.

These challenges demonstrated the need to plan system architecture, test edge cases, preserve evidence, and document known limitations.

## Final Outcomes

Through the module, I gained practical experience across the complete generative-AI development lifecycle:

- Data cleaning and representation
- Traditional machine-learning evaluation
- Neural sequence modelling
- Transformer architecture implementation
- BPE tokenisation
- LoRA fine-tuning
- Document ingestion and embedding
- Hybrid retrieval and reranking
- Knowledge-graph enrichment
- Persistent conversation memory
- Tool-calling agent design
- OAuth-integrated calendar actions
- Streamlit and Gradio application development
- Technical documentation and screenshot-based evidence

Most importantly, I developed the ability to select appropriate technologies for a problem and assess whether a result is technically successful, evidence-based, and suitable for the intended use. I now understand that effective LLM applications require more than a model response: they need well-prepared data, retrieval or tool context, robust interfaces, secure configuration, measurable evaluation, and clear limitations.

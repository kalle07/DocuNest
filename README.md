# ModelChat
### Your documents. Your knowledge. Your AI.

ModelChat is a personal AI workspace that combines local language models with your own document library. Chat with AI, organize your documents, and find information across your collected knowledge.
<br><br>
<img width="1878" height="1246" alt="grafik" src="https://github.com/user-attachments/assets/d0c82293-a959-443e-8d65-6c4cf678fb06" />
<br>



## What can you do?

- **Chat with AI** – Run local GGUF language models and have conversations with them.
- **Manage documents** – Import PDF and TXT files, organize them into libraries and topics.
- **Search your knowledge** – Find relevant information in your documents using local embedding models and reranking.
- **Ask questions about documents** – Get answers based on your own files.
- **Read your files** – Open original PDFs and their parsed TXT versions directly from the library.
- **Manage duplicates** – Files are identified by SHA-256, with options to overwrite or create a separate copy.
- **Stay in control** – Monitor operations, warnings and errors, and cancel supported tasks.

## Getting started

1. Start ModelChat.
2. Select and load a GGUF chat model.
3. Open **Knowledge** to create or select a library.
4. Register and load an embedding model.
5. Add PDF or TXT documents.
6. Organize documents into topics.
7. Enable Knowledge in Chat and start asking questions.

You can also use ordinary chat without enabling document retrieval.

## Local models

ModelChat supports separate models for different tasks:

- **Chat model:** generates responses.
- **Embedder:** converts documents and questions into searchable representations.
- **Reranker:** improves the relevance of retrieved document passages.

The models can be managed independently.

## Document management

Imported documents are mirrored into the local Knowledge storage. PDF parsing creates associated TXT and media files. Original imported files are kept separate from generated parser output.

The same document can belong to multiple topics without creating additional physical copies.

## Privacy and control

ModelChat is designed around local models and local document storage. You control your models, libraries and imported documents.

**ModelChat – Your own AI. Your own knowledge. Your control.**

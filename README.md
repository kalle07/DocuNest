
<b>Do you have countless PDF and text files but can’t find what you need?
Let InvenLens do the reading and find the answers for you!
Chat with your own AI, search through your documents and get answers in a matter of seconds.
Your AI. Your documents. Your computer. Your knowledge! All stored locally. </b><br>
This app is similar to JanAi, LM-Studio, Anything-LM and Koboldcpp, but focuses only/exclusively on Talk2DOC!<br>
If you need to search for a specific word or phrase, have a look at my repository "text snippets search".<br><br>


**EXE install ONLY FOR WINDOWS 10+ and NVIDIA RTX GPU (>6GB), CUDA12.8** <br>
-> download (~200-700MB exe) + ~3GB Models<br>
https://github.com/kalle07/InvenLens/releases/download/alpha-101/InvenLens-Setup-1.0.1.exe<br>
**EXE install ONLY FOR WINDOWS 10+ Nvidia and AMD GPU, VulKan**<br>
https://github.com/kalle07/InvenLens/releases/download/alpha-101/InvenLens-Setup-1.0.1-vulkan.exe<br>
<br>
A few tips to get you started: The memory storage is set up so that you can retrieve your document from a chat around two to three times, should you need the chat history – I’d recommend deleting the chat or creating a new one each time you make a new request. OC you can raise up models memory (context size) but need more Vram. It is not currently possible to summarise a document that cannot be pinned. Put simply, it’s as if you were asking: "Find the 10 most important chunks in my document that cover my question." (one chunk ~2000 character).<br>
<br>

The ‘Code’ also focuses on Windows – sorry, those days of it being exclusively for Linux are over ^^ Just joking, but if I don’t have it, I’m not going to promote it either.<br>
This project is linked to SimpleRAG (private for now) – which, whilst being more compatible with other platforms and is based on a different GUI concept.<br><br>

# InvenLens — First-Use Guide
<img width="128" height="128" alt="invenlens-128" src="https://github.com/user-attachments/assets/dbb85dd6-268e-4973-b967-8040aafeb79d" />


InvenLens lets you chat with a local GGUF language model and, optionally, retrieve information from your own PDF and TXT documents. The language model, embedding model and documents are managed separately.

This guide takes you from the first launch to your first question using your documents.

<img width="1942" height="1254" alt="grafik" src="https://github.com/user-attachments/assets/73999004-3504-4cc4-bc10-62c23321e6a4" />
<br>-
<img width="1968" height="1208" alt="grafik" src="https://github.com/user-attachments/assets/8397baeb-4469-4544-8137-2fa8a3d75582" />
<br>


## 0. semi automatic model download - simple start the APP
download the 3 Models, after finished "open chat"<br>
<img width="512" height="821" alt="grafik" src="https://github.com/user-attachments/assets/3bd91d15-abe5-4340-9f6c-1fe40050d6d6" />
<br>
<br>
If you’d prefer to do it manually, follow steps 1–7.

## 1. Installer

1. Install wherever you want to keep InvenLens, for example `c:\Program Files\InvenLens` for program files.
The APP creates a second folder in `%USERPROFILE%\AppData\Local\InvenLens` here are stored all setups, chats and models.

These are suggested locations, not a requirement. You can store models elsewhere and select them with the **Browse** or **Open GGUF...** buttons.


## 2. Download your GGUF models (first start "downlaod missing models") 

Download the model files from a source you trust, such as the model author's Hugging Face repository. Check the model card and license before downloading. At the moment, the app won’t launch unless all three models are present; this is by design, to ensure it works for everyone on first launch.

You need these model types, suggestion:

| Model type | Purpose | Suggested folder |
|---|---|---|
| Chat / Instruct model | Generates the assistant's answers | `models\llm\`  https://huggingface.co/kalle07/embedder_collection/blob/main/LFM3-1.7B-Q8_0.gguf |
| Embedding model | Converts document passages and questions into vectors for semantic search | `models\embedder\`  https://huggingface.co/kalle07/embedder_collection/blob/main/bge-m3.F16.gguf |
| Reranker *(optional)* | Reorders retrieved passages so the most relevant ones are considered first | `models\embedder\`  https://huggingface.co/kalle07/embedder_collection/blob/main/bge-reranker-v2-m3-FP16.gguf|

Use **GGUF** files for these models. An embedding model is not a chat model, and a reranker is not a replacement for an embedding model. Make sure the repository provides the correct model type and a GGUF version compatible with llama.cpp.


## 3. Start InvenLens and load the chat model (first starts automatic and is automatic registered)

1. Double-click `InvenLens.exe`.
2. InvenLens starts its local web interface and opens it in your browser. Keep the application running while you use the browser interface.
3. In the top-left area, click **Open GGUF...**.
4. Select your chat / instruct model, for example the file in `models\llm\`.
5. Wait until the model is loaded. The top-left status should no longer say **Model unloaded**.

The chat model is responsible for writing the answer. It is separate from the embedding model used by Knowledge.

## 4. Set up the embedding model (bge-m3 register automatic)

Open **Knowledge** in the left sidebar. The Knowledge window contains the embedding model, optional reranker, selected files and library management sections.

In the **Embedding model** section:

1. Click **Browse** and select your embedding GGUF file.
2. Click **Register GGUF** to register the embedding model. InvenLens uses this registration for its embedding database/library. Select the registered entry in the **Registered embedder** dropdown when needed.
3. Load the embedding model with **Load-GPU** or **Load-CPU**. Use **Load-GPU** when you want embedding work on the GPU and sufficient GPU memory is available. Use **Load-CPU** when you prefer or need CPU processing.
4. Check the status text below the controls. It should indicate that the embedding model is loaded.

The embedding model must be available when you create embeddings for documents. It is also used for retrieval when you ask questions with Knowledge enabled.

## 5. Configure the optional reranker (automatic enabled for bge)

A reranker is optional. You can complete your first import and chat without one.

To use one:

1. In **Optional reranker**, click **Browse** and select the reranker GGUF file.
2. Click **Load-GPU** or **Load-CPU**.
3. Enable **Use reranker when loaded**.

The reranker does not replace the embedding model. It improves the ordering of candidate passages after the initial search.

## 6. Choose a library and topic (optional - it starts with a default)

In **Library Management**:

1. Select the library associated with your registered embedding model in the **Library** dropdown.
2. Create a topic with **+ Topic** when you want to organize documents into a named group. For example, create `Project documentation` or `Research papers`.
3. Keep the library root as the target when you do not need a topic, or select the topic where the imported documents should be organized.

A library is associated with an embedding model registration. You can create multiple libraries, but as a rule, several topics are sufficient to cover most use cases.

## 7. Add PDF or TXT documents -> Knowledge (simple open pdf and press "PARSE AND EMBED")

In the **Selected files** section:

1. Set **Target library** to the library you want to use. (you can do later)
2. Set **Target topic** to the topic you selected or created. The library root is also available. (you can do later)
3. Click **Add PDF/TXT files** to select individual files, or **Add folder** to add files from a folder. You can also drag PDF or TXT files into the table.
4. Check the file list and make sure the intended files are present.

InvenLens copies imported files into its own imports area. The original files are left untouched.

The table displays processing information such as pages, progress, status, word count, images, drawings and formulas, where applicable.

## 8. Parse and embed the documents

For a first import, use **PARSE AND EMBED**.

- **PARSE AND EMBED** — converts the selected PDF/TXT files into parsed text and then creates embeddings so the content can be searched. This is the recommended option for new documents.
- **PARSE** — converts the selected files but does not complete the embedding step. The parsed content is not yet ready for semantic retrieval until it is embedded.
- **EMBED** — creates embeddings from content that has already been parsed.

The initial chunk settings are **Chunk size (characters): 1500** and **Overlap (characters): 150** in the shown interface. Leave these values unchanged for your first test; you can tune them later if you have a reason to do so.

Click **PARSE AND EMBED** and let the job finish. Do not close InvenLens while the job is running. When processing is complete, the documents should appear in the library contents with their chunk counts. You can take a look at the convertet pdf via small icon next to the document.

## 9. Enable Knowledge in Chat (ON/OFF)

Return to the Chat screen using the close button in the Knowledge window (or click outside).

1. In the Knowledge area at the bottom of the left sidebar, turn **Knowledge** **On**.
2. Select the same library you used when importing the documents.
3. Expand the topic/file tree and select the topics or documents you want InvenLens to search. This lets you limit retrieval to relevant material.
4. Start a **New chat** for your first test, or use an existing conversation.
5. Ask a question that can be answered from the imported documents.
<b></b>-> turn **Knowledge** **OFF**, if you only want to chat with the model or using content already in the chat!</b>

* Ask your document a specific semantic/meaningful question!
* It is not possible to summarise a lengthy document (for now)!
* It is not possible find or count individual words (for now)!

The **Generate 3 search questions** is only optional and is available for questions that may benefit from several search formulations. Leave it unchecked for your first simple test.

## 10. Review the retrieved snippets

After the assistant answers, use **View retrieved snippets message** below the answer to inspect the passages that were retrieved for that response.

Review whether:

- the passages come from the documents you expected;
- the passages actually relate to your question;
- important parts of the source document are represented;
- the answer is consistent with the retrieved text.

If the snippets are irrelevant or missing, first check that Knowledge is On, the correct library is selected, the intended files are selected, and **PARSE AND EMBED** completed successfully. Then try a more specific question.

## Quick checklist

Before your first document-based chat, confirm the following:

- [ ] The chat / instruct GGUF model is loaded in the top-left area.
- [ ] An embedding GGUF is registered and loaded.
- [ ] A library associated with that embedding model is selected.
- [ ] Your PDF/TXT files were added to the intended library and topic.
- [ ] **PARSE AND EMBED** completed successfully.
- [ ] Knowledge is **On** in the Chat sidebar.
- [ ] The correct library and documents are selected for retrieval.
- [ ] You reviewed the retrieved snippets below the answer.

## Troubleshooting

**The chat says that no model is loaded.**

Click **Open GGUF...** and load a chat / instruct GGUF model.

**The embedding model is not loaded.**

Check the selected GGUF path and use **Load-GPU** or **Load-CPU**. If GPU memory is insufficient, try **Load-CPU**.

**The documents appear in the list, but Knowledge finds nothing.**

Confirm that you used **PARSE AND EMBED**, that the job completed, that Knowledge is On, and that the correct library and documents are selected in the Chat sidebar.

**A document is in the wrong topic or library.**

Check **Target library** and **Target topic** before importing. The selected target controls where newly added files are organized.

**The reranker is unavailable.**

The reranker is optional. You can disable **Use reranker when loaded** and use the embedding model by itself.

---

## Model files and document files are separate

Keep these roles in mind:

- **Chat model:** writes the response.
- **Embedding model:** makes document passages searchable and helps find passages relevant to a question.
- **Reranker:** optionally improves the order of retrieved passages.
- **Knowledge library:** stores the indexed document content and its organization into topics.

Loading a chat model alone does not index your PDFs. Adding PDFs alone does not make them searchable. For document-based answers, the files must be parsed and embedded, and Knowledge must be enabled in Chat.

---

<br>
📥 Downloads: <!--download-count-->010<!--/download-count--> 
<br>

---

Based on:<br>
llama.cpp / llama-cpp-python	- Local GGUF model inference, chat, embeddings and reranking<br>
PyMuPDF	PDF - reading, text extraction, page processing, images, drawings and formulas<br>
LanceDB	- Persistent vector database and semantic retrieval<br>
PyArrow	- Columnar data structures and vector database schemas<br>
NumPy	- Vector calculations and similarity operations<br>
SQLite - Document metadata, topics, libraries, settings and relationships<br>
FastAPI	- Local backend API and application services<br>
Uvicorn	- Runs the local FastAPI server<br>
Pydantic - API data models and request validation<br>
<br>
Thx to JamePeng for the Backend<br>
https://github.com/JamePeng/llama-cpp-python<br>

PDF Parser<br>
https://github.com/kalle07/pdf2txt-parser<br>

---

## Disclaimer

This project was developed using a combination of my brain, and problem-solving, with assistance from both local and online AI models.

The software is provided **"AS IS"**, without any warranties or guarantees of any kind. Use it at your own risk and always keep backups of your data.

I accept no responsibility or liability for data loss, damage, malfunctions, or any other consequences resulting from the use of this software, to the maximum extent permitted by applicable law.

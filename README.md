# **DocuChat AI 📚🤖**

Meet **# DocuChat AI** 🚀 Chat seamlessly with **multiple PDFs** using **LangChain**, **Google Gemini 2.5 Pro**, and **FAISS Vector DB**, all wrapped in a smooth **Streamlit** interface. Get instant and accurate responses from the powerful **Google Gemini 2.5 Pro** model. 📚💬 Transform your PDF experience now! 🔥✨  

---

## 📝 **Description**

The **# DocuChat AI** is a Streamlit-based web application that lets you **chat interactively with multiple PDF documents**. It extracts content, generates embeddings, and allows you to ask natural language questions — all powered by Google’s advanced Gemini models.


## 💻 **Demo Preview**
![Demo 1: Chatbot Output](img/LLMframework.jpg)

---

## ⚙️ **How It Works**

![Architecture](img/Architecture.jpg)

1. **PDF Loading** → Extracts text from multiple PDFs.  
2. **Text Chunking** → Breaks the text into manageable chunks for better processing.  
3. **Embeddings Generation** → Uses Google Gemini embeddings to represent chunks numerically.  
4. **Similarity Search** → Finds the most relevant chunks for your query using FAISS.  
5. **Response Generation** → The **Gemini 2.5 Pro model** produces contextual and accurate answers.

---

## 🌟 **Key Features**

- **Adaptive Chunking:** Smart sliding window chunking for context-aware retrieval.  
- **Multi-Document Conversational QA:** Handles queries across multiple PDFs simultaneously.  
- **Supports PDF & TXT Files.**  
- **LLM Compatibility:** Works seamlessly with:
  - **Google Gemini 2.5 Pro / Flash**
  - **OpenAI GPT-3.5 / GPT-4**
  - **Anthropic Claude**
  - **Meta LLaMA / Gemma**

---

## 🧠 **Tech Stack**

- **Frontend:** Streamlit  
- **LLM:** Google Gemini 2.5 Pro  
- **Vector Store:** FAISS  
- **Libraries:** LangChain, PyPDF2, google-generativeai, dotenv  

---

## 📦 **Installation**

Clone the repository:
```bash
git clone https://github.com/pushpanthgudla/DocuChat_AI-Agent.git
cd Multi-PDFs_ChatApp_AI-Agent
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Set up your Google API key:  
Create a `.env` file in the root folder with:
```bash
GOOGLE_API_KEY=<your-api-key-here>
```

Run the Streamlit app:
```bash
streamlit run chatapp.py
```

---

## 💡 **Usage Guide**

1. Upload your PDF(s) using the sidebar.  
2. Click **“Submit & Process”** to embed your documents.  
3. Ask any question in natural language in the chat box.  
4. The app retrieves the most relevant sections and answers using **Gemini 2.5 Pro**.

---

## 🧩 **Supported Models**

You can modify the model in your code:
```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro", temperature=0)
```

💡 Alternatives:
- `models/gemini-2.5-flash` → Faster, cost-efficient  
- `models/gemini-2.5-pro` → Most accurate for document Q&A  
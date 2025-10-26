import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import ChatGoogleGenerativeAI
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------
# 🔑 Load environment variables
# -----------------------------
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("🚨 GOOGLE_API_KEY not found! Please add it to your .env file.")
    st.stop()

genai.configure(api_key=api_key)

# -----------------------------
# 📄 Extract Text from PDFs
# -----------------------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        try:
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                content = page.extract_text()
                if content:
                    text += content
        except Exception as e:
            st.warning(f"⚠️ Could not read {pdf.name}: {e}")
    return text

# -----------------------------
# ✂️ Split Text into Chunks
# -----------------------------
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    return text_splitter.split_text(text)

# -----------------------------
# 💾 Create and Save Vector Store
# -----------------------------
def get_vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

# -----------------------------
# 🧠 Create Conversational Chain
# -----------------------------
def get_conversational_chain(vector_store):
    prompt_template = """
    You are a helpful AI assistant. Use the provided context to answer the user's question as accurately and clearly as possible.
    If the answer is not found in the context, respond with "The answer is not available in the provided context."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    model = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro", temperature=0)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    return RetrievalQA.from_chain_type(
        llm=model,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )

# -----------------------------
# 💬 Handle User Questions
# -----------------------------
def user_input(user_question):
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except Exception:
        st.error("⚠️ No FAISS index found! Please upload and process your PDFs first.")
        return

    chain = get_conversational_chain(vector_store)
    response = chain.invoke({"query": user_question})
    st.markdown(f"**🤖 Reply:** {response['result']}")

# -----------------------------
# 🎯 Streamlit UI
# -----------------------------
def main():
    st.set_page_config("DocuChat AI", page_icon="📚", layout="wide")

    # ---------- Compact Layout Styling ----------
    st.markdown("""
        <style>
        body, .stApp {
            font-size: 14px;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
            padding-left: 3rem;
            padding-right: 3rem;
            max-width: 100%;
        }
        .stTextInput > div > div > input {
            font-size: 14px;
            padding: 0.4rem 0.6rem;
        }
        .stButton > button {
            font-size: 14px !important;
            padding: 0.3rem 0.8rem !important;
        }
        .fixed-image img {
            width: 220px !important;
            height: 220px !important;
            object-fit: cover;
            border-radius: 15px;
            display: block;
            margin-left: auto;
            margin-right: auto;
        }
        footer {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)

    st.title("📚 DocuChat AI 🤖")

    # Layout divided into two columns
    col1, col2 = st.columns([3, 1], gap="medium")

    with col1:
        user_question = st.text_input("Ask a Question from your uploaded PDFs ✍️")
        if user_question:
            user_input(user_question)

    with col2:
        st.markdown('<div class="fixed-image">', unsafe_allow_html=True)
        st.image("img/Robot.jpg")
        st.markdown('</div>', unsafe_allow_html=True)

        st.write("---")
        st.subheader("📁 Upload PDF Files")

        pdf_docs = st.file_uploader(
            "Upload your PDF files and click 'Submit & Process' ⬇️",
            accept_multiple_files=True
        )

        if st.button("Submit & Process"):
            if not pdf_docs:
                st.warning("⚠️ Please upload at least one PDF.")
            else:
                with st.spinner("Processing your PDFs..."):
                    raw_text = get_pdf_text(pdf_docs)
                    if not raw_text.strip():
                        st.error("❌ No readable text found in the uploaded PDFs.")
                    else:
                        text_chunks = get_text_chunks(raw_text)
                        get_vector_store(text_chunks)
                        st.success("✅ Processing Complete! You can now ask questions.")

        st.write("---")
        st.caption("DocuChat AI App by @Pushpanth Gudla")

    # ---------- Footer ----------
    st.markdown("""
        <div style="position: fixed; bottom: 0; left: 0; width: 100%; background-color: #0E1117;
                    color: #ccc; padding: 10px; font-size: 13px; text-align: center;">
            © <a href="https://github.com/pushpanthgudla" target="_blank" style="color:#4FA3FF; text-decoration:none;">
            Pushpanth Gudla</a> | Made with ❤️
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

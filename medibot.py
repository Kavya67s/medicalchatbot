import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


# Load GROQ_API_KEY from a local .env file when running on your own machine
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
except ImportError:
    pass


DB_FAISS_PATH="vectorstore/db_faiss"
@st.cache_resource
def get_vectorstore():
    embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt=PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt


MAX_QUESTION_LENGTH = 1000

CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""


@st.cache_resource
def get_qa_chain():
    """Build the retrieval + LLM chain once and reuse it for every question."""
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        return None
    return RetrievalQA.from_chain_type(
        # Groq shut down Llama 4 Maverick in March 2026; gpt-oss-120b is its suggested replacement
        llm=ChatGroq(
            model_name=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0.0,
            groq_api_key=groq_api_key,
        ),
        chain_type="stuff",
        retriever=get_vectorstore().as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)},
    )


def format_sources(source_documents):
    """Turn retrieved chunks into a short, readable list of page references."""
    lines = []
    for doc in source_documents:
        page = doc.metadata.get("page")
        page_label = f"page {page + 1}" if isinstance(page, int) else "unknown page"
        snippet = " ".join(doc.page_content.split())[:200]
        lines.append(f"- **Gale Encyclopedia of Medicine, {page_label}:** {snippet}...")
    return "\n".join(lines)


def main():
    st.set_page_config(page_title="MediBot", page_icon="🩺")
    st.title("🩺 MediBot")
    st.caption(
        "Ask a medical question and I'll answer from the Gale Encyclopedia of Medicine. "
        "Built by Kavya Soni as a student project. It isn't medical advice."
    )

    with st.sidebar:
        st.header("How MediBot works")
        st.markdown(
            "1. Your question is matched against pages of the Gale Encyclopedia of Medicine.\n"
            "2. The 3 closest passages are sent to an AI model with your question.\n"
            "3. The model answers only from those passages, and you can see them under **Sources**."
        )
        if st.button("Clear chat"):
            st.session_state.messages = []

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.info("Try: *What are the symptoms of diabetes?* or *How is malaria treated?*")

    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    prompt = st.chat_input("Ask a medical question")
    if not prompt or not prompt.strip():
        return

    prompt = prompt.strip()
    if len(prompt) > MAX_QUESTION_LENGTH:
        st.warning(f"Please keep your question under {MAX_QUESTION_LENGTH} characters.")
        return

    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    qa_chain = get_qa_chain()
    if qa_chain is None:
        st.error("The chatbot isn't set up yet: the GROQ_API_KEY secret is missing.")
        return

    try:
        with st.spinner("Looking through the encyclopedia..."):
            response = qa_chain.invoke({"query": prompt})
    except Exception as e:  # network errors, rate limits, bad key
        print(f"Chatbot error: {e!r}")
        st.error("Sorry, I couldn't get an answer just now. Please try again in a moment.")
        return

    answer = response["result"]
    sources = format_sources(response.get("source_documents", []))
    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                st.markdown(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()

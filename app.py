import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# ----------------------------
# 1. Load document (FIXED ENCODING)
# ----------------------------
loader = TextLoader("data/sample.txt", encoding="utf-8")
documents = loader.load()

# ----------------------------
# 2. Split document into chunks
# ----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# ----------------------------
# 3. Create embeddings (local, updated)
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# 4. Create FAISS vector store
# ----------------------------
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# ----------------------------
# 5. Initialize Groq LLM (VALID MODEL)
# ----------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# ----------------------------
# 6. Prompt template
# ----------------------------
prompt = ChatPromptTemplate.from_template(
    """
You are an AI assistant. Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question:
{question}
"""
)

print("📄 DocuMind-Groq is ready! Ask questions from your document.\n")

# ----------------------------
# 7. Question–Answer loop
# ----------------------------
while True:
    question = input("❓ Ask a question (type 'exit' to quit): ")
    if question.lower() == "exit":
        print("👋 Exiting...")
        break

    # Retrieve relevant documents (new API)
    retrieved_docs = retriever.invoke(question)

    # Combine retrieved text
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # Format prompt
    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    # Get response from Groq
    response = llm.invoke(formatted_prompt)

    print("\n🤖 Answer:\n", response.content)

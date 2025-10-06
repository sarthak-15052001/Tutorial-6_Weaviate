'''
In this Tutoril-6 I have done vector database using weaviate. 
'''



import os
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Weaviate
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
import weaviate
from weaviate.classes.init import Auth
from weaviate.embedded import EmbeddedOptions  # Optional if you use embedded mode



# -----------------------------------------------------
# 1️⃣ Load Environment Variables
# -----------------------------------------------------
load_dotenv()
WEAVIATE_URL = os.getenv("WEAVIATE_URL")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# -----------------------------------------------------
# 2️⃣ Connect to Weaviate (Local or Cloud)
# -----------------------------------------------------
# For Local Weaviate
client =  weaviate.connect_to_weaviate_cloud(
    cluster_url=WEAVIATE_URL,  # change to your Weaviate Cloud endpoint if needed
    auth_credentials=weaviate.auth.AuthApiKey(api_key=WEAVIATE_API_KEY)
)

print("✅ Connected to Weaviate!")

# -----------------------------------------------------
# 3️⃣ Load PDF Documents
# -----------------------------------------------------
loader = PyPDFDirectoryLoader("pdfs")
data = loader.load()
print(f"✅ Loaded {len(data)} documents")

# -----------------------------------------------------
# 4️⃣ Split into Text Chunks
# -----------------------------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(data)
print(f"✅ Split into {len(chunks)} chunks")

# -----------------------------------------------------
# 5️⃣ Use Weaviate’s Built-in Embeddings
# -----------------------------------------------------
# No external embeddings needed! Weaviate’s `text2vec-transformers` module will handle this automatically.

vector_store = Weaviate.from_texts(
    texts=[chunk.page_content for chunk in chunks],
    embedding=None,  # ✅ Tell LangChain not to embed — use Weaviate’s internal model
    client=client,
    index_name="DocumentIndex"
)
print("✅ Texts stored and embedded inside Weaviate!")

# -----------------------------------------------------
# 6️⃣ Initialize LLM (Groq)
# -----------------------------------------------------
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant"
)
print("✅ Groq LLM initialized")

# -----------------------------------------------------
# 7️⃣ Create Retriever & RetrievalQA Chain
# -----------------------------------------------------
retriever = vector_store.as_retriever()
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
print("✅ RetrievalQA chain ready")

# -----------------------------------------------------
# 8️⃣ Ask Questions
# -----------------------------------------------------
while True:
    query = input("\nAsk a question (type 'exit' to quit): ")
    if query.lower() == "exit":
        print("👋 Exiting...")
        break

    result = qa.run(query)
    print(f"\nAnswer: {result}\n")

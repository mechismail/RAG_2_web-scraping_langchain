import os
from dotenv import load_dotenv
os.environ["HF_HUB_TIMEOUT"] = "120"
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found")
print("OpenAI API key loaded successfully")

from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader("https://en.wikipedia.org/wiki/Artificial_intelligence")
data = loader.load()
print(f"Loaded {len(data)} documents")
#print(data[0].page_content[:100])  # Print a snippet of the first document

from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(data)
print(f"Split into {len(texts)} chunks")

#print(texts[1].page_content)

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")

from langchain_community.vectorstores import Chroma
vectorstore = Chroma.from_documents(texts, embeddings)
print("Vector store created with Chroma")
print(f"Number of vectors in store: {vectorstore._collection.count()}")
#print(vectorstore._collection.get())

# RAG starts here
# Retrieval
retriever = vectorstore.as_retriever()

#Prompt

from langchain_core.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_template(
    """Context:
{context}

Question:
{question}

Answer:"""
)

#LLM
from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
hf_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=hf_pipeline)

# Ask a question
question = "What is Artificial Intelligence?"

# 1. Retrieve relevant documents
docs = retriever.invoke(question)

# 2. Convert documents into context text
context = "\n\n".join(doc.page_content for doc in docs)

# 3. Fill the prompt
messages = prompt.format_messages( context=context, question=question)

# 4. Call the Hugging Face LLM
response = llm.invoke(messages)

# 5. Print the result
print("\nQuestion:", question)
print("\nAnswer:")
print(response)



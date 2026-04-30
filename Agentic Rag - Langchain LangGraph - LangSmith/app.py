from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

import tiktoken

# =========================
# ENV
# =========================
load_dotenv(override=True)

# =========================
# LOAD PDF
# =========================
loader = PyPDFLoader("Chapitre 1 ioT.pdf")

tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name=tokenizer.name,
    chunk_size=300,
    chunk_overlap=20
)

chunks = loader.load_and_split(splitter)

# =========================
# VECTOR STORE (RAG)
# =========================
embedding_model = OpenAIEmbeddings()

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="rag-collection"
)

retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# =========================
# TOOL 1: RAG RETRIEVER
# =========================
@tool
def retriever_tool(query: str) -> str:
    """
    Retrieve relevant IoT course context from PDF using semantic search.
    """
    docs = retriever.invoke(query)
    return "\n".join([d.page_content for d in docs])


# =========================
# TOOL 2: STATIC INFO
# =========================
@tool
def get_infos(cours_name: str) -> dict:
    """
    Return metadata about IoT course.
    """
    return {
        "cours_name": cours_name,
        "domain": "IoT",
        "turnover": 120_870_000
    }


# =========================
# SIMPLE LLM (TEST MODE)
# =========================
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# =========================
# SIMPLE AGENTIC FLOW (SAFE VERSION)
# =========================
def run_agent(question: str):
    """
    Minimal RAG + tools orchestration (LangGraph not required for basic run).
    """

    # Step 1: retrieve context
    context = retriever_tool.invoke(question)

    # Step 2: build prompt
    messages = [
        HumanMessage(content=f"""
You are an IoT assistant.

Use the context below to answer the question.

CONTEXT:
{context}

QUESTION:
{question}
""")
    ]

    # Step 3: LLM response
    response = llm.invoke(messages)

    return response.content


# =========================
# TEST RUN
# =========================
if __name__ == "__main__":
    question = "Quels sont les objectifs du cours IoT ?"
    result = run_agent(question)
    print("\n🤖 RESPONSE:\n")
    print(result)
from langgraph.graph import StateGraph, END
from typing import TypedDict
class State(TypedDict):
    question: str
    context: str
    answer: str


def retrieve(state: State):
    docs = retriever.invoke(state["question"])
    context = "\n".join([d.page_content for d in docs])
    return {"context": context}


def generate(state: State):
    prompt = f"""
Context:
{state['context']}

Question:
{state['question']}
"""
    response = llm.invoke(prompt)
    return {"answer": response.content}


graph = StateGraph(State)

graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)

graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

app = graph.compile()
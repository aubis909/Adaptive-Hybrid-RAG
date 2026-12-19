import os
import warnings
from dotenv import load_dotenv # this is used to load the api key which plays an important role in the project i.e communicating with the llm
# i am using fast api web server which will connect my rag system to the frontend 
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel # this helps in ensuring whether the session id of user is generated and whether the user has given the questions as an input 

from langchain_google_genai import ChatGoogleGenerativeAI #answers the user's questions
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda # this is used to provide event listeners
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory # our model also has conversational memory
from langchain_core.output_parsers import StrOutputParser

from sentence_transformers import CrossEncoder
from app.hybrid_index import build_or_open_index
from app.retrieval_ranking import adaptive_sparse_weight, fuse_rankings, select_diverse_evidence

warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv()

app = FastAPI(title="Smart AI Research Assistant") # app is the main varibale which is used ahead to run server also while executing the code through terminal

# self explanatory code

rag_chain = None

# SQLite database file path on your local disk
DB_URL = "sqlite:///chat_history.db"

def get_session_history(session_id: str):
    """
    Retrieves or creates persistent chat history stored in SQLite file.
    """
    return SQLChatMessageHistory(
        session_id=session_id,
        connection=DB_URL
    )

def initialize_rag_system():
    pdf_files = sorted(os.path.join("data", name) for name in os.listdir("data") if name.lower().endswith(".pdf")) if os.path.isdir("data") else []
    if not pdf_files:
        print("❌ No PDF files found in 'data/' directory.")
        return None

    print("⚡ Opening or building the batched disk-backed hybrid index...")
    vector_db, bm25_retriever, index_dir = build_or_open_index(
        pdf_files,
        index_root=os.getenv("RAG_INDEX_DIR", "./rag_index"),
        embedding_model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("INDEX_BATCH_SIZE", "64")),
    )
    print(f"📚 Index ready: {index_dir}")
    candidate_k = max(1, min(100, int(os.getenv("RETRIEVAL_CANDIDATES", "24"))))
    bm25_retriever.k = candidate_k
    vector_retriever = vector_db.as_retriever(search_kwargs={"k": candidate_k})
    reranker_name = os.getenv("RERANKER_MODEL", "").strip()
    reranker = CrossEncoder(reranker_name) if reranker_name else None
    if reranker:
        print(f"🎯 Cross-encoder reranking enabled: {reranker_name}")

    print("🤖 Connecting to Google Gemini API...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest", # we are using latest model -> gemini-3.7-flash
        temperature=0.2 # gives more logical answers than creative answers
    )
    # reformulation of the question based on past history chat of user 
    # template 1
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    question_rewriter = contextualize_q_prompt | llm | StrOutputParser() # chain formation
    # decomposition of multi-part questions into stand - alone questions
    decomposition_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI assistant. Break down the user's input into separate single standalone sub-questions if it contains multiple questions or distinct topics. Return each sub-question on a new line. If it is already a single question, return it as is."),
        ("human", "{question}")
    ])
    query_decomposer = decomposition_prompt | llm | StrOutputParser()
    # template 2
    template = """You are a helpful research assistant. 
Answer the user's question accurately using ONLY the provided context. 
If the answer to any part cannot be found in the context, state clearly which parts could not be found.

Context:
{context}"""

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", template),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    # self - explanatory code 
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def retrieve_for_query(query: str):
        sparse_docs = bm25_retriever.invoke(query)
        dense_docs = vector_retriever.invoke(query)
        sparse_weight = adaptive_sparse_weight(query)
        candidates = fuse_rankings(
            [sparse_docs, dense_docs], [sparse_weight, 1.0 - sparse_weight]
        )
        if reranker and candidates:
            pairs = [(query, doc.page_content) for doc in candidates]
            scores = reranker.predict(pairs, show_progress_bar=False)
            candidates = [doc for _, doc in sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)]
        return candidates

    def rag_with_sources(input_data):
        raw_question = input_data["question"]
        chat_history = input_data.get("chat_history", [])
        
        if chat_history:
            standalone_question = question_rewriter.invoke({
                "chat_history": chat_history,
                "question": raw_question
            })
        else:
            standalone_question = raw_question
            
        sub_queries_raw = query_decomposer.invoke({"question": standalone_question})
        sub_queries = [q.strip(" -*\t") for q in sub_queries_raw.split("\n") if q.strip(" -*\t")]
        sub_queries = list(dict.fromkeys([standalone_question, *sub_queries]))[:5]
        
        slot_results = [retrieve_for_query(query) for query in sub_queries]
        retrieved_docs = select_diverse_evidence(
            slot_results,
            max_docs=int(os.getenv("CONTEXT_MAX_DOCS", "12")),
            max_words=int(os.getenv("CONTEXT_MAX_WORDS", "7000")),
            diversity=float(os.getenv("CONTEXT_DIVERSITY", "0.35")),
        )
        
        formatted_context = format_docs(retrieved_docs)
        
        citations = []
        for doc in retrieved_docs:
            source_file = os.path.basename(doc.metadata.get("source", "Unknown")) # name of the pdf
            page_num = doc.metadata.get("page", 0) + 1 # page no.
            citation_str = f"• {source_file} (Page {page_num})"
            if citation_str not in citations: # prevents similar type of citations to get printed multiple times
                citations.append(citation_str)

        qa_chain = qa_prompt | llm | StrOutputParser()
        llm_response = qa_chain.invoke({
            "context": formatted_context,
            "chat_history": chat_history,
            "question": raw_question
        })

        sources_text = "\n\n📌 **Sources Used:**\n" + "\n".join(citations)
        return llm_response + sources_text

    return RunnableWithMessageHistory(
        runnable=RunnableLambda(rag_with_sources),
        get_session_history=get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history"
    )
# self explanatory code 
@app.on_event("startup")
def startup_event():
    global rag_chain
    rag_chain = initialize_rag_system()

# Request model for API
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default_session"

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    if not rag_chain:
        raise HTTPException(status_code=500, detail="RAG system failed to initialize.")
    
    try:
        response = rag_chain.invoke(
            {"question": request.question},
            config={"configurable": {"session_id": request.session_id}}
        )
        return {"answer": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files folder
app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/")
async def read_index():
    return FileResponse("app/static/index.html")
# end of the code . Thankyou!!

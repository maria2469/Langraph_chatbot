import uuid
import sqlite3
import datetime as dt
from typing import Annotated, TypedDict, List, Optional

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ---------- State schema for LangGraph
class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    # Additional runtime controls we pass from the UI in "state"
    system_prompt: Optional[str]
    model_name: Optional[str]
    temperature: Optional[float]
    max_tokens: Optional[int]

# ---------- DB connection and checkpointer
DB_PATH = "chatbot.db"
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row
checkpointer = SqliteSaver(conn=_conn)

# ---------- threads metadata table (titles + timestamps)
_conn.execute(
    """
    CREATE TABLE IF NOT EXISTS threads (
        thread_id TEXT PRIMARY KEY,
        title TEXT,
        created_at TEXT,
        updated_at TEXT
    );
    """
)
_conn.commit()

ISO = "%Y-%m-%dT%H:%M:%S"

# ---------- Simple LLM factory (Groq by default)
def get_llm(model_name: Optional[str], temperature: float = 0.3, max_tokens: Optional[int] = None):
    if model_name and model_name.startswith("groq:"):
        name = model_name.split(":", 1)[1]
        return ChatGroq(model=name, temperature=temperature, max_tokens=max_tokens)
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=temperature, max_tokens=max_tokens)

# ---------- Node: receives ChatState and returns assistant message(s)
def chat_node(state: ChatState):
    sys_prompt = state.get("system_prompt") or "You are a helpful assistant."
    model_name = state.get("model_name")
    temperature = state.get("temperature") or 0.3
    max_tokens = state.get("max_tokens")

    llm = get_llm(model_name, temperature=temperature, max_tokens=max_tokens)

    msgs = [SystemMessage(content=sys_prompt)] + list(state["messages"])  # type: ignore
    response = llm.invoke(msgs)
    return {"messages": [response]}

# ---------- Build graph and compile with checkpointer
_graph = StateGraph(ChatState)
_graph.add_node("chat_node", chat_node)
_graph.add_edge(START, "chat_node")
_graph.add_edge("chat_node", END)
chatbot = _graph.compile(checkpointer=checkpointer)

# ---------- Thread helpers (metadata)
def generate_thread_id() -> str:
    return str(uuid.uuid4())

def _now_iso() -> str:
    return dt.datetime.utcnow().strftime(ISO)

def upsert_thread(thread_id: str, title: Optional[str] = None):
    now = _now_iso()
    cur = _conn.execute("SELECT 1 FROM threads WHERE thread_id=?", (thread_id,))
    exists = cur.fetchone() is not None
    if exists:
        if title is not None:
            _conn.execute("UPDATE threads SET title=?, updated_at=? WHERE thread_id=?", (title, now, thread_id))
        else:
            _conn.execute("UPDATE threads SET updated_at=? WHERE thread_id=?", (now, thread_id))
    else:
        _conn.execute("INSERT INTO threads(thread_id, title, created_at, updated_at) VALUES(?,?,?,?)",
                      (thread_id, title or "New chat", now, now))
    _conn.commit()

def rename_thread(thread_id: str, new_title: str):
    _conn.execute("UPDATE threads SET title=?, updated_at=? WHERE thread_id=?",
                  (new_title, _now_iso(), thread_id))
    _conn.commit()

def delete_thread(thread_id: str):
    _conn.execute("DELETE FROM threads WHERE thread_id=?", (thread_id,))
    _conn.commit()
    try:
        for cp in checkpointer.list(None):
            cfg = cp.config.get("configurable", {})
            if cfg.get("thread_id") == thread_id:
                try:
                    checkpointer.delete(cp.name)
                except Exception:
                    pass
    except Exception:
        pass

def list_threads() -> List[dict]:
    rows = _conn.execute(
        "SELECT thread_id, title, created_at, updated_at FROM threads ORDER BY updated_at DESC"
    ).fetchall()
    if rows:
        return [{"thread_id": r["thread_id"], "title": r["title"],
                 "created_at": r["created_at"], "updated_at": r["updated_at"]}
                for r in rows]
    ids = set()
    try:
        for cp in checkpointer.list(None):
            cfg = cp.config.get("configurable", {})
            tid = cfg.get("thread_id")
            if tid:
                ids.add(tid)
    except Exception:
        pass
    return [{"thread_id": t, "title": "Conversation", "created_at": "", "updated_at": ""} for t in ids]

def retrieve_all_threads():
    return [t["thread_id"] for t in list_threads()]

def load_messages(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    if not state or not state.values or "messages" not in state.values:
        return []
    return state.values["messages"]

# ---------- Auto title generator
def generate_title_from_message(user_message: str) -> str:
    llm = get_llm("groq:llama-3.3-70b-versatile", temperature=0.2, max_tokens=32)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an assistant that generates short, concise titles for chat threads."),
        ("user", f"Generate a 5-8 word title that summarizes this chat topic:\n\n{user_message}")
    ])

    response = llm.invoke(prompt.format_messages())
    return response.content.strip().replace('"', "")

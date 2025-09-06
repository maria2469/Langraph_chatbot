import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from langraph_backend import (
    chatbot,
    generate_thread_id,
    load_messages,
    upsert_thread,
    list_threads,
    rename_thread,
    delete_thread,
    generate_title_from_message,
)
import time

st.set_page_config(page_title="AI Agent Chat – Demo", layout="wide", page_icon="🤖")

# ------------------- Session bootstrap -------------------
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()
    upsert_thread(st.session_state["thread_id"], "New chat")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "_last_msg_ts" not in st.session_state:
    st.session_state["_last_msg_ts"] = 0.0
RATE_SECONDS = 0.6

# ------------------- Sidebar -------------------
with st.sidebar:
    st.title("🤖 My Chatbot")

    st.subheader("Model & Controls")
    model_choice = st.selectbox(
        "Model",
        [
            "groq:llama-3.3-70b-versatile",
            "groq:llama-3.1-70b-versatile",
        ],
        index=0,
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05)
    max_tokens = st.number_input("Max tokens (0 = default)", min_value=0, value=0, step=128)

    system_prompt = "You are a concise, helpful assistant. Use markdown for code."

    st.divider()
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state["thread_id"] = generate_thread_id()
        upsert_thread(st.session_state["thread_id"], "New chat")
        st.session_state["message_history"] = []
        st.rerun()

    st.subheader("Conversations")
    threads = list_threads()
    for t in threads:
        label = f"{t['title'][:28]} · {t['updated_at'][:16]}"
        if st.button(label, key=t["thread_id"]):
            st.session_state["thread_id"] = t["thread_id"]
            msgs = load_messages(st.session_state["thread_id"])
            temp = []
            for m in msgs:
                if isinstance(m, HumanMessage):
                    temp.append({"role": "user", "content": m.content})
                elif isinstance(m, AIMessage):
                    temp.append({"role": "assistant", "content": m.content})
            st.session_state["message_history"] = temp
            st.rerun()

    st.divider()
    if st.button("🗑️ Delete Current Chat", type="secondary"):
        delete_thread(st.session_state["thread_id"])
        st.session_state["thread_id"] = generate_thread_id()
        upsert_thread(st.session_state["thread_id"], "New chat")
        st.session_state["message_history"] = []
        st.rerun()

    if st.button("⬇️ Export Current Chat (Markdown)"):
        md = "\n\n".join(
            [f"**User:**\n\n{m['content']}" if m["role"] == "user" else f"**Assistant:**\n\n{m['content']}"
             for m in st.session_state["message_history"]]
        )
        st.download_button("Download chat.md", md, file_name="chat.md")



# ------------------- Render conversation history -------------------
for m in st.session_state["message_history"]:
    avatar = "🧑" if m["role"] == "user" else "🤖"
    with st.chat_message(m["role"], avatar=avatar):
        if m["role"] == "assistant":
            st.markdown(m["content"])
        else:
            st.write(m["content"])

# ------------------- Chat input & streaming -------------------
user_text = st.chat_input("Type your message and press Enter")

if user_text:
    now = time.time()
    if now - st.session_state["_last_msg_ts"] < RATE_SECONDS:
        st.warning("You're sending messages too quickly. Please wait a moment.")
        st.stop()
    st.session_state["_last_msg_ts"] = now

    st.session_state["message_history"].append({"role": "user", "content": user_text})
    with st.chat_message("user", avatar="🧑"):
        st.write(user_text)

    cfg = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "state": {
            "system_prompt": system_prompt,
            "model_name": model_choice,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens) if max_tokens > 0 else None,
        },
    }

    with st.chat_message("assistant", avatar="🤖"):
        placeholder = st.empty()
        buffer = ""
        try:
            for chunk, meta in chatbot.stream(
                {"messages": [HumanMessage(content=user_text)]},
                config=cfg,
                stream_mode="messages",
            ):
                if hasattr(chunk, "content") and chunk.content:
                    buffer += chunk.content
                    placeholder.markdown(buffer)
        except Exception as e:
            placeholder.error(f"Model error: {e}")
            buffer = "Sorry — I couldn't generate a response. Try again."

    st.session_state["message_history"].append({"role": "assistant", "content": buffer})

    # Auto-generate title on the first exchange
    if len(st.session_state["message_history"]) == 2:
        auto_title = generate_title_from_message(user_text)
        upsert_thread(st.session_state["thread_id"], title=auto_title)

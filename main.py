import streamlit as st
from streamlit_chat import message
from rag import ChatLaw
from utils.filters import filter_non_legal
from utils.auth import Authenticator

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="JurisAi – Legal RAG Assistant",
    layout="wide",
    page_icon="⚖️"
)

# ------------------ INITIALIZE AUTH SESSION ------------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "username" not in st.session_state:
    st.session_state["username"] = None

auth = Authenticator()

# ------------------ ROUTING (LOGIN / SIGNUP) ------------------
if not st.session_state["logged_in"]:
    st.title("⚖️ Welcome to JurisAi")
    st.markdown("Please log in or create an account to access the legal assistant.")
    
    tab1, tab2 = st.tabs(["🔒 Login", "📝 Create Account"])
    
    with tab1:
        st.subheader("Login")
        login_user = st.text_input("Username", key="login_user")
        login_pass = st.text_input("Password", type="password", key="login_pass")
        
        if st.button("Login"):
            if not login_user or not login_pass:
                st.error("Please enter both username and password.")
            elif auth.verify_user(login_user, login_pass):
                st.session_state["logged_in"] = True
                st.session_state["username"] = login_user
                st.success("Logged in successfully!")
                st.rerun()
            else:
                st.error("Incorrect username or password.")

    with tab2:
        st.subheader("Create a New Account")
        new_user = st.text_input("Choose Username", key="new_user")
        new_pass = st.text_input("Choose Password", type="password", key="new_pass")
        confirm_pass = st.text_input("Confirm Password", type="password", key="confirm_pass")
        
        if st.button("Create Account"):
            if not new_user or not new_pass:
                st.error("Please fill in all fields.")
            elif new_pass != confirm_pass:
                st.error("Passwords do not match.")
            else:
                if auth.create_user(new_user, new_pass):
                    st.success(f"Account '{new_user}' created! You can now log in.")
                else:
                    st.error("Username already exists. Please choose a different one.")
                    
    # Stop rendering the rest of the application
    st.stop()


# =========================================================================
# ================== MAIN APP (ONLY FOR LOGGED IN USERS) ==================
# =========================================================================

# ------------------ INITIALIZE SESSION ------------------
if "assistant" not in st.session_state:
    st.session_state["assistant"] = ChatLaw()
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "search_history" not in st.session_state:
    st.session_state["search_history"] = []

# ------------------ SIDEBAR ------------------
with st.sidebar:
    st.title("⚖️ JurisAi Assistant")
    
    # Show who is logged in
    st.markdown(f"**Welcome back, {st.session_state['username']}! 👋**")
    if st.button("🚪 Logout"):
        st.session_state["logged_in"] = False
        st.session_state["username"] = None
        st.rerun()
        
    st.divider()

    st.markdown(
        "Your intelligent assistant for the **HMA**, **IPC**, and **NIA** acts.\n"
        "Ask questions about Indian laws and sections in natural language."
    )
    st.divider()

    persona = st.selectbox(
        "Select Persona 🎭",
        ("Normal Citizen", "Police Officer", "Legal Professional"),
        index=0,
        help="The AI will adapt its tone and depth of legal discussion based on the selected persona."
    )

    language = st.selectbox(
        "Select Language 🌐",
        ("English", "Hindi", "Gujarati", "Marathi", "Tamil", "Telugu", "Bengali", "Spanish", "French"),
        index=0,
        help="The AI will reply in the language you select."
    )

    top_k = st.slider("Top-K Results", 1, 10, 4, help="Number of legal sections to retrieve per query.")
    temperature = st.slider("Response Creativity", 0.0, 1.0, 0.1)

    if st.button("🧹 Clear Chat"):
        st.session_state["messages"] = []
        st.session_state["assistant"].clear()
        st.rerun()

    st.divider()
    
    # --- SEARCH HISTORY UI ---
    st.markdown("### 🕒 Search History")
    if not st.session_state["search_history"]:
        st.caption("No history yet. Ask a question!")
    else:
        for idx, past_query in enumerate(reversed(st.session_state["search_history"])):
            if st.button(f"🔍 {past_query}", key=f"history_btn_{idx}"):
                st.session_state["history_clicked"] = past_query
                st.rerun()

    if st.session_state["search_history"]:
        if st.button("🗑️ Clear History"):
            st.session_state["search_history"] = []
            st.rerun()

# ------------------ HEADER ------------------
st.title("📘 JurisAi – Legal Research Chat")
st.caption("Ask about sections from **HMA**, **IPC**, or **NIA** Acts. Example: “Can husband and wife divorce by mutual consent?”")

st.divider()

# ------------------ CHAT DISPLAY ------------------
for i, msg_data in enumerate(st.session_state["messages"]):
    # Handle older session messages that might be a dict {"text": ..., "is_user": ...}
    if isinstance(msg_data, dict):
        msg = msg_data["text"]
        is_user = msg_data["is_user"]
    else:
        msg, is_user = msg_data

    message(msg, is_user=is_user, key=str(i))

# ------------------ USER INPUT ------------------
# Check if a history button was clicked
history_query = st.session_state.get("history_clicked", None)
user_query = st.chat_input("💬 Type a legal question:")

# Use the history query if clicked, otherwise use the chat input
active_query = history_query if history_query else user_query

if active_query:
    # Clear the history click state so it doesn't loop
    if "history_clicked" in st.session_state:
        del st.session_state["history_clicked"]
        
    # Append to search history if it's a new query
    if active_query not in st.session_state["search_history"]:
        st.session_state["search_history"].append(active_query)
        
    st.session_state["messages"].append((active_query, True))
    
    with st.spinner(f"⚖️ Processing question as {persona} in {language}..."):
        response = st.session_state["assistant"].ask(active_query, persona=persona, language=language)

    # --- Format response neatly ---
    formatted_answer = f"""
**Question:** {active_query}

---

**Answer:**
{response}
"""
    
    st.session_state["messages"].append((formatted_answer, False))
    st.rerun()

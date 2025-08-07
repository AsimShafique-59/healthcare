import streamlit as st
from langchain.chat_models import ChatOllama
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# ⛑ Style fix for dark blank screens
st.set_page_config(page_title="Healthcare AI Chat", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
        body {
            background-color: white;
            color: black;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# 🧠 Prompt to restrict to healthcare
prompt_template = PromptTemplate(
    input_variables=["history", "input"],
    template="""
You are a helpful AI assistant that only answers health-related questions.

Only provide answers related to medical topics, diseases, symptoms, treatments, wellness, nutrition, or healthcare systems.

If the user's question is not related to healthcare, politely reply: "Sorry, I can only answer healthcare-related questions."

Conversation so far:
{history}

User: {input}
AI:"""
)

# 🚀 Initialize LLM and memory
llm = ChatOllama(model="mistral")  # Make sure `ollama run mistral` is running
memory = ConversationBufferMemory()

# 🔗 Create conversation chain
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    prompt=prompt_template,
    verbose=True
)

# 🎨 Streamlit layout
st.title("🩺 Healthcare Assistant")

left, right = st.columns([1, 3])

# ⬅️ Chat History Sidebar
with left:
    st.subheader("💬 Chat History")
    if "history" not in st.session_state:
        st.session_state["history"] = []

    if st.session_state["history"]:
        for i, (user, bot) in enumerate(st.session_state["history"]):
            st.markdown(f"**You {i+1}:** {user}")
            st.markdown(f"**Bot {i+1}:** {bot}")
            st.markdown("---")
    else:
        st.info("No messages yet. Ask something!")

# ➡️ Main Chat Window
with right:
    st.subheader("Ask a health-related question")
    user_input = st.text_input("Your question:", key="user_input")

    if user_input:
        try:
            response = conversation.run(user_input)
            st.session_state["history"].append((user_input, response))
            st.markdown(f"**Response:** {response}")
        except Exception as e:
            st.error(f"❌ Error: {e}")
    else:
        st.write("👈 Start by typing a healthcare question above.")

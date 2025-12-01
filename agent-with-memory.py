from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from typing import Any

model = ChatOllama(
    model="llama3.1",
    temperature=0.7,
)

@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Keep only the last few messages to fit the context window."""
    messages = state["messages"]

    if len(messages) <= 3:
        return None
    fist_msg = messages[0]
    recent_msgs = messages[-3:]
    new_messages = [fist_msg] + recent_msgs

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages
        ]
    }

agent = create_agent(
    model,
    system_prompt= "Tu rol es ser un asistente útil que recuerda información proporcionada anteriormente en la conversación.",
    middleware=[trim_messages],
    checkpointer=InMemorySaver(),
)

config: RunnableConfig = {"configurable": {"thread_id": "1"}}

first_response = agent.invoke({"messages": "Hola! mi nombre es agustin."}, config)   
second_response = agent.invoke({"messages": "Escribe una cancion sobre mi perro boxer Donkho"}, config)  
third_response = agent.invoke({"messages": "Escribe un poema sobre Red Dead Redemption 2"}, config)  
final_response = agent.invoke({"messages": "Cual es mi nombre? Y el de mi perro?"}, config)  

first_response["messages"][-1].pretty_print()
second_response["messages"][-1].pretty_print()
third_response["messages"][-1].pretty_print()
final_response["messages"][-1].pretty_print()
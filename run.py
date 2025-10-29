import os
import requests
from dotenv import load_dotenv

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# --- Load API key ---
load_dotenv()
API_KEY = os.getenv("NVIDIA_API_KEY")

# --- Custom NVIDIA Chat Model Wrapper ---
class NvidiaChatModel(BaseChatModel):
    """LangChain-compatible wrapper for NVIDIA chat API."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._tools = None
    
    def bind_tools(self, tools):
        new_model = self.model_copy()
        new_model._tools = tools
        return new_model
    
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        url = "https://integrate.api.nvidia.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
        # Convert messages to NVIDIA format
        nvidia_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                nvidia_messages.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                nvidia_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                nvidia_messages.append({"role": "assistant", "content": msg.content})
        
        payload = {
            "model": "meta/llama-4-maverick-17b-128e-instruct",
            "messages": nvidia_messages,
            "max_tokens": 800,
            "temperature": 0.7
        }
        if stop:
            payload["stop"] = stop
        
        if self._tools:
            # Convert tools to API format
            api_tools = []
            for tool in self._tools:
                api_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.args_schema.model_json_schema() if hasattr(tool, 'args_schema') else {}
                    }
                })
            payload["tools"] = api_tools
        
        response = requests.post(url, headers=headers, json=payload)
        try:
            resp_msg = response.json()["choices"][0]["message"]
            content = resp_msg.get("content", "")
            tool_calls = resp_msg.get("tool_calls") or []
            if tool_calls:
                message = AIMessage(content=content, tool_calls=tool_calls)
            else:
                message = AIMessage(content=content)
            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])
        except Exception as e:
            error_content = f"Error: {e} | Response: {response.text}"
            message = AIMessage(content=error_content)
            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])

    @property
    def _identifying_params(self):
        return {"endpoint": "nvidia"}

    @property
    def _llm_type(self):
        return "nvidia"

# --- Define Tool: Run Python Code ---
@tool
def run_python_code(code: str) -> str:
    """Executes Python safely (demo only)."""
    try:
        local_vars = {}
        exec(code, {}, local_vars)
        return str(local_vars)
    except Exception as e:
        return f"Error: {e}"

tools = [run_python_code]

llm = NvidiaChatModel()

# Build a ReAct-style agent using LangGraph
agent = create_react_agent(llm, tools)

# --- Interactive Loop ---
if __name__ == "__main__":
    print("🤖 NVIDIA Agentic AI is ready. Type 'exit' to quit.")
    messages = [SystemMessage(content="You are an AI coding assistant that can use tools.")]
    while True:
        query = input("\n💬 You: ")
        if query.lower() in ["exit", "quit"]:
            break
        messages.append(HumanMessage(content=query))
        result = agent.invoke({"messages": messages})
        ai_message = result["messages"][-1]
        messages.append(ai_message)
        print(f"\n🧠 Agent: {ai_message.content}")

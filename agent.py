import os
from typing import Dict, Any
from langchain.chat_models import ChatOpenAI
from langchain.agents import initialize_agent, AgentExecutor, AgentType
from langchain.tools import Tool
from langchain import OpenAI
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from tools import search_course_docs, fetch_course_meta

# Ensure OpenAI API key is set
if not os.getenv("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable not set.")

# Define tools
TOOLS = [
    Tool.from_function(
        func=search_course_docs,
        name="search_course_docs",
        description="Search local course documents in ChromaDB. Use when the question is about course content."
    ),
    Tool.from_function(
        func=fetch_course_meta,
        name="fetch_course_meta",
        description="Fetch course metadata from the mock server. Use when the question is about course details or metadata."
    )
]

# System prompt to guide the agent
SYSTEM_PROMPT = """
You are an FAQ assistant. You have access to two tools:
1. search_course_docs: searches local course documents.
2. fetch_course_meta: fetches course metadata.

You must not use both tools in the same response unless absolutely necessary.
When you answer a question, first state the source in the format:
source: <chroma | mcp_meta>
followed by the answer. Do not mention the tool name in the answer.
"""

# Create LLM
llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")

# Create agent executor
agent_executor = initialize_agent(
    tools=TOOLS,
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=False,
    agent_kwargs={"system_message": SYSTEM_PROMPT}
)

def ask(question: str) -> Dict[str, Any]:
    """
    Ask a question to the agent and return the response dict.
    """
    response = agent_executor.run(question)
    return {"response": response}

if __name__ == "__main__":
    # Simple test
    print(ask("What is Python?"))

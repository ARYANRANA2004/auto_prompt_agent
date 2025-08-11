"""
Autonomous Prompt-Engineering Agent with LangChain Integration + Autonomous Mode + Web UI + Multi-Agent Orchestration + Persistence + Configurable Models

This file is a corrected version that fixes a SyntaxError caused by stray Markdown-style code fences (```).

What I changed:
- Removed any Markdown code fence markers (```python / ```). These cause a SyntaxError when running the .py file directly.
- Kept the top-level docstring as the module documentation.
- Added a small smoke-test (`--test`) that validates the DB can be written to so you can verify the module imports and basic pieces work without invoking the LLM or web server.

How to run:
- CLI interactive mode: `python auto_prompt_agent.py`
- Autonomous/demo mode (CLI): `python auto_prompt_agent.py --autonomous`
- Web mode: `python auto_prompt_agent.py --web` (this will run uvicorn)
- Smoke tests (no LLM calls): `python auto_prompt_agent.py --test`

Requirements:
- pip install langchain openai fastapi uvicorn sqlalchemy
- (Optional) Set OPENAI_API_KEY in your environment if you want real LLM calls.
"""

import os
import json
import sys
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# ---------------------- Database setup ----------------------
Base = declarative_base()
engine = create_engine("sqlite:///sessions.db", echo=False)
SessionLocal = sessionmaker(bind=engine)

class SessionData(Base):
    __tablename__ = "sessions"
    id = Column(Integer, primary_key=True, index=True)
    goal = Column(String, index=True)
    memory = Column(Text)
    status = Column(String)

# Create tables if they don't exist
Base.metadata.create_all(bind=engine)

# ---------------------- Configuration ----------------------
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
MAX_QUESTIONS = int(os.environ.get("MAX_QUESTIONS", "25"))

# ---------------------- LLM factory ----------------------

def make_llm(model_name: str = MODEL, temperature: float = 0.2):
    """Create the LangChain LLM wrapper.

    If OPENAI_API_KEY is not set, this will still construct the ChatOpenAI object
    but actual API calls will fail later if invoked. Use `--test` to run checks
    that do not call the LLM.
    """
    return ChatOpenAI(model=model_name, temperature=temperature, openai_api_key=OPENAI_API_KEY)

# ---------------------- Chains factory ----------------------

def make_chains(model_name: str = MODEL):
    """Create the three chains (PEA, SGA, Auto-Answer) and a ConversationBufferMemory.
    Returns: (pea_chain, sga_chain, auto_answer_chain, memory)
    """
    llm = make_llm(model_name)
    memory = ConversationBufferMemory(memory_key="memory", return_messages=True)

    pea_prompt = PromptTemplate(
        input_variables=["goal", "memory"],
        template=(
            "You are an expert Prompt-Engineering Agent.\n"
            "Goal: {goal}\n"
            "Conversation so far:\n"
            "{memory}\n"
            "Ask exactly ONE question needed to gather more details, OR say READY when you have enough info.\n"
            "Respond in JSON format:\n"
            "{{\"type\": \"question\", \"text\": \"<question>\", \"why\": \"<reason>\"}} "
            "OR {{\"type\": \"ready\", \"explain\": \"<reason>\", \"required_fields\": [..]}}"
        )
    )
    pea_chain = LLMChain(llm=llm, prompt=pea_prompt, memory=memory)

    sga_prompt = PromptTemplate(
        input_variables=["goal", "memory"],
        template=(
            "You are the Solution Generation Agent.\n"
            "Goal: {goal}\n"
            "Collected details:\n"
            "{memory}\n"
            "Produce a complete, structured final deliverable."
        )
    )
    sga_chain = LLMChain(llm=llm, prompt=sga_prompt)

    auto_answer_prompt = PromptTemplate(
        input_variables=["goal", "memory", "question"],
        template=(
            "You are a stakeholder for a project.\n"
            "Goal: {goal}\n"
            "Details so far:\n"
            "{memory}\n"
            "Question: {question}\n"
            "Provide a short, direct answer in one sentence."
        )
    )
    auto_answer_chain = LLMChain(llm=llm, prompt=auto_answer_prompt)

    return pea_chain, sga_chain, auto_answer_chain, memory

# ---------------------- Web API ----------------------
app = FastAPI()

@app.get("/", response_class=HTMLResponse)
async def index():
    # Simple HTML form to start a session
    return (
        "<html><body>"
        "<h2>Auto Prompt Agent — Start Session</h2>"
        "<form action='/start' method='post'>"
        "Goal: <input type='text' name='goal' style='width:400px'><br><br>"
        "Model: <input type='text' name='model' value='gpt-4o-mini'><br><br>"
        "<input type='submit' value='Start'>"
        "</form>"
        "</body></html>"
    )

@app.post("/start")
async def start(goal: str = Form(...), model: str = Form("gpt-4o-mini")):
    """Start a session, run the PEA loop in autonomous mode (auto-answers), and return final deliverable."""
    pea_chain, sga_chain, auto_answer_chain, memory = make_chains(model)

    # Persist a session row to track progress
    db = SessionLocal()
    session_entry = SessionData(goal=goal, memory=json.dumps([]), status="in_progress")
    db.add(session_entry)
    db.commit()
    db.refresh(session_entry)

    for step in range(MAX_QUESTIONS):
        # Run the Prompt Engineering Agent; because pea_chain has a memory object
        # attached, it will include conversation history when rendering the prompt.
        response = pea_chain.run(goal=goal)

        # Expect the PEA to return pure JSON; try to parse.
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            # If parsing fails, mark session and return an error-looking page
            session_entry.status = "pea_json_error"
            db.commit()
            return HTMLResponse(f"<p>PEA returned invalid JSON:\n<pre>{response}</pre></p>")

        if data.get("type") == "question":
            # Use the auto-answer chain to provide a short answer for autonomous mode.
            ans = auto_answer_chain.run(
                goal=goal, memory=memory.load_memory_variables({})["memory"], question=data["text"]
            )
            # Record the answer into memory for the next iteration
            memory.chat_memory.add_user_message(ans)

        elif data.get("type") == "ready":
            # PEA decided it's ready — generate final deliverable
            final = sga_chain.run(goal=goal, memory=memory.load_memory_variables({})["memory"])
            session_entry.memory = json.dumps(memory.load_memory_variables({}))
            session_entry.status = "completed"
            db.commit()
            return HTMLResponse(f"<h1>Final Deliverable</h1><pre>{final}</pre>")

    # If we exit the loop, the agent never returned READY
    session_entry.status = "max_questions_reached"
    db.commit()
    return HTMLResponse("<p>Max questions reached without final deliverable.</p>")

# ---------------------- CLI interactive/autonomous runner ----------------------

def interactive_run(autonomous: bool = False):
    """Run a simple CLI loop. If autonomous=True, the agent will auto-answer its own questions."""
    goal = input("Enter your goal: ").strip() if not autonomous else "I want to make a car"
    pea_chain, sga_chain, auto_answer_chain, memory = make_chains(MODEL)

    for step in range(MAX_QUESTIONS):
        response = pea_chain.run(goal=goal)
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            print("PEA returned invalid JSON:\n", response)
            break

        if data.get("type") == "question":
            print(f"Q{step+1}: {data['text']} (Why: {data.get('why')})")
            if autonomous:
                ans = auto_answer_chain.run(goal=goal, memory=memory.load_memory_variables({})["memory"], question=data["text"])
                print("Auto-Answer:", ans)
            else:
                ans = input("Your answer: ").strip()
            memory.chat_memory.add_user_message(ans)

        elif data.get("type") == "ready":
            print("PEA: READY ->", data.get("explain"))
            final = sga_chain.run(goal=goal, memory=memory.load_memory_variables({})["memory"])
            print("\n--- Final Deliverable ---\n", final)
            break

    else:
        print("Reached max question limit. Consider refining the PEA prompts or reviewing memory.")

# ---------------------- Smoke test ----------------------

def run_smoke_test():
    """A lightweight smoke test that ensures the DB is writable and the module imports.

    This test purposefully does NOT call any LLM APIs so it can be used without
    an API key.
    """
    print("Running smoke test...")
    try:
        db = SessionLocal()
        entry = SessionData(goal="smoke-test", memory=json.dumps([]), status="test")
        db.add(entry)
        db.commit()
        db.refresh(entry)
        # delete the test row
        db.delete(entry)
        db.commit()
        print("DB smoke test passed.")
    except Exception as e:
        print("DB smoke test failed:", e)
        raise
    print("Smoke test completed — basic sanity checks passed.")

# ---------------------- Entry point ----------------------

if __name__ == "__main__":
    # CLI flags: --web, --autonomous, --test
    if "--web" in sys.argv:
        # start uvicorn programmatically
        try:
            import uvicorn
        except Exception as e:
            print("uvicorn not installed. Install with: pip install uvicorn")
            raise
        print("Starting web server on http://0.0.0.0:8000")
        uvicorn.run("auto_prompt_agent:app", host="0.0.0.0", port=8000, reload=True)

    elif "--test" in sys.argv:
        run_smoke_test()

    else:
        autonomous_flag = "--autonomous" in sys.argv
        interactive_run(autonomous=autonomous_flag)

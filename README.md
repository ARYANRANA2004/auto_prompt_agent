# auto_prompt_agent
Autonomous Prompt-Engineering Agent with LangChain — Multi-agent orchestration, CLI &amp; Web UI, SQLite persistence, and autonomous mode.
# 🤖 Autonomous Prompt-Engineering Agent

An AI-powered **multi-agent orchestration system** built with [LangChain](https://www.langchain.com/) that:
- Uses a **Prompt-Engineering Agent (PEA)** to gather clarifying information about a goal.
- Uses a **Solution Generation Agent (SGA)** to produce a complete final deliverable.
- Supports **CLI**, **Web UI**, and **Autonomous** operation.
- Stores session state in **SQLite** for persistence.

---

## 🚀 Features
- **Multi-Agent Design**  
  - **PEA** asks clarifying questions or signals `"READY"`.  
  - **SGA** generates the final structured deliverable.  
  - Optional **Auto-Answer Agent** simulates a stakeholder for demos.
- **Multiple Modes**  
  - CLI Interactive Mode (human-in-the-loop)  
  - CLI Autonomous Mode (auto-answering)  
  - Web Mode (FastAPI + HTML form)
- **Persistence** with SQLite (`sessions.db`).
- **Configurable** model names, question limits, and temperature.

---

## 📦 Requirements
- Python 3.9+
- Install dependencies:
```bash
pip install -r requirements.txt


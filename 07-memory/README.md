# 07 — Persistent Agent Memory

Give agents persistent state across runs using checkpointers and PostgreSQL, while keeping conversations separated by thread.

## Objective

This project is part of my hands-on journey to strengthen my AI Engineering skills. The objective is to implement the concept, understand the underlying components, and document the technical decisions and lessons learned.

## Key Learning Topics

- Conversation state and thread identifiers
- Checkpointers and state persistence
- PostgreSQL fundamentals for agent memory
- Resuming conversations across sessions
- Separating multiple users and conversation threads
- Inspecting and managing persisted state

## Planned Deliverables

- [ ] An agent with checkpointed conversation state
- [ ] PostgreSQL-backed persistence
- [ ] Examples showing separate conversation threads

## Technology Stack

- Python
- LangGraph or compatible agent framework
- PostgreSQL
- Checkpointer integration

## Project Structure

The implementation and supporting materials will be added here as the project develops. A typical structure may look like:

```text
07-memory/
├── README.md
├── requirements.txt
├── .env.example
└── src/
    └── ...
```

## Setup

Setup instructions will be added once the implementation and dependencies are in place. Do not commit API keys or other secrets; use environment variables and a local `.env` file.

## Notes and Lessons Learned

I will use this section to document implementation notes, challenges, experiments, and what I learn while building the project.

## Status

**Planned / In progress** — this README describes the learning objectives and intended implementation. It will be updated as the project is built.

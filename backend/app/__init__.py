"""
RAG Agentic Chatbot Application

This package contains the core application logic for the chatbot.

Package Structure:
- agents/      - LangGraph orchestration and RAG subgraph
- tools/       - Individual tools (web search, weather, etc.)
- rag/         - Document processing, embeddings, retrieval
- api/         - FastAPI endpoints
- models/      - Pydantic data models
- config.py    - Configuration management
- database.py  - PostgreSQL + pgvector setup
- main.py      - FastAPI application entry point
"""

__version__ = "1.0.0"
__author__ = "Saurabh"
__description__ = "RAG Agentic Chatbot with LangGraph, multiple tools, and intelligent routing"
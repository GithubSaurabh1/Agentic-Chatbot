"""
Core LangGraph nodes.

Responsibilities:
1. Intent classification (LLM-based)
2. Planning (multi-step reasoning)
3. Tool execution
4. Final response generation

This file intentionally contains ZERO RAG logic.
RAG is delegated to the rag_subgraph.
"""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from app.agents.state import ChatState, RAGState
from app.agents.rag_subgraph import rag_subgraph
from app.config import settings
from app.tools import TOOLS_REGISTRY
from time import perf_counter
from app.agents.utils import record_tool_metric
from app.llm import get_llm
import re

import json  # ← MISSING! This is why JSON parsing fails
import logging

logger = logging.getLogger(__name__)


# ───────────────────────────────────────────────
# LLM INITIALIZATION (from centralized factory)
# ───────────────────────────────────────────────

llm = get_llm()

# ───────────────────────────────────────────────
# 1️⃣ INTENT NODE (LLM-BASED)
# ───────────────────────────────────────────────

def intent_node(state: ChatState) -> dict:
    """
    Enhanced intent classification with temporal and document awareness.
    
    Now checks if documents exist for the thread to better classify
    borderline queries like "Python libraries" or "What libraries are used?"
    """

    query = state["messages"][-1].content.strip()
    thread_id = state.get("thread_id", "unknown")
    
    # ─── CHECK IF DOCUMENTS EXIST FOR THIS THREAD ───────────────────
    has_documents = False
    document_count = 0
    try:
        from app.rag.retriever import count_chunks
        document_count = count_chunks(thread_id)
        has_documents = document_count > 0
        logger.info(f"[INTENT] Thread {thread_id} has {document_count} document chunks")
    except Exception as e:
        logger.warning(f"[INTENT] Could not check document count: {e}")
    
    # ─── BUILD CONTEXT-AWARE PROMPT ─────────────────────────────────
    document_context = ""
    if has_documents:
        document_context = f"""
⚠️ IMPORTANT CONTEXT: The user has {document_count} document chunks uploaded in this conversation.
When documents are present, STRONGLY prefer "document_rag" for ANY query that could be asking about:
- Content from uploaded documents
- Libraries, frameworks, tools mentioned in documents
- Specific information that might be in the documents
- Questions that don't require real-time data
Only use "generative" if the question is CLEARLY about general knowledge unrelated to any documents."""
    else:
        document_context = """
📝 NOTE: No documents are currently uploaded for this conversation.
Use "document_rag" ONLY if the user explicitly mentions documents/files."""

    prompt = f"""You are an intent classification engine.
{document_context}

Classify into EXACTLY ONE category:

1. **generative**
   - Timeless general knowledge
   - Coding help, explanations, creative writing
   - Historical facts (before 2024)
   - Examples: "Explain OOP", "Write a poem", "How does gravity work?"
   - Use ONLY when no documents are uploaded OR query is clearly unrelated to uploaded content

2. **document_rag** (PRIORITIZE when documents exist)
   - Questions about uploaded documents, files, PDFs
   - Company policies, handbooks, employee rules, HR questions
   - Technical guides, manuals, or documentation content
   - Questions about specific procedures, guidelines, or benefits
   - Questions mentioning "policy", "handbook", "guide", "document"
   - Questions about "libraries", "frameworks", "tools", "dependencies" (when docs exist)
   - Examples: "What does my document say?", "How many sick days?", 
              "What's the vacation policy?", "What libraries are mentioned?",
              "Python libraries", "What frameworks are used?",
              "According to the guide...", "What does the handbook say?"
   - USE THIS when user asks about policies, procedures, leave, benefits
   - USE THIS for any content-based query when documents are uploaded

3. **financial_guidance**
   - Investment advice, budgeting, retirement planning
   - Financial education and money management
   - NOT stock prices (use web_search for that)
   - NOT HR policies like sick leave or vacation (use document_rag)

4. **real_time_tool**
   - Weather: "What's the weather in Tokyo?"
   - Date/Time: "What time is it?", "What day is today?"
   - Math: "Calculate 25% of 500"

5. **web_search**
   - Current events, news (2024-2025)
   - Stock prices, sports scores
   - "Latest", "current", "recent" information
   - Software versions: "Latest version of X"
   - Current positions: "Who is the current PM/President?"
   - Any changing/recent facts

🎯 KEY DETECTION RULES:
- Documents uploaded + ambiguous query → document_rag (PREFER THIS)
- Contains "policy", "handbook", "guide", "leave", "vacation", "sick days" → document_rag
- Contains "libraries", "frameworks", "dependencies", "tools used" (with docs) → document_rag
- Asks about employee benefits or company rules → document_rag
- Contains "latest", "current", "recent", "today", "now" → web_search
- Asks about 2024-2025 events → web_search
- Stock prices/tickers → web_search
- Software versions → web_search
- "Who is the current [position]" → web_search

User query: "{query}"

Return JSON: {{"intent": "<category>"}}"""

    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        response_text = response.content.strip()
        
        # Handle empty response
        if not response_text:
            logger.warning("[INTENT] Empty LLM response, using fallback classification")
            # Check if query mentions documents/policies as fallback
            query_lower = query.lower()
            doc_keywords = ['document', 'policy', 'handbook', 'guide', 'leave', 'vacation', 'sick', 
                           'libraries', 'frameworks', 'dependencies', 'tools', 'mentioned', 'according to']
            if any(kw in query_lower for kw in doc_keywords) or has_documents:
                intent = "document_rag"
                logger.info(f"[INTENT] Fallback: document_rag (has_documents={has_documents})")
            else:
                intent = "generative"
            return {
                "intent": intent,
                "original_query": query,
                "current_query": query,
                "plan": [],
                "current_step": 0,
                "tool_results": {},
            }
        
        # Try to extract JSON from response (handles text around JSON)
        import json
        import re
        
        # First try direct parse
        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError:
            # Try to find JSON object in text
            json_match = re.search(r'\{[^}]+\}', response_text)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                # Last resort: look for intent keyword
                for valid_intent in ["document_rag", "financial_guidance", "real_time_tool", "web_search", "generative"]:
                    if valid_intent in response_text.lower():
                        parsed = {"intent": valid_intent}
                        break
                else:
                    parsed = {"intent": "generative"}
        
        intent = parsed.get("intent", "generative")

        valid_intents = {
            "generative", "document_rag", "financial_guidance",
            "real_time_tool", "web_search"
        }
        
        if intent not in valid_intents:
            logger.warning(f"[INTENT] Invalid '{intent}', using generative")
            intent = "generative"

        logger.info(f"[INTENT] ✅ Classified as: {intent}")

    except Exception as e:
        logger.error(f"[INTENT] ❌ Error: {e}")
        # Fallback with keyword detection for document queries
        query_lower = query.lower()
        doc_keywords = ['document', 'policy', 'handbook', 'guide', 'leave', 'vacation', 'sick', 
                       'my documents', 'according to', 'libraries', 'frameworks', 'dependencies', 'tools']
        if any(kw in query_lower for kw in doc_keywords) or has_documents:
            intent = "document_rag"
            logger.info(f"[INTENT] Error fallback: document_rag (has_documents={has_documents})")
        else:
            intent = "generative"

    return {
        "intent": intent,
        "original_query": query,
        "current_query": query,
        "plan": [],
        "current_step": 0,
        "tool_results": {},
    }

# ───────────────────────────────────────────────
# 2️⃣ PLANNING NODE (THE BRAIN)
# ───────────────────────────────────────────────

def planning_node(state: ChatState) -> dict:
    """
    LLM-powered planner with robust error handling.
    """

    query = state["original_query"]
    intent = state["intent"]

    logger.info(f"[PLANNING] Intent={intent} | Query={query[:50]}...")

    system_prompt = f"""You are a planning agent that outputs STRICT JSON.

Available tools:
- rag_subgraph: Search uploaded documents
- financial_education: Financial advice and education
- get_weather: Current weather for any location
- get_datetime: Current date and time
- calculator: Math operations and percentages
- web_search: Search the web for current information
- direct_llm: Answer using general knowledge

YOUR TASK: Generate a plan as JSON array of steps.

STRICT JSON FORMAT (no markdown, no explanation):
{{
  "plan": [
    {{
      "tool": "tool_name",
      "args": {{"key": "value"}}
    }}
  ]
}}

MAPPING RULES:
- Intent "generative" → use "direct_llm" with {{"query": "user question"}}
- Intent "document_rag" → use "rag_subgraph" with {{"query": "user question"}}
- Intent "financial_guidance" → use "financial_education" with {{"input": "user question"}}
- Intent "real_time_tool":
  * Weather → "get_weather" with {{"input": "city name"}}
  * Date/time → "get_datetime" with {{"input": ""}}
  * Math → "calculator" with {{"input": "expression"}}
- Intent "web_search" → use "web_search" with {{"input": "search query"}}

IMPORTANT:
- Output ONLY the JSON object
- No markdown code blocks
- No explanations
- Tool names must match exactly
"""

    user_prompt = f"""Intent: {intent}
Query: {query}

Generate the plan JSON:"""

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        plan_text = response.content.strip()
        
        # Remove markdown code blocks if present
        plan_text = plan_text.replace("```json", "").replace("```", "").strip()
        
        logger.info(f"[PLANNING] Raw response: {plan_text[:200]}")

        # Parse JSON
        parsed = json.loads(plan_text)
        plan = parsed.get("plan", [])

        if not plan:
            logger.warning("[PLANNING] Empty plan, using fallback")
            plan = _get_fallback_plan(intent, query)

        logger.info(f"[PLANNING] Generated {len(plan)} steps")
        
        return {
            "plan": plan,
            "current_step": 0,
            "tool_results": {},
        }

    except json.JSONDecodeError as e:
        logger.error(f"[PLANNING] JSON parse error: {e}")
        logger.error(f"[PLANNING] Response was: {plan_text[:500]}")
        
        # Use fallback
        plan = _get_fallback_plan(intent, query)
        return {
            "plan": plan,
            "current_step": 0,
            "tool_results": {},
        }

    except Exception as e:
        logger.exception(f"[PLANNING] Unexpected error: {e}")
        
        # Use fallback
        plan = _get_fallback_plan(intent, query)
        return {
            "plan": plan,
            "current_step": 0,
            "tool_results": {},
        }

# ───────────────────────────────────────────────
# 3️⃣ FALLBACK NODE
# ───────────────────────────────────────────────


def _get_fallback_plan(intent: str, query: str) -> list:
    """
    Generate a deterministic fallback plan when LLM planning fails.
    """
    
    logger.info(f"[FALLBACK] Creating plan for intent={intent}")
    
    if intent == "document_rag":
        return [{
            "tool": "rag_subgraph",
            "args": {"query": query}
        }]
    
    elif intent == "financial_guidance":
        return [{
            "tool": "financial_education",
            "args": {"input": query}
        }]
    
    elif intent == "real_time_tool":
        # Detect which tool is needed
        query_lower = query.lower()
        
        if any(word in query_lower for word in ["weather", "temperature", "rain", "sunny"]):
            # Extract location (simple heuristic)
            import re
            match = re.search(r'(?:in|of|for)\s+([A-Za-z\s]+?)(?:\s|$|\?)', query)
            location = match.group(1).strip() if match else "London"
            
            return [{
                "tool": "get_weather",
                "args": {"input": location}
            }]
        
        elif any(word in query_lower for word in ["time", "date", "day", "today"]):
            return [{
                "tool": "get_datetime",
                "args": {"input": ""}
            }]
        
        elif any(word in query_lower for word in ["calculate", "+", "-", "*", "/", "%"]):
            # Extract math expression
            import re
            expr = re.search(r'[\d\s+\-*/%()\.]+', query)
            expression = expr.group(0).strip() if expr else query
            
            return [{
                "tool": "calculator",
                "args": {"input": expression}
            }]
        
        else:
            # Default to direct LLM
            return [{
                "tool": "direct_llm",
                "args": {"query": query}
            }]
    
    elif intent == "web_search":
        return [{
            "tool": "web_search",
            "args": {"input": query}
        }]
    
    else:  # generative or unknown
        return [{
            "tool": "direct_llm",
            "args": {"query": query}
        }]

# ───────────────────────────────────────────────
# 4 TOOL EXECUTION NODE
# ───────────────────────────────────────────────

def tool_node(state: ChatState) -> dict:
    """
    Execute ONE step of the plan with proper error handling.
    """
    if state["cancel_token"].is_cancelled():
        return {
            "final_response": "⛔ Cancelled",
        }
    step = state["current_step"]
    plan = state["plan"]

    logger.info(f"[TOOL] Executing step {step + 1}/{len(plan)}")

    if step >= len(plan):
        logger.warning("[TOOL] No more steps to execute")
        return {}

    task = plan[step]
    tool_name = task["tool"]
    args = task["args"]

    logger.info(f"[TOOL] Running: {tool_name} with args={args}")

    
    start_time = perf_counter()
    duration_ms = round((perf_counter() - start_time) * 1000, 2)
    success = True
    error_msg = None

    try:
        # ── RAG Subgraph ────────────────────────────
        if tool_name == "rag_subgraph":
            from app.agents.rag_subgraph import rag_subgraph
            from app.agents.state import RAGState
            
            rag_state = RAGState(
                thread_id=state.get("thread_id", "unknown"),
                query=args["query"],
                original_query=state["original_query"],
                retrieved_docs=None,
                context=None,
                answer=None,
                is_grounded=None,
                retry_count=0,
                max_retries=settings.MAX_RAG_RETRIES,
                final_answer=None,
            )

            result = rag_subgraph.invoke(rag_state)
            output = result.get("final_answer", "No answer found.")
            logger.info(f"[TOOL] RAG result: {output[:100]}...")

        # ── Direct LLM (Generative) ─────────────────
        elif tool_name == "direct_llm":
            response = llm.invoke([
                SystemMessage(content="You are a helpful AI assistant."),
                HumanMessage(content=args["query"])
            ])
            output = response.content
            logger.info(f"[TOOL] LLM result: {output[:100]}...")

        # ── Standard Tools ──────────────────────────
        else:
            tool = TOOLS_REGISTRY.get(tool_name)
            if not tool:
                output = f"❌ Error: Tool '{tool_name}' not found. Available tools: {list(TOOLS_REGISTRY.keys())}"
                logger.error(f"[TOOL] Tool not found: {tool_name}")
            else:
                output = tool.invoke(args)
                logger.info(f"[TOOL] Tool result: {output[:100]}...")

    except Exception as e:
        logger.exception(f"[TOOL] Error executing {tool_name}")
        output = f"❌ Error executing {tool_name}: {str(e)}"
        success = False
        error_msg = str(e)

    duration_ms = round((perf_counter() - start_time) * 1000, 2)

    metric = {
        "step": step,
        "tool": tool_name,
        "duration_ms": duration_ms,
        "success": success,
        "error": error_msg,
        "args": args,
    }


    state["tool_results"][step] = output
    state.setdefault("tool_metrics", []).append(metric)

    return {
        "tool_results": state["tool_results"],
        "tool_metrics": state["tool_metrics"],
        "current_step": step + 1,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def observe_node(state: ChatState) -> dict:
    """
    🧠 OBSERVE & DECIDE - This is what makes it a real agent.
    
    After each tool execution, this node:
    1. Observes the result
    2. Decides what to do next
    3. Sets control flags
    
    Flow decisions:
    - Tool failed? → Replan
    - Plan complete? → Finish
    - Plan in progress? → Continue
    - Too many iterations? → Force exit
    """
    
    logger.info("[OBSERVE] Analyzing tool execution...")
    
    step = state["current_step"]
    plan = state["plan"]
    metrics = state.get("tool_metrics", [])
    iteration_count = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 10)
    
    # Get last execution metric
    last_metric = metrics[-1] if metrics else None
    
    # ───────────────────────────────────────────────────────────────
    # DECISION 1: Safety check (prevent infinite loops)
    # ───────────────────────────────────────────────────────────────
    
    if iteration_count >= max_iterations:
        logger.warning(f"[OBSERVE] Max iterations ({max_iterations}) reached. Forcing exit.")
        return {
            "should_continue": False,
            "should_replan": False,
            "final_response": (
                "I've reached the maximum number of steps for this task. "
                "Let me provide what I've found so far."
            )
        }
    
    # ───────────────────────────────────────────────────────────────
    # DECISION 2: Tool failure → Replan
    # ───────────────────────────────────────────────────────────────
    
    if last_metric and not last_metric.get("success", True):
        error_msg = last_metric.get("error", "Unknown error")
        logger.warning(f"[OBSERVE] Tool failed: {error_msg}")
        
        # Check if it's a recoverable error
        if _is_recoverable_error(error_msg):
            logger.info("[OBSERVE] Error is recoverable. Triggering replan.")
            return {
                "should_continue": False,
                "should_replan": True,
            }
        else:
            # Unrecoverable error → exit with error
            logger.error("[OBSERVE] Unrecoverable error. Exiting.")
            return {
                "should_continue": False,
                "should_replan": False,
            }
    
    # ───────────────────────────────────────────────────────────────
    # DECISION 3: Check if plan is complete
    # ───────────────────────────────────────────────────────────────
    
    if step >= len(plan):
        logger.info("[OBSERVE] All planned steps completed. Moving to final.")
        return {
            "should_continue": False,
            "should_replan": False,
        }
    
    # ───────────────────────────────────────────────────────────────
    # DECISION 4: Check if result indicates we should stop early
    # ───────────────────────────────────────────────────────────────
    
    last_result = state["tool_results"].get(step - 1) if step > 0 else None
    
    if last_result and _should_stop_early(last_result, state):
        logger.info("[OBSERVE] Tool result indicates early completion.")
        return {
            "should_continue": False,
            "should_replan": False,
        }
    
    # ───────────────────────────────────────────────────────────────
    # DECISION 5: Continue with plan
    # ───────────────────────────────────────────────────────────────
    
    logger.info(f"[OBSERVE] Continuing plan (step {step + 1}/{len(plan)})")
    return {
        "should_continue": True,
        "should_replan": False,
    }


def _is_recoverable_error(error_msg: str) -> bool:
    """
    Determine if an error can be recovered via replanning.
    
    Recoverable:
    - Missing parameters
    - Invalid input format
    - Timeout (can retry)
    
    Unrecoverable:
    - Permission errors
    - API key invalid
    - Service completely down
    """
    recoverable_patterns = [
        "missing",
        "invalid input",
        "timeout",
        "not found",
        "empty result",
    ]
    
    error_lower = error_msg.lower()
    return any(pattern in error_lower for pattern in recoverable_patterns)


def _should_stop_early(result: str, state: ChatState) -> bool:
    """
    Check if tool result indicates we can skip remaining steps.
    
    Examples:
    - RAG says "I don't have that information" → no point continuing
    - Web search found definitive answer → no need for backup tools
    """
    
    # Check for explicit "not found" patterns
    not_found_patterns = [
        "don't have enough information",
        "couldn't find",
        "no information available",
        "not in the documents",
    ]
    
    result_lower = result.lower()
    
    # If RAG/search says "not found", stop early
    if any(pattern in result_lower for pattern in not_found_patterns):
        # But only if this was the primary tool
        if state["current_step"] <= 1:
            return True
    
    return False



# ───────────────────────────────────────────────
# 4️⃣ FINAL RESPONSE NODE
# ───────────────────────────────────────────────

def final_node(state: ChatState) -> dict:
    """
    Universal synthesis layer - ALL tool outputs go through LLM.
    
    Flow:
    1. Get tool results
    2. Pass to LLM for synthesis
    3. LLM formats response naturally
    
    Benefits:
    - Consistent response style
    - Contextual answers
    - Error handling
    - Multi-tool combination
    """

    logger.info("[FINAL] Generating final response")

    # ───────────────────────────────────────────────────────────────
    # 1. CHECK IF TOOLS EXECUTED
    # ───────────────────────────────────────────────────────────────

    if not state.get("tool_results"):
        msg = "I couldn't process your request. No tools were executed."
        logger.warning("[FINAL] No tool results found")
        return {
            "messages": [AIMessage(content=msg)],
            "final_response": msg
        }

    # ───────────────────────────────────────────────────────────────
    # 2. COLLECT ALL TOOL RESULTS
    # ───────────────────────────────────────────────────────────────

    user_query = state["original_query"]
    intent = state.get("intent", "unknown")
    plan = state.get("plan", [])
    
    # Build context from all executed tools
    tool_context = []
    
    for step_idx, result in state["tool_results"].items():
        tool_name = plan[step_idx]["tool"] if step_idx < len(plan) else "unknown"
        tool_context.append(f"Tool: {tool_name}\nOutput: {result}")
    
    combined_context = "\n\n".join(tool_context)
    
    logger.info(f"[FINAL] Synthesizing {len(state['tool_results'])} tool results")
    logger.info(f"[FINAL] Intent: {intent}, Tools used: {[plan[i]['tool'] for i in state['tool_results'].keys()]}")

    # ───────────────────────────────────────────────────────────────
    # 3. UNIVERSAL SYNTHESIS PROMPT
    # ───────────────────────────────────────────────────────────────

    synthesis_prompt = f"""You are a helpful AI assistant synthesizing tool results into a natural response.

USER'S ORIGINAL QUESTION:
{user_query}

INTENT: {intent}

TOOL RESULTS:
{combined_context}

YOUR TASK:
Convert the tool output(s) into a clear, natural, conversational response that directly answers the user's question.

GUIDELINES BY INTENT:

🔍 **web_search**:
- Extract the DIRECT ANSWER from search results
- Provide 2-3 sentence summary
- Cite sources at the end (e.g., "According to [source]...")
- DON'T just list links
- Example: "Narendra Modi is the current Prime Minister of India, serving since 2014. He was sworn in for his third term on June 9, 2024. (Source: pmindia.gov.in)"

🌤️ **weather (get_weather)**:
- Keep the emoji formatting
- Add conversational context
- Example: "The weather in Tokyo is currently 8°C with clear skies. It feels like 5°C with moderate winds."

📅 **datetime (get_datetime)**:
- Convert to natural language
- Example: "Today is Friday, January 17, 2025. The current time is 2:30 PM."

🧮 **calculator**:
- Keep the calculation visible
- Add brief explanation if helpful
- Example: "25% of 500 = 125. That means a quarter of 500 is 125."

💰 **financial_education**:
- Keep the educational content
- Ensure disclaimers are preserved
- Make it conversational and helpful

📚 **rag_subgraph (documents)**:
- If answer found: Present it naturally with source citation
- If not found: Be honest about limitations
- Example: "According to your document 'report.pdf', the quarterly revenue was $2.3M..."

🤖 **direct_llm**:
- Use the response as-is (already synthesized)

⚠️ **ERROR HANDLING**:
- If tool returned an error (starts with ❌), explain what went wrong
- Suggest alternatives
- Stay helpful and friendly

IMPORTANT:
- Be conversational and natural
- Directly answer the question
- Don't mention "tool outputs" or "synthesis" to the user
- Keep formatting (emojis, bullet points) if it improves clarity
- For errors, be empathetic and helpful

Now synthesize the response:"""

    # ───────────────────────────────────────────────────────────────
    # 4. LLM SYNTHESIS
    # ───────────────────────────────────────────────────────────────

    try:
        response = llm.invoke([
            SystemMessage(content=synthesis_prompt)
        ])
        
        final_output = response.content.strip()
        
        logger.info(f"[FINAL] ✅ Synthesized response ({len(final_output)} chars)")
        
    except Exception as e:
        logger.error(f"[FINAL] ❌ Synthesis failed: {e}")
        
        # Fallback: Return last tool result as-is
        last_step = max(state["tool_results"].keys())
        final_output = state["tool_results"][last_step]
        
        logger.warning("[FINAL] Using raw tool output as fallback")

    # ───────────────────────────────────────────────────────────────
    # 5. RETURN FINAL RESPONSE
    # ───────────────────────────────────────────────────────────────

    return {
        "messages": [AIMessage(content=final_output)],
        "final_response": final_output
    }

def final_node_with_metadata(state: ChatState) -> dict:
    """
    Alternative version that includes execution metadata.
    Useful for debugging and user transparency.
    """
    
    # ... (same synthesis logic as above) ...
    
    final_output = "..."  # Result from synthesis
    
    # Optional: Add metadata footer in debug mode
    if settings.DEBUG:
        tools_used = [state["plan"][i]["tool"] for i in state["tool_results"].keys()]
        metadata = f"\n\n---\n🔧 Tools used: {', '.join(tools_used)}\n⚡ Intent: {state.get('intent')}"
        final_output += metadata
    
    return {
        "messages": [AIMessage(content=final_output)],
        "final_response": final_output,
        "metadata": {
            "tools_used": [state["plan"][i]["tool"] for i in state["tool_results"].keys()],
            "intent": state.get("intent"),
            "num_steps": len(state["tool_results"])
        }
    }
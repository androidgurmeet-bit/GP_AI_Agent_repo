import re
from app.calculator import calculator_tool
from app.llm import ask_llm
from app.rag import rag_tool


class Agent:
    """Base interface for a named agent."""

    name = "agent"

    def can_handle(self, query: str) -> bool:
        raise NotImplementedError

    def run(self, query: str) -> str:
        raise NotImplementedError


class CalculatorAgent(Agent):
    name = "calculator"

    def can_handle(self, query: str) -> bool:
        return any(op in query for op in ["+", "-", "*", "/"]) and not query.lower().strip().startswith("what")

    def run(self, query: str) -> str:
        return calculator_tool(query)


class RAGAgent(Agent):
    name = "rag"

    def __init__(self, model, index, chunks, memory):
        self.model = model
        self.index = index
        self.chunks = chunks
        self.memory = memory

    def can_handle(self, query: str) -> bool:
        return True

    def run(self, query: str) -> str:
        return rag_tool(query, self.model, self.index, self.chunks, ask_llm, self.memory)


class ReActAgent(Agent):
    name = "react"

    def __init__(self, model, index, chunks, memory):
        self.model = model
        self.index = index
        self.chunks = chunks
        self.memory = memory

    def can_handle(self, query: str) -> bool:
        return True

    def run(self, query: str) -> str:
        return self._run_react(query)

    def _run_react(self, query: str) -> str:
        transcript = []
        for step in range(4):
            prompt = self._build_prompt(query, transcript)
            response = ask_llm(prompt)
            action, action_input, final_answer = self._parse_react_response(response)

            if final_answer is not None:
                return final_answer.strip()

            if action is None or action_input is None:
                return "Failed to parse ReAct action from model output."

            observation = self._execute_tool(action, action_input)
            transcript.append({
                "thought": response,
                "action": action,
                "action_input": action_input,
                "observation": observation,
            })

        return "Reached maximum ReAct reasoning steps without a final answer."

    def _build_prompt(self, query: str, transcript: list) -> str:
        tool_docs = (
            "Calculator: use this tool for arithmetic expressions."
            "\nRAG: use this tool to answer from the loaded document context."
        )

        history_text = ""
        for turn in transcript:
            history_text += (
                f"Thought: {turn['thought']}\n"
                f"Action: {turn['action']}\n"
                f"Action_Input: {turn['action_input']}\n"
                f"Observation: {turn['observation']}\n\n"
            )

        return f"""
You are a ReAct agent with access to two tools.

Tools:
{tool_docs}

When you decide, respond using exactly one of the following patterns:
- ACTION: <tool name>\nACTION_INPUT: <input for the tool>
- FINAL_ANSWER: <final answer>

{history_text}
Question: {query}
""".strip()

    def _parse_react_response(self, text: str):
        final_match = re.search(r"FINAL_ANSWER\s*:\s*(.*)", text, re.I | re.S)
        if final_match:
            return None, None, final_match.group(1).strip()

        action_match = re.search(r"ACTION\s*:\s*(.+)", text, re.I)
        input_match = re.search(r"ACTION_INPUT\s*:\s*([\s\S]+)", text, re.I)

        if not action_match or not input_match:
            return None, None, None

        action = action_match.group(1).strip()
        action_input = input_match.group(1).strip()
        return action, action_input, None

    def _execute_tool(self, action: str, action_input: str) -> str:
        name = action.strip().lower()
        if name == "calculator":
            return calculator_tool(action_input)
        if name == "rag":
            return rag_tool(action_input, self.model, self.index, self.chunks, ask_llm, self.memory)
        return f"Unknown tool: {action}"


class MultiAgent:
    def __init__(self, agents):
        self.agents = agents

    def dispatch(self, query: str) -> str:
        for agent in self.agents:
            if agent.can_handle(query):
                print(f"Routing to: {agent.name}")
                return agent.run(query)
        return "I don't know how to handle that query."

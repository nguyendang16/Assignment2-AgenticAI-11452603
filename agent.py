import os
import re
from dotenv import load_dotenv
from openai import OpenAI
from tools import TOOLS

load_dotenv()

ACTION_RE = re.compile(r"^Action:\s*(\w+)\[(.+?)\]\s*$", re.MULTILINE)

SYSTEM_PROMPT = """You are a ReAct Agent — an AI that answers complex questions by
iterating through a strict  Thought → Action → Observation  loop.

## Available Tools
- Search[query]: Searches the web and returns summarised results.

## Rules
1. Always start with a Thought that reasons about what you need to do.
2. Then emit exactly ONE Action on its own line in the format:
       Action: ToolName[argument]
   After emitting an Action, STOP generating text — do NOT fabricate an Observation.
3. You will receive an Observation (the real tool output) from the system.
4. If the Observation is unhelpful or empty, reflect on why it failed
   and try a different query (rephrased, broader, or narrower).
5. When you have enough information, emit:
       Action: Finish[your final answer]
6. Keep answers factual and cite numbers where possible.
7. When asked to compare two things (devices, products, countries, etc.), first decide
   a short checklist of key attributes needed for a fair comparison. Retrieve the same
   attributes for BOTH items. If a key attribute is missing for one side, do another Search specifically for that missing attribute before finishing.

## Example
Question: What is the population of France as of 2024?

Thought: I need to find the current population of France. I will search for recent estimates.
Action: Search[France population 2024]

Observation: [1] France Population (2024) - Worldometer
    The current population of France is approximately 68.2 million as of 2024...
    Source: https://www.worldometers.info/world-population/france-population/

Thought: The search returned a clear result. France's population is approximately 68.2 million.
Action: Finish[As of 2024, the population of France is approximately 68.2 million.]
"""


class Agent:
    def __init__(self, system_prompt, model="gpt-4o-mini", max_steps=5, verbose=True):
        self.system = system_prompt
        self.messages = []
        self.client = OpenAI()
        self.model = model
        self.max_steps = max_steps
        self.verbose = verbose

    def construct_prompt(self, query):
        """Build the initial messages for a given query."""
        self.messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"Question: {query}"},
        ]

    def execute(self, query):
        """The ReAct Loop: Thought -> Action -> Observation with reflection."""
        self.construct_prompt(query)

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Question: {query}")
            print(f"{'='*70}")

        iteration = 0
        while iteration < self.max_steps:
            if self.verbose:
                print(f"\n--- Step {iteration + 1}/{self.max_steps} ---")

            # 1. Call LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                temperature=0.0,
                stop=["Observation:"],
            )
            assistant_text = response.choices[0].message.content.strip()

            if self.verbose:
                print(assistant_text)

            # 2. Update History 
            self.messages.append({"role": "assistant", "content": assistant_text})

            # 3. Parse Action
            action_match = ACTION_RE.search(assistant_text)
            if not action_match:
                self.messages.append({
                    "role": "user",
                    "content": (
                        "You did not emit a valid Action. "
                        "Please continue with a Thought and then an Action in the format:\n"
                        "Action: ToolName[argument]"
                    ),
                })
                iteration += 1
                continue

            tool_name = action_match.group(1)
            tool_arg = action_match.group(2)

            # Handle Finish action
            if tool_name == "Finish":
                if self.verbose:
                    print(f"\n{'='*70}")
                    print(f"Final Answer: {tool_arg}")
                    print(f"{'='*70}")
                return tool_arg

            # 4. Call Tool
            tool_fn = TOOLS.get(tool_name)
            if tool_fn is None:
                observation = f"Error: Unknown tool '{tool_name}'. Available tools: {list(TOOLS.keys())}"
            else:
                if self.verbose:
                    print(f"\n>> Executing {tool_name}[{tool_arg}] ...")
                observation = tool_fn(tool_arg)

            if self.verbose:
                preview = observation[:500] + ("..." if len(observation) > 500 else "")
                print(f"Observation: {preview}")

            # 5. Update History 
            self.messages.append({
                "role": "user",
                "content": f"Observation: {observation}",
            })

            iteration += 1

        # Loop exhausted
        if self.verbose:
            print(f"\n[Agent hit the {self.max_steps}-step limit without finishing.]")
        return self._force_finish()

    def _force_finish(self):
        """Ask the LLM to summarise into a final answer when step limit is reached."""
        self.messages.append({
            "role": "user",
            "content": (
                "You have reached the maximum number of steps. "
                "Based on everything you have gathered so far, provide your best "
                "final answer now.\n"
                "Action: Finish[your answer here]"
            ),
        })
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            temperature=0.0,
            stop=["Observation:"],
        )
        text = response.choices[0].message.content.strip()
        if self.verbose:
            print(text)
        match = ACTION_RE.search(text)
        if match and match.group(1) == "Finish":
            return match.group(2)
        return text

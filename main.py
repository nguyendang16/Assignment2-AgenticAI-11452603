from agent import Agent, SYSTEM_PROMPT


def main():
    agent = Agent(system_prompt=SYSTEM_PROMPT, max_steps=5, verbose=True)

    tasks = [
        {
            "label": "Task 1 — Planning & Quantitative Reasoning",
            "question": (
                "What fraction of Japan's population is Taiwan's population as of 2025?"
            ),
        },
        {
            "label": "Task 2 — Technical Specificity",
            "question": (
                "Compare the main display specs of iPhone 15 and Samsung S24."
            ),
        },
        {
            "label": "Task 3 — Resilience & Reflection Test",
            "question": (
                "Who is the CEO of the startup 'Morphic' AI search?"
            ),
        },
    ]

    results = {}

    for task in tasks:
        print(f"\n{'#'*70}")
        print(f"# {task['label']}")
        print(f"{'#'*70}")
        answer = agent.execute(task["question"])
        results[task["label"]] = answer

    # Summary 
    print(f"\n\n{'='*70}")
    print("SUMMARY OF RESULTS")
    print(f"{'='*70}")
    for label, answer in results.items():
        print(f"\n>> {label}")
        print(f"   {answer}")


if __name__ == "__main__":
    main()

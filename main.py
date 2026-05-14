import sys
from agent import run_agent


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print("\nSearching and summarizing news...\n")
        print(run_agent(query))
    else:
        print("News Agent")
        print("Example: \"Tell me the top news for Canada in the last 7 days\"")
        print("Type 'quit' to exit\n")
        while True:
            query = input("Query: ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            if query:
                print("\nSearching and summarizing news...\n")
                print(run_agent(query))
                print("\n" + "─" * 60 + "\n")


if __name__ == "__main__":
    main()

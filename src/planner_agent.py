"""
Top-level entrypoint module for the Planner Agent.
Allows running via: python -m src.planner_agent --contract ...
"""
import sys
from src.planner.planner_agent import main

if __name__ == "__main__":
    sys.exit(main())

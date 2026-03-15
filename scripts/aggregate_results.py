
import sys
import os

# Ensure the src module is found
sys.path.insert(0, os.getcwd())

from src.results_aggregator import main

if __name__ == "__main__":
    main()

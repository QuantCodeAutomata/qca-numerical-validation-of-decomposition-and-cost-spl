"""Root conftest.py — makes the project root available on sys.path."""
import sys
import os

# Ensure the repository root is importable so 'from src.X import ...' works
# from both pytest and direct `python exp/exp_N.py` invocations.
sys.path.insert(0, os.path.dirname(__file__))

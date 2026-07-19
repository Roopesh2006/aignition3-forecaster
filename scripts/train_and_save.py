"""
Convenience wrapper — train and save model from project root.

Usage:
    python scripts/train_and_save.py
    python scripts/train_and_save.py --data-dir ./data --model-out ./pickle/model.pkl
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import main

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-command reproducible entry point:
Data loading -> EDA summary -> Feature Engineering -> 5-Fold StratifiedKFold Training -> OOF & Submission Generation -> Verification.
"""
import subprocess
import sys


def main():
    print("=== Running Full Reproducible Earthquake Damage Prediction Pipeline ===")
    ret = subprocess.call([sys.executable, "train.py"])
    if ret != 0:
        sys.exit(ret)
    print("=== Running Ensemble Weight Optimization & Error Analysis ===")
    ret_eval = subprocess.call([sys.executable, "evaluate_and_analyze.py"])
    if ret_eval != 0:
        sys.exit(ret_eval)
    print("=== Verifying OOF and Submission with check_submission.py ===")
    ret_chk = subprocess.call([sys.executable, "check_submission.py"])
    sys.exit(ret_chk)


if __name__ == "__main__":
    main()

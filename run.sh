#!/usr/bin/env bash
# Pokretanje na macOS/Linux jednom komandom:  bash run.sh
# Kreira .venv (ako ne postoji), instalira zavisnosti i pokreće aplikaciju.
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r requirements.txt
if [ ! -f "results/e1_poredjenje_strategija.csv" ]; then
  python -m experiments.run_experiments
fi
streamlit run app.py

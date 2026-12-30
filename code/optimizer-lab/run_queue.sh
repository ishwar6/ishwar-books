#!/bin/sh
# Run training commands one after another (never in parallel: timing would be contaminated).
# Usage: ./run_queue.sh "<train.py args>" "<train.py args>" ...
for args in "$@"; do
  name=$(echo "$args" | sed -n 's/.*--name \([^ ]*\).*/\1/p')
  mkdir -p "runs/$name"
  .venv/bin/python -u train.py $args > "runs/$name/stdout.txt" 2>&1
  echo "$(date +%H:%M:%S) finished $name: $(grep -o '"final_val_loss": [0-9.a-zA-Z]*' runs/$name/summary.json 2>/dev/null)"
done

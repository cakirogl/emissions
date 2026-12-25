#!/bin/bash
# Usage: run.sh DATA_DIR AA_DIR CEMS.csv.gz OUT_DIR [--open-holdout]   (DATA_DIR holds the Envirofacts tables as pickles)
set -e; H=$(dirname "$(readlink -f "$0")"); D=$1; A=$2; C=$3; O=$4; X=$5; mkdir -p "$O"
python3 -W ignore "$H/tier12.py" "$D" "$O/tier12.pkl" > "$O/tier12.log" & p1=$!
python3 -W ignore "$H/tier34.py" "$D" "$O/tier34.pkl" "$A" $X > "$O/tier34.log" & p2=$!
python3 -W ignore "$H/engine.py" "$D" "$O/engine.pkl" $X
python3 -W ignore "$H/heatcheck.py" "$D" "$O/engine.pkl" "$O/heat.pkl" "$C" $X > "$O/heat.log"
wait $p1; wait $p2
python3 "$H/findings.py" "$O/engine.pkl" "$O/heat.pkl" "$O/findings.pkl" "$O/tier12.pkl" "$O/tier34.pkl"

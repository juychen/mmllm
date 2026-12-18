#!/bin/bash
set -u
cd /home/junyichen/code/mmllm
PY=/home/junyichen/anaconda3/envs/evo2/bin/python
$PY -u fig4_screen_m.py deliverables/fig4_pool6_5mc_pilot --per-class 32 --background 32 --seed 20261214
echo "EXIT=$?"

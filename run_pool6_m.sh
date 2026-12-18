#!/bin/bash
set -u
cd /home/junyichen/code/mmllm
PY=/home/junyichen/anaconda3/envs/evo2/bin/python
$PY -u fig4_pool6_m.py deliverables/fig4_pool6_5mc_pilot --device cuda:0
echo "EXIT=$?"

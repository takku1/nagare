#!/bin/sh
# Dev sweep 1 (seeds 100-102): kill criteria 1-2 and retention. [DEV]
cd "$(dirname "$0")/.."
py experiments/dev.py --arms A0,A1,A2,A3s --tasks bg8 --steps 1500 --out dev1 > results/logs/dev1_bind.log 2>&1
py experiments/dev.py --arms A2,A3s,A3h,A3s_perturb --tasks distract16 --steps 1500 --out dev1 > results/logs/dev1_distract.log 2>&1
py experiments/dev.py --arms A2,A3s --tasks recall120to240,chain4 --steps 1500 --out dev1 > results/logs/dev1_hold.log 2>&1

#!/bin/sh
# Sprint 1 (dev seeds 100-102): reproduction check, matched baselines, capacity transfer. [DEV]
cd "$(dirname "$0")/.."
py experiments/dev.py --arms A2 --tasks bg8 --seeds 100 --out sprint1_repro > results/logs/s1_repro.log 2>&1
py experiments/dev.py --arms GRU,GDN,A0@576 --tasks bg8 --out sprint1 > results/logs/s1_bg8.log 2>&1
py experiments/dev.py --arms A0,A1,A2,A3s,GRU,GDN,A0@576 --tasks bgcap --out sprint1 > results/logs/s1_cap.log 2>&1
py experiments/dev.py --arms GRU,GDN,A0@576 --tasks distract16 --out sprint1 > results/logs/s1_distract.log 2>&1

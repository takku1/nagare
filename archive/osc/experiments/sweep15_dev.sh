#!/usr/bin/env bash
# Rev15 development sweep (dev seeds 100-102 only). One thread per job; resumable by row key. See rev15 §21.3.
cd "$(dirname "$0")/.."
R="py -W ignore experiments/run15.py --threads 1"
L=results/logs15
for s in 100 101 102; do
  $R --kinds GX15,GX15s,GX15r --tasks role,kk,compose2,chain4,chain8 --seeds $s --out dev15_gate >> $L/gate_$s.log 2>&1 &
  $R --kinds GX15,GX15s,GX15r --tasks distract16,distract64 --seeds $s --out dev15_gate2 >> $L/gate2_$s.log 2>&1 &
  $R --kinds GX15,BIL15 --tasks bg4,compose2,role --seeds $s --lrs 0.001,0.003,0.01 --out dev15_ctl_a >> $L/ctla1_$s.log 2>&1 &
  $R --kinds FHRR15,RBIL15 --tasks bg4,compose2,role --seeds $s --lrs 0.001,0.003,0.01 --out dev15_ctl_a >> $L/ctla2_$s.log 2>&1 &
  $R --kinds BGRU15,TF15,GRU,MulGRU --tasks bg4,compose2,role --seeds $s --lrs 0.001,0.003,0.01 --out dev15_ctl_b >> $L/ctlb_$s.log 2>&1 &
  $R --kinds GX15nc,GX15fz,GX15w0,GX15nq --tasks bg4,compose2,role --seeds $s --out dev15_abl >> $L/abl_$s.log 2>&1 &
  $R --kinds GX15,GX15s --tasks tp_heldout,chain12to4,pipeline40,recall120to240 --seeds $s --out dev15_gen >> $L/gen_$s.log 2>&1 &
  $R --kinds GX15,GX15s --tasks multi:core6 --seeds $s --steps 3000 --out dev15_multi >> $L/multi1_$s.log 2>&1 &
  $R --kinds BIL15,TF15 --tasks multi:core6 --seeds $s --steps 3000 --out dev15_multi >> $L/multi2_$s.log 2>&1 &
done
for N in 8 16 32 64; do
  $R --kinds GX15,BIL15,RBIL15 --tasks bg2,bg4,bg6,bg8 --seeds 100 --size $N --out dev15_cap >> $L/cap_$N.log 2>&1 &
done
wait
echo ALL DONE

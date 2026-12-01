@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
set PY=C:\Users\usuario\anaconda3\envs\generative\python.exe
set W=baselines\B14A_tfpnp_learned_cross_L.py
set CK=runs\baselines\B14A_tfpnp_learned_L4\checkpoint.pt
set OUT=runs\baselines\B14A_tfpnp_L4train_L1eval
echo START L2 %time%
%PY% %W% --train-num-masks 4 --adapt tile -- --num-masks 2 --eval-only --max-samples 500 --checkpoint %CK% --no-eval-stop --snr-db 30 --save-dir %OUT%\tile_ffhq_uniform_30dB_L2_nostop > %OUT%\tile_ffhq_uniform_30dB_L2_nostop.log 2>&1
echo END L2 exit=%errorlevel% %time%
echo START L4 %time%
%PY% %W% --train-num-masks 4 --adapt tile -- --num-masks 4 --eval-only --max-samples 500 --checkpoint %CK% --no-eval-stop --snr-db 30 --save-dir %OUT%\tile_ffhq_uniform_30dB_L4_nostop > %OUT%\tile_ffhq_uniform_30dB_L4_nostop.log 2>&1
echo END L4 exit=%errorlevel% %time%
echo ALL DONE

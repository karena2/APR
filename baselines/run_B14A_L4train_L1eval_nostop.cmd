@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
set PY=C:\Users\usuario\anaconda3\envs\generative\python.exe
set W=baselines\B14A_tfpnp_learned_cross_L.py
set CK=runs\baselines\B14A_tfpnp_learned_L4\checkpoint.pt
set OUT=runs\baselines\B14A_tfpnp_L4train_L1eval
set COMMON=--num-masks 1 --eval-only --max-samples 500 --checkpoint %CK% --no-eval-stop

call :run ffhq_uniform_25dB_nostop  --snr-db 25
call :run ffhq_binary_30dB_nostop   --snr-db 30 --mask-design binary_j
call :run ffhq_gaussian_30dB_nostop --snr-db 30 --mask-design gaussian
call :run bsds_uniform_30dB_nostop  --snr-db 30 --data-dir data/BSDS500
call :run ffhq_uniform_20dB_nostop  --snr-db 20
echo ALL DONE
exit /b 0

:run
set NAME=%1
shift
set EXTRA=
:collect
if "%~1"=="" goto go
set EXTRA=%EXTRA% %1
shift
goto collect
:go
if exist %OUT%\tile_%NAME%\per_sample.csv (
  echo SKIP tile_%NAME%
  exit /b 0
)
echo START tile_%NAME% %time%
%PY% %W% --train-num-masks 4 --adapt tile -- %COMMON% %EXTRA% --save-dir %OUT%\tile_%NAME% > %OUT%\tile_%NAME%.log 2>&1
echo END tile_%NAME% exit=%errorlevel% %time%
exit /b 0

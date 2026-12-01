@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
set PY=C:\Users\usuario\anaconda3\envs\generative\python.exe
set W=baselines\B14A_tfpnp_learned_cross_L.py
set CK=runs\baselines\B14A_tfpnp_learned_L4\checkpoint.pt
set OUT=runs\baselines\B14A_tfpnp_L4train_L1eval
set COMMON=--num-masks 1 --eval-only --max-samples 500 --checkpoint %CK%
if not exist %OUT% mkdir %OUT%

call :run tile ffhq_uniform_30dB  --snr-db 30
call :run tile ffhq_uniform_25dB  --snr-db 25
call :run tile ffhq_binary_30dB   --snr-db 30 --mask-design binary_j
call :run tile ffhq_gaussian_30dB --snr-db 30 --mask-design gaussian
call :run tile bsds_uniform_30dB  --snr-db 30 --data-dir data/BSDS500
call :run tile ffhq_uniform_20dB  --snr-db 20
call :run tile ffhq_uniform_30dB_nostop --snr-db 30 --no-eval-stop
call :run zero ffhq_uniform_30dB  --snr-db 30
call :run zero ffhq_uniform_30dB_nostop --snr-db 30 --no-eval-stop
echo ALL DONE
exit /b 0

:run
set ADAPT=%1
set NAME=%2
shift
shift
set EXTRA=
:collect
if "%~1"=="" goto go
set EXTRA=%EXTRA% %1
shift
goto collect
:go
if exist %OUT%\%ADAPT%_%NAME%\per_sample.csv (
  echo SKIP %ADAPT%_%NAME%
  exit /b 0
)
echo START %ADAPT%_%NAME% %date% %time%
%PY% %W% --train-num-masks 4 --adapt %ADAPT% -- %COMMON% %EXTRA% --save-dir %OUT%\%ADAPT%_%NAME% > %OUT%\%ADAPT%_%NAME%.log 2>&1
echo END %ADAPT%_%NAME% exit=%errorlevel% %time%
exit /b 0

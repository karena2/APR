@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
set PY=C:\Users\usuario\anaconda3\envs\torch-env\python.exe
set S=real_data\code\real_data_rpi_cdtools.py
set R=real_data\runs
echo START K200 %time%
%PY% %S% --iterations 200 --out-dir %R%\real_data_rpi_baseline_K200 > %R%\logs\rpi_cdtools_K200.log 2>&1
echo END K200 exit=%errorlevel% %time%
echo START K300 %time%
%PY% %S% --iterations 300 --out-dir %R%\real_data_rpi_baseline_K300 > %R%\logs\rpi_cdtools_K300.log 2>&1
echo END K300 exit=%errorlevel% %time%
echo START K1000check %time%
%PY% %S% --iterations 1000 --out-dir %R%\real_data_rpi_baseline_K1000check > %R%\logs\rpi_cdtools_K1000check.log 2>&1
echo END K1000check exit=%errorlevel% %time%
echo START rescore %time%
%PY% real_data\code\real_data_rescore.py > %R%\logs\rpi_cdtools_rescore.log 2>&1
echo END rescore exit=%errorlevel% %time%
echo ALL DONE

@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
C:\Users\usuario\anaconda3\envs\generative\python.exe theory\code\agent_regret_multistep.py --images 1 --out theory\runs\agent_regret_multistep_smoke > theory\runs\agent_regret_multistep_smoke.log 2>&1
echo exit=%errorlevel%
type theory\runs\agent_regret_multistep_smoke.log

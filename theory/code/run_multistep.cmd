@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
C:\Users\usuario\anaconda3\envs\generative\python.exe theory\code\agent_regret_multistep.py --images 20 > theory\runs\agent_regret_multistep.log 2>&1
echo exit=%errorlevel%
findstr /c:"[multistep]" theory\runs\agent_regret_multistep.log

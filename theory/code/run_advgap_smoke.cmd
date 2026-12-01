@echo off
cd /d C:\Users\usuario\Documents\Agentic-Nonlinear
C:\Users\usuario\anaconda3\envs\generative\python.exe theory\code\agent_advantage_gap.py --images 1 --onpolicy 10 --no-comparator --out theory\runs\agent_advantage_gap_smoke > theory\runs\agent_advantage_gap_smoke.log 2>&1
echo exit=%errorlevel%
type theory\runs\agent_advantage_gap_smoke.log

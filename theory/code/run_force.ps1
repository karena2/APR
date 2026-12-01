$root = "C:\Users\usuario\Documents\Agentic-Nonlinear"
Set-Location $root
$py = "C:\Users\usuario\anaconda3\envs\generative\python.exe"
$p = Start-Process -FilePath $py -ArgumentList "theory\code\agent_force_early.py --images 20" -WorkingDirectory $root -RedirectStandardOutput "theory\runs\agent_force_early.log" -RedirectStandardError "theory\runs\agent_force_early.err" -NoNewWindow -PassThru
$p | Wait-Process
"force done"

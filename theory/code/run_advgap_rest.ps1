$root = "C:\Users\usuario\Documents\Agentic-Nonlinear"
Set-Location $root
$py = "C:\Users\usuario\anaconda3\envs\generative\python.exe"
$procs = @()
for ($i = 0; $i -lt 4; $i++) {
  $start = 12 + 2 * $i
  $procs += Start-Process -FilePath $py -ArgumentList "theory\code\agent_advantage_gap.py --images 2 --start-index $start" -WorkingDirectory $root -RedirectStandardOutput "theory\runs\agent_advantage_gap_q$i.log" -RedirectStandardError "theory\runs\agent_advantage_gap_q$i.err" -NoNewWindow -PassThru
}
$procs | Wait-Process
"all done" | Out-File "theory\runs\agent_advantage_gap_rest.done"

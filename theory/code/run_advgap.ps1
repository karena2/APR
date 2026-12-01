$root = "C:\Users\usuario\Documents\Agentic-Nonlinear"
Set-Location $root
$py = "C:\Users\usuario\anaconda3\envs\generative\python.exe"
$procs = @()
for ($i = 0; $i -lt 4; $i++) {
  $start = 3 * $i
  $procs += Start-Process -FilePath $py -ArgumentList "theory\code\agent_advantage_gap.py --images 3 --start-index $start" -WorkingDirectory $root -RedirectStandardOutput "theory\runs\agent_advantage_gap_p$i.log" -RedirectStandardError "theory\runs\agent_advantage_gap_p$i.err" -NoNewWindow -PassThru
}
$procs += Start-Process -FilePath $py -ArgumentList "theory\code\agent_advantage_gap.py --condition training --images 10 --start-index 0" -WorkingDirectory $root -RedirectStandardOutput "theory\runs\agent_advantage_gap_training_p0.log" -RedirectStandardError "theory\runs\agent_advantage_gap_training_p0.err" -NoNewWindow -PassThru
$procs | Wait-Process
"all done"

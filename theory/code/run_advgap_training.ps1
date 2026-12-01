$root = "C:\Users\usuario\Documents\Agentic-Nonlinear"
Set-Location $root
$py = "C:\Users\usuario\anaconda3\envs\generative\python.exe"
$procs = @()
for ($i = 0; $i -lt 2; $i++) {
  $start = 10 * $i
  $log = "theory\runs\agent_advantage_gap_training_p$i.log"
  $err = "theory\runs\agent_advantage_gap_training_p$i.err"
  $procs += Start-Process -FilePath $py -ArgumentList "theory\code\agent_advantage_gap.py --condition training --images 10 --start-index $start" -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -NoNewWindow -PassThru
}
$procs | Wait-Process
"training done"

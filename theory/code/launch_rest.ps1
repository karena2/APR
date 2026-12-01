$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\usuario\Documents\Agentic-Nonlinear\theory\code\run_advgap_rest.ps1'; CurrentDirectory='C:\Users\usuario\Documents\Agentic-Nonlinear'}
"pid=$($r.ProcessId) rc=$($r.ReturnValue)"

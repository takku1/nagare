# Relaunch the 2026-12-11 capacity batch (theory D6-D8) after a reboot. Runs at BelowNormal on all cores.
# Usage (from Z:\ldgn\nagare):  powershell -ExecutionPolicy Bypass -File bench/relaunch_capacity.ps1
$env:NAGARE_THREADS = '1'
$kv32 = @('--steps','3000','--train-len','256','--test-lens','256','--kv','32','--vocab','1024')
$jobs = @()
foreach ($m in 'N5k:256:d4','N5k:64:d16','N5k:32:d30','N5k:128:d16','N5k:128:d32','N5ke:128','N5kl:128',
                'N7:128','N7a2:128','N7a8:128','N8:128','N8s:128') { $jobs += ,(@('bench/run.py','mqar',$m,'100') + $kv32 + "benchm_kv32L256_$($m -replace ':','-')_100") }
foreach ($s in 101,102) { $jobs += ,(@('bench/run.py','mqar','N5k:128',"$s") + $kv32 + "benchm_kv32L256_N5k-128_$s") }
foreach ($j in $jobs) {
    $name = $j[-1]; $a = $j[0..($j.Count - 2)]
    $p = Start-Process -NoNewWindow -PassThru -FilePath py -ArgumentList $a -RedirectStandardOutput "results/$name.log" -RedirectStandardError "results/$name.err"
}
$env:NAGARE_UNITS = '128'
foreach ($r in @(@('N7','101'),@('N7','102'),@('N8','100'))) {
    $null = Start-Process -NoNewWindow -FilePath py -ArgumentList 'experiments/unified.py',$r[0],$r[1],'singleT','2500','6000' -RedirectStandardOutput "results/uni_$($r[0])_singleT_$($r[1]).log" -RedirectStandardError "results/uni_$($r[0])_singleT_$($r[1]).err"
}
$env:NAGARE_UNITS = $null
Start-Sleep 5
Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'bench/run.py|unified.py' -and $_.Name -eq 'python.exe' } | % { try { (Get-Process -Id $_.ProcessId).PriorityClass = 'BelowNormal' } catch {} }
"launched $($jobs.Count + 3) runs"

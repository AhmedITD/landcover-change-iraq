# Resume after the disk-full stop: RF metrics, MLP maps, then the deep models.
$ErrorActionPreference = "Continue"
$env:PYTHONWARNINGS = "ignore"; $env:PYTHONUNBUFFERED = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
& $py scripts\03_train_rf.py
Remove-Item outputs\random_forest\model.joblib -ErrorAction SilentlyContinue   # 350 MB, not needed after testing
& $py scripts\06_predict.py --model mlp
& $py scripts\07_change.py --model mlp
& $py -u scripts\run_all.py --models unet_resnet34 unet unet_resnet34_scratch --epochs 15

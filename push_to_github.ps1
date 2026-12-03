# push_to_github.ps1 - publish PhishCard-EG to https://github.com/KHAYAATI/Phish_Card_EG
# Usage (PowerShell, from the project folder):
#   powershell -ExecutionPolicy Bypass -File .\push_to_github.ps1

$ErrorActionPreference = "Continue"
$Remote = "https://github.com/KHAYAATI/Phish_Card_EG.git"
Set-Location -LiteralPath $PSScriptRoot
Write-Host "Dossier du projet : $PWD" -ForegroundColor Cyan

# 1. Git present ?
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git n'est pas installe : https://git-scm.com/download/win" -ForegroundColor Red; exit 1
}
if (-not (git config --global user.name))  { git config --global user.name  "Mohamed Khayati" }
if (-not (git config --global user.email)) { git config --global user.email "mohamed.khayati@usms.ac.ma" }

# 2. Files larger than 95 MB (GitHub refuses > 100 MB) -> added to .gitignore
$big = Get-ChildItem -Recurse -File -Force |
       Where-Object { $_.Length -gt 95MB -and $_.FullName -notmatch '\\(\.venv|\.git|Data_sets)\\' }
foreach ($f in $big) {
    $rel = $f.FullName.Substring($PWD.Path.Length + 1).Replace('\', '/')
    Write-Host ("Trop gros, exclu : {0} ({1:N0} Mo)" -f $rel, ($f.Length / 1MB)) -ForegroundColor Yellow
    Add-Content .gitignore "`n$rel"
}

# 3. Repository init + commit
if (-not (Test-Path .git)) { git init | Out-Null }
git add -A

# Safety: no raw dataset may be staged
$raw = git diff --cached --name-only | Select-String -Pattern 'creditcard\.csv|train_transaction|train_identity|PS_2017|SMSSpamCollection|\.arff$|Data_sets/|\.venv/'
if ($raw) {
    Write-Host "ARRET : des fichiers de donnees brutes sont prets a etre envoyes :" -ForegroundColor Red
    $raw | ForEach-Object { Write-Host "   $_" }
    Write-Host "Ajoute-les a .gitignore puis relance le script." -ForegroundColor Red
    git reset | Out-Null; exit 1
}

$n = (git diff --cached --name-only | Measure-Object).Count
Write-Host "$n fichiers prets a etre envoyes." -ForegroundColor Cyan
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -m "PhishCard-EG: code, notebook, results, figures, manuscript and documentation" | Out-Null
}
git branch -M main

# 4. Remote + push
git remote get-url origin 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) { git remote set-url origin $Remote } else { git remote add origin $Remote }

Write-Host "Envoi vers GitHub (une fenetre de connexion peut s'ouvrir)..." -ForegroundColor Cyan
git push -u origin main
if ($LASTEXITCODE -ne 0) {
    Write-Host "Push refuse. Si le depot distant contient deja des fichiers, lance :" -ForegroundColor Yellow
    Write-Host "   git pull origin main --allow-unrelated-histories --no-edit ; git push -u origin main"
    exit 1
}
Write-Host "Termine : https://github.com/KHAYAATI/Phish_Card_EG" -ForegroundColor Green

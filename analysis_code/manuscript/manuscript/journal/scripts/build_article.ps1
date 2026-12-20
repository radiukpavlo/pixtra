<#
.SYNOPSIS
  Build the journal article (main.tex) or its supplement (supply.tex) with MiKTeX,
  or the same pair in another manuscript folder (-ArticleDir).

.DESCRIPTION
  Runs pdflatex, bibtex (only when the document has \bibliography), and two more
  pdflatex passes into the ignored build tree manuscript/journal/build/<leaf name of
  ArticleDir>, which is manuscript/journal/build/article for the default folder
  manuscript/journal/article. It uses direct passes because latexmk under Git Bash or
  Git's MSYS perl mixes POSIX and Windows paths on this PC (knowledge base, file 11).
  It prints the undefined references and citations and exits non-zero on any LaTeX or
  BibTeX error, or when anything is undefined.
  -ArticleDir names a folder with main.tex, supply.tex, references.bib and the MDPI
  class folder Definitions/ (for example a copy of manuscript/journal/article for a
  later paper); it defaults to manuscript/journal/article. Its leaf name must not be
  'article' or 'submission', which belong to the default build and to the bundle.
  With -Install, a successful main.tex build of the default folder is copied to
  manuscript/journal/dist/main.pdf (final builds only; the PDF is the canonical copy).

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File manuscript/journal/scripts/build_article.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File manuscript/journal/scripts/build_article.ps1 -Document supply
  powershell -NoProfile -ExecutionPolicy Bypass -File manuscript/journal/scripts/build_article.ps1 -ArticleDir D:\papers\paper2
#>
param(
    [ValidateSet('main', 'supply', 'main_clean', 'supply_clean')]
    [string]$Document = 'main',
    [string]$ArticleDir = (Join-Path $PSScriptRoot '..\article'),
    [switch]$Install,
    [switch]$WithValues
)

$ErrorActionPreference = 'Stop'
$article = (Resolve-Path $ArticleDir).Path.TrimEnd('\', '/')
$isDefault = $article -eq (Resolve-Path (Join-Path $PSScriptRoot '..\article')).Path
$leaf = Split-Path $article -Leaf
if (-not $isDefault -and @('article', 'submission') -contains $leaf) {
    throw "ArticleDir leaf name '$leaf' would collide with the default build folders; rename the folder."
}
if ($Install -and -not $isDefault) { throw '-Install is only for the default article folder.' }
# Value-free by default (PI FINAL 20261211-2002): the prefix lane_valuefree.tex keeps the values file, the built
# tables and the results figures out of the build. -WithValues builds with them and is for final builds only.
if ($Install -and -not $WithValues) { throw '-Install needs -WithValues (final builds only).' }
$valueFreePrefix = (Join-Path $PSScriptRoot 'lane_valuefree.tex') -replace '\\', '/'
# A value-free build refuses to start when a round-1 values folder or bind file can be reached from the article
# folder. It does not open them.
if (-not $WithValues) {
    $reach = @()
    if (Test-Path (Join-Path $article 'r1')) { $reach += (Join-Path $article 'r1') }
    $reach += @(Get-ChildItem -Path $article -Recurse -File -Filter 'r1_values_bind.tex' -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    $reach += @(Get-ChildItem -Path $article -Recurse -File -Filter 'results_values.tex' -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    if ($reach.Count -gt 0) {
        $reach | Select-Object -Unique | ForEach-Object { Write-Output "REACHABLE: $_" }
        throw 'Value-free build refused: a round-1 values folder, a bind file or a values file can be reached from the article folder.'
    }
}
$build = Join-Path $PSScriptRoot "..\build\$leaf"
New-Item -ItemType Directory -Force -Path $build | Out-Null
$build = (Resolve-Path $build).Path

$miktex = Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64'
if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
    if (Test-Path (Join-Path $miktex 'pdflatex.exe')) { $env:PATH = "$miktex;$env:PATH" }
    else { throw 'pdflatex not found: install MiKTeX (winget install MiKTeX.MiKTeX --scope user).' }
}
# BibTeX runs in the build directory; it finds Definitions/mdpi.bst and references.bib through these.
$env:BIBINPUTS = "$article;"
$env:BSTINPUTS = "$article;"

$tex = "$Document.tex"
$texArg = if ($WithValues) { $tex } else { "\input{$valueFreePrefix}\input{$tex}" }
$log = Join-Path $build "$Document.log"
# A clean-proof wrapper (main_clean, supply_clean) only inputs its document, so look for \bibliography there.
$bibSource = ($Document -replace '_clean$', '') + '.tex'
$source = Get-Content (Join-Path $article $bibSource) -Raw
$script:passNumber = 0
$script:passSummary = ''
function Test-PassTrace {
    param([string]$Nonce, [string]$Problem)
    # Value-free verdict of ONE pass, from its file-access trace and not from the text of the source. It runs
    # after every pass, so a later clean pass cannot clear an earlier prohibited read. Every file that TeX opened
    # for reading must lie in the article folder, in the build folder or in the TeX system, or be the prefix
    # itself, and no path may name a results location. Anything else fails at once, and the products are removed.
    $norm = { param($p) ([IO.Path]::GetFullPath($p) -replace '\\', '/').ToLowerInvariant() }
    $articleN = (& $norm $article).TrimEnd('/') + '/'
    $buildN = (& $norm $build).TrimEnd('/') + '/'
    $prefixN = & $norm $valueFreePrefix
    $fls = Join-Path $build "$Document.fls"
    $docN = & $norm (Join-Path $article $tex)
    $bad = @()
    $inputs = 0
    $sawDocument = $false
    $sawPrefix = $false
    if ($Problem) { $bad += $Problem }
    if (-not (Test-Path $fls)) { $bad += 'NO-TRACE: the file-access trace is missing' }
    elseif (-not $Nonce -or -not (Select-String -Path $fls -Pattern $Nonce -SimpleMatch -Quiet)) {
        # The trace does not list the one-time marker file of this pass, so it is not proven to be its trace.
        $bad += 'STALE-TRACE: the file-access trace does not list the marker file of the pass'
    }
    else {
        $cwd = $article
        foreach ($line in Get-Content $fls) {
            if ($line.StartsWith('PWD ')) { $cwd = $line.Substring(4); continue }
            if (-not $line.StartsWith('INPUT ')) { continue }
            $p = $line.Substring(6)
            if (-not [IO.Path]::IsPathRooted($p)) { $p = Join-Path $cwd $p }
            $n = & $norm $p
            $inputs++
            if ($n -eq $docN) { $sawDocument = $true }
            if ($n -eq $prefixN) { $sawPrefix = $true }
            $named = $n -match 'rp_out|/evidence/|/artifacts/|results_values|r1_values_bind|cxr-local-only'
            $inArticle = $n.StartsWith($articleN) -and -not $n.StartsWith($articleN + 'r1/')
            $allowed = $inArticle -or $n.StartsWith($buildN) -or ($n -eq $prefixN) -or ($n -match '/miktex/')
            if ($named -or -not $allowed) { $bad += $n }
        }
        if ($inputs -lt 1) { $bad += 'EMPTY-TRACE: the file-access trace lists no input file' }
        # A trace of this pass must list the document that was built and the value-free prefix.
        if (-not $sawDocument) { $bad += 'INCOMPLETE-TRACE: the file-access trace does not list the current document as an input' }
        if (-not $sawPrefix) { $bad += 'INCOMPLETE-TRACE: the file-access trace does not list the value-free prefix as an input' }
    }
    $marker = 0
    if (Test-Path $log) { $marker = @(Select-String -Path $log -Pattern 'RESULTS-VALUES-NOT-FOUND' -SimpleMatch).Count }
    if ($source -match 'results_values' -and $marker -lt 1) { $bad += 'NO-MARKER: the document names a values file, but the not-found marker is absent' }
    if ($bad.Count -gt 0) {
        $bad | Select-Object -Unique | Select-Object -First 20 | ForEach-Object { Write-Output "VALUE-FREE CHECK FAILED (pass $($script:passNumber)): $_" }
        foreach ($ext in 'pdf', 'aux', 'log', 'out', 'toc', 'bbl', 'synctex.gz') {
            $f = Join-Path $build "$Document.$ext"
            if (Test-Path $f) { Remove-Item -Force $f }
        }
        throw "Value-free build failed its file-access check in pass $($script:passNumber); the build products of $Document were removed (the trace $Document.fls is kept)."
    }
    $blocked = @(Select-String -Path $log -Pattern 'LANE-VALUEFREE-BLOCKED' -SimpleMatch).Count
    $script:passSummary = "VALUE-FREE: trace clean, $inputs input files; RESULTS-VALUES-NOT-FOUND marker count $marker; blocked attempts $blocked; passes checked $($script:passNumber)"
}
function Invoke-Pdflatex {
    $script:passNumber++
    $strayFls = Join-Path $article "$Document.fls"
    $buildFls = Join-Path $build "$Document.fls"
    $passArg = $texArg
    $nonce = $null
    if (-not $WithValues) {
        # Bind the file-access trace to this pass: no older trace may survive in either folder, and the pass
        # reads a one-time marker file that its own trace must then list.
        foreach ($old in $strayFls, $buildFls) {
            if (Test-Path $old) { Remove-Item -Force $old }
            if (Test-Path $old) { throw "Value-free build refused: an older file-access trace could not be removed: $old" }
        }
        Get-ChildItem -Path $build -File -Filter 'lane_pass_*.tex' -ErrorAction SilentlyContinue | Remove-Item -Force
        $nonce = 'lane_pass_' + [guid]::NewGuid().ToString('N') + '.tex'
        $nonceFile = Join-Path $build $nonce
        Set-Content -Path $nonceFile -Value '\relax' -Encoding ascii
        $passArg = "\input{$($nonceFile -replace '\\', '/')}" + $texArg
    }
    Push-Location $article
    try { & pdflatex -interaction=nonstopmode -halt-on-error -recorder "-jobname=$Document" "-output-directory=$build" $passArg | Out-Null; $code = $LASTEXITCODE }
    finally { Pop-Location }
    # The file-access trace of the pass (-recorder); keep it with the other build output.
    if ($WithValues) {
        if (Test-Path $strayFls) { Move-Item -Force $strayFls $buildFls }
    }
    else {
        # Both locations were emptied before the pass, so a trace found now was written by this pass. Two traces
        # are ambiguous and are not reconciled.
        $problem = $null
        if ((Test-Path $strayFls) -and (Test-Path $buildFls)) { $problem = 'AMBIGUOUS-TRACE: the pass left a trace in both the article and the build folder' }
        elseif (Test-Path $strayFls) { Move-Item -Force $strayFls $buildFls }
        Remove-Item -Force (Join-Path $build $nonce) -ErrorAction SilentlyContinue
        # The verdict of this pass, before anything else is done with its output.
        Test-PassTrace -Nonce $nonce -Problem $problem
    }
    if ($code -ne 0) {
        if (Test-Path $log) { Select-String -Path $log -Pattern '^!' -Context 0, 3 | Select-Object -First 5 | ForEach-Object { $_.ToString() } }
        if (-not $WithValues) {
            # A failed pass leaves no product behind in a value-free build (the first error lines are printed above).
            foreach ($ext in 'pdf', 'aux', 'log', 'out', 'toc', 'bbl', 'synctex.gz') {
                $f = Join-Path $build "$Document.$ext"
                if (Test-Path $f) { Remove-Item -Force $f }
            }
            throw "pdflatex failed on $tex (exit $code) in pass $($script:passNumber); the build products of $Document were removed."
        }
        throw "pdflatex failed on $tex (exit $code); see $log"
    }
}

Invoke-Pdflatex
if ($source -match '(?m)^[^%]*\\bibliography\{') {
    Push-Location $build
    try { & bibtex $Document | Out-Null; $code = $LASTEXITCODE }
    finally { Pop-Location }
    if ($code -ne 0) {
        Get-Content (Join-Path $build "$Document.blg") | Select-String -Pattern 'error|couldn''t|Warning' | Select-Object -First 10 | ForEach-Object { $_.ToString() }
        throw "bibtex failed on $Document (exit $code)"
    }
}
Invoke-Pdflatex
Invoke-Pdflatex

$pdf = Join-Path $build "$Document.pdf"
if (-not $WithValues) { Write-Output $script:passSummary }
$problems = Select-String -Path $log -Pattern 'undefined on input line|There were undefined|multiply defined'
if ($problems) {
    $problems | Select-Object -First 20 | ForEach-Object { $_.Line }
    Write-Output "UNDEFINED OR DUPLICATE REFERENCES: $($problems.Count) line(s) in $log"
    exit 1
}
Write-Output "BUILD OK: $pdf"
if ($Install -and $isDefault -and $Document -eq 'main') {
    $dist = Join-Path $article '..\dist'
    New-Item -ItemType Directory -Force -Path $dist | Out-Null
    Copy-Item $pdf (Join-Path $dist 'main.pdf') -Force
    Write-Output 'Installed manuscript/journal/dist/main.pdf'
}

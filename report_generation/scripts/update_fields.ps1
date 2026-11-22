# Opens the built report in Microsoft Word (hidden), updates every field (Contents, List of
# Figures, List of Tables, SEQ caption numbers, PAGE numbers), saves, and exports a PDF copy.
# Called by build_docx.py; prints PAGES=<n> on success.
param(
    [Parameter(Mandatory = $true)][string]$Docx,
    [string]$Pdf = ""
)
$ErrorActionPreference = "Stop"
$word = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($Docx, $false, $false, $false)
    $null = $doc.Fields.Update()
    foreach ($t in $doc.TablesOfContents) { $null = $t.Update() }
    foreach ($t in $doc.TablesOfFigures) { $null = $t.Update() }
    $null = $doc.Repaginate()
    # second pass: page numbers move once the lists themselves fill their pages
    foreach ($t in $doc.TablesOfContents) { $null = $t.UpdatePageNumbers() }
    foreach ($t in $doc.TablesOfFigures) { $null = $t.UpdatePageNumbers() }
    $pages = $doc.ComputeStatistics(2)
    $doc.Save()
    if ($Pdf -ne "") { $doc.ExportAsFixedFormat($Pdf, 17) }
    $doc.Close($false)
    Write-Output "PAGES=$pages"
}
catch {
    Write-Output "ERROR: $($_.Exception.Message)"
    exit 1
}
finally {
    if ($word -ne $null) { $word.Quit() | Out-Null }
}

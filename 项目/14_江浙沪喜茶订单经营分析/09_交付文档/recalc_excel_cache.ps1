# 用本机 Microsoft Excel COM 对账模板执行完整重算并保存公式缓存值。
# 用于 make_excel_template.py（openpyxl 生成，不写缓存）之后、check_truth_drift.py --include-xlsx 之前。
param(
    [string]$Path = (Join-Path $PSScriptRoot "对账与评审模板.xlsx")
)

$ErrorActionPreference = "Stop"
$fullPath = (Resolve-Path -LiteralPath $Path).ProviderPath
$excel = $null
$wb = $null
$rc = 0

try {
    $excel = New-Object -ComObject Excel.Application
    $excel.Visible = $false
    $excel.DisplayAlerts = $false
    $excel.ScreenUpdating = $false

    $wb = $excel.Workbooks.Open($fullPath)
    $excel.CalculateFullRebuild()
    $wb.Save()

    $formulaCount = 0
    $errorCount = 0
    foreach ($ws in $wb.Worksheets) {
        try {
            $fcells = $ws.UsedRange.SpecialCells(-4123) # xlCellTypeFormulas
            $formulaCount += $fcells.Count
            foreach ($c in $fcells) {
                if ($c.Text -like "#*") { $errorCount++ }
            }
        } catch { }
    }

    $wb.Close($true)
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($wb)
    $wb = $null
    $excel.Quit()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($excel)
    $excel = $null
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()

    Write-Output "[OK] Excel COM 重算并保存完成：$fullPath（公式单元格 $formulaCount 个，错误值 $errorCount 个）"
    if ($errorCount -gt 0) { $rc = 1 }
} catch {
    Write-Error "Excel COM 重算失败：$($_.Exception.Message)"
    $rc = 1
} finally {
    if ($wb -ne $null) { try { $wb.Close($false) } catch {}; [void][Runtime.InteropServices.Marshal]::ReleaseComObject($wb) }
    if ($excel -ne $null) { try { $excel.Quit() } catch {}; [void][Runtime.InteropServices.Marshal]::ReleaseComObject($excel) }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
exit $rc

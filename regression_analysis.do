* =====================================================================
*  上市公司面板数据：描述性统计 + 双向固定效应回归 + 结果输出（Stata 版）
*  对应 Python 脚本：regression_analysis.py
*  运行：do "C:/Users/Zpphz/WorkBuddy/2026-11-27-17-18-08/regression_analysis.do"
*
*  首次使用需安装外部命令（取消下面 3 行注释，执行一次即可）：
*    ssc install ftools,  replace
*    ssc install reghdfe, replace
*    ssc install estout,  replace
* =====================================================================
clear all
set more off
set linesize 255

* --- 1. 读取数据（路径按本机实际修改）---
cd "C:/Users/Zpphz/Desktop"
use "上市公司 控制变量_剔除金融剔除ST或PT已缩尾(2).dta", clear
xtset stkcd year

* --- 2. 变量设定：共 5 个变量 ---
local Y ROA                          // 被解释变量
local X INST                         // 核心解释变量
local C Size Lev Growth               // 3 个控制变量
local ALL `Y' `X' `C'

* --- 3. 描述性统计（表 1）---
estpost summarize `ALL', detail
esttab using "表1_描述性统计.rtf", replace                              ///
    cells("count(fmt(%12.0fc)) mean(fmt(4)) sd(fmt(4)) min(fmt(4)) p50(fmt(4)) max(fmt(4))") ///
    collabels("观测值" "均值" "标准差" "最小值" "中位数" "最大值")      ///
    label nonumber nomtitle noobs                                       ///
    title("表 1  主要变量描述性统计")
* 注：若 estpost 版本无 p50，改为 p50 -> median 或直接用 esttab, cells("mean sd min max count")

* --- 4. 三个模型；标准误均按公司聚类 ---
*    vce(cluster stkcd)      = 公司层面聚类稳健标准误
*    absorb(stkcd year)      = 公司 + 年份双向固定效应
eststo clear

eststo m1: regress `Y' `X' `C', vce(cluster stkcd)
estadd local firm_fe "否"
estadd local year_fe "否"

eststo m2: reghdfe `Y' `X' `C', absorb(stkcd) vce(cluster stkcd)
estadd local firm_fe "是"
estadd local year_fe "否"

eststo m3: reghdfe `Y' `X' `C', absorb(stkcd year) vce(cluster stkcd)
estadd local firm_fe "是"
estadd local year_fe "是"

* --- 5. 回归结果表（表 2）---
esttab m1 m2 m3 using "表2_回归结果.rtf", replace                       ///
    b(4) se(4) star(* 0.10 ** 0.05 *** 0.01)                            ///
    label nogaps compress                                                ///
    mtitles("(1) 混合最小二乘" "(2) 公司固定效应" "(3) 双向固定效应")    ///
    scalars("firm_fe 公司固定效应" "year_fe 年份固定效应" "N 观测值" "r2 决定系数R2") ///
    title("表 2  双向固定效应回归结果（被解释变量：总资产净利润率 ROA）") ///
    addnotes("注：括号内为公司层面聚类稳健标准误；***、**、* 分别表示 1%、5%、10% 显著性水平。" ///
             "「是」表示已控制该固定效应，「否」表示未控制；第 (3) 列为双向固定效应模型。")

* --- 6. 不用 reghdfe 时的等价写法（Stata 自带命令）---
* xtreg `Y' `X' `C' i.year, fe vce(cluster stkcd)

* ---------------------------------------------------------------------
*  把 esttab 输出的 RTF 网格表改成「三线表」（Word 端操作）：
*   1) 用 Word 打开 表1_描述性统计.rtf / 表2_回归结果.rtf；
*   2) 选中整表 ->「表设计」->「边框」->「无框线」（去掉左右及内部所有线）；
*   3) 选中整表 ->「边框」-> 只勾选「上框线」「下框线」，线宽 1.5 磅（上下加粗）；
*   4) 只选中表头行 ->「边框」->「下框线」，线宽 0.5 磅（表头下细线）；
*   5) 选中第一行 ->「布局」->「合并单元格」，填入「表 2 双向固定效应回归结果」，
*      让四列共用一个表头；表格标签与「是/否」均保持中文。
*
*  说明：esttab 本身无法精确控制三线表边框；如需 Stata 直接产出精确三线表 .docx，
*  可用 putdocx（Stata 15+）逐单元格设置 border(top/bottom, thick/single/nil)。
*  本次交付的 regression_analysis.py 已直接生成符合全部要求的三线表 .docx。
* ---------------------------------------------------------------------

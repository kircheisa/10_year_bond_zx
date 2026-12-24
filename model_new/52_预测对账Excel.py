# -*- coding: utf-8 -*-
"""
52_预测对账Excel.py — 历史预测 vs 真实结果 输出Excel（每次预测后增量刷新）

数据源：data_new/预测记录.csv（台账，40每次按发出日覆盖追加）+ 原始数据日频10Y收益率。
逻辑：到期日 <= 收益率最新完整日 的信号视为已到期，比对：
  - 预测隐含点位（XGB / 融合） vs 到期实际收益率（误差bp）
  - 方向命中（隐含点位方向 vs 实际变动方向；|实际变动|<2bp 记走平不计）
增量方式：台账本身是累积的，本脚本每次全量重算已到期部分并整表重写，
未到期信号单列一页待下期滚动；Excel 直接覆盖写，无重复行风险。
输出：data_new/out/预测对账.xlsx（页：已到期明细 / 未到期 / 分周期汇总）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "data_ori" / "2026_ori_data_new.xlsx"
DATA = BASE / "data_new"
OUT = DATA / "out"
LEDGER = DATA / "预测记录.csv"
XLSX = OUT / "预测对账.xlsx"
SHEET_D = "滚动稳健标准化日频"
YCOL = "中国:国债到期收益率:10年"
DEADZONE_BP = 2.0


def load_y() -> pd.Series:
    raw = pd.read_excel(SRC, sheet_name=SHEET_D, header=None)
    hi = raw.index[raw[0] == "指标名称"][0]
    names = list(raw.iloc[hi, 1:])
    df = raw.iloc[hi + 1:].copy()
    df.columns = ["date"] + names
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index().apply(pd.to_numeric, errors="coerce")
    return df[YCOL].replace(0, pd.NA).dropna()


def main() -> None:
    if not LEDGER.exists():
        print("台账不存在，跳过")
        return
    led = pd.read_csv(LEDGER, dtype={"发出日": str, "到期日": str})
    y = load_y()
    last = y.index.max()

    def act_of(dstr):
        try:
            t = pd.Timestamp(dstr)
        except Exception:
            return np.nan
        return float(y[t]) if t in y.index else np.nan

    recs, pend = [], []
    for _, r in led.iterrows():
        act = act_of(r["到期日"])
        base = {"发出日": r["发出日"], "周期": r["周期"], "到期日": r["到期日"],
                "当日收益率%": r.get("当日收益率"),
                "XGB隐含点位%": r.get("隐含点位估算(%)"),
                "融合概率": r.get("融合概率"),
                "融合隐含点位%": r.get("融合隐含点位(%)"),
                "融合分级": r.get("融合分级"),
                "震荡市开关": r.get("震荡市开关", "")}
        if pd.isna(act) or pd.Timestamp(r["到期日"]) > last:
            pend.append({**base, "状态": "未到期"})
            continue
        move_bp = (act - float(r["当日收益率"])) * 100
        row = {**base, "到期实际%": round(act, 4),
               "实际变动bp": round(move_bp, 1),
               "走平": bool(abs(move_bp) < DEADZONE_BP)}
        for leg, src in [("XGB", "隐含点位估算(%)"), ("融合", "融合隐含点位(%)")]:
            imp = r.get(src)
            try:
                imp = float(imp)
            except Exception:
                imp = np.nan
            if np.isfinite(imp):
                row[f"{leg}误差bp"] = round((act - imp) * 100, 1)
                row[f"{leg}方向"] = "下行" if imp < float(r["当日收益率"]) else "上行"
                row[f"{leg}命中"] = ("走平" if abs(move_bp) < DEADZONE_BP else
                                     ("✓" if (imp < float(r["当日收益率"]))
                                      == (move_bp < 0) else "✗"))
            else:
                row[f"{leg}误差bp"] = row[f"{leg}方向"] = row[f"{leg}命中"] = None
        _lp = r.get('LLM修正概率')
        try:
            _lp = float(_lp)
            if not np.isfinite(_lp):
                _lp = None
        except Exception:
            _lp = None
        row['LLM命中'] = (None if _lp is None else
                          ('走平' if abs(move_bp) < DEADZONE_BP else
                           ('✓' if (_lp >= 0.5) == (move_bp < 0) else '✗')))
        recs.append(row)

    det = pd.DataFrame(recs).sort_values(["到期日", "周期"])
    pen = pd.DataFrame(pend)

    # 汇总：周期 × 发出日年份（死区口径）
    rows = []
    det2 = det.dropna(subset=["融合隐含点位%"]).copy()
    det2["融合误差bp"] = pd.to_numeric(det2["融合误差bp"], errors="coerce")
    for (h, yr), g in det2.groupby(["周期", det2["发出日"].str[:4]]):
        s = g[~g["走平"] & g["融合命中"].notna()]
        rows.append({"周期": h, "发出年": yr, "已到期": len(g),
                     "有效(≥2bp)": len(s),
                     "融合命中率%": round(s["融合命中"].eq("✓").mean() * 100, 1)
                     if len(s) else None,
                     "平均点位误差bp": round(g["融合误差bp"].abs().mean(), 1),
                     "朴素基线%": round((s["实际变动bp"] < 0).mean() * 100, 1)
                     if len(s) else None})
    summ = pd.DataFrame(rows)

    try:
        target = XLSX
        with pd.ExcelWriter(target, engine="openpyxl") as w:
            _write_sheets(w, det, pen, summ)
    except PermissionError:
        target = OUT / "预测对账_更新版.xlsx"
        with pd.ExcelWriter(target, engine="openpyxl") as w:
            _write_sheets(w, det, pen, summ)
        print("[提示] 原Excel被占用(可能正在Excel/WPS中打开)，已写入备用文件名；"
              "关闭后重跑本脚本即可刷新原文件。")
    print(f"预测对账Excel: {target}")
    print(f"  已到期 {len(det)} 条 / 未到期 {len(pen)} 条 | "
          f"收益率截至 {last.date()}")
    if len(summ):
        print(summ.to_string(index=False))


def _write_sheets(w, det, pen, summ) -> None:
    det.to_excel(w, sheet_name="已到期明细", index=False)
    (pen if len(pen) else pd.DataFrame([{"状态": "暂无未到期信号"}])
     ).to_excel(w, sheet_name="未到期", index=False)
    summ.to_excel(w, sheet_name="分周期汇总", index=False)
    for ws in w.book.worksheets:
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0
                        for c in col[:50]) + 2
            ws.column_dimensions[col[0].column_letter].width = min(width, 22)


if __name__ == "__main__":
    main()

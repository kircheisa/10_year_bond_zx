# -*- coding: utf-8 -*-
"""台账回补：把 12-24 / 12-25 两日预测按点时(point-in-time)口径追加到 预测记录.csv。

复用 40 的模型与信号逻辑，但做三件事保证无前视：
  1) 特征/收益率序列截断到 asof 当日（NN 的 asof_pos=len-1 假定也由此成立）
  2) 标签文件是 later 重建的（含至12-28），屏蔽 horizon 端点 > asof 的行
     （label = y[t+h]-y[t] 符号，真实当时这些行还没有标签）
  3) 震荡市开关按当日状态（meta_flag_series: 12-24/25 均 False）→ 顺势闸门路径
LLM 修正列(41)依赖当日新闻检索，无法可靠重建，留空。
"""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m40", BASE / "model_new" / "40_最新时点预测.py")
m40 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m40)

ASOFS = [pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-25")]


def mask_labels(lab: pd.DataFrame, y: pd.Series, asof: pd.Timestamp, h: int) -> pd.DataFrame:
    """屏蔽 horizon 端点晚于 asof 的标签行（当时不可见）"""
    pos = y.index.get_loc(asof)
    cut = y.index[pos - h]  # 最后一个可训练行（其 h 步后 ≤ asof）
    lab = lab.copy()
    beyond = lab.index > cut
    lab.loc[beyond, ["label", "sample_weight"]] = np.nan
    return lab


def predict_one(feats, y, asof, with_nn=True):
    nn17 = m40._load_nn17() if with_nn else None
    bd = pd.bdate_range(asof, asof + pd.Timedelta(days=45))
    rows = []
    for h, lab_file in m40.HORIZONS:
        lab = pd.read_csv(m40.DATA / lab_file, index_col=0, parse_dates=True)
        lab = mask_labels(lab, y, asof, h)
        df = feats.join(lab, how="inner")
        train = df[(df.index <= asof) & df["label"].notna()
                   & df["sample_weight"].notna()].iloc[-756:]
        m, xgb_src = m40.get_xgb_model(feats, train, asof, h, retrain=False)
        p = float(m.predict_proba(feats.loc[[asof]])[:, 1][0])
        p_nn, nn_src = (m40.get_nn_probas(nn17, feats, lab, asof, h, retrain=False)
                        if with_nn else (float("nan"), "-"))
        p_fu = (p + p_nn) / 2
        med_bp = ((y.shift(-h) - y).abs().dropna()
                  [lambda s: s.index >= (asof - pd.Timedelta(days=730))].median() * 100)
        rows.append({"周期": f"h{h}", "到期日": bd[h].date().isoformat(),
                     "下行概率": round(p, 3),
                     "信号": "下行(债涨)" if p >= 0.5 else "上行(债跌)",
                     "隐含点位估算(%)": round(y[asof] + (1 - 2 * p) * med_bp / 100, 3),
                     "NN概率": round(p_nn, 3),
                     "融合概率": round(p_fu, 3),
                     "融合分级": m40.grade(p_fu),
                     "融合信号": "下行(债涨)" if p_fu >= 0.5 else "上行(债跌)",
                     "融合隐含点位(%)": round(y[asof] + (1 - 2 * p_fu) * med_bp / 100, 3),
                     "训练样本截至": train.index.max().date().isoformat(),
                     "模型来源": f"XGB:{xgb_src}/NN:{nn_src}"})
    return pd.DataFrame(rows)


def main():
    print("[1/3] 读取原始数据与特征 ...")
    df_d, y_d = m40.load_sheet_dates(m40.SHEET_D)
    df_b, _ = m40.load_sheet_dates(m40.SHEET_B)

    # 备份当日模型缓存（_model_dir 会清掉其它发出日的缓存）
    mdir_today = m40.MODELS_DIR / "20261228"
    tmp_bak = m40.MODELS_DIR.parent / "_models_20261228_bak"
    if mdir_today.exists() and not tmp_bak.exists():
        shutil.copytree(mdir_today, tmp_bak)
        print("  已备份模型缓存 20261228 ->", tmp_bak)

    all_rows = []
    for asof in ASOFS:
        netbuy_ok = (asof in df_b.index
                     and df_b.loc[asof, [c for c in m40.NETBUY if c in df_b.columns]]
                     .notna().sum() >= 3)
        ymode = "含净买入(43v4)" if netbuy_ok else "无净买入(43v4nb，日频sheet口径)"
        feats_file = "43v4_features.csv" if netbuy_ok else "43v4nb_features.csv"
        print(f"[2/3] asof={asof.date()}  口径: {ymode}")
        feats = pd.read_csv(m40.DATA / feats_file, index_col=0, parse_dates=True)
        assert asof in feats.index, f"{asof.date()} 不在特征网格"
        feats_t = feats[feats.index <= asof]
        y_t = y_d[y_d.index <= asof]

        sig = predict_one(feats_t, y_t, asof)
        meta = None  # 当日开关状态 False(未触发) -> 走顺势闸门路径，与 meta=None 等价
        sig = m40.apply_meta_switch(sig, meta, y_t, asof)
        sig.insert(0, "发出日", asof.date().isoformat())
        sig.insert(1, "特征口径", ymode)
        sig.insert(2, "当日收益率", round(y_t[asof], 4))
        print(sig.to_string(index=False))
        all_rows.append(sig)

    # 恢复 12-28 模型缓存
    if tmp_bak.exists():
        if mdir_today.exists():
            shutil.rmtree(mdir_today, ignore_errors=True)
        shutil.copytree(tmp_bak, mdir_today)
        shutil.rmtree(tmp_bak, ignore_errors=True)
        print("[3/3] 已恢复模型缓存 20261228")

    new = pd.concat(all_rows, ignore_index=True)
    old = pd.read_csv(m40.LEDGER, dtype={"发出日": str})
    old = old[~old["发出日"].isin(new["发出日"].unique())]
    pd.concat([old, new], ignore_index=True).to_csv(
        m40.LEDGER, index=False, encoding="utf-8-sig")
    print(f"台账已更新: {m40.LEDGER}（累计{len(old) + len(new)}条）")


if __name__ == "__main__":
    main()

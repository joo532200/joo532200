from __future__ import annotations

import re
from io import BytesIO
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

st.set_page_config(page_title="4肖推荐系统", layout="wide")

COLUMN_MAP = {
    "issue": "期号",
    "draw_time": "开奖时间",
    "positions": ["平一", "平二", "平三", "平四", "平五", "平六", "特码"],
}
ANIMAL_ORDER = ["鼠", "牛", "虎", "兔", "龙", "蛇", "马", "羊", "猴", "鸡", "狗", "猪"]
NUM_COLS = COLUMN_MAP["positions"]


def parse_number_animal(cell: str) -> Tuple[int, str]:
    if pd.isna(cell):
        raise ValueError("发现空单元格，无法解析号码和生肖")
    m = re.match(r"^\s*(\d{1,2})\s+(.+?)\s*$", str(cell).strip())
    if not m:
        raise ValueError(f"单元格格式不正确：{cell!r}，应类似 '21 狗'")
    return int(m.group(1)), m.group(2).strip()


def safe_ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def get_color_wave(n: int) -> str:
    red = {1, 2, 7, 8, 12, 13, 18, 19, 23, 24, 29, 30, 34, 35, 40, 45, 46}
    blue = {3, 4, 9, 10, 14, 15, 20, 25, 26, 31, 36, 37, 41, 42, 47, 48}
    green = {5, 6, 11, 16, 17, 21, 22, 27, 28, 32, 33, 38, 39, 43, 44, 49}
    if n in red:
        return "红"
    if n in blue:
        return "蓝"
    if n in green:
        return "绿"
    raise ValueError(f"号码超范围: {n}")


def compute_basic_draw_features(numbers: List[int]) -> Dict[str, float]:
    nums = sorted(numbers)
    odd_count = sum(n % 2 for n in nums)
    even_count = len(nums) - odd_count
    small_count = sum(1 <= n <= 16 for n in nums)
    mid_count = sum(17 <= n <= 33 for n in nums)
    large_count = sum(34 <= n <= 49 for n in nums)
    consecutive_pairs = sum(nums[i] - nums[i - 1] == 1 for i in range(1, len(nums)))

    feats = {
        "sum_all": float(sum(nums)),
        "mean_all": float(np.mean(nums)),
        "std_all": float(np.std(nums)),
        "span_all": float(max(nums) - min(nums)),
        "odd_count": float(odd_count),
        "even_count": float(even_count),
        "odd_even_ratio": safe_ratio(odd_count, even_count),
        "small_count": float(small_count),
        "mid_count": float(mid_count),
        "large_count": float(large_count),
        "consecutive_pairs": float(consecutive_pairs),
    }

    for i in range(10):
        feats[f"tail_{i}"] = float(sum(n % 10 == i for n in nums))

    for color in ["红", "蓝", "绿"]:
        feats[f"color_{color}"] = float(sum(get_color_wave(n) == color for n in nums))

    return feats


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)

    raise ValueError("仅支持 csv 或 xlsx 文件")


def load_and_parse_df(df: pd.DataFrame) -> pd.DataFrame:
    required = [COLUMN_MAP["issue"], COLUMN_MAP["draw_time"], *COLUMN_MAP["positions"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"缺少列: {missing}")

    out = df.copy()
    out[COLUMN_MAP["draw_time"]] = pd.to_datetime(out[COLUMN_MAP["draw_time"]], errors="coerce")
    out[COLUMN_MAP["issue"]] = pd.to_numeric(out[COLUMN_MAP["issue"]], errors="coerce")

    if out[COLUMN_MAP["draw_time"]].isna().any():
        raise ValueError("开奖时间列存在无法解析的值")
    if out[COLUMN_MAP["issue"]].isna().any():
        raise ValueError("期号列存在无法解析的值")

    for pos in NUM_COLS:
        parsed = out[pos].apply(parse_number_animal)
        out[f"{pos}_num"] = parsed.apply(lambda x: x[0])
        out[f"{pos}_animal"] = parsed.apply(lambda x: x[1])

    out = out.sort_values([COLUMN_MAP["draw_time"], COLUMN_MAP["issue"]]).reset_index(drop=True)
    return out


def build_features(df_raw: pd.DataFrame, windows=(3, 5, 10)) -> pd.DataFrame:
    df = load_and_parse_df(df_raw)

    num_cols = [f"{c}_num" for c in NUM_COLS]
    animal_cols = [f"{c}_animal" for c in NUM_COLS]

    basic_rows = []
    for _, row in df.iterrows():
        nums = [int(row[c]) for c in num_cols]
        basic_rows.append(compute_basic_draw_features(nums))

    basic = pd.DataFrame(basic_rows)
    df = pd.concat([df, basic], axis=1)

    for a in ANIMAL_ORDER:
        df[f"animal_count_{a}"] = df[animal_cols].apply(lambda r: float(sum(x == a for x in r)), axis=1)

    numeric_feature_cols = list(basic.columns) + [f"animal_count_{a}" for a in ANIMAL_ORDER]

    for col in numeric_feature_cols:
        for lag in [1, 2, 3, 5]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

        shifted = df[col].shift(1)
        for w in windows:
            df[f"{col}_rollmean_{w}"] = shifted.rolling(w).mean()
            df[f"{col}_rollstd_{w}"] = shifted.rolling(w).std()

    for a in ANIMAL_ORDER:
        series = (df["特码_animal"] == a).astype(float).shift(1)
        for w in windows:
            df[f"target_hist_rate_{a}_{w}"] = series.rolling(w).mean()

    df["weekday"] = df[COLUMN_MAP["draw_time"]].dt.weekday
    df["day"] = df[COLUMN_MAP["draw_time"]].dt.day
    df["month"] = df[COLUMN_MAP["draw_time"]].dt.month
    df["timestamp"] = df[COLUMN_MAP["draw_time"]].astype("int64") // 10**9
    df["target"] = df["特码_animal"]

    drop_cols = [*NUM_COLS, *num_cols, *animal_cols, COLUMN_MAP["draw_time"]]
    df = df.drop(columns=drop_cols, errors="ignore")
    df = df.dropna().reset_index(drop=True)
    return df


def time_split(df: pd.DataFrame, train_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split = max(1, int(len(df) * train_ratio))
    return df.iloc[:split].copy(), df.iloc[split:].copy()


def train_and_predict(df_raw: pd.DataFrame, train_ratio: float = 0.8):
    model_df = build_features(df_raw)

    if len(model_df) < 20:
        raise ValueError("有效样本太少，建议至少 30 期以上")

    train_df, valid_df = time_split(model_df, train_ratio)

    if len(valid_df) < 3:
        raise ValueError("验证集太小，请调低训练比例或增加数据")

    le = LabelEncoder()
    le.fit(model_df["target"].astype(str))

    def prep(part: pd.DataFrame):
        X = part.drop(columns=["target"]).copy()
        y = le.transform(part["target"].astype(str))
        return X, y

    X_train, y_train = prep(train_df)
    X_valid, y_valid = prep(valid_df)

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(le.classes_),
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=3,
        random_state=42,
        eval_metric="mlogloss",
        tree_method="hist",
    )

    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

    proba_valid = model.predict_proba(X_valid)
    pred_valid = np.argmax(proba_valid, axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_valid, pred_valid)),
        "logloss": float(log_loss(y_valid, proba_valid, labels=list(range(len(le.classes_))))),
        "top4": float(
            np.mean([
                y_valid[i] in np.argsort(-proba_valid[i])[:min(4, len(le.classes_))]
                for i in range(len(y_valid))
            ])
        ),
    }

    X_next = model_df.drop(columns=["target"]).iloc[[-1]].copy()
    next_proba = model.predict_proba(X_next)[0]

    result = pd.DataFrame({
        "生肖": le.classes_,
        "概率": next_proba
    }).sort_values("概率", ascending=False).reset_index(drop=True)

    fi = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    pred_table = valid_df[["期号", "target"]].copy()
    pred_table["预测"] = le.inverse_transform(pred_valid)

    return metrics, result, fi, pred_table


def to_excel_bytes(result_df: pd.DataFrame, fi_df: pd.DataFrame, pred_df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        result_df.to_excel(writer, index=False, sheet_name="生肖概率")
        fi_df.to_excel(writer, index=False, sheet_name="特征重要性")
        pred_df.to_excel(writer, index=False, sheet_name="验证集预测")
    return output.getvalue()


st.title("上传 Excel → 自动分析 → 自动生成 4 肖推荐")
st.caption("支持 .xlsx 和 .csv。适合学习机器学习流程与特征工程。")

with st.expander("Excel / CSV 必要列名"):
    st.write("期号, 开奖时间, 平一, 平二, 平三, 平四, 平五, 平六, 特码")
    st.write("单元格格式必须类似：21 狗")

uploaded = st.file_uploader("上传 Excel 或 CSV 文件", type=["xlsx", "csv"])
train_ratio = st.slider("训练集比例", 0.6, 0.9, 0.8, 0.05)

if uploaded is not None:
    try:
        raw_preview = read_uploaded_file(uploaded)
        st.subheader("数据预览")
        st.dataframe(raw_preview.head(10), use_container_width=True)
    except Exception as e:
        st.error(f"文件读取失败：{e}")

if st.button("开始自动分析并生成 4 肖推荐", type="primary"):
    if uploaded is None:
        st.warning("请先上传文件")
    else:
        try:
            uploaded.seek(0)
            raw_df = read_uploaded_file(uploaded)

            with st.spinner("正在分析中..."):
                metrics, result_df, fi_df, pred_df = train_and_predict(raw_df, train_ratio=train_ratio)

            st.success("分析完成")

            c1, c2, c3 = st.columns(3)
            c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            c2.metric("Log Loss", f"{metrics['logloss']:.4f}")
            c3.metric("Top-4 命中率", f"{metrics['top4']:.4f}")

            st.subheader("自动推荐 4 肖")
            top4 = result_df.head(4)["生肖"].tolist()
            st.markdown(
                f"""
                <div style="padding:16px;border-radius:12px;background:#f2f7ff;font-size:22px;font-weight:700;">
                推荐 4 肖：{' / '.join(top4)}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.subheader("生肖概率分布")
            st.dataframe(result_df, use_container_width=True)

            st.subheader("特征重要性 Top 30")
            st.dataframe(fi_df.head(30), use_container_width=True)

            st.subheader("验证集：实际 vs 预测")
            st.dataframe(pred_df, use_container_width=True)

            excel_bytes = to_excel_bytes(result_df, fi_df, pred_df)
            st.download_button(
                label="下载分析结果 Excel",
                data=excel_bytes,
                file_name="4肖分析结果.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

        except Exception as e:
            st.error(f"运行失败：{e}")

st.markdown("---")
st.caption("说明：这是机器学习学习演示，不代表对随机开奖具备稳定预测能力。")
"""把原始 Steam 資料清理成分析與儀表板共用的資料表。
用法：python prepare.py <raw_parquet_1> [<raw_parquet_2> ...] <output_parquet>
資料：FronkonGames Steam Games Dataset（Hugging Face，2026-12-06 版，MIT）
"""
import ast
import sys
import numpy as np
import pandas as pd

*SRCS, OUT = sys.argv[1:]
SNAPSHOT = pd.Timestamp("2026-12-06")

COLS = ["AppID", "Name", "Release date", "Estimated owners", "Price", "Initial price", "DLC count",
        "Supported languages", "Windows", "Mac", "Linux", "Positive", "Negative", "Achievements",
        "Median playtime forever", "Developers", "Publishers", "Categories", "Genres", "Tags", "Uses AI"]
raw = pd.concat([pd.read_parquet(p, columns=COLS) for p in SRCS], ignore_index=True)
raw = raw.drop_duplicates("AppID")


def split_csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if isinstance(s, str) and s else []


def parse_langs(s):
    try:
        return len(ast.literal_eval(s)) if isinstance(s, str) and s.startswith("[") else 0
    except (ValueError, SyntaxError):
        return 0


SOFTWARE = {"Utilities", "Design & Illustration", "Animation & Modeling", "Education",
            "Video Production", "Game Development", "Audio Production", "Software Training",
            "Photo Editing", "Web Publishing", "Accounting"}

df = pd.DataFrame({
    "appid": raw.AppID,
    "name": raw.Name,
    "release": pd.to_datetime(raw["Release date"], format="mixed", errors="coerce"),
    "price": raw.Price,
    "initial_price": raw["Initial price"].fillna(raw.Price),
    "dlc_count": raw["DLC count"],
    "n_lang": raw["Supported languages"].map(parse_langs),
    "mac_linux": raw.Mac | raw.Linux,
    "positive": raw.Positive,
    "negative": raw.Negative,
    "achievements": raw.Achievements,
    "median_playtime_min": raw["Median playtime forever"],
    "developers": raw.Developers.map(split_csv),
    "publishers": raw.Publishers.map(split_csv),
    "categories": raw.Categories.map(split_csv),
    "genres": raw.Genres.map(split_csv),
    "tags": raw.Tags.map(split_csv),
    "uses_ai": raw["Uses AI"].astype("boolean"),
    "owners": raw["Estimated owners"],
})

junk = df.name.str.contains(r"Playtest|Soundtrack|OST\b|Demo\b|Dedicated Server|SDK",
                            case=False, na=True, regex=True)
software = df.genres.map(lambda g: len(g) > 0 and set(g) <= SOFTWARE)
df = df[~junk & ~software & df.release.notna() & (df.release <= SNAPSHOT)].copy()

df["year"] = df.release.dt.year.astype(int)
df["reviews"] = df.positive + df.negative
df["pos_ratio"] = (df.positive / df.reviews.replace(0, np.nan)).astype(float)
df["free"] = df.initial_price.eq(0) | df.genres.map(lambda g: "Free To Play" in g)
# 商業成功：評論 ≥ 500（銷量代理，約 1.5–3 萬套以上）；口碑：好評率 ≥ 80%
df["success"] = df.reviews >= 500
df["well_received"] = df.pos_ratio >= 0.80
df["acclaimed"] = df.success & df.well_received  # 叫好又叫座
own = df.owners.str.split(" - ", expand=True).astype(float)
df["owners_mid"] = (own[0] + own[1]) / 2
has = lambda c: df.categories.map(lambda cs: c in cs)
df["f_achievements"] = has("Steam Achievements")
df["f_cloud"] = has("Steam Cloud")
df["f_controller"] = has("Full controller support")
df["f_online_coop"] = has("Online Co-op")
df["f_online_pvp"] = has("Online PvP")
df["f_workshop"] = has("Steam Workshop")
df["f_multiplayer"] = has("Multi-player")
df["self_published"] = [bool(d) and set(d) == set(p) for d, p in zip(df.developers, df.publishers)]

df = df.drop(columns=["owners"]).reset_index(drop=True)
df.to_parquet(OUT, index=False)
print(f"raw={len(raw):,} clean={len(df):,} -> {OUT}")

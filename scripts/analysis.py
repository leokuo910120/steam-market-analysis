"""Steam 遊戲市場分析 v2
用法：python analysis.py <games_clean.parquet> <output_dir>
（games_clean.parquet 由 prepare.py 產生）
"""
import sys, json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG, RES = OUT / "figures", OUT / "results"
FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b5b5b5"
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#d0d0d0", "axes.labelcolor": TXT2,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
    "axes.axisbelow": True, "figure.dpi": 150, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left",
})


def save(fig, name, note=None):
    if note:
        fig.text(0.01, 0.01, note, fontsize=7.5, color=TXT2)
        fig.tight_layout(rect=(0, 0.035 * (1 + note.count("\n")), 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(FIG / name); plt.close(fig)


df = pd.read_parquet(SRC)
S = {"games_clean": len(df)}
SUCCESS_NOTE = "Commercial success (hit) = ≥500 reviews. Well received = ≥80% positive."

# 成功分析世代：2018–2025 上架（快照 2026-12-06，每款至少約 11 個月累積評論）
co = df[df.year.between(2018, 2025)].copy()
S["cohort"] = "2018–2025"
S["cohort_n"] = len(co)
S["cohort_success_rate"] = co.success.mean()
S["cohort_acclaimed_rate"] = co.acclaimed.mean()
S["hits_well_received_share"] = co.acclaimed.sum() / co.success.sum()
S["cohort_zero_review_share"] = (co.reviews == 0).mean()
S["cohort_under10_review_share"] = (co.reviews < 10).mean()
AVG = S["cohort_success_rate"]

# ---------- 1. 供給 ----------
yr = df[df.year.between(2012, 2026)].groupby("year").size()
S["releases_by_year"] = yr.to_dict()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(yr.index, yr.values, color=[BLUE] * (len(yr) - 1) + [ORANGE], width=0.7)
for x in [2015, 2020, 2025, 2026]:
    ax.annotate(f"{yr[x]:,}", (x, yr[x]), ha="center", va="bottom", fontsize=9, color=TXT,
                xytext=(0, 3), textcoords="offset points")
ax.set_title("Steam yearly game releases (excl. demos/playtests/software)")
ax.set_ylabel("Games released"); ax.grid(axis="x", visible=False)
save(fig, "01_releases_by_year.png", "2026 (orange) = Jan 1 – Dec 6, 2026.")

# ---------- 2. 集中度 ----------
r = co.reviews.sort_values(ascending=False).values
cum = r.cumsum() / r.sum()
for p in [0.01, 0.05, 0.10]:
    S[f"top{int(p*100)}pct_review_share"] = float(cum[int(len(r) * p) - 1])
S["median_reviews"] = float(np.median(r))
fig, ax = plt.subplots(figsize=(6.5, 4))
x = np.arange(1, len(r) + 1) / len(r) * 100
ax.plot(x, cum * 100, color=BLUE, lw=2)
for p, k in [(1, "top1pct_review_share"), (10, "top10pct_review_share")]:
    ax.axvline(p, color=GRAY, lw=1, ls="--")
    ax.annotate(f"Top {p}% = {S[k]*100:.0f}% of reviews", (p, S[k] * 100), xytext=(8, -14),
                textcoords="offset points", fontsize=9, color=TXT)
ax.set_xscale("log"); ax.set_xlim(0.01, 100); ax.set_ylim(0, 102)
ax.set_xlabel("Top X% of games (log scale)"); ax.set_ylabel("Cumulative share of all reviews (%)")
ax.set_title("Winner-take-all: review concentration, 2018–2025")
save(fig, "02_concentration.png")

# ---------- 3. 官方類型 ----------
GENRES = ["Action", "Adventure", "Casual", "Simulation", "Strategy", "RPG", "Sports", "Racing",
          "Massively Multiplayer"]
g = co.explode("genres"); g = g[g.genres.isin(GENRES)]
gstat = g.groupby("genres").agg(n=("appid", "size"), success_rate=("success", "mean"),
                                acclaimed_rate=("acclaimed", "mean"), median_reviews=("reviews", "median"))
gstat["hits_well_received"] = gstat.acclaimed_rate / gstat.success_rate
ge = df[df.year.isin([2019, 2025])].explode("genres")
growth = ge.groupby(["genres", "year"]).size().unstack()
gstat["growth_19_25"] = growth[2025] / growth[2019] - 1
gstat = gstat.sort_values("success_rate", ascending=False)
gstat.to_csv(RES / "genre_stats.csv")
mkt_growth = (df.year == 2025).sum() / (df.year == 2019).sum() - 1
S["market_growth_19_25"] = mkt_growth
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(gstat.growth_19_25 * 100, gstat.success_rate * 100, s=np.sqrt(gstat.n) * 4,
           color=BLUE, alpha=0.85, edgecolor="white", linewidth=2)
for name, row in gstat.iterrows():
    ax.annotate(name, (row.growth_19_25 * 100, row.success_rate * 100), xytext=(7, 4),
                textcoords="offset points", fontsize=9, color=TXT)
ax.axhline(AVG * 100, color=GRAY, ls="--", lw=1); ax.axvline(mkt_growth * 100, color=GRAY, ls="--", lw=1)
ax.set_xlabel("Supply growth, releases 2025 vs 2019 (%)"); ax.set_ylabel("Hit rate (≥500 reviews), 2018–2025 releases (%)")
ax.set_title("Genre map: competition growth vs. chance of a hit")
save(fig, "03_genre_map.png", SUCCESS_NOTE + " Dashed lines = market average. Bubble size = # games.")

# ---------- 4. 定價（首發原價） ----------
paid = co[~co.free]
bins = [0, 4.99, 9.99, 14.99, 19.99, 29.99, 1e9]
labels = ["<$5", "$5–9.99", "$10–14.99", "$15–19.99", "$20–29.99", "$30+"]
paid = paid.assign(band=pd.cut(paid.initial_price, bins=bins, labels=labels, include_lowest=True))
pstat = paid.groupby("band", observed=True).agg(n=("appid", "size"), success_rate=("success", "mean"),
                                                median_reviews=("reviews", "median"), acclaimed_rate=("acclaimed", "mean"))
free = co[co.free]
pstat.loc["Free"] = [len(free), free.success.mean(), free.reviews.median(), free.acclaimed.mean()]
pstat = pstat.reindex(["Free"] + labels)
pstat.to_csv(RES / "price_stats.csv")
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(pstat.index, pstat.success_rate * 100, color=[GRAY] + [BLUE] * len(labels), width=0.65)
for b, (_, row) in zip(bars, pstat.iterrows()):
    ax.annotate(f"{row.success_rate*100:.1f}%\n(n={int(row.n):,})", (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center", va="bottom", fontsize=8, color=TXT, xytext=(0, 2), textcoords="offset points")
ax.set_ylabel("Hit rate (%)"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, pstat.success_rate.max() * 130)
ax.set_title("Hit rate (≥500 reviews) by launch price, 2018–2025 releases")
save(fig, "04_price_success.png", SUCCESS_NOTE + " Price = initial (launch) price, not current discounted price.")

# ---------- 5. 功能 lift + 語言 ----------
feat = pd.DataFrame({
    "Steam Achievements": co.f_achievements, "Steam Cloud": co.f_cloud,
    "Full controller support": co.f_controller, "Online Co-op": co.f_online_coop,
    "Online PvP": co.f_online_pvp, "Steam Workshop": co.f_workshop,
    "Mac or Linux build": co.mac_linux, "10+ languages": co.n_lang >= 10,
    "Self-published": co.self_published,
})
rows = [{"feature": f, "share_of_games": feat[f].mean(), "success_with": co.success[feat[f]].mean(),
         "success_without": co.success[~feat[f]].mean()} for f in feat]
fstats = pd.DataFrame(rows); fstats["lift_x"] = fstats.success_with / fstats.success_without
fstats = fstats.sort_values("lift_x"); fstats.to_csv(RES / "feature_lift.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh(fstats.feature, fstats.lift_x, color=[BLUE if v >= 1 else ORANGE for v in fstats.lift_x], height=0.6)
ax.axvline(1, color=TXT2, lw=1)
for i, v in enumerate(fstats.lift_x):
    ax.text(v + 0.05, i, f"{v:.1f}×", va="center", fontsize=8.5, color=TXT)
ax.set_xlabel("Hit rate with feature ÷ without"); ax.grid(axis="y", visible=False)
ax.set_title("Store features vs. hit rate (correlation, not causation)")
save(fig, "05_feature_lift.png", SUCCESS_NOTE + " 2018–2025 releases.")
co["lang_band"] = pd.cut(co.n_lang, [-1, 1, 3, 6, 10, 1000], labels=["1", "2–3", "4–6", "7–10", "11+"])
co.groupby("lang_band", observed=True).agg(n=("appid", "size"), success_rate=("success", "mean"), acclaimed_rate=("acclaimed", "mean")).to_csv(RES / "language_stats.csv")

# ---------- 6. 使用者標籤：利基分析 ----------
# 注意 1：標籤只存在於「至少有 1 則評論」的遊戲，所以這一節的母體是有評論的遊戲。
# 注意 2：Steam 的標籤詞彙會隨時間改變（例如 Turn-Based 被拆成 Turn-Based Combat/Tactics），
#         跨年份比較同一標籤的數量會失真，所以只看近期（2021–2025）同一時期的供給與成功率。
rv = co[(co.reviews > 0) & co.year.between(2021, 2025)]
S["tag_universe"] = "reviewed games released 2021–2025"
S["tag_universe_n"] = len(rv)
S["tag_universe_success_rate"] = rv.success.mean()
TAVG = S["tag_universe_success_rate"]
# 排除太泛的類型／描述性標籤與成人內容標籤，保留玩法、題材與利基標籤
EXCLUDE = {"Indie", "Singleplayer", "Casual", "Action", "Adventure", "Simulation", "Strategy", "RPG",
           "2D", "3D", "Early Access", "Free to Play", "Multiplayer", "Controller", "Great Soundtrack",
           "Sports", "Racing", "Massively Multiplayer", "Colorful", "Atmospheric", "Stylized", "Cute",
           "Funny", "Family Friendly", "Realistic", "Cartoony", "Cartoon", "Minimalist", "Beautiful",
           "Classic", "Addictive", "Short", "Masterpiece", "Replay Value", "Immersive", "Linear",
           "Software", "Utilities", "Education", "Design & Illustration", "Gaming", "Cinematic",
           "Moddable", "Experimental", "Old School", "Hand-drawn", "Emotional", "Fast-Paced",
           "Difficult", "Dark", "Memes", "Soundtrack", "Tutorial", "Mouse only",
           "Hentai", "NSFW", "Sexual Content", "Nudity", "Mature", "Gore", "Violent"}
t = rv[["appid", "tags", "success", "acclaimed", "reviews", "pos_ratio", "initial_price"]].explode("tags").dropna(subset=["tags"])
t = t[~t.tags.isin(EXCLUDE)]
tstat = t.groupby("tags").agg(n=("appid", "size"), success_rate=("success", "mean"),
                              acclaimed_rate=("acclaimed", "mean"), median_reviews=("reviews", "median"), median_pos=("pos_ratio", "median"),
                              median_price=("initial_price", "median"))
tstat = tstat[tstat.n >= 300].copy()
tstat["success_index"] = tstat.success_rate / TAVG
tstat["hits_well_received"] = tstat.acclaimed_rate / tstat.success_rate
tstat = tstat.sort_values("success_rate", ascending=False)
tstat.round(4).to_csv(RES / "tag_niche_stats.csv")
S["n_tags_analyzed"] = len(tstat)
SUP_MED = tstat.n.median()
S["tag_supply_median"] = SUP_MED

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(tstat.n, tstat.success_rate * 100, s=28, color=GRAY, alpha=0.6, edgecolor="white", linewidth=0.8)
niche = tstat[(tstat.n < SUP_MED * 2)].head(10)
crowd = tstat[tstat.n >= tstat.n.quantile(0.8)].sort_values("success_rate").head(6)
ax.scatter(niche.n, niche.success_rate * 100, s=50, color=BLUE, edgecolor="white", linewidth=1.5)
ax.scatter(crowd.n, crowd.success_rate * 100, s=50, color=ORANGE, edgecolor="white", linewidth=1.5)
texts = [ax.text(row.n, row.success_rate * 100, name, fontsize=8.5, color=TXT)
         for name, row in pd.concat([niche, crowd]).iterrows()]
try:
    from adjustText import adjust_text
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6))
except ImportError:
    pass
ax.axhline(TAVG * 100, color=TXT2, ls="--", lw=1)
ax.text(ax.get_xlim()[1] if False else tstat.n.max(), TAVG * 100, "average ", ha="right", va="bottom", fontsize=8, color=TXT2)
ax.set_xscale("log")
ax.set_xlabel("Supply: # reviewed games with this tag, released 2021–2025 (log scale)")
ax.set_ylabel("Hit rate (%)")
ax.set_title("Niche map: Steam user tags")
save(fig, "06_tag_niche_map.png",
     f"Tags on ≥300 games; adult tags excluded. Blue = highest hit rate among smaller niches; orange = crowded tags with low hit rate.\n{SUCCESS_NOTE}")

# 標籤組合
pairs = {}
focus = set(tstat.index)
for tags, ok in zip(rv.tags, rv.success):
    ts = sorted(set(tags) & focus)
    for a, b in combinations(ts, 2):
        n, s = pairs.get((a, b), (0, 0)); pairs[(a, b)] = (n + 1, s + ok)
pstat2 = pd.DataFrame([{"tag_a": a, "tag_b": b, "n": n, "success_rate": s / n} for (a, b), (n, s) in pairs.items() if n >= 150])
pstat2["success_index"] = pstat2.success_rate / TAVG
pstat2 = pstat2.sort_values("success_rate", ascending=False)
pstat2.round(4).to_csv(RES / "tag_pair_stats.csv", index=False)

# ---------- 7. AI 使用 ----------
ai_share = df[df.year.between(2021, 2026)].groupby("year").uses_ai.mean()
S["ai_share_by_year"] = ai_share.round(4).to_dict()
ai = df[df.year.isin([2024, 2025]) & df.uses_ai.notna()]
aistat = ai.groupby("uses_ai").agg(n=("appid", "size"), success_rate=("success", "mean"), acclaimed_rate=("acclaimed", "mean"),
                                   median_reviews=("reviews", "median"), zero_review_share=("reviews", lambda s: (s == 0).mean()),
                                   median_pos=("pos_ratio", "median"))
aistat.to_csv(RES / "ai_stats.csv")
S["ai_2024_25"] = {("ai" if k else "no_ai"): v for k, v in aistat.round(4).to_dict(orient="index").items()}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
ax.bar(ai_share.index, ai_share.values * 100, color=[BLUE] * (len(ai_share) - 1) + [ORANGE], width=0.65)
for x_, v in ai_share.items():
    ax.annotate(f"{v*100:.0f}%", (x_, v * 100), ha="center", va="bottom", fontsize=9, color=TXT,
                xytext=(0, 2), textcoords="offset points")
ax.set_title("Share of new releases disclosing AI use"); ax.set_ylabel("% of releases"); ax.grid(axis="x", visible=False)
ax = axes[1]
lab = ["No AI disclosed", "AI disclosed"]
vals = [aistat.loc[False, "success_rate"] * 100, aistat.loc[True, "success_rate"] * 100]
b = ax.bar(lab, vals, color=[GRAY, BLUE], width=0.55)
for bb, v, n in zip(b, vals, [aistat.loc[False, "n"], aistat.loc[True, "n"]]):
    ax.annotate(f"{v:.1f}%\n(n={int(n):,})", (bb.get_x() + bb.get_width() / 2, v), ha="center", va="bottom",
                fontsize=9, color=TXT, xytext=(0, 2), textcoords="offset points")
ax.set_ylim(0, max(vals) * 1.35)
ax.set_title("Hit rate (≥500 reviews), 2024–2025 releases"); ax.set_ylabel("Hit rate (%)"); ax.grid(axis="x", visible=False)
save(fig, "07_ai_use.png", "AI = developer disclosed generative-AI content (Steam disclosure rule began Jan 2024, so earlier years are not comparable). 2026 = through Dec 6.\n" + SUCCESS_NOTE)

# ---------- 8. Logistic regression ----------
try:
    from sklearn.linear_model import LogisticRegression
    X = feat.astype(int).copy()
    X["log_initial_price"] = np.log1p(co.initial_price); X["free"] = co.free.astype(int)
    for gn in GENRES[:8]:
        X[f"genre_{gn}"] = co.genres.map(lambda g, gn=gn: gn in g).astype(int)
    X["year"] = co.year - 2018
    lr = LogisticRegression(max_iter=3000).fit(X, co.success)
    coef = pd.Series(np.exp(lr.coef_[0]), index=X.columns).sort_values(ascending=False)
    coef.rename("odds_ratio").round(3).to_csv(RES / "logit_odds_ratios.csv")
    S["logit_odds_ratios"] = coef.round(2).to_dict()
except ImportError:
    pass

# ---------- 9. 叫好 vs 叫座 ----------
hits = co[co.success]
S["n_hits"] = len(hits)
hq = hits.assign(quadrant=np.where(hits.well_received, "Hit & well received", "Hit but divisive (<80%)"))
top_div = hits[~hits.well_received].sort_values("reviews", ascending=False).head(25)
top_div[["name", "year", "reviews", "pos_ratio", "initial_price", "free"]].round(3).to_csv(RES / "hits_divisive_top25.csv", index=False)
# 用付費 vs 免費、價格帶、AI 看口碑差異
S["hits_well_received_free"] = hits[hits.free].well_received.mean()
S["hits_well_received_paid"] = hits[~hits.free].well_received.mean()
big = hits[hits.reviews >= 10000]
S["bighits_n"] = len(big); S["bighits_well_received"] = big.well_received.mean()
S["bighits_well_received_free"] = big[big.free].well_received.mean()
S["bighits_well_received_paid"] = big[~big.free].well_received.mean()
# 標籤四象限：命中率 vs 命中作品的好評比例
tq = tstat.copy()
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(tq.success_rate * 100, tq.hits_well_received * 100, s=28, color=GRAY, alpha=0.6, edgecolor="white", linewidth=0.8)
xm, ym = TAVG * 100, (rv.acclaimed.sum() / rv.success.sum()) * 100
S["tag_universe_hits_well_received"] = ym / 100
star = tq[(tq.success_rate * 100 > xm) & (tq.hits_well_received * 100 > ym)].sort_values("acclaimed_rate", ascending=False).head(8)
div = tq[(tq.success_rate * 100 > xm)].sort_values("hits_well_received").head(6)
ax.scatter(star.success_rate * 100, star.hits_well_received * 100, s=50, color=BLUE, edgecolor="white", linewidth=1.5)
ax.scatter(div.success_rate * 100, div.hits_well_received * 100, s=50, color=ORANGE, edgecolor="white", linewidth=1.5)
texts = [ax.text(r.success_rate * 100, r.hits_well_received * 100, n, fontsize=8.5, color=TXT) for n, r in pd.concat([star, div]).iterrows()]
try:
    from adjustText import adjust_text
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6))
except ImportError:
    pass
ax.axvline(xm, color=TXT2, ls="--", lw=1); ax.axhline(ym, color=TXT2, ls="--", lw=1)
ax.set_xlabel("Hit rate: % of games reaching ≥500 reviews"); ax.set_ylabel("Of those hits, % well received (≥80% positive)")
ax.set_title("Sells vs. loved: Steam user tags")
ax.text(0.98, 0.97, "Sells AND loved", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=BLUE)
ax.text(0.98, 0.03, "Sells but divisive", transform=ax.transAxes, ha="right", fontsize=9, color=ORANGE)
save(fig, "08_sells_vs_loved.png", "Reviewed games released 2021–2025; tags on ≥300 games; adult tags excluded. Dashed lines = averages.")
tq.sort_values("acclaimed_rate", ascending=False).round(4).to_csv(RES / "tag_niche_stats.csv")

(RES / "stats.json").write_text(json.dumps(S, indent=2, default=float, ensure_ascii=False))
print(json.dumps(S, indent=1, default=float, ensure_ascii=False))
for name, tb in [("genre", gstat), ("price", pstat), ("feature", fstats)]:
    print("\n==", name); print(tb.round(3).to_string())
print("\n== tags top 25"); print(tstat.head(25).round(3).to_string()); print(niche.index.tolist(), crowd.index.tolist())
print("\n== tags bottom 12"); print(tstat.tail(12).round(3).to_string())
print("\n== pairs top 15"); print(pstat2.head(15).round(3).to_string())
print("\n== star", star.index.tolist(), "\n== divisive", div.round(3).to_string())
print(top_div.head(15).to_string())

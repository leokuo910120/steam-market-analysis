"""Steam 遊戲市場互動式儀表板
執行：streamlit run app.py
資料：data/games_clean.parquet（由 scripts/prepare.py 產生）
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Steam 遊戲市場分析", page_icon="🎮", layout="wide")

DATA = Path(__file__).parent / "data" / "games_clean.parquet"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b5b5b5"
SNAPSHOT = "2026-12-06"
ADULT = {"Hentai", "NSFW", "Sexual Content", "Nudity", "Mature"}
GENERIC = {"Indie", "Singleplayer", "Casual", "Action", "Adventure", "Simulation", "Strategy", "RPG",
           "2D", "3D", "Early Access", "Free to Play", "Multiplayer", "Controller", "Great Soundtrack",
           "Sports", "Racing", "Massively Multiplayer", "Colorful", "Atmospheric", "Stylized", "Cute",
           "Funny", "Family Friendly", "Realistic", "Cartoony", "Cartoon", "Minimalist", "Beautiful",
           "Classic", "Addictive", "Short", "Masterpiece", "Replay Value", "Immersive", "Linear",
           "Gore", "Violent", "Gaming", "Cinematic", "Moddable", "Experimental", "Old School",
           "Hand-drawn", "Emotional", "Fast-Paced", "Difficult", "Dark", "Memes", "Soundtrack"}
GENRES = ["Action", "Adventure", "Casual", "Simulation", "Strategy", "RPG", "Sports", "Racing",
          "Massively Multiplayer"]
PRICE_BINS = [-0.01, 0, 4.99, 9.99, 14.99, 19.99, 29.99, 1e9]
PRICE_LABELS = ["Free", "<$5", "$5–9.99", "$10–14.99", "$15–19.99", "$20–29.99", "$30+"]


@st.cache_data
def load():
    df = pd.read_parquet(DATA)
    df["tags"] = df.tags.map(list)
    df["genres"] = df.genres.map(list)
    df["price_band"] = pd.cut(df.initial_price.where(~df.free, 0), PRICE_BINS, labels=PRICE_LABELS)
    return df


@st.cache_data
def tag_options(df):
    counts = df.tags.explode().value_counts()
    return [t for t in counts.index if t not in ADULT and counts[t] >= 50]


df = load()

# ---------------- Sidebar ----------------
st.sidebar.header("篩選條件")
y0, y1 = st.sidebar.slider("上架年份", 2010, 2026, (2018, 2025))
pmax = st.sidebar.slider("首發價格上限（USD）", 0, 70, 70)
sel_genres = st.sidebar.multiselect("官方類型（符合任一）", GENRES)
sel_tags = st.sidebar.multiselect("使用者標籤（須全部符合）", tag_options(df),
                                  help="標籤只出現在至少有 1 則評論的遊戲上")
ai_mode = st.sidebar.radio("生成式 AI 揭露", ["全部", "排除使用 AI", "只看使用 AI"], horizontal=False)

st.sidebar.header("「成功」的定義")
min_reviews = st.sidebar.number_input("評論數至少", 10, 100000, 500, step=100)
min_pos = st.sidebar.slider("好評率至少（%）", 50, 100, 80) / 100

f = df[df.year.between(y0, y1) & (df.initial_price <= pmax)]
if sel_genres:
    f = f[f.genres.map(lambda g: any(x in g for x in sel_genres))]
if sel_tags:
    need = set(sel_tags)
    f = f[f.tags.map(lambda t: need <= set(t))]
if ai_mode == "排除使用 AI":
    f = f[f.uses_ai.eq(False)]
elif ai_mode == "只看使用 AI":
    f = f[f.uses_ai.eq(True)]
f = f.assign(success=(f.reviews >= min_reviews) & (f.pos_ratio >= min_pos))

# ---------------- Header & KPIs ----------------
st.title("🎮 Steam 遊戲市場分析")
st.caption(f"資料：FronkonGames Steam Games Dataset（MIT），快照 {SNAPSHOT}，已排除 Demo／Playtest／原聲帶／純軟體。"
           f"目前定義的成功：評論 ≥ {min_reviews:,} 且好評率 ≥ {min_pos:.0%}。")

if f.empty:
    st.warning("沒有符合條件的遊戲，請放寬篩選條件。")
    st.stop()

base_rate = ((df.year.between(y0, y1)) & (df.reviews >= min_reviews) & (df.pos_ratio >= min_pos)).sum() / \
    max(df.year.between(y0, y1).sum(), 1)
k1, k2, k3, k4 = st.columns(4)
k1.metric("遊戲數", f"{len(f):,}")
k2.metric("成功率", f"{f.success.mean():.1%}", f"{(f.success.mean() - base_rate) * 100:+.1f} pp vs 同期大盤")
k3.metric("評論數中位數", f"{f.reviews.median():,.0f}")
k4.metric("沒有任何評論的比例", f"{(f.reviews == 0).mean():.0%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["市場供給", "標籤利基", "定價", "功能", "遊戲清單"])

# ---------------- Tab 1: supply ----------------
with tab1:
    c1, c2 = st.columns(2)
    yr = f.groupby("year").agg(games=("appid", "size"), success_rate=("success", "mean")).reset_index()
    fig = px.bar(yr, x="year", y="games", title="每年上架數", labels={"year": "年份", "games": "遊戲數"},
                 color_discrete_sequence=[BLUE])
    fig.update_traces(hovertemplate="%{x}：%{y:,} 款<extra></extra>")
    c1.plotly_chart(fig, width="stretch")
    r = np.sort(f.reviews.values)[::-1]
    if r.sum() > 0:
        cum = r.cumsum() / r.sum()
        idx = np.unique(np.geomspace(1, len(r), 300).astype(int)) - 1
        conc = pd.DataFrame({"top_pct": (idx + 1) / len(r) * 100, "share": cum[idx] * 100})
        fig = px.line(conc, x="top_pct", y="share", log_x=True, title="評論集中度（贏者全拿程度）",
                      labels={"top_pct": "前 X% 的遊戲", "share": "拿走的評論比例 (%)"},
                      color_discrete_sequence=[BLUE])
        fig.update_traces(hovertemplate="前 %{x:.2f}% 的遊戲拿走 %{y:.0f}% 評論<extra></extra>")
        c2.plotly_chart(fig, width="stretch")
        top1 = cum[max(int(len(r) * 0.01) - 1, 0)]
        c2.caption(f"前 1% 的遊戲拿走 {top1:.0%} 的評論。")
    st.caption("2026 年資料只到 12 月 6 日；越新的遊戲累積評論的時間越短，成功率會偏低。")

# ---------------- Tab 2: tags ----------------
with tab2:
    cc1, cc2 = st.columns([3, 1])
    min_n = cc1.slider("標籤至少出現在幾款遊戲上", 50, 1000, 300, step=50)
    hide_generic = cc2.checkbox("隱藏泛用標籤", True, help="例如 Indie、2D、Colorful 這類幾乎不區分玩法的標籤")
    rv = f[f.reviews > 0]
    t = rv[["appid", "tags", "success", "reviews", "initial_price"]].explode("tags").dropna(subset=["tags"])
    t = t[~t.tags.isin(ADULT | set(sel_tags) | (GENERIC if hide_generic else set()))]
    ts = t.groupby("tags").agg(games=("appid", "size"), success_rate=("success", "mean"),
                               median_reviews=("reviews", "median"), median_price=("initial_price", "median"))
    ts = ts[ts.games >= min_n].reset_index()
    if ts.empty:
        st.info("沒有標籤達到門檻，請調低數量門檻或放寬篩選。")
    else:
        avg = rv.success.mean()
        ts["vs_avg"] = ts.success_rate / avg if avg > 0 else np.nan
        fig = px.scatter(ts, x="games", y="success_rate", log_x=True, hover_name="tags",
                         title="標籤利基地圖：供給量 vs 成功率（左上＝供給少、成功率高）",
                         labels={"games": "有此標籤的遊戲數（有評論者）", "success_rate": "成功率"},
                         hover_data={"median_reviews": ":,.0f", "median_price": ":$.2f", "games": ":,"},
                         color_discrete_sequence=[BLUE])
        fig.add_hline(y=avg, line_dash="dash", line_color=GRAY, annotation_text="平均")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        show = ts.sort_values("success_rate", ascending=False).rename(columns={
            "tags": "標籤", "games": "遊戲數", "success_rate": "成功率", "median_reviews": "評論中位數",
            "median_price": "首發價中位數", "vs_avg": "相對平均倍數"})
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "成功率": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=float(show["成功率"].max())),
            "首發價中位數": st.column_config.NumberColumn(format="$%.2f"),
            "相對平均倍數": st.column_config.NumberColumn(format="%.2f×")})
        st.caption("母體為至少有 1 則評論的遊戲（Steam 只對有評論的遊戲顯示使用者標籤）。已排除成人內容標籤。")

# ---------------- Tab 3: price ----------------
with tab3:
    ps = f.groupby("price_band", observed=True).agg(games=("appid", "size"), success_rate=("success", "mean"),
                                                     median_reviews=("reviews", "median")).reset_index()
    fig = px.bar(ps, x="price_band", y="success_rate", title="各首發價格帶的成功率",
                 labels={"price_band": "首發價格帶", "success_rate": "成功率"},
                 hover_data={"games": ":,", "median_reviews": ":,.0f"},
                 color="price_band", color_discrete_map={**{p: BLUE for p in PRICE_LABELS}, "Free": GRAY})
    fig.update_layout(showlegend=False); fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("價格用首發原價（不是折扣後的現價）。高價和成功的關係有反向因果：大預算作品才敢定高價。")

# ---------------- Tab 4: features ----------------
with tab4:
    feats = {"Steam 成就": f.f_achievements, "雲端存檔": f.f_cloud, "完整控制器支援": f.f_controller,
             "線上合作": f.f_online_coop, "線上 PvP": f.f_online_pvp, "創意工坊": f.f_workshop,
             "Mac / Linux 版本": f.mac_linux, "10 種以上語言": f.n_lang >= 10, "自行發行": f.self_published}
    rows = []
    for name, m in feats.items():
        if m.sum() > 0 and (~m).sum() > 0:
            w, wo = f.success[m].mean(), f.success[~m].mean()
            rows.append({"功能": name, "有此功能的比例": m.mean(), "有：成功率": w, "沒有：成功率": wo,
                         "倍數": w / wo if wo > 0 else np.nan})
    fl = pd.DataFrame(rows).sort_values("倍數")
    fig = px.bar(fl, x="倍數", y="功能", orientation="h", title="有這項功能的遊戲，成功率是沒有的幾倍？",
                 hover_data={"有：成功率": ":.1%", "沒有：成功率": ":.1%", "有此功能的比例": ":.0%"},
                 color_discrete_sequence=[BLUE])
    fig.add_vline(x=1, line_color=GRAY)
    st.plotly_chart(fig, width="stretch")
    st.caption("這是相關性，不是因果。成就、雲端存檔等多半代表製作完整度，本身未必帶來銷量。")

# ---------------- Tab 5: game list ----------------
with tab5:
    q = st.text_input("搜尋遊戲名稱")
    g = f if not q else f[f.name.str.contains(q, case=False, na=False)]
    g = g.sort_values("reviews", ascending=False).head(300)
    out = pd.DataFrame({
        "遊戲": g.name, "上架": g.release.dt.date, "首發價": g.initial_price, "評論數": g.reviews,
        "好評率": g.pos_ratio * 100, "成功": g.success, "標籤": g.tags.map(lambda t: ", ".join(t[:5])),
        "Steam 頁面": "https://store.steampowered.com/app/" + g.appid.astype(str)})
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        "首發價": st.column_config.NumberColumn(format="$%.2f"),
        "好評率": st.column_config.NumberColumn(format="%.0f%%"),
        "Steam 頁面": st.column_config.LinkColumn(display_text="開啟")})
    st.caption("依評論數排序，最多顯示 300 款。")

import pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import engine

st.set_page_config(page_title="马股短线分析", layout="wide")
st.title("马股短线分析")
st.caption("行情来自 Yahoo Finance，可能延迟约 15 分钟或更久。下单前请以券商 App 的价格为准。仅供研究，不是投资建议。")

with st.sidebar:
    st.header("我的设定")
    engine.CAPITAL = st.number_input("本金 RM", 1000, 10_000_000, 10000, 1000)
    engine.RISK_PCT = st.slider("每笔最多亏本金 %", 0.5, 3.0, 1.0, 0.5) / 100
    engine.MAX_POS = st.slider("最多同时持有", 1, 5, 3)
    engine.HOLD_DAYS = st.slider("持有天数", 3, 5, 5)
    engine.MIN_PRICE = st.number_input("最低股价 RM", 0.05, 100.0, 0.30, 0.05)
    engine.MIN_VALUE_RM = st.number_input("20日平均成交额下限（百万 RM）", 0.1, 100.0, 2.0, 0.5) * 1e6
    engine.MIN_RR = st.slider("最低风险回报比", 1.0, 3.0, 1.5, 0.1)
    engine.COST = st.slider("来回交易成本 %", 0.2, 3.0, 1.0, 0.1) / 100
    codes = st.text_area("只分析这些代码（可空白；如 Shariah 清单）", placeholder="5347, 8869, 0166")
    engine.ONLY_CODES = [c for c in codes.replace("，", ",").replace(",", " ").split() if c]
    st.subheader("评分权重")
    names = dict(vol="进出量", mom="动能", trend="趋势", pos="位置", value="基本面")
    engine.WEIGHTS = {k: st.slider(v, 0, 50, engine.WEIGHTS[k]) for k, v in names.items()}
    go_btn = st.button("运行分析", type="primary", width="stretch")

if go_btn:
    with st.spinner("分析中，需要几分钟…"):
        try:
            st.session_state.res = engine.run()
        except Exception as e:
            st.error(f"分析失败：{e}")

@st.cache_data(ttl=60, show_spinner=False)
def quote(ticker, period, interval):
    d = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    return d[["Open", "High", "Low", "Close", "Volume"]].dropna() if len(d) else d

def status(price, p):
    if price <= p["stop"]: return "跌破止损：不买；已持有就卖"
    if price >= p["t1"]: return "已到第一目标：不追"
    if price < p["buy_lo"]: return "低于买进区：等重新站回"
    if price <= p["buy_hi"]: return "在买进区间内"
    return "高于买进区：等回调"

@st.fragment(run_every=60)
def chart(ticker, plan):
    view = st.radio("图表", ["今天走势", "日线"], horizontal=True)
    try:
        d = quote(ticker, "1d", "5m") if view == "今天走势" else quote(ticker, "1y", "1d")
    except Exception as e:
        st.warning(f"暂时拿不到行情：{e}"); return
    if d.empty:
        st.info("没有行情数据（可能休市）。"); return
    price = float(d.Close.iloc[-1])
    st.metric("最新价", f"RM {price:.3f}", help="每 60 秒刷新")
    st.caption(f"数据时间：{d.index[-1]:%d-%m %H:%M}")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    if view == "日线":
        ma = {n: d.Close.rolling(n).mean() for n in (10, 20, 50)}
        d = d.tail(120)
        for n, m in ma.items():
            fig.add_scatter(x=d.index, y=m.tail(120), name=f"MA{n}", line=dict(width=1), row=1, col=1)
    fig.add_candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="价格", row=1, col=1)
    fig.add_bar(x=d.index, y=d.Volume, name="成交量", row=2, col=1)
    if plan:
        st.write(f"**{status(price, plan)}**")
        fig.add_hrect(y0=plan["buy_lo"], y1=plan["buy_hi"], opacity=0.15, fillcolor="green", line_width=0, row=1, col=1)
        for key, label, color in (("stop", "止损", "red"), ("s1", "支撑", "gray"), ("t1", "目标1/压力", "green"), ("t2", "目标2", "green")):
            fig.add_hline(y=plan[key], line_dash="dot", line_color=color, annotation_text=f"{label} {plan[key]:.3f}", row=1, col=1)
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

res = st.session_state.get("res")
plans = {}
if res:
    st.subheader(f"精选结果（按 {res['asof']} 收市数据）")
    if res["note"]: st.warning(res["note"])
    st.caption(f"分析了 {res['count']} 只。改设定后要重新按「运行分析」。")
    nbuy = sum(not r["why"] for r in res["rows"])
    (st.success if nbuy else st.warning)(f"{len(res['rows'])} 只候选中，{nbuy} 只符合全部条件（可以买）。" + ("" if nbuy else "今天建议空仓观望，下面仍列出分数最高的供参考。"))
    from collections import Counter
    cnt = Counter(w.split("（")[0].split("，")[0].split(" 1:")[0] for r in res["rows"] for w in r["why"])
    if cnt:
        with st.expander("为什么不买？各门槛卡住了几只", expanded=not nbuy):
            st.table(pd.DataFrame(cnt.most_common(), columns=["原因", "只数"]))
            st.caption("卡住最多的那一项，就是该考虑放宽的设定。")
    if True:
        st.dataframe(pd.DataFrame([{"结论": "✅ 可以买" if not r["why"] else "⛔ 不买", "不买原因": "；".join(r["why"]),
            "代码": r["ticker"][:4], "公司": r["name"], "KLSE Screener": f"https://www.klsescreener.com/v2/charting/chart/{r['ticker'][:4]}", "总分": r["total"],
            "收市": r["close"], "买进": f"{r['buy_lo']:.3f}-{r['buy_hi']:.3f}", "止损": r["stop"],
            "目标1": r["t1"], "目标2": r["t2"], "回报比": r["rr"], "lot": r["lots"]} for r in res["rows"]]),
            hide_index=True, width="stretch",
            column_config={"KLSE Screener": st.column_config.LinkColumn("实时图表", display_text="打开")})
        plans = {r["ticker"][:4]: r for r in res["top"]}
    with st.expander("回测（先看这里再决定要不要用真钱）"):
        st.write(res["backtest"])
    st.download_button("下载完整报告（含新闻）", res["report"], f"bursa_{res['asof']}.html", "text/html")

st.subheader("走势图")
pick = st.selectbox("选精选股", ["（自己输入代码）"] + list(plans), index=1 if plans else 0)
code = st.text_input("股票代码", "1155") if pick not in plans else pick
code = code.strip()
c1, c2, c3 = st.columns(3)
c1.link_button("📈 KLSE Screener 图表（盯盘）", f"https://www.klsescreener.com/v2/charting/chart/{code}", width="stretch")
c2.link_button("📄 公告、季报、财务", f"https://www.klsescreener.com/v2/stocks/view/{code}", width="stretch")
c3.link_button("📰 Google 新闻", f"https://news.google.com/search?q={code}%20Bursa%20when%3A30d", width="stretch")
st.caption("实时价请在 KLSE Screener（需订阅实时方案）或你的券商 App 查看；下面的图可能延迟。")
chart(code + ".KL", plans.get(code))

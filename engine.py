# 分析引擎（设置由 app.py 传入，以下是默认值）
WEIGHTS = dict(trend=15, vol=35, mom=20, pos=15, value=15)
NOTE = ""
CAPITAL       = 10000   # 投资本金 RM
RISK_PCT      = 0.01    # 每笔最多亏本金的 1%（RM100）
MIN_VALUE_RM  = 2e6     # 20日平均成交额下限 RM
MIN_PRICE     = 0.30    # 排除仙股
MIN_RR        = 1.5     # 最低风险回报比
MAX_POS       = 3       # 最多同时持有几只
HOLD_DAYS     = 5       # 最长持有交易日
COST          = 0.01    # 回测假设的来回成本（佣金、印花税、价差）
ONLY_CODES    = []      # 只分析指定股票（如你的 Shariah 清单）：["5347","8869"]

import re, html, warnings
import numpy as np, pandas as pd, yfinance as yf, requests
import xml.etree.ElementTree as ET
from datetime import datetime
from zoneinfo import ZoneInfo
from urllib.parse import quote
warnings.filterwarnings("ignore")

FALLBACK = "1155 1023 1295 5347 5183 8869 6947 4065 1961 2445 5225 5819 1066 6012 4863 3182 5285 5296 4197 5398 3816 6033 5681 4707 6742 4677 5211 0166 5005 3867 7113 5168 7277 1015 5288 8664 5249 3336 0128 0097 1082 2488".split()

# ---------- 1. 股票池 ----------
def universe():
    global NOTE
    NOTE = ""
    if ONLY_CODES:
        return [c + ".KL" for c in ONLY_CODES]
    try:
        Q = yf.EquityQuery
        q = Q("and", [Q("eq", ["region", "my"]), Q("gt", ["intradaymarketcap", 5e8])])
        out = []
        for off in range(0, 1000, 250):
            r = yf.screen(q, offset=off, size=250, sortField="intradaymarketcap", sortAsc=False)["quotes"]
            out += [x["symbol"] for x in r]
            if len(r) < 250: break
        out = sorted({s for s in out if re.fullmatch(r"\d{4}\.KL", s)})
        if len(out) >= 50: return out
    except Exception as e:
        print("自动获取股票名单失败：", e)
    NOTE = "自动抓股票名单失败，这次只分析内置的大型股。"
    return [c + ".KL" for c in FALLBACK]

def download(tickers):
    raw = yf.download(tickers, period="2y", auto_adjust=False, group_by="ticker", progress=False, threads=True)
    now = datetime.now(ZoneInfo("Asia/Kuala_Lumpur"))
    data = {}
    for t in tickers:
        try: d = raw[t][["Open","High","Low","Close","Volume"]].dropna()
        except KeyError: continue
        # 收市前运行时，丢掉当天未完成的数据
        if len(d) and d.index[-1].date() == now.date() and (now.hour, now.minute) < (17, 15):
            d = d.iloc[:-1]
        if len(d) >= 220: data[t] = d
    if data:  # 排除停牌或数据过旧的股票
        last = max(d.index[-1] for d in data.values())
        data = {t: d for t, d in data.items() if (last - d.index[-1]).days <= 5}
    return data

# ---------- 2. 指标与技术评分（每一天都算，方便回测）----------
def indicators(d):
    d = d.copy()
    c, h, l, v = d.Close, d.High, d.Low, d.Volume
    for n in (10, 20, 50, 90): d[f"ma{n}"] = c.rolling(n).mean()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi"] = 100 * up / (up + dn)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    mfm = (((c-l) - (h-c)) / (h-l).replace(0, np.nan)).fillna(0)
    d["cmf"] = (mfm * v).rolling(20).sum() / v.rolling(20).sum()
    obv = (np.sign(diff).fillna(0) * v).cumsum()
    d["obv_up"] = obv > obv.rolling(20).mean()
    d["vr"] = v.rolling(5).mean() / v.rolling(20).mean()          # 量比
    d["value"] = (c * v).rolling(20).mean()
    d["sup"] = l.rolling(20).min()
    d["res"] = h.rolling(60).max()

    # 短线权重：进出量 35、动能 20、趋势 15、位置 15
    d["s_trend"] = 5*(c > d.ma10) + 4*(d.ma10 > d.ma20) + 3*(d.ma20 > d.ma50) + 3*(c > d.ma90)
    d["s_vol"] = 12*(d.cmf/0.2).clip(0, 1) + 8*d.obv_up + 15*((d.vr-0.8)/0.7).clip(0, 1)*(c > c.shift(3))
    d["s_mom"] = 7*((d.rsi >= 48) & (d.rsi <= 68)) + 7*(d["hist"] > d["hist"].shift()) + 6*(c > c.shift(3))
    pos = ((c - d["sup"]) / (d.res - d["sup"]).replace(0, np.nan)).clip(0, 1)
    d["s_pos"] = (15*(1-pos)).fillna(0)
    W = WEIGHTS
    d["tech"] = d.s_trend*W["trend"]/15 + d.s_vol*W["vol"]/35 + d.s_mom*W["mom"]/20 + d.s_pos*W["pos"]/15
    d["ok"] = (d.value >= MIN_VALUE_RM) & (c >= MIN_PRICE) & (d.rsi < 75) & (c > d.ma90)
    return d

# ---------- 3. 性价比（基本面）15 分 ----------
def fundamentals(t):
    try: return yf.Ticker(t).info or {}
    except Exception: return {}

def value_score(i, sector_pe):
    pe, roe = i.get("trailingPE"), i.get("returnOnEquity")
    dy = i.get("trailingAnnualDividendYield")
    g = i.get("earningsGrowth")
    ref = sector_pe.get(i.get("sector"), 15)
    s = 0.0
    s += 4 if pe is None else (8*np.clip((1.5 - pe/ref), 0, 1) if pe > 0 else 0)
    s += 3.5 if roe is None else 7*np.clip(roe/0.15, 0, 1)
    s += 2.5 if dy is None else 5*np.clip(dy/0.05, 0, 1)
    s += 2.5 if g is None else 5*np.clip((g + 0.05)/0.25, 0, 1)
    missing = sum(x is None for x in (pe, roe, dy, g))
    return round(float(s)*WEIGHTS["value"]/25, 1), missing

# ---------- 4. 买卖价位 ----------
def tick(p):
    return 0.005 if p < 1 else 0.01 if p < 10 else 0.02 if p < 100 else 0.10

def rnd(p):
    t = tick(p); return round(round(p/t)*t, 3)

def swings(s, kind, k=5):
    w = s.rolling(2*k+1, center=True)
    m = w.max() if kind == "high" else w.min()
    return s[s == m].tolist()

def plan(d):
    x = d.iloc[-1]; c, atr = x.Close, x.atr
    r = d.tail(60)
    sups = [p for p in swings(r.Low, "low", 3) + [x.ma10, x.ma20, d.Low.tail(10).min()] if p < c - 0.2*atr]
    ress = [p for p in swings(r.High, "high", 3) + [d.High.tail(60).max()] if p > c + 0.5*atr]
    s1 = max(sups) if sups else c - atr
    r1 = min(min(ress), c + 2.5*atr) if ress else c + 2*atr     # 5天内够得着的目标
    r2 = min([p for p in ress if p > r1 + 0.3*atr], default=r1 + atr)
    buy_hi = rnd(min(c, s1 + 0.5*atr))       # 回调到支撑附近才买
    buy_lo = rnd(min(s1 + 0.1*atr, buy_hi))
    stop   = rnd(s1 - 0.5*atr)
    entry  = buy_hi                          # 按区间最差价计算
    risk   = entry - stop
    rr     = (r1 - entry)/risk if risk > 0 else 0
    lots   = int(min(CAPITAL*RISK_PCT/risk, CAPITAL/MAX_POS/entry) // 100) if risk > 0 else 0
    sig = np.log(d.Close).diff().tail(20).std()
    rng = [(rnd(c*np.exp(-sig*n**0.5)), rnd(c*np.exp(sig*n**0.5))) for n in range(1, HOLD_DAYS+1)]
    return dict(close=c, buy_lo=buy_lo, buy_hi=buy_hi, stop=stop, t1=rnd(r1), t2=rnd(r2),
                s1=rnd(s1), r1=rnd(r1), rr=round(rr, 2), lots=lots, rng=rng)

# ---------- 5. 回测：技术分前5名，之后几天表现 ----------
def backtest(ind, hold=5, days=250):
    frames = []
    for t, d in ind.items():
        entry = d.Open.shift(-1)                       # 次日开盘买
        fwd = d.Close.shift(-hold)/entry - 1           # 持有 hold 个交易日
        sig = np.log(d.Close).diff().rolling(20).std()
        inside = (np.log(d.Close.shift(-hold)/d.Close).abs() <= sig*hold**0.5).astype(float)
        inside[d.Close.shift(-hold).isna()] = np.nan
        f = pd.DataFrame(dict(tech=d.tech, ok=d.ok, fwd=fwd, inside=inside)).tail(days+hold)
        frames.append(f)
    a = pd.concat(frames).dropna()
    a = a[a.ok.astype(bool)]
    if a.empty: return "回测数据不足"
    top = a.sort_values("tech", ascending=False).groupby(level=0).head(5)
    p, m = top.groupby(level=0).fwd.mean(), a.groupby(level=0).fwd.mean()
    return (f"过去约{len(p)}个交易日：前5名{hold}天平均 {p.mean()-COST:+.2%}（已扣成本），"
            f"同期合格股平均 {m.mean()-COST:+.2%}；前5名扣成本后赚钱比例 {(top.fwd > COST).mean():.0%}；"
            f"{hold}天价位区间实际命中率 {a.inside.mean():.0%}。")

# ---------- 6. 公司最新动态 ----------
def news(name, n=4):
    try:
        u = f"https://news.google.com/rss/search?q={quote(chr(34)+name+chr(34)+' when:30d')}&hl=en-MY&gl=MY&ceid=MY:en"
        root = ET.fromstring(requests.get(u, timeout=15).content)
        items = [(i.findtext("title"), i.findtext("link"), i.findtext("pubDate")) for i in root.iter("item")]
        from email.utils import parsedate_to_datetime
        items.sort(key=lambda x: parsedate_to_datetime(x[2]), reverse=True)
        return [(a, b, c[5:16]) for a, b, c in items[:n]]
    except Exception:
        return []

# ---------- 7. 主程序 ----------
def run():
    data = download(universe())
    if not data: raise RuntimeError("下载不到行情（数据源可能限流），请过几分钟再试。")
    ind = {t: indicators(d) for t, d in data.items()}
    asof = max(d.index[-1] for d in ind.values()).date()
    cand = sorted(ind, key=lambda t: -ind[t].tech.iloc[-1])[:40]   # 不合格的也保留，后面标明原因
    info = {t: fundamentals(t) for t in cand}
    pes = pd.DataFrame([(i.get("sector"), i.get("trailingPE")) for i in info.values()], columns=["s","pe"])
    sector_pe = pes[pes.pe > 0].groupby("s").pe.median().to_dict()

    rows = []
    for t in cand:
        x, p = ind[t].iloc[-1], plan(ind[t])
        vs, miss = value_score(info[t], sector_pe)
        why = []
        if x.value < MIN_VALUE_RM: why.append(f"成交太淡（日均 RM{x.value/1e6:.1f}M）")
        if x.Close < MIN_PRICE: why.append("股价低于下限")
        if x.rsi >= 75: why.append(f"已超买（RSI {x.rsi:.0f}）")
        if x.Close <= x.ma90: why.append("在90天线下，中期趋势弱")
        if p["rr"] < MIN_RR: why.append(f"风险回报比只有 1:{p['rr']}，低于 1:{MIN_RR}")
        if p["lots"] < 1: why.append("按风险设定买不起 1 lot")
        rows.append(dict(why=why, note=("基本面数据缺 %d 项，该部分按中性分计算" % miss) if miss >= 3 else "", verdict="可以买（等回到买进区）" if not why else "不买",
                         ticker=t, name=info[t].get("longName") or info[t].get("shortName") or t,
                         total=round((float(x.tech)+vs)*100/max(sum(WEIGHTS.values()), 1), 1), value=vs, miss=miss, **p,
                         trend=x.s_trend, vol=x.s_vol, cmf=x.cmf, vr=x.vr, rsi=x.rsi))
    rows.sort(key=lambda r: (bool(r["why"]), -r["total"]))   # 可以买的排前面
    top = rows[:5]
    bt = "【持有3天】" + backtest(ind, 3) + "【持有5天】" + backtest(ind, 5)

    e = html.escape
    out = [f"<meta charset='utf-8'><style>body{{font-family:sans-serif;max-width:760px;margin:auto}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:5px;text-align:left}}</style>",
           f"<h2>马股短线精选（数据截至 {asof} 收市）</h2><p><b>纪律：</b>5只是观察名单，最多买 {MAX_POS} 只；没回到买进区间就不买；跌破止损就卖；到第一目标先卖一半（只有 1 lot 就全卖）；第 {HOLD_DAYS} 天收市前清仓。</p><p>分析了 {len(ind)} 只股票。{e(bt)}</p>"]
    nbuy = sum(not r["why"] for r in rows)
    out.append(f"<p><b>结论：{len(rows)} 只候选里，{nbuy} 只符合全部条件（可以买）。"
               + ("" if nbuy else "今天没有股票通过，建议空仓观望；下面仍列出分数最高的 5 只供参考。") + "</b></p>")
    for k, r in enumerate(top, 1):
        i, code = info[r["ticker"]], r["ticker"][:4]
        flow = "资金流入" if r["cmf"] > 0.05 else "资金流出" if r["cmf"] < -0.05 else "进出平衡"
        fmt = lambda v, f: "无数据" if v is None else format(v, f)
        out.append(f"<h3>{k}. {e(r['name'])}（{code}）总分 {r['total']}/100 — {'✅ 可以买' if not r['why'] else '⛔ 不买'}</h3>"
          + (f"<p>不买原因：{e('；'.join(r['why']))}。以下价位仅供观察。</p>" if r['why'] else "") + "<table>"
          f"<tr><th>收市价</th><td>RM {r['close']:.3f}</td></tr>"
          f"<tr><th>买进区间</th><td>RM {r['buy_lo']:.3f} – {r['buy_hi']:.3f}（不追高）</td></tr>"
          f"<tr><th>卖出目标</th><td>第一 RM {r['t1']:.3f}；第二 RM {r['t2']:.3f}</td></tr>"
          f"<tr><th>止损价</th><td>RM {r['stop']:.3f}</td></tr>"
          f"<tr><th>支撑 / 压力</th><td>RM {r['s1']:.3f} / RM {r['r1']:.3f}</td></tr>"
          f"<tr><th>风险回报比</th><td>1 : {r['rr']}</td></tr>"
          f"<tr><th>建议数量</th><td>{r['lots']} lot</td></tr>"
          f"<tr><th>进出量</th><td>{flow}（CMF {r['cmf']:+.2f}），量比 {r['vr']:.2f}，RSI {r['rsi']:.0f}</td></tr>"
          f"<tr><th>基本面</th><td>PE {fmt(i.get('trailingPE'),'.1f')}，ROE {fmt(i.get('returnOnEquity'),'.1%')}，"
          f"股息率 {fmt(i.get('trailingAnnualDividendYield'),'.1%')}，盈利增长 {fmt(i.get('earningsGrowth'),'+.0%')}（缺 {r['miss']} 项）</td></tr>"
          + "".join(f"<tr><th>第{n}天区间</th><td>RM {a:.3f} – {b:.3f}</td></tr>" for n,(a,b) in enumerate(r["rng"],1))
          + "</table><p><b>近30天新闻</b></p><ul>"
          + ("".join(f"<li>{d} <a href='{e(u or '')}'>{e(h or '')}</a></li>" for h,u,d in news(r["name"])) or "<li>没有抓到</li>")
          + f"</ul><p><a href='https://www.klsescreener.com/v2/stocks/view/{code}'>KLSE Screener 查公告和季报</a></p>")
    out.append("<p><small>区间是按近20天波动算出的统计范围，不是走势预测。本报告只供研究，不是投资建议。</small></p>")
    report = "".join(out)
    return dict(report=report, top=top, rows=rows, data=data, asof=asof, backtest=bt, count=len(ind), note=NOTE)

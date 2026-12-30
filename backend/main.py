import os
from datetime import datetime, timedelta
import requests
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

TOKEN = os.getenv("TUSHARE_TOKEN", "").strip()
API = "https://api.tushare.pro"
app = FastAPI(title="AIQuant Master API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def tushare(api_name, params=None, fields=""):
    if not TOKEN:
        raise RuntimeError("TUSHARE_TOKEN is not configured")
    r = requests.post(API, json={"api_name": api_name, "token": TOKEN, "params": params or {}, "fields": fields}, timeout=25)
    r.raise_for_status()
    payload = r.json()
    if payload.get("code") != 0:
        raise RuntimeError(payload.get("msg", "Tushare API error"))
    data = payload.get("data") or {}
    return pd.DataFrame(data.get("items") or [], columns=data.get("fields") or [])

@app.get("/api/health")
def health():
    if not TOKEN:
        return {"ok": False, "message": "尚未配置 Tushare Token", "data_status": "missing_token"}
    try:
        df = tushare("trade_cal", {"exchange": "SSE", "start_date": datetime.now().strftime("%Y%m%d"), "end_date": datetime.now().strftime("%Y%m%d")}, "cal_date,is_open")
        return {"ok": True, "message": "Tushare 已连接", "data_status": "connected"}
    except Exception as e:
        return {"ok": False, "message": "行情接口暂不可用：" + str(e)[:160], "data_status": "error"}

def latest_daily():
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=20)).strftime("%Y%m%d")
    cal = tushare("trade_cal", {"exchange":"SSE","start_date":start,"end_date":end,"is_open":"1"}, "cal_date,is_open")
    if cal.empty:
        return pd.DataFrame()
    day = sorted(cal["cal_date"].astype(str).tolist())[-1]
    df = tushare("daily", {"trade_date":day}, "ts_code,trade_date,open,high,low,close,pre_close,pct_chg,vol,amount")
    if df.empty:
        return df
    names = tushare("stock_basic", {"list_status":"L"}, "ts_code,name")
    if not names.empty:
        df = df.merge(names, on="ts_code", how="left")
    return df

@app.get("/api/candidates")
def candidates():
    try:
        df = latest_daily()
        if df.empty:
            return {"items": [], "message": "暂无交易日数据"}
        df = df[~df["name"].fillna("").str.contains("ST|退", case=False, regex=True)] if "name" in df else df
        df["pct_chg"] = pd.to_numeric(df["pct_chg"], errors="coerce")
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df = df[(df["pct_chg"].between(-1.5, 5.0)) & (df["amount"] >= 30000)]
        df = df.sort_values("amount", ascending=False).head(10)
        items = []
        for _, x in df.iterrows():
            items.append({"ts_code":str(x.get("ts_code","")), "name":str(x.get("name","")), "close":float(x.get("close",0)), "pct_chg":float(x.get("pct_chg",0)), "reason":"按涨跌幅区间及成交额筛选；仅作观察"})
        return {"items":items, "data_date":str(df.iloc[0].get("trade_date","")) if len(df) else None, "data_type":"daily"}
    except Exception as e:
        return {"items": [], "error": str(e)[:200]}

@app.get("/api/zhixing")
def zhixing_candidates():
    """知行合一策略观察信号；使用最近完整日线，非实时买卖指令。"""
    try:
        from backend.zhixing import screen_history
        latest = latest_daily()
        if latest.empty:
            return {"items": [], "message": "暂无最新交易日数据"}
        latest["amount"] = pd.to_numeric(latest["amount"], errors="coerce")
        latest = latest[~latest["name"].fillna("").str.contains("ST|退", case=False, regex=True)]
        universe = latest.sort_values("amount", ascending=False).head(20)
        start = (datetime.now() - timedelta(days=230)).strftime("%Y%m%d")
        end = datetime.now().strftime("%Y%m%d")
        names = dict(zip(latest["ts_code"].astype(str), latest["name"].fillna("").astype(str)))
        items = []
        errors = 0
        for code in universe["ts_code"].astype(str).tolist():
            try:
                hist = tushare("daily", {"ts_code":code, "start_date":start, "end_date":end},
                               "trade_date,open,high,low,close,vol")
                signal = screen_history(hist)
                if signal:
                    signal.update({"ts_code":code, "name":names.get(code, "")})
                    items.append(signal)
            except Exception:
                errors += 1
        return {"items":items, "universe_size":len(universe), "history_errors":errors,
                "data_type":"daily", "message":"已取消大盘白黄线过滤；仅按个股策略条件筛选历史日线观察信号，不是实时行情或自动下单"}
    except Exception as e:
        return {"items": [], "error": str(e)[:200]}

@app.get("/api/quotes")
def quotes():
    try:
        df = latest_daily()
        if df.empty:
            return {"items":[]}
        df = df.sort_values("amount", ascending=False).head(8)
        return {"items":[{"ts_code":str(x.ts_code),"price":float(x.close),"pct":float(x.pct_chg)} for x in df.itertuples()]}
    except Exception as e:
        return {"items": [], "error": str(e)[:200]}

@app.get("/api/config")
def config():
    return {"token_configured": bool(TOKEN), "provider":"Tushare Pro"}


@app.get("/api/risk")
def risk_calculator(
    price: float,
    stop_pct: float = 5.0,
    capital: float = 20000.0,
    allocation_pct: float = 25.0,
    max_loss_pct: float = 1.0
):
    """A-share position sizing helper; estimates only, never places orders."""
    if price <= 0:
        return {"ok": False, "message": "price 必须大于 0"}
    if not (0 < stop_pct < 100):
        return {"ok": False, "message": "stop_pct 必须在 0 到 100 之间"}
    if capital <= 0 or not (0 < allocation_pct <= 100) or not (0 < max_loss_pct <= 100):
        return {"ok": False, "message": "capital、allocation_pct、max_loss_pct 参数无效"}
    budget = capital * allocation_pct / 100.0
    risk_budget = capital * max_loss_pct / 100.0
    per_share_loss = price * stop_pct / 100.0
    max_shares_by_budget = int(budget // price)
    max_shares_by_risk = int(risk_budget // per_share_loss)
    shares = min(max_shares_by_budget, max_shares_by_risk)
    shares = (shares // 100) * 100
    amount = round(shares * price, 2)
    estimated_loss = round(shares * per_share_loss, 2)
    return {
        "ok": True,
        "capital": round(capital, 2),
        "allocation_pct": allocation_pct,
        "budget_limit": round(budget, 2),
        "max_loss_pct": max_loss_pct,
        "risk_budget": round(risk_budget, 2),
        "price": price,
        "stop_pct": stop_pct,
        "shares": shares,
        "estimated_amount": amount,
        "estimated_loss": estimated_loss,
        "cash_remaining": round(capital - amount, 2),
        "lot_size": 100,
        "message": "按A股100股整数倍估算；未计费用、滑点、跳空及涨跌停影响，不构成买卖指令"
    }

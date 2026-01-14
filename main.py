import os
import yfinance as yf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

# ENV VARIABLES
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

# NVIDIA CLIENT
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

# SUPABASE CLIENT
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI(
    title="AlphaStock AI Backend",
    version="1.0"
)

class StockQuery(BaseModel):
    company: str
    symbol: str
    question: str

@app.get("/")
def health():
    return {
        "status": "running",
        "platform": "Render",
        "ai": "NVIDIA StockMark"
    }

def fetch_stock(symbol: str):
    stock = yf.Ticker(symbol)
    hist = stock.history(period="6mo")

    if hist.empty:
        raise Exception("Invalid stock symbol")

    stock_graph = {
        "dates": hist.index.astype(str).tolist(),
        "prices": hist["Close"].round(2).tolist()
    }

    financials = stock.financials
    profit_graph = {}

    if not financials.empty and "Net Income" in financials.index:
        profit_graph = {
            "years": financials.columns.astype(str).tolist(),
            "net_income": financials.loc["Net Income"].fillna(0).astype(int).tolist()
        }

    return stock_graph, profit_graph

def ai_report(question: str, symbol: str):
    response = client.chat.completions.create(
        model="stockmark/stockmark-2-100b-instruct",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are AlphaStock AI. Explain company performance, "
                    "trends, risks, and fundamentals. Educational only."
                )
            },
            {
                "role": "user",
                "content": f"{question} (Stock: {symbol})"
            }
        ],
        temperature=0.7,
        top_p=0.95,
        max_tokens=900
    )
    return response.choices[0].message.content

@app.post("/ai/company-analysis")
def company_analysis(data: StockQuery):
    try:
        stock_graph, profit_graph = fetch_stock(data.symbol)
        report = ai_report(data.question, data.symbol)

        supabase.table("stock_reports").insert({
            "company": data.company,
            "symbol": data.symbol,
            "user_question": data.question,
            "stock_prices": stock_graph,
            "profit_data": profit_graph,
            "ai_report": report
        }).execute()

        return {
            "company": data.company,
            "symbol": data.symbol,
            "stock_graph": stock_graph,
            "profit_graph": profit_graph,
            "report": report,
            "disclaimer": "Educational use only. Not financial advice."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

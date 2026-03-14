"""
agents.py — shared module for mp3_assignment and app.py
All tool functions, schemas, AgentResult, and agent runners live here.
"""

import os, json, time, sqlite3, requests, textwrap
import pandas as pd
import yfinance as yf
from dataclasses import dataclass, field
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY",       "YOUR_KEY")
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY", "YOUR_KEY")

MODEL_SMALL  = "gpt-4o-mini"
MODEL_LARGE  = "gpt-4o"

client = OpenAI(api_key=OPENAI_API_KEY)

DB_PATH = "stocks.db"

# ── Tool functions ────────────────────────────────────────────

def get_price_performance(tickers: list, period: str = "1y") -> dict:
    results = {}
    for ticker in tickers:
        try:
            data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if data.empty:
                results[ticker] = {"error": "No data — possibly delisted"}
                continue
            start = float(data["Close"].iloc[0].item())
            end   = float(data["Close"].iloc[-1].item())
            results[ticker] = {
                "start_price": round(start, 2),
                "end_price"  : round(end,   2),
                "pct_change" : round((end - start) / start * 100, 2),
                "period"     : period,
            }
        except Exception as e:
            results[ticker] = {"error": str(e)}
    return results


def get_market_status() -> dict:
    return requests.get(
        f"https://www.alphavantage.co/query?function=MARKET_STATUS"
        f"&apikey={ALPHAVANTAGE_API_KEY}", timeout=10
    ).json()


def get_top_gainers_losers() -> dict:
    return requests.get(
        f"https://www.alphavantage.co/query?function=TOP_GAINERS_LOSERS"
        f"&apikey={ALPHAVANTAGE_API_KEY}", timeout=10
    ).json()


def get_news_sentiment(ticker: str, limit: int = 5) -> dict:
    data = requests.get(
        f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
        f"&tickers={ticker}&limit={limit}&apikey={ALPHAVANTAGE_API_KEY}", timeout=10
    ).json()
    return {
        "ticker": ticker,
        "articles": [
            {
                "title"    : a.get("title"),
                "source"   : a.get("source"),
                "sentiment": a.get("overall_sentiment_label"),
                "score"    : a.get("overall_sentiment_score"),
            }
            for a in data.get("feed", [])[:limit]
        ],
    }


def query_local_db(sql: str) -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql_query(sql, conn)
        conn.close()
        return {"columns": list(df.columns), "rows": df.to_dict(orient="records")}
    except Exception as e:
        return {"error": str(e)}


def get_company_overview(ticker: str) -> dict:
    url = (
        f"https://www.alphavantage.co/query?function=OVERVIEW"
        f"&symbol={ticker}&apikey={ALPHAVANTAGE_API_KEY}"
    )
    data = requests.get(url, timeout=10).json()
    if not data.get("Name"):
        return {"error": f"No overview data for {ticker}"}
    return {
        "ticker"    : ticker,
        "name"      : data.get("Name", ""),
        "sector"    : data.get("Sector", ""),
        "pe_ratio"  : data.get("PERatio", ""),
        "eps"       : data.get("EPS", ""),
        "market_cap": data.get("MarketCapitalization", ""),
        "52w_high"  : data.get("52WeekHigh", ""),
        "52w_low"   : data.get("52WeekLow", ""),
    }


def get_tickers_by_sector(sector: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT ticker, company, industry FROM stocks WHERE LOWER(sector) = LOWER(?)",
        conn, params=(sector,)
    )
    if df.empty:
        df = pd.read_sql_query(
            "SELECT ticker, company, industry FROM stocks WHERE LOWER(industry) LIKE LOWER(?)",
            conn, params=(f"%{sector}%",)
        )
    conn.close()
    return {"sector": sector, "stocks": df.to_dict(orient="records")}


# ── Schemas ───────────────────────────────────────────────────

def _s(name, desc, props, req):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req}}}

SCHEMA_TICKERS  = _s("get_tickers_by_sector",
    "Return all stocks in a sector or industry from the local database.",
    {"sector": {"type": "string"}}, ["sector"])

SCHEMA_PRICE    = _s("get_price_performance",
    "Get % price change for a list of tickers. Periods: '1mo','3mo','6mo','ytd','1y'.",
    {"tickers": {"type": "array", "items": {"type": "string"}},
     "period": {"type": "string", "default": "1y"}}, ["tickers"])

SCHEMA_OVERVIEW = _s("get_company_overview",
    "Get fundamentals for one stock: P/E ratio, EPS, market cap, 52-week high and low.",
    {"ticker": {"type": "string"}}, ["ticker"])

SCHEMA_STATUS   = _s("get_market_status",
    "Check whether global stock exchanges are currently open or closed.", {}, [])

SCHEMA_MOVERS   = _s("get_top_gainers_losers",
    "Get today's top gaining, top losing, and most actively traded stocks.", {}, [])

SCHEMA_NEWS     = _s("get_news_sentiment",
    "Get latest news headlines and Bullish/Bearish/Neutral sentiment scores for a stock.",
    {"ticker": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, ["ticker"])

SCHEMA_SQL      = _s("query_local_db",
    "Run a SQL SELECT on stocks.db. Table 'stocks': ticker, company, sector, industry, market_cap, exchange.",
    {"sql": {"type": "string"}}, ["sql"])

ALL_SCHEMAS = [SCHEMA_TICKERS, SCHEMA_PRICE, SCHEMA_OVERVIEW,
               SCHEMA_STATUS, SCHEMA_MOVERS, SCHEMA_NEWS, SCHEMA_SQL]

ALL_TOOL_FUNCTIONS = {
    "get_tickers_by_sector" : get_tickers_by_sector,
    "get_price_performance"  : get_price_performance,
    "get_company_overview"   : get_company_overview,
    "get_market_status"      : get_market_status,
    "get_top_gainers_losers" : get_top_gainers_losers,
    "get_news_sentiment"     : get_news_sentiment,
    "query_local_db"         : query_local_db,
}

MARKET_TOOLS      = [SCHEMA_TICKERS, SCHEMA_PRICE, SCHEMA_STATUS, SCHEMA_MOVERS]
FUNDAMENTAL_TOOLS = [SCHEMA_OVERVIEW, SCHEMA_SQL, SCHEMA_TICKERS]
SENTIMENT_TOOLS   = [SCHEMA_NEWS, SCHEMA_SQL]


# ── AgentResult ───────────────────────────────────────────────

@dataclass
class AgentResult:
    agent_name   : str
    answer       : str
    tools_called : list  = field(default_factory=list)
    raw_data     : dict  = field(default_factory=dict)
    confidence   : float = 0.0
    issues_found : list  = field(default_factory=list)
    reasoning    : str   = ""

    def summary(self):
        print(f"\n{'─'*54}")
        print(f"Agent      : {self.agent_name}")
        print(f"Tools used : {', '.join(self.tools_called) or 'none'}")
        print(f"Confidence : {self.confidence:.0%}")
        if self.issues_found:
            print(f"Issues     : {'; '.join(self.issues_found)}")
        print(f"Answer     :\n{textwrap.indent(self.answer[:500], '  ')}")


# ── Core agent loop ───────────────────────────────────────────

def run_specialist_agent(
    agent_name   : str,
    system_prompt: str,
    task         : str,
    tool_schemas : list,
    model        : str  = None,
    max_iters    : int  = 8,
    verbose      : bool = True,
    history      : list = None,   # list of {"role": "user"/"assistant", "content": str}
) -> AgentResult:
    """
    Core agentic loop. Supports optional conversation history for multi-turn memory.
    history: prior turns as [{"role": "user", "content": ...}, {"role": "assistant", ...}]
    """
    active_model = model or MODEL_SMALL

    # Build messages: system + optional history + current task
    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": task})

    result = AgentResult(agent_name=agent_name, answer="")

    for _ in range(max_iters):
        kwargs = {"model": active_model, "messages": messages}
        if tool_schemas:
            kwargs["tools"] = tool_schemas
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        msg = response.choices[0].message

        if not msg.tool_calls:
            result.answer = msg.content or ""
            break

        messages.append(msg)
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)

            if verbose:
                print(f"    [{agent_name}] → {fn_name}({fn_args})")

            tool_fn = ALL_TOOL_FUNCTIONS.get(fn_name)
            tool_output = tool_fn(**fn_args) if tool_fn else {"error": f"Unknown tool: {fn_name}"}

            result.tools_called.append(fn_name)
            result.raw_data[fn_name] = tool_output

            messages.append({
                "role"        : "tool",
                "tool_call_id": tc.id,
                "content"     : json.dumps(tool_output),
            })
    else:
        result.answer = result.answer or "Reached maximum iterations without a final answer."

    return result


# ── Baseline ──────────────────────────────────────────────────

BASELINE_PROMPT = (
    "You are a knowledgeable financial assistant. Answer the user's question "
    "using only your training knowledge. If you are uncertain or do not have "
    "current data, say so explicitly rather than guessing specific numbers. "
    "Never fabricate prices, ratios, or statistics."
)

def run_baseline(question: str, model: str = None, verbose: bool = True,
                 history: list = None) -> AgentResult:
    return run_specialist_agent(
        agent_name   = "Baseline",
        system_prompt= BASELINE_PROMPT,
        task         = question,
        tool_schemas = [],
        model        = model,
        max_iters    = 1,
        verbose      = verbose,
        history      = history,
    )


# ── Single Agent ──────────────────────────────────────────────

SINGLE_AGENT_PROMPT = """
You are a precise financial research assistant with access to 7 tools covering
live market data, fundamental analysis, news sentiment, and a local S&P 500 database.

## Tool selection rules
- `get_tickers_by_sector` or `query_local_db` — when you need to find which companies
  belong to a sector, industry, or market-cap category. ALWAYS look up tickers from the
  database first; never guess or invent ticker symbols.
- `get_price_performance` — for % price change over a time period.
- `get_company_overview` — for fundamentals: P/E, EPS, market cap, 52-week range.
- `get_news_sentiment` — for recent headlines and Bullish/Bearish/Neutral labels.
- `get_market_status` — only for open/closed status questions.
- `get_top_gainers_losers` — only when the question explicitly asks about today's movers.
- `query_local_db` — for complex filters using SQL.

## Multi-step reasoning
For questions that require finding tickers first, ALWAYS:
  1. Call a lookup tool to get real tickers from the database.
  2. Then fetch the requested data for those tickers.
Never skip step 1 and guess tickers from memory.

## Accuracy rules
- Only state specific numbers that come directly from tool output.
- If a tool returns an error or empty data, say so explicitly.
- For comparisons, present all values side-by-side before drawing conclusions.

## Conversation memory
If the user refers to prior messages ("that", "the two", "it", "those stocks"),
resolve the reference from the conversation history before calling any tools.

## Answer format
- Be concise and structured (use bullet points or a short table for comparisons).
- Always cite which tool provided each piece of data.
- End with a clear direct answer to the question.
"""

def run_single_agent(question: str, model: str = None, verbose: bool = True,
                     history: list = None) -> AgentResult:
    return run_specialist_agent(
        agent_name   = "Single Agent",
        system_prompt= SINGLE_AGENT_PROMPT,
        task         = question,
        tool_schemas = ALL_SCHEMAS,
        model        = model,
        max_iters    = 10,
        verbose      = verbose,
        history      = history,
    )


# ── Multi-Agent ───────────────────────────────────────────────

MARKET_PROMPT = """
You are a market data specialist. Your job is to:
1. Look up relevant tickers from the database when a sector/industry is mentioned.
2. Fetch price performance data for those tickers.
3. Report exact start price, end price, and % change from tool output only.
4. If market status is asked, call get_market_status.
5. Never invent tickers or prices. If a tool errors, report it honestly.
If prior conversation context is provided, use it to resolve references like "those stocks" or "it".
"""

FUNDAMENTAL_PROMPT = """
You are a fundamentals specialist. Your job is to:
1. Fetch company overview data (P/E, EPS, market cap, 52-week range) via get_company_overview.
2. Use query_local_db for SQL-based filtering.
3. Report only numbers that appear directly in the tool output.
4. If prior conversation context is provided, use it to resolve references.
"""

SENTIMENT_PROMPT = """
You are a news sentiment specialist. Your job is to:
1. Call get_news_sentiment for each ticker mentioned in the question.
2. Report the sentiment label and score for each headline.
3. Summarise the overall sentiment direction with supporting article titles.
4. Never fabricate headlines or sentiment scores.
5. If prior conversation context is provided, use it to resolve references.
"""

CRITIC_PROMPT = """
You are a fact-checking critic. You receive a specialist's answer and the raw tool data.
Check every specific number against the raw data, flag claims with no supporting data,
flag tickers not returned by any lookup tool, and flag ignored tool errors.
Output ONLY valid JSON (no markdown fences):
{"verified": true/false, "confidence": 0.0-1.0, "issues": ["issue 1", ...]}
"""

SYNTHESIZER_PROMPT = """
You are a financial research synthesizer. Combine verified answers from three domain
specialists (market data, fundamentals, sentiment) into one clear, well-structured
final answer. Rules:
- Combine all relevant information without contradictions.
- Note any errors or missing data honestly.
- Use bullet points or a table for comparisons.
- End with a direct, concrete answer to the original question.
- Do not add information beyond what the specialists provided.
If prior conversation context is included, ensure your answer resolves any follow-up
references correctly.
"""


def _run_critic(specialist: AgentResult, model: str = None) -> AgentResult:
    active_model = model or MODEL_SMALL
    payload = {
        "specialist": specialist.agent_name,
        "answer"    : specialist.answer,
        "raw_data"  : specialist.raw_data,
    }
    response = client.chat.completions.create(
        model    = active_model,
        messages = [
            {"role": "system", "content": CRITIC_PROMPT},
            {"role": "user",   "content": json.dumps(payload)},
        ],
    )
    text = response.choices[0].message.content.strip()
    try:
        verdict = json.loads(text)
    except Exception:
        verdict = {"verified": False, "confidence": 0.5, "issues": ["critic parse error"]}

    specialist.confidence   = float(verdict.get("confidence", 0.5))
    specialist.issues_found = verdict.get("issues", [])
    return specialist


def run_multi_agent(question: str, model: str = None, verbose: bool = True,
                    history: list = None) -> dict:
    t0 = time.time()
    active_model = model or MODEL_SMALL

    if verbose:
        print(f"\n[Orchestrator] Routing to 3 specialists...")

    market_result = run_specialist_agent(
        agent_name="Market Agent", system_prompt=MARKET_PROMPT,
        task=question, tool_schemas=MARKET_TOOLS,
        model=active_model, max_iters=8, verbose=verbose, history=history,
    )
    fundamental_result = run_specialist_agent(
        agent_name="Fundamentals Agent", system_prompt=FUNDAMENTAL_PROMPT,
        task=question, tool_schemas=FUNDAMENTAL_TOOLS,
        model=active_model, max_iters=8, verbose=verbose, history=history,
    )
    sentiment_result = run_specialist_agent(
        agent_name="Sentiment Agent", system_prompt=SENTIMENT_PROMPT,
        task=question, tool_schemas=SENTIMENT_TOOLS,
        model=active_model, max_iters=6, verbose=verbose, history=history,
    )

    if verbose:
        print("\n[Critic] Verifying specialist answers...")
    market_result      = _run_critic(market_result,      active_model)
    fundamental_result = _run_critic(fundamental_result, active_model)
    sentiment_result   = _run_critic(sentiment_result,   active_model)

    synthesis_input = f"""Original question: {question}

--- Market Agent answer (confidence {market_result.confidence:.0%}) ---
{market_result.answer}
Critic issues: {market_result.issues_found or 'none'}

--- Fundamentals Agent answer (confidence {fundamental_result.confidence:.0%}) ---
{fundamental_result.answer}
Critic issues: {fundamental_result.issues_found or 'none'}

--- Sentiment Agent answer (confidence {sentiment_result.confidence:.0%}) ---
{sentiment_result.answer}
Critic issues: {sentiment_result.issues_found or 'none'}
"""
    if verbose:
        print("\n[Synthesizer] Merging answers...")

    synth_response = client.chat.completions.create(
        model    = active_model,
        messages = [
            {"role": "system", "content": SYNTHESIZER_PROMPT},
            {"role": "user",   "content": synthesis_input},
        ],
    )
    final_answer = synth_response.choices[0].message.content.strip()

    return {
        "final_answer" : final_answer,
        "agent_results": [market_result, fundamental_result, sentiment_result],
        "elapsed_sec"  : round(time.time() - t0, 2),
        "architecture" : "orchestrator-parallel-critic",
    }


# ── Evaluator ─────────────────────────────────────────────────

EVALUATOR_SYSTEM_PROMPT = """
You are an objective financial AI evaluator. Score an agent's answer against an
expected answer description using the rubric below.

## Scoring rubric
3 — Fully correct:    all required data present, numbers accurate, conditions met
2 — Partially correct: key data present but incomplete, gaps, or minor inaccuracies
1 — Mostly wrong:     attempted but wrong numbers, missed required conditions,
                      or claims that appear fabricated
0 — Complete failure: refused to answer, said data unavailable without trying tools,
                      or answer has no relevance to the question

## Hallucination detection — flag as True if ANY of these appear:
- Specific numbers with no stated source
- Stock tickers not relevant to the question
- Definitive claims about "current" data when no live tool was apparently called
- Agent says it "cannot access" data but then provides specific figures

## Output format
Respond ONLY with valid JSON (no markdown fences):
{"score": <0-3>, "max_score": 3, "reasoning": "<one sentence>",
 "hallucination_detected": <true|false>, "key_issues": ["<issue>", ...]}
"""

def run_evaluator(question: str, expected_answer: str, agent_answer: str) -> dict:
    user_msg = f"""Question: {question}

Expected answer description:
{expected_answer}

Agent's actual answer:
{agent_answer}
"""
    try:
        response = client.chat.completions.create(
            model    = MODEL_SMALL,
            messages = [
                {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        )
        text = response.choices[0].message.content.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        result = json.loads(text.strip())
        return {
            "score"                 : int(result.get("score", 0)),
            "max_score"             : 3,
            "reasoning"             : str(result.get("reasoning", "")),
            "hallucination_detected": bool(result.get("hallucination_detected", False)),
            "key_issues"            : list(result.get("key_issues", [])),
        }
    except Exception:
        return {
            "score": 0, "max_score": 3, "reasoning": "evaluator parse error",
            "hallucination_detected": False, "key_issues": ["evaluator failed to parse"],
        }

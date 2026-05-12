import json

from langchain_core.messages import HumanMessage

from src.graph.state import AgentState, show_agent_reasoning
from src.tools.api import get_prices, prices_to_df
from src.utils.api_key import get_api_key_from_state
from src.utils.progress import progress

##### Risk Management Agent #####

MAX_POSITION_PCT = 0.20
TARGET_POSITION_VOLATILITY = 0.15
MIN_CONVICTION_SCALAR = 0.35
MIN_ABSOLUTE_CONSENSUS_TO_ENTER = 0.15
MIN_ALPHA_SCORE_TO_TRADE = 0.18
TRADING_DAYS = 252


SIGNAL_DIRECTIONS = {
    "bullish": 1.0,
    "bearish": -1.0,
    "neutral": 0.0,
}


def calculate_price_risk_metrics(prices_df):
    """Calculate price-derived risk metrics used for risk-adjusted position sizing."""
    if prices_df.empty or "close" not in prices_df:
        return {
            "annualized_volatility": 0.0,
            "max_drawdown": 0.0,
            "momentum_63d": 0.0,
            "momentum_126d": 0.0,
            "risk_regime": "unknown",
        }

    close_prices = prices_df["close"].astype(float)
    daily_returns = close_prices.pct_change().dropna()

    annualized_volatility = 0.0
    if len(daily_returns) > 1:
        annualized_volatility = float(daily_returns.std() * (TRADING_DAYS**0.5))

    rolling_peak = close_prices.cummax()
    drawdowns = (close_prices / rolling_peak) - 1.0
    max_drawdown = float(drawdowns.min()) if not drawdowns.empty else 0.0

    latest_price = close_prices.iloc[-1]
    momentum_63d = float((latest_price / close_prices.iloc[-64]) - 1.0) if len(close_prices) > 63 else 0.0
    momentum_126d = float((latest_price / close_prices.iloc[-127]) - 1.0) if len(close_prices) > 126 else 0.0

    if annualized_volatility >= 0.60 or max_drawdown <= -0.45:
        risk_regime = "extreme"
    elif annualized_volatility >= 0.35 or max_drawdown <= -0.30:
        risk_regime = "high"
    elif annualized_volatility >= 0.20 or max_drawdown <= -0.20:
        risk_regime = "moderate"
    else:
        risk_regime = "low"

    return {
        "annualized_volatility": annualized_volatility,
        "max_drawdown": max_drawdown,
        "momentum_63d": momentum_63d,
        "momentum_126d": momentum_126d,
        "risk_regime": risk_regime,
    }


def calculate_consensus_score(analyst_signals: dict, ticker: str) -> dict:
    """Convert analyst signals into a conviction score between -1 and 1."""
    weighted_score = 0.0
    total_weight = 0.0
    bullish_count = 0
    bearish_count = 0
    neutral_count = 0

    for agent, signals in analyst_signals.items():
        if agent.startswith("risk_management_agent") or ticker not in signals:
            continue

        signal = str(signals[ticker].get("signal", "neutral")).lower()
        direction = SIGNAL_DIRECTIONS.get(signal, 0.0)
        confidence = float(signals[ticker].get("confidence") or 0.0)
        confidence_weight = min(max(confidence / 100.0, 0.0), 1.0)

        weighted_score += direction * confidence_weight
        total_weight += confidence_weight

        if direction > 0:
            bullish_count += 1
        elif direction < 0:
            bearish_count += 1
        else:
            neutral_count += 1

    consensus_score = weighted_score / total_weight if total_weight > 0 else 0.0
    if consensus_score > 0.15:
        consensus_signal = "bullish"
    elif consensus_score < -0.15:
        consensus_signal = "bearish"
    else:
        consensus_signal = "neutral"

    participating_agents = bullish_count + bearish_count + neutral_count
    dominant_count = max(bullish_count, bearish_count, neutral_count)
    agreement_ratio = dominant_count / participating_agents if participating_agents > 0 else 0.0

    return {
        "signal": consensus_signal,
        "score": float(consensus_score),
        "participating_agents": participating_agents,
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "neutral_count": neutral_count,
        "agreement_ratio": float(agreement_ratio),
        "confidence_weight": float(total_weight),
    }


def calculate_drawdown_scalar(max_drawdown: float) -> float:
    """Reduce risk budgets when the ticker is in a severe drawdown."""
    if max_drawdown <= -0.45:
        return 0.35
    if max_drawdown <= -0.30:
        return 0.55
    if max_drawdown <= -0.20:
        return 0.75
    return 1.0


def calculate_volatility_scalar(annualized_volatility: float) -> float:
    """Scale position limits down when realized volatility exceeds the target."""
    if annualized_volatility <= 0:
        return 0.50
    return float(min(1.0, TARGET_POSITION_VOLATILITY / annualized_volatility))


def calculate_conviction_scalar(consensus: dict) -> float:
    """Require investable consensus before allocating any new position budget."""
    consensus_score = float(consensus.get("score", 0.0))
    participating_agents = int(consensus.get("participating_agents", 0))
    if participating_agents == 0 or abs(consensus_score) < MIN_ABSOLUTE_CONSENSUS_TO_ENTER:
        return 0.0
    return float(max(MIN_CONVICTION_SCALAR, min(abs(consensus_score), 1.0)))


def calculate_alpha_assessment(consensus: dict, metrics: dict) -> dict:
    """Estimate whether signal direction is confirmed by trend and compensated for risk."""
    consensus_score = float(consensus.get("score", 0.0))
    direction = 1.0 if consensus_score > 0 else -1.0 if consensus_score < 0 else 0.0
    momentum_63d = float(metrics.get("momentum_63d", 0.0))
    momentum_126d = float(metrics.get("momentum_126d", 0.0))
    blended_momentum = (0.65 * momentum_63d) + (0.35 * momentum_126d)
    momentum_alignment = max(-1.0, min(direction * blended_momentum / 0.20, 1.0)) if direction else 0.0
    annualized_volatility = float(metrics.get("annualized_volatility", 0.0))
    volatility_penalty = 1.0 + max(0.0, annualized_volatility - TARGET_POSITION_VOLATILITY)
    trend_bonus = 1.0 + (0.25 * max(0.0, momentum_alignment))
    agreement_ratio = float(consensus.get("agreement_ratio", 0.0))
    breadth_bonus = 0.5 + (0.5 * agreement_ratio)
    risk_reward_score = abs(consensus_score) * breadth_bonus * trend_bonus / volatility_penalty
    signed_alpha_score = direction * risk_reward_score

    if risk_reward_score >= 0.65:
        edge_quality = "strong"
    elif risk_reward_score >= 0.35:
        edge_quality = "moderate"
    elif risk_reward_score >= MIN_ALPHA_SCORE_TO_TRADE:
        edge_quality = "watchlist"
    else:
        edge_quality = "weak"

    return {
        "direction": "long" if direction > 0 else "short" if direction < 0 else "none",
        "blended_momentum": float(blended_momentum),
        "momentum_alignment": float(momentum_alignment),
        "risk_reward_score": float(risk_reward_score),
        "signed_alpha_score": float(signed_alpha_score),
        "edge_quality": edge_quality,
    }


def rank_alpha_opportunities(risk_analysis: dict) -> dict:
    """Rank opportunities cross-sectionally so capital is allocated to the best edges first."""
    ranked_tickers = sorted(
        risk_analysis,
        key=lambda ticker: risk_analysis[ticker].get("alpha_assessment", {}).get("risk_reward_score", 0.0),
        reverse=True,
    )
    universe_size = len(ranked_tickers)

    for rank, ticker in enumerate(ranked_tickers, start=1):
        alpha_assessment = risk_analysis[ticker].setdefault("alpha_assessment", {})
        risk_reward_score = float(alpha_assessment.get("risk_reward_score", 0.0))
        percentile = 1.0 - ((rank - 1) / max(universe_size, 1))
        is_tradable = risk_reward_score >= MIN_ALPHA_SCORE_TO_TRADE
        alpha_assessment["opportunity_rank"] = rank
        alpha_assessment["opportunity_percentile"] = float(percentile)
        alpha_assessment["is_tradable"] = is_tradable

    return risk_analysis


def risk_management_agent(state: AgentState, agent_id: str = "risk_management_agent"):
    """Controls position sizing based on real-world risk factors for multiple tickers."""
    portfolio = state["data"]["portfolio"]
    data = state["data"]
    tickers = data["tickers"]
    api_key = get_api_key_from_state(state, "FINANCIAL_DATASETS_API_KEY")
    analyst_signals = data.get("analyst_signals", {})
    # Initialize risk analysis for each ticker
    risk_analysis = {}
    current_prices = {}  # Store prices here to avoid redundant API calls
    price_risk_metrics = {}

    # First, fetch prices for all relevant tickers
    all_tickers = set(tickers) | set(portfolio.get("positions", {}).keys())

    for ticker in all_tickers:
        progress.update_status(agent_id, ticker, "Fetching price data")

        prices = get_prices(
            ticker=ticker,
            start_date=data["start_date"],
            end_date=data["end_date"],
            api_key=api_key,
        )

        if not prices:
            progress.update_status(agent_id, ticker, "Warning: No price data found")
            continue

        prices_df = prices_to_df(prices)

        if not prices_df.empty:
            current_price = prices_df["close"].iloc[-1]
            current_prices[ticker] = current_price
            price_risk_metrics[ticker] = calculate_price_risk_metrics(prices_df)
            progress.update_status(agent_id, ticker, f"Current price: {current_price}")
        else:
            progress.update_status(agent_id, ticker, "Warning: Empty price data")

    # Calculate total portfolio value based on current market prices (Net Liquidation Value)
    total_portfolio_value = portfolio.get("cash", 0.0)

    for ticker, position in portfolio.get("positions", {}).items():
        if ticker in current_prices:
            # Add market value of long positions
            total_portfolio_value += position.get("long", 0) * current_prices[ticker]
            # Subtract market value of short positions
            total_portfolio_value -= position.get("short", 0) * current_prices[ticker]

    progress.update_status(agent_id, None, f"Total portfolio value: {total_portfolio_value}")

    # Calculate risk limits for each ticker in the universe
    for ticker in tickers:
        progress.update_status(agent_id, ticker, "Calculating position limits")

        if ticker not in current_prices:
            progress.update_status(agent_id, ticker, "Failed: No price data available")
            risk_analysis[ticker] = {
                "remaining_position_limit": 0.0,
                "current_price": 0.0,
                "reasoning": {"error": "Missing price data for risk calculation"},
            }
            continue

        current_price = current_prices[ticker]

        # Calculate current market value of this position
        position = portfolio.get("positions", {}).get(ticker, {})
        long_value = position.get("long", 0) * current_price
        short_value = position.get("short", 0) * current_price
        current_position_value = abs(long_value - short_value)  # Use absolute exposure

        metrics = price_risk_metrics.get(ticker, {})
        consensus = calculate_consensus_score(analyst_signals, ticker)
        volatility_scalar = calculate_volatility_scalar(metrics.get("annualized_volatility", 0.0))
        drawdown_scalar = calculate_drawdown_scalar(metrics.get("max_drawdown", 0.0))
        conviction_scalar = calculate_conviction_scalar(consensus)
        alpha_assessment = calculate_alpha_assessment(consensus, metrics)
        trend_scalar = 1.0 + (0.25 * max(0.0, alpha_assessment["momentum_alignment"]))

        # Start with a hard concentration cap, then allocate less to volatile, weak-consensus, or deeply drawn-down names.
        # A modest trend scalar rewards alpha signals confirmed by price action without overriding the risk controls.
        base_position_limit = total_portfolio_value * MAX_POSITION_PCT
        risk_adjusted_position_limit = base_position_limit * volatility_scalar * drawdown_scalar * conviction_scalar * trend_scalar

        # Calculate remaining limit for this position
        remaining_position_limit = risk_adjusted_position_limit - current_position_value

        # Ensure we don't exceed available cash. The portfolio manager also checks margin for shorts.
        max_position_size = max(0.0, min(remaining_position_limit, portfolio.get("cash", 0)))
        target_weight = risk_adjusted_position_limit / total_portfolio_value if total_portfolio_value > 0 else 0.0

        risk_analysis[ticker] = {
            "remaining_position_limit": float(max_position_size),
            "current_price": float(current_price),
            "target_weight": float(target_weight),
            "risk_adjusted_position_limit": float(risk_adjusted_position_limit),
            "risk_metrics": {
                "annualized_volatility": float(metrics.get("annualized_volatility", 0.0)),
                "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
                "momentum_63d": float(metrics.get("momentum_63d", 0.0)),
                "momentum_126d": float(metrics.get("momentum_126d", 0.0)),
                "risk_regime": metrics.get("risk_regime", "unknown"),
            },
            "consensus": consensus,
            "alpha_assessment": alpha_assessment,
            "reasoning": {
                "portfolio_value": float(total_portfolio_value),
                "current_position_value": float(current_position_value),
                "base_position_limit": float(base_position_limit),
                "risk_adjusted_position_limit": float(risk_adjusted_position_limit),
                "remaining_limit": float(remaining_position_limit),
                "available_cash": float(portfolio.get("cash", 0)),
                "volatility_scalar": float(volatility_scalar),
                "drawdown_scalar": float(drawdown_scalar),
                "conviction_scalar": float(conviction_scalar),
                "trend_scalar": float(trend_scalar),
            },
        }

        progress.update_status(agent_id, None, "Done")

    risk_analysis = rank_alpha_opportunities(risk_analysis)

    message = HumanMessage(
        content=json.dumps(risk_analysis),
        name=agent_id,
    )

    if state["metadata"]["show_reasoning"]:
        show_agent_reasoning(risk_analysis, "Risk Management Agent")

    # Add the signal to the analyst_signals list
    state["data"]["analyst_signals"][agent_id] = risk_analysis

    return {
        "messages": state["messages"] + [message],
        "data": data,
    }

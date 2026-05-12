import json
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from src.graph.state import AgentState, show_agent_reasoning
from pydantic import BaseModel, Field
from typing_extensions import Literal
from src.utils.progress import progress
from src.utils.llm import call_llm

MIN_ALPHA_SCORE_TO_TRADE = 0.18


class PortfolioDecision(BaseModel):
    action: Literal["buy", "sell", "short", "cover", "hold"]
    quantity: int = Field(description="Number of shares to trade")
    confidence: float = Field(description="Confidence in the decision, between 0.0 and 100.0")
    reasoning: str = Field(description="Reasoning for the decision")


class PortfolioManagerOutput(BaseModel):
    decisions: dict[str, PortfolioDecision] = Field(description="Dictionary of ticker to trading decisions")


##### Portfolio Management Agent #####
def portfolio_management_agent(state: AgentState, agent_id: str = "portfolio_manager"):
    """Makes final trading decisions and generates orders for multiple tickers"""

    # Get the portfolio and analyst signals
    portfolio = state["data"]["portfolio"]
    analyst_signals = state["data"]["analyst_signals"]
    tickers = state["data"]["tickers"]

    # Get position limits, current prices, and signals for every ticker
    position_limits = {}
    current_prices = {}
    max_shares = {}
    signals_by_ticker = {}
    risk_analysis_by_ticker = {}
    for ticker in tickers:
        progress.update_status(agent_id, ticker, "Processing analyst signals")

        # Get position limits and current prices for the ticker
        # Find the corresponding risk manager for this portfolio manager
        if agent_id.startswith("portfolio_manager_"):
            suffix = agent_id.split("_")[-1]
            risk_manager_id = f"risk_management_agent_{suffix}"
        else:
            risk_manager_id = "risk_management_agent"  # Fallback for CLI

        risk_data = analyst_signals.get(risk_manager_id, {}).get(ticker, {})
        risk_analysis_by_ticker[ticker] = risk_data
        position_limits[ticker] = risk_data.get("remaining_position_limit", 0)
        current_prices[ticker] = risk_data.get("current_price", 0)

        # Calculate maximum shares allowed based on position limit and price
        if current_prices[ticker] > 0:
            max_shares[ticker] = int(position_limits[ticker] / current_prices[ticker])
        else:
            max_shares[ticker] = 0

        # Get signals for the ticker
        ticker_signals = {}
        for agent, signals in analyst_signals.items():
            # Skip all risk management agents (they have different signal structure)
            if not agent.startswith("risk_management_agent") and ticker in signals:
                ticker_signals[agent] = {"signal": signals[ticker]["signal"], "confidence": signals[ticker]["confidence"]}
        signals_by_ticker[ticker] = ticker_signals

    # Add current_prices to the state data so it's available throughout the workflow
    state["data"]["current_prices"] = current_prices

    progress.update_status(agent_id, None, "Generating trading decisions")

    # Generate the trading decision
    result = generate_trading_decision(
        tickers=tickers,
        signals_by_ticker=signals_by_ticker,
        current_prices=current_prices,
        max_shares=max_shares,
        risk_analysis_by_ticker=risk_analysis_by_ticker,
        portfolio=portfolio,
        agent_id=agent_id,
        state=state,
    )

    result = apply_portfolio_risk_controls(
        result=result,
        tickers=tickers,
        current_prices=current_prices,
        max_shares=max_shares,
        risk_analysis_by_ticker=risk_analysis_by_ticker,
        portfolio=portfolio,
    )

    # Create the portfolio management message
    message = HumanMessage(
        content=json.dumps({ticker: decision.model_dump() for ticker, decision in result.decisions.items()}),
        name=agent_id,
    )

    # Print the decision if the flag is set
    if state["metadata"]["show_reasoning"]:
        show_agent_reasoning({ticker: decision.model_dump() for ticker, decision in result.decisions.items()}, "Portfolio Manager")

    progress.update_status(agent_id, None, "Done")

    return {
        "messages": state["messages"] + [message],
        "data": state["data"],
    }


def apply_portfolio_risk_controls(
    result: PortfolioManagerOutput,
    tickers: list[str],
    current_prices: dict[str, float],
    max_shares: dict[str, int],
    risk_analysis_by_ticker: dict[str, dict],
    portfolio: dict[str, float],
) -> PortfolioManagerOutput:
    """Clamp LLM decisions to deterministic risk, cash, margin, and signal-alignment limits."""
    decisions_by_ticker = {}
    cash = float(portfolio.get("cash", 0.0))
    margin_requirement = float(portfolio.get("margin_requirement", 0.0))
    ordered_tickers = sorted(
        tickers,
        key=lambda ticker: risk_analysis_by_ticker.get(ticker, {}).get("alpha_assessment", {}).get("risk_reward_score", 0.0),
        reverse=True,
    )

    for ticker in ordered_tickers:
        decision = result.decisions.get(ticker, PortfolioDecision(action="hold", quantity=0, confidence=0.0, reasoning="Missing LLM decision; defaulting to hold"))
        current_price = float(current_prices.get(ticker, 0.0) or 0.0)
        position = portfolio.get("positions", {}).get(ticker, {})
        long_shares = int(position.get("long", 0) or 0)
        short_shares = int(position.get("short", 0) or 0)
        allowed_new_shares = max(0, int(max_shares.get(ticker, 0) or 0))
        risk_data = risk_analysis_by_ticker.get(ticker, {})
        consensus = risk_data.get("consensus", {})
        consensus_signal = consensus.get("signal", "neutral")
        consensus_score = float(consensus.get("score", 0.0) or 0.0)
        risk_regime = risk_data.get("risk_metrics", {}).get("risk_regime", "unknown")
        alpha_assessment = risk_data.get("alpha_assessment", {})
        is_tradable_alpha = bool(alpha_assessment.get("is_tradable", False))
        risk_reward_score = float(alpha_assessment.get("risk_reward_score", 0.0) or 0.0)

        action = decision.action
        quantity = max(0, int(decision.quantity or 0))
        control_notes = []

        if current_price <= 0:
            action, quantity = "hold", 0
            control_notes.append("risk control: missing current price")
        elif action == "buy":
            if not is_tradable_alpha or risk_reward_score < MIN_ALPHA_SCORE_TO_TRADE:
                action, quantity = "hold", 0
                control_notes.append("risk control: buy blocked because alpha score is below trade threshold")
            elif short_shares > 0:
                action, quantity = "hold", 0
                control_notes.append("risk control: buy blocked while short; cover first")
            elif consensus_signal != "bullish":
                action, quantity = "hold", 0
                control_notes.append("risk control: buy blocked without bullish consensus")
            elif risk_regime == "extreme" and abs(consensus_score) < 0.80:
                action, quantity = "hold", 0
                control_notes.append("risk control: buy blocked in extreme risk regime without very high conviction")
            else:
                affordable_shares = int(cash / current_price)
                quantity = min(quantity, allowed_new_shares, affordable_shares)
        elif action == "short":
            if not is_tradable_alpha or risk_reward_score < MIN_ALPHA_SCORE_TO_TRADE:
                action, quantity = "hold", 0
                control_notes.append("risk control: short blocked because alpha score is below trade threshold")
            elif long_shares > 0:
                action, quantity = "hold", 0
                control_notes.append("risk control: short blocked while long; sell first")
            elif consensus_signal != "bearish":
                action, quantity = "hold", 0
                control_notes.append("risk control: short blocked without bearish consensus")
            elif risk_regime == "extreme" and abs(consensus_score) < 0.80:
                action, quantity = "hold", 0
                control_notes.append("risk control: short blocked in extreme risk regime without very high conviction")
            else:
                margin_limited_shares = int(cash / (current_price * margin_requirement)) if margin_requirement > 0 else allowed_new_shares
                quantity = min(quantity, allowed_new_shares, margin_limited_shares)
        elif action == "sell":
            quantity = min(quantity, long_shares)
        elif action == "cover":
            quantity = min(quantity, short_shares)

        if quantity <= 0:
            if action != "hold":
                control_notes.append(f"risk control: {action} quantity clamped to zero")
            action = "hold"
            quantity = 0

        if action == "buy":
            cash -= quantity * current_price
        elif action == "sell":
            cash += quantity * current_price
        elif action == "short":
            proceeds = quantity * current_price
            cash += proceeds - (proceeds * margin_requirement)

        reasoning = decision.reasoning
        if control_notes:
            reasoning = f"{reasoning} ({'; '.join(control_notes)})"

        decisions_by_ticker[ticker] = PortfolioDecision(
            action=action,
            quantity=quantity,
            confidence=decision.confidence,
            reasoning=reasoning,
        )

    controlled_decisions = {ticker: decisions_by_ticker[ticker] for ticker in tickers if ticker in decisions_by_ticker}
    return PortfolioManagerOutput(decisions=controlled_decisions)


def generate_trading_decision(
    tickers: list[str],
    signals_by_ticker: dict[str, dict],
    current_prices: dict[str, float],
    max_shares: dict[str, int],
    risk_analysis_by_ticker: dict[str, dict],
    portfolio: dict[str, float],
    agent_id: str,
    state: AgentState,
) -> PortfolioManagerOutput:
    """Attempts to get a decision from the LLM with retry logic"""
    # Create the prompt template
    template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a portfolio manager making final trading decisions based on multiple tickers.

              IMPORTANT: You are managing an existing portfolio with current positions. The portfolio_positions shows:
              - "long": number of shares currently held long
              - "short": number of shares currently held short
              - "long_cost_basis": average price paid for long shares
              - "short_cost_basis": average price received for short shares
              
              Trading Rules:
              - For long positions:
                * Only buy if you have available cash
                * Only sell if you currently hold long shares of that ticker
                * Sell quantity must be ≤ current long position shares
                * Buy quantity must be ≤ max_shares for that ticker
              
              - For short positions:
                * Only short if you have available margin (position value × margin requirement)
                * Only cover if you currently have short shares of that ticker
                * Cover quantity must be ≤ current short position shares
                * Short quantity must respect margin requirements
              
              - The max_shares values are pre-calculated from risk-adjusted position limits
              - Consider both long and short opportunities based on signals
              - Optimize for total return by taking the highest-conviction asymmetric opportunities first
              - Minimize risk by respecting the risk analysis for volatility, drawdown, consensus, alpha score, and target weight
              - Prioritize top-ranked tradable alpha opportunities before lower-ranked ideas
              - Avoid adding to low-conviction, non-tradable, or high-risk-regime names unless the expected reward is exceptional

              Available Actions:
              - "buy": Open or add to long position
              - "sell": Close or reduce long position (only if you currently hold long shares)
              - "short": Open or add to short position
              - "cover": Close or reduce short position (only if you currently hold short shares)
              - "hold": Maintain current position without any changes (quantity should be 0 for hold)

              Inputs:
              - signals_by_ticker: dictionary of ticker → signals
              - max_shares: maximum shares allowed per ticker after risk adjustment
              - risk_analysis_by_ticker: risk budgets, target weights, volatility, drawdown, momentum, consensus scores, alpha scores, opportunity ranks, and tradability flags
              - portfolio_cash: current cash in portfolio
              - portfolio_positions: current positions (both long and short)
              - current_prices: current prices for each ticker
              - margin_requirement: current margin requirement for short positions (e.g., 0.5 means 50%)
              - total_margin_used: total margin currently in use
              """,
            ),
            (
                "human",
                """Based on the team's analysis, make your trading decisions for each ticker.

              Here are the signals by ticker:
              {signals_by_ticker}

              Current Prices:
              {current_prices}

              Maximum Shares Allowed For Purchases:
              {max_shares}

              Risk Analysis By Ticker:
              {risk_analysis_by_ticker}

              Portfolio Cash: {portfolio_cash}
              Current Positions: {portfolio_positions}
              Current Margin Requirement: {margin_requirement}
              Total Margin Used: {total_margin_used}

              IMPORTANT DECISION RULES:
              - If you currently hold LONG shares of a ticker (long > 0), you can:
                * HOLD: Keep your current position (quantity = 0)
                * SELL: Reduce/close your long position (quantity = shares to sell)
                * BUY: Add to your long position (quantity = additional shares to buy)
                
              - If you currently hold SHORT shares of a ticker (short > 0), you can:
                * HOLD: Keep your current position (quantity = 0)
                * COVER: Reduce/close your short position (quantity = shares to cover)
                * SHORT: Add to your short position (quantity = additional shares to short)
                
              - If you currently hold NO shares of a ticker (long = 0, short = 0), you can:
                * HOLD: Stay out of the position (quantity = 0)
                * BUY: Open a new long position (quantity = shares to buy)
                * SHORT: Open a new short position (quantity = shares to short)

              PURE ALPHA OBJECTIVE:
              - Prefer longs when consensus is bullish, risk-adjusted limit is meaningful, and momentum/drawdown do not imply unrewarded downside risk.
              - Prefer shorts when consensus is bearish and risk metrics permit the exposure.
              - Size larger only when conviction, trend, alpha rank, and risk budget agree; otherwise scale down or hold.
              - Do not open new longs or shorts when alpha_assessment.is_tradable is false.
              - Preserve optionality: holding cash is acceptable when risk-adjusted opportunity quality is weak.

              Output strictly in JSON with the following structure:
              {{
                "decisions": {{
                  "TICKER1": {{
                    "action": "buy/sell/short/cover/hold",
                    "quantity": integer,
                    "confidence": float between 0 and 100,
                    "reasoning": "string explaining your decision considering current position"
                  }},
                  "TICKER2": {{
                    ...
                  }},
                  ...
                }}
              }}
              """,
            ),
        ]
    )

    # Generate the prompt
    prompt_data = {
        "signals_by_ticker": json.dumps(signals_by_ticker, indent=2),
        "current_prices": json.dumps(current_prices, indent=2),
        "max_shares": json.dumps(max_shares, indent=2),
        "risk_analysis_by_ticker": json.dumps(risk_analysis_by_ticker, indent=2),
        "portfolio_cash": f"{portfolio.get('cash', 0):.2f}",
        "portfolio_positions": json.dumps(portfolio.get("positions", {}), indent=2),
        "margin_requirement": f"{portfolio.get('margin_requirement', 0):.2f}",
        "total_margin_used": f"{portfolio.get('margin_used', 0):.2f}",
    }

    prompt = template.invoke(prompt_data)

    # Create default factory for PortfolioManagerOutput
    def create_default_portfolio_output():
        return PortfolioManagerOutput(decisions={ticker: PortfolioDecision(action="hold", quantity=0, confidence=0.0, reasoning="Default decision: hold") for ticker in tickers})

    return call_llm(
        prompt=prompt,
        pydantic_model=PortfolioManagerOutput,
        agent_name=agent_id,
        state=state,
        default_factory=create_default_portfolio_output,
    )

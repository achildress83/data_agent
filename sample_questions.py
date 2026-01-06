USER_QUESTIONS = {
    "trades_and_funding": (
        "what are the top 3 companies with the most trades last quarter "
        "and when was their last funding round?"
    ),
    "trades_and_news": (
        "what company had the largest trade increase this year "
        "and was there any news driving it?"
    ),
    "multi_valuation": (
        "what is the latest valuation of anthropic, cohere, and lambda"
    )
}

SAMPLE_PLANS = {
    "trades_and_funding": {
        "1": {
            "agent": "cortex_researcher",
            "action": "Identify the top 3 companies ranked by number of trades in the most recent completed quarter.",
        },
        "2": {
            "agent": "cortex_researcher",
            "action": "For the first company from step 1, find the most recent funding round, including date, round type, and amount if available.",
        },
        "3": {
            "agent": "cortex_researcher",
            "action": "For the second company from step 1, find the most recent funding round, including date, round type, and amount if available.",
        },
        "4": {
            "agent": "cortex_researcher",
            "action": "For the third company from step 1, find the most recent funding round, including date, round type, and amount if available.",
        },
        "5": {
            "agent": "synthesizer",
            "action": "Combine the results from steps 1-4 into a concise answer listing the top 3 most traded companies last quarter and the details of their latest funding rounds.",
        },
    },
    "trades_and_news": {
  "1": {
    "agent": "cortex_researcher",
    "action": "Identify the company with the largest year-to-date increase in trade volume compared to the previous comparable period in the available trading dataset, and return its name, ticker, and the quantitative change in trade volume."
  },
  "2": {
    "agent": "news_researcher",
    "action": "For the company identified in step 1, fetch significant news stories from this year that are plausibly related to or could have driven the observed increase in trading activity (e.g., earnings, product launches, M&A, regulatory events)."
  },
  "3": {
    "agent": "synthesizer",
    "action": "Summarize the findings by stating which company had the largest trade volume increase this year (with basic figures if available) and explaining what relevant news events may have driven that increase, referencing the results from steps 1 and 2."
  }
},
    "multi_valuation": {
  "1": {
    "agent": "cortex_researcher",
    "action": "Fetch the most recent available valuations for Anthropic, Cohere, and Lambda Labs (Lambda) from company/funding/valuation datasets."
  },
  "2": {
    "agent": "synthesizer",
    "action": "Summarize and clearly present the latest valuations for Anthropic, Cohere, and Lambda Labs, including valuation amount, currency, date, and data source notes."
  }
    }

}

# Dummy cortex outputs for offline/testing use.
# Keys match USER_QUESTIONS entries; inner keys are step order for cortex_researcher calls.
SAMPLE_CORTEX_OUTPUT = {
    "trades_and_funding": {
        1: "Top 3 traded companies last quarter: AlphaCorp, BetaSystems, GammaTech.",
        2: "AlphaCorp latest funding: Series C on 2024-05-10, $120M.",
        3: "BetaSystems latest funding: Series B on 2024-03-02, $75M.",
        4: "GammaTech latest funding: Series A on 2023-11-18, $42M.",
    },
}

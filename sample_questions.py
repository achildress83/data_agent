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
}

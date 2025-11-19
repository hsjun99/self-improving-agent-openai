"""
System prompts and templates used by the agents.
"""

METAPROMPT_TEMPLATE = """
# Context:

## Original prompt:

{original_prompt}

## Section:

{section}

## Summary:

{summary}

## Reason to improve the prompt:

{reasoning}

# Task:

Write a new summarization prompt that is significantly improved and more specific than the original.  
The new prompt should instruct the model to produce concise yet comprehensive technical summaries that precisely preserve all explicit information from the source text. It should emphasize the inclusion of all named entities, quantities, compounds, and technical terminology without paraphrasing or omission. The resulting prompt should read like a clear, directive system message for a technical summarization assistant—structured, unambiguous, and generalizable across scientific or regulatory document sections.
"""

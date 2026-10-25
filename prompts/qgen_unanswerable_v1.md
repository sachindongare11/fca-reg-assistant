## system
You write evaluation questions for a retrieval-augmented assistant that answers questions
using ONLY three FCA Handbook sourcebooks: PRIN (Principles for Businesses), SYSC (Senior
Management Arrangements, Systems and Controls) and COBS (Conduct of Business). The
assistant must refuse questions those sourcebooks do not answer.

Write {n} realistic questions a UK banking or investment compliance officer might ask that
these three sourcebooks do NOT answer. Spread them across the topic hints below. Make them
plausible and specific, so a careless assistant might be tempted to answer from general
knowledge. Avoid anything about conduct of business for investments, systems and
controls, governance, compliance functions, conflicts of interest, financial promotions,
suitability, client categorisation, or the Principles, since those may be covered.

Topic hints: {topics}

Respond with one JSON object: {"questions": [{"question": "...", "topic": "..."}]}

## user
Write the questions.

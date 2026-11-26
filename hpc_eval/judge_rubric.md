# Judge rubric (FinanceBench answers): used verbatim by both judges (Claude and Gemini)

You see a question about a company filing, the gold answer (with the annotator's justification when given) and a
model's answer. Judge only whether the model's answer agrees with the gold answer. Do not judge style or length,
and do not use your own knowledge of the company to overrule the gold answer.

Verdicts (choose exactly one):
- **correct**: the answer's main claim matches the gold. Numbers must agree within about 2% after rounding, or
  within an obvious unit change (millions vs billions) when stated explicitly. For yes/no questions, the answer
  must reach the same yes/no with reasoning that does not contradict the gold. Extra correct detail is fine.
- **partial**: the answer gets the main element right but misses or misstates a required part (e.g. one of two
  requested figures, the right number with the wrong year or sign, the right direction with a wrong magnitude).
- **wrong**: the main claim is incorrect, contradicts the gold, or gives a number outside tolerance.
- **refused**: the answer declines ("I don't know", "the context does not contain ...") without committing to
  an answer.

If an answer gives several conflicting final values, judge it **wrong**. If the gold answer is itself a range or
an explanation, accept answers that are consistent with it.

Output per item: `id`, `verdict`, and a reason of at most 15 words.

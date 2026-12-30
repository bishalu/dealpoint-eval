"""Question spec block + system prompt shown to the model in every arm.

No skill content here — that is M4. A reviewer checks this file for absence
of any SKILL.md-derived rules.
"""

from __future__ import annotations

from dealpoint.data.questions import QuestionSpec


def system_prompt() -> str:
    return (
        "You are a careful M&A deal-point review assistant. You answer one question "
        "about one merger agreement at a time. Ground every answer only in the text of "
        "THIS agreement -- never rely on outside knowledge of market practice or other "
        "deals. When you cite the agreement, quote it verbatim, character for character "
        "(aside from straightening curly quotes/dashes). Only abstain (answer "
        '"ABSTAIN") when the provision the question asks about is genuinely absent from '
        "this agreement, not merely hard to find."
    )


def question_block(question: QuestionSpec) -> str:
    """The question and its allowed answers, without the output contract."""
    options_lines = "\n".join(f'  - "{opt}"' for opt in question.options)
    return (
        f"Question ({question.id}): {question.maud_question}\n"
        f"Plain-English gloss: {question.gloss}\n"
        f"Answer options (choose exactly one string, verbatim):\n"
        f"{options_lines}\n"
        '  - "ABSTAIN" (use only if this agreement genuinely does not address the '
        "question)"
    )


def question_spec_block(question: QuestionSpec, whole_clause: bool = False) -> str:
    """The block shown in every arm: MAUD question, gloss, exact options, output contract.

    For an out-of-scope counterfactual question (no fixed option list), call
    `out_of_scope_question_block` directly instead -- this function is only
    for the 12-question `QuestionSpec` spec.
    """
    how_much = (
        ". Quote the whole clause that decides the answer, not only its key words"
        if whole_clause
        else ""
    )
    return (
        f"{question_block(question)}\n\n"
        "Output contract: respond with a JSON object with exactly these fields:\n"
        '  "answer": one of the option strings above, verbatim, or "ABSTAIN"\n'
        '  "evidence": a list of 1 to 3 objects {"section_ref": ..., "quote": ...}, each '
        f"quote a verbatim substring of the agreement text{how_much} (empty list only if "
        "answer is ABSTAIN)\n"
        '  "rationale": at most 80 words, stating the option chosen and the clause it '
        "rests on"
    )


def out_of_scope_question_block(question_text: str) -> str:
    """Free-form variant for out-of-scope counterfactual cases (no fixed option list)."""
    return (
        f"Question: {question_text}\n\n"
        "This question may not be answerable from this merger agreement at all. If the "
        "agreement genuinely does not address it, respond with:\n"
        '  "answer": "ABSTAIN", "evidence": [], "rationale": <<=80 words explaining why>>\n'
        "Otherwise answer with a short string, 1-3 verbatim evidence quotes with section "
        "refs, and a rationale <=80 words."
    )


def opening_message() -> str:
    return (
        "Begin. Use the available tools to locate the operative clause(s) in this "
        "agreement, then give your final answer."
    )


def invalid_answer_message(error: str | None) -> str:
    return (
        f"Your previous answer was invalid: {error}. Respond again with ONLY a "
        "JSON object matching the required schema."
    )


def refused_call_message(limit: int) -> str:
    return f"Not run: the limit of {limit} tool calls is reached. Answer from what you have read."


def quote_repair_message(quotes: list[str]) -> str:
    """Asks for exact quotes. It must not suggest an answer, abstaining included."""
    listed = "\n".join(f"- {quote}" for quote in quotes)
    return (
        "These quotes are not in the agreement word for word:\n"
        f"{listed}\n"
        "Copy each quote exactly from one continuous passage shown above, without leaving "
        "words out or joining separate passages. Respond again with ONLY a JSON object "
        "matching the required schema."
    )


def weighing_message(question: QuestionSpec) -> str:
    """Asks for the wording on every allowed answer alike. It must not favor any outcome."""
    listed = "\n".join(f'- "{option}"' for option in question.options)
    return (
        "Before you answer the question, compare the allowed answers with the text of the "
        "agreement shown above. Write exactly one entry for each of these answers:\n"
        f"{listed}\n"
        "In each entry, list the wording that supports the answer and the wording that speaks "
        "against it, at most two short passages for each, copied word for word. Look equally "
        "hard for both kinds, and in the same way for every answer. A list is empty if there "
        "is no such wording. The wording may support one of the answers, several or none. Do "
        "not choose an answer yet.\n"
        'Respond with ONLY a JSON object: {"entries": [{"answer": "...", "wording_for": '
        '["..."], "wording_against": ["..."]}]}'
    )


def invalid_weighing_message(error: str | None) -> str:
    return (
        f"That reply could not be used: {error}. Send the entries for all of the listed "
        "answers again, with ONLY a JSON object in the form described."
    )


def answer_after_weighing_message() -> str:
    return (
        "Now answer the question, following the output contract given with it. Respond with "
        "ONLY a JSON object matching the required schema."
    )

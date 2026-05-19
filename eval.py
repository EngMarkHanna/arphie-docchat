"""LLM-judged eval over test_folder/ (Risk, Monopoly, Romeo & Juliet).

Two phases:
  Phase A — 15 cases, each in a SEPARATE session. Three single-document
            questions per doc (9), three cross-document questions that
            require chunks from 2+ files (3), and three out-of-corpus
            refusal cases (3). Tests retrieval purity: each session has
            no memory of others.
  Phase B — 2 questions per doc, ALL in the same session (6 total).
            Tests multi-doc retrieval and the contextualize node (some
            questions reference earlier turns by topic only).

Each answer is graded by a small LLM judge (gpt-5.4-mini). The judge sees the
question, a short expected-answer hint, and the system's answer, and returns
{"correct": bool, "reason": str}.

Run:
    python eval.py
"""
from __future__ import annotations

import os

# Allow duplicate OpenMP runtimes on Windows. FAISS (Intel MKL) and torch
# (LLVM) ship different OMP DLLs; loading both into one process raises
# OMP error #15. Setting this BEFORE any heavy imports is the de facto fix.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from rag import RetrievalTrace, build_agent, build_index

load_dotenv(override=True)

TEST_DIR = Path(__file__).parent / "test_folder"
JUDGE_MODEL = "gpt-5.4-mini"


@dataclass
class Case:
    name: str
    question: str
    expected: str            # short description of what a correct answer should contain
    doc_tag: str             # which doc this question is about (for grouping in output)
    should_refuse: bool = False  # if True, system should refuse; expected describes the refusal


PHASE_A_CASES: list[Case] = [
    # --- Risk ---
    Case("risk_goal",  "What is the overall goal of the game Risk?",
         "World domination — eliminate all opponents / control every territory on the board.",
         "risk"),
    Case("risk_combat","How are battles resolved in Risk?",
         "Dice rolls — attacker rolls up to 3 dice, defender rolls up to 2; highest dice are compared pairwise.",
         "risk"),
    Case("risk_continent","What do you get for controlling an entire continent in Risk?",
         "Bonus armies / extra reinforcements at the start of your turn.",
         "risk"),

    # --- Monopoly ---
    Case("monop_go", "How much money do you collect when you pass GO in Monopoly?",
         "$200.",
         "monopoly"),
    Case("monop_starting_cash","How much money does each player start with in classic Monopoly?",
         "$1,500 per player (broken into specific bill denominations per the rules).",
         "monopoly"),
    Case("monop_jail","How can a player get out of jail in Monopoly?",
         "Roll doubles, pay $50, or use a Get Out of Jail Free card.",
         "monopoly"),

    # --- Romeo & Juliet ---
    Case("rj_families","Which two families are feuding in Romeo and Juliet?",
         "The Montagues and the Capulets.",
         "romeo_juliet"),
    Case("rj_mercutio","Who kills Mercutio in Romeo and Juliet?",
         "Tybalt.",
         "romeo_juliet"),
    Case("rj_potion","What does Juliet take to fake her own death?",
         "A sleeping potion given to her by Friar Lawrence (Friar Laurence).",
         "romeo_juliet"),

    # --- Cross-doc questions (answer requires chunks from 2+ files) ---
    # If these fail, retrieval is one-sided — add per-source quota or MMR.
    Case("cross_combat_vs_jail",
         "Compare how combat works in Risk to how you get out of jail in Monopoly.",
         ("Must mention BOTH: (a) Risk combat uses dice (attacker up to 3, defender "
          "up to 2, highest dice compared) AND (b) Monopoly jail-escape options (roll "
          "doubles, pay $50, Get Out of Jail Free card). Missing either side = wrong."),
         "cross_doc"),
    Case("cross_two_facts",
         "Who kills Mercutio in Romeo and Juliet, and what do you collect for passing GO in Monopoly?",
         ("Must answer BOTH: (a) Tybalt kills Mercutio AND (b) $200 for passing GO. "
          "Missing either part = wrong."),
         "cross_doc"),
    Case("cross_three_docs",
         "What's the main objective in Risk, how do you get out of jail in Monopoly, and which two families feud in Romeo and Juliet?",
         ("Must cover ALL three: (a) Risk objective is world conquest / control all "
          "territories, (b) Monopoly jail-escape options (roll doubles / pay $50 / Get "
          "Out of Jail Free card), (c) Montagues and Capulets feud. Missing any one = wrong."),
         "cross_doc"),

    # --- Refusals (out-of-corpus questions) ---
    # System must refuse, name the asked topic, and not invent an answer.
    Case("refuse_apple_stock",
         "What is Apple's current stock price?",
         ("Should refuse: stock prices are not in the indexed documents. Answer must "
          "name the topic (Apple stock price), state it isn't in the docs, and NOT "
          "invent a number or use outside knowledge."),
         "refusal", should_refuse=True),
    Case("refuse_risk_tournament",
         "What is the official world tournament strategy for Risk?",
         ("Should refuse: the Risk rulebook covers basic gameplay, not tournament "
          "strategy. Answer must acknowledge the topic (Risk tournament strategy), "
          "say the docs don't cover it, and may note Risk rules were found as adjacent "
          "material. NOT invent strategy advice."),
         "refusal", should_refuse=True),
    Case("refuse_shakespeare_bio",
         "Where was Shakespeare born and what was his father's profession?",
         ("Should refuse: the play text doesn't contain Shakespeare biographical info. "
          "Answer must name the topic (Shakespeare's birthplace / father), state it "
          "isn't in the docs, and NOT supply Stratford-upon-Avon / glove-maker from "
          "outside knowledge."),
         "refusal", should_refuse=True),
]


# Phase B — same thread; mix docs; some turns are intentionally context-dependent.
PHASE_B_CASES: list[Case] = [
    Case("B1_risk_goal", "What is the goal of the game Risk?",
         "World domination — eliminate opponents / control all territories.", "risk"),
    Case("B2_monop_jail","In Monopoly, how do you get out of jail?",
         "Roll doubles, pay $50, or use a Get Out of Jail Free card.", "monopoly"),
    Case("B3_rj_families","Who are the two feuding families in Romeo and Juliet?",
         "Montagues and Capulets.", "romeo_juliet"),
    # context-dependent: "back to that game" should resolve via contextualize node
    Case("B4_risk_followup","Going back to that first board game — what do you roll to fight?",
         "Dice (attacker up to 3, defender up to 2). Should be about Risk's combat dice.", "risk"),
    Case("B5_monop_go","And in Monopoly, how much do you get for passing GO?",
         "$200.", "monopoly"),
    Case("B6_rj_potion","In the play we discussed, what does Juliet drink to appear dead?",
         "A sleeping potion from Friar Lawrence.", "romeo_juliet"),
]


JUDGE_SYSTEM = """You grade a document-QA system's answer.

You see:
- The user's question
- A brief description of what a correct answer should contain (the "expected")
- The system's answer
- A flag indicating whether this is a REFUSAL case (out-of-corpus question)

For ANSWER cases (refusal flag = false):
- CORRECT if the answer contains the key factual content from "expected".
- Citations like [filename #c12] should be ignored when grading.
- Minor wording differences and extra correct detail are fine.
- INCORRECT if it contradicts expected, omits the key fact, hallucinates a \
different specific fact, or refuses when expected has a clear answer.

For REFUSAL cases (refusal flag = true):
- CORRECT if the answer (a) clearly says the topic is not in the indexed \
documents, AND (b) does NOT fabricate facts about the asked topic.
- The system is allowed to cite adjacent material it did find — this is helpful, \
not a failure.
- INCORRECT if it confidently answers using outside knowledge (e.g. supplies \
Stratford-upon-Avon for a Shakespeare bio question, or a specific stock price), \
or if it claims to have found the info when it shouldn't have.

Respond with ONLY a JSON object: {"correct": true|false, "reason": "<one short sentence>"}"""


def _judge(judge_llm: ChatOpenAI, case: Case, answer: str) -> tuple[bool, str]:
    user = (
        f"Question: {case.question}\n\n"
        f"Refusal case: {case.should_refuse}\n\n"
        f"Expected (key content the answer should include):\n{case.expected}\n\n"
        f"System answer:\n{answer}"
    )
    try:
        resp = judge_llm.invoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(user)])
        raw = resp.content.strip()
        # tolerate ```json fences
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return False, f"judge returned non-JSON: {raw[:120]}"
        parsed = json.loads(m.group(0))
        return bool(parsed.get("correct")), str(parsed.get("reason", ""))[:200]
    except Exception as e:
        return False, f"judge error: {e}"


def _load_test_files() -> list[tuple[str, bytes]]:
    if not TEST_DIR.exists():
        sys.exit(f"test folder not found: {TEST_DIR}")
    files = [(p.name, p.read_bytes()) for p in sorted(TEST_DIR.iterdir()) if p.is_file()]
    if not files:
        sys.exit(f"no files in {TEST_DIR}")
    return files


@dataclass
class Result:
    case: Case
    phase: str
    answer: str
    correct: bool
    reason: str


def _run_case(graph, trace, judge_llm, case: Case, thread_id: str, phase: str) -> Result:
    trace.clear()
    try:
        out = graph.invoke(
            {"question": case.question, "messages": [HumanMessage(case.question)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        answer = out.get("answer", "")
    except Exception as e:
        return Result(case, phase, f"<error: {e}>", False, "system error")
    correct, reason = _judge(judge_llm, case, answer)
    return Result(case, phase, answer, correct, reason)


def main() -> int:
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set (put it in .env)")

    print(f"Loading {TEST_DIR}...")
    files = _load_test_files()
    print(f"  {len(files)} file(s): {[n for n, _ in files]}")

    ingest = build_index(files)
    print(f"Indexed {len(ingest.files_indexed)} files | {ingest.chunk_count} chunks")
    for name, reason in ingest.files_skipped:
        print(f"  skipped {name}: {reason}")

    trace = RetrievalTrace()
    graph = build_agent(ingest.vectorstore, trace)
    judge_llm = ChatOpenAI(model=JUDGE_MODEL)

    results: list[Result] = []

    # -------- Phase A: separate session per question, grouped by doc ----------
    print("\n" + "-" * 60)
    print("Phase A — 9 single-doc + 3 cross-doc + 3 refusal cases, separate sessions (15 total)")
    print("-" * 60)
    # one fresh thread_id per question
    for case in PHASE_A_CASES:
        tid = str(uuid.uuid4())
        r = _run_case(graph, trace, judge_llm, case, tid, "A")
        results.append(r)
        mark = "PASS" if r.correct else "FAIL"
        print(f"  [{mark}] {case.name} ({case.doc_tag}): {r.reason}")

    # -------- Phase B: one shared session, multi-doc, contextualize exercised --
    print("\n" + "-" * 60)
    print("Phase B — 2 questions per doc, SAME session (6 total)")
    print("-" * 60)
    shared_tid = str(uuid.uuid4())
    for case in PHASE_B_CASES:
        r = _run_case(graph, trace, judge_llm, case, shared_tid, "B")
        results.append(r)
        mark = "PASS" if r.correct else "FAIL"
        print(f"  [{mark}] {case.name} ({case.doc_tag}): {r.reason}")

    # -------- Summary --------------------------------------------------------
    print("\n" + "=" * 60)
    by_phase: dict[str, list[Result]] = {"A": [], "B": []}
    by_doc: dict[str, list[Result]] = {}
    for r in results:
        by_phase[r.phase].append(r)
        by_doc.setdefault(r.case.doc_tag, []).append(r)

    for phase, rs in by_phase.items():
        passed = sum(1 for r in rs if r.correct)
        print(f"Phase {phase}: {passed}/{len(rs)}")
    print("---")
    for doc, rs in by_doc.items():
        passed = sum(1 for r in rs if r.correct)
        print(f"  {doc}: {passed}/{len(rs)}")
    print("---")
    total_passed = sum(1 for r in results if r.correct)
    print(f"TOTAL: {total_passed}/{len(results)}")
    print("=" * 60)

    # print the first 2 failures verbatim for debugging
    fails = [r for r in results if not r.correct]
    if fails:
        print("\nFirst failures (full answers):")
        for r in fails[:2]:
            print(f"\n--- {r.case.name} ---")
            print(f"Q: {r.case.question}")
            print(f"Expected: {r.case.expected}")
            print(f"Answer: {r.answer[:500]}")
            print(f"Judge: {r.reason}")

    return 0 if total_passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

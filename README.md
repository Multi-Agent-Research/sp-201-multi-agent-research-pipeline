# Sift: SP-201 Multi-Agent Research and Fact-Checking Pipeline

CS 4850 Senior Project, Section 01, Fall 2026, Kennesaw State University.
Advisor: Professor Sharon Perry.
Team: Jackson Hainey (team leader), Raul Rodriguez, Samit Patel, Vansh Patel.

Sift takes one research question, gathers source material from Wikipedia,
arXiv and the web, drafts a cited report, and checks every claim in that report
against the evidence it cites. Three language-model agents do the writing and
judging; Search and the EscalationChecker are plain code with no model call.
The pipeline is orchestrated with the Google Agent Development Kit (ADK) and
runs on `gemini-3.5-flash-lite` through the Google AI Studio free tier.

**Status: complete for the Fall 2026 Final Report.** Every component is built,
tested and connected. A question runs end to end from the command line or a
local web page, and `python -m pytest tests` reports 260 passed.

## Components

| Component | What it does | Built by |
|---|---|---|
| Manager | Splits the question into sub-questions (3 by default) and picks sources for each; its plan is refused until every sub-question has been searched | Jackson |
| Search | A tool the Manager calls once per sub-question: retrieves from Wikipedia, arXiv and web search, splits what it finds into passages and stores them | Raul and Vansh |
| Evidence store and data contract | The SQLite store (`evidence_store.py`) and the Pydantic schemas every agent reads and writes (`schemas.py`) | Samit |
| Synthesizer | Drafts a structured report from stored evidence only, every claim citing evidence IDs; revises on the Fact-Checker's feedback | Samit |
| Fact-Checker | Judges each claim against the evidence it cites and passes or fails the draft | Jackson |
| EscalationChecker and pipeline assembly | Saves each checked draft and ends the revision loop when the Fact-Checker passes it; `pipeline.py` wires every part together | Vansh |
| Rate limiter | Paces every model call under the free tier's per-minute limit, retries on 429 and 503, and asks once more when a JSON reply comes back cut off | Vansh |
| Command-line interface | `python -m sp201`: runs one question and prints the checked report | Vansh |
| Web interface | `web.py`: the same run from a local web page | Samit (progress view and colors: Vansh) |
| Evaluation set and harness | 20 questions with expected facts and sources; `python -m sp201.evaluate` runs them and scores every report | Vansh |

The Manager, Synthesizer and Fact-Checker are LLM agents. Search and the
EscalationChecker make no model call and no judgment of their own. The
interfaces display what the pipeline produced and verify nothing themselves.

## Architecture

```
SequentialAgent  sp201_pipeline
  Manager                        # holds the Search tool
  LoopAgent  revision_loop       # at most 2 iterations (SP201_MAX_REVISIONS + 1)
    Synthesizer                  # first in the loop, not before it
    Fact-Checker
    EscalationChecker            # saves the verdicts; control only, no model call
```

One question goes to the Manager, which splits it into sub-questions and calls
Search once for each. Search writes passages to SQLite and returns integer
evidence IDs; full source text never enters session state. Two locks hold the
Manager to searching: its first turn may only call Search, and a plan with a
sub-question it has not searched is refused, at most twice, so a run can never
loop. The loop then drafts, checks and saves, at most twice, which is exactly
one revision. Every iteration ends on a verification, so no path through the
system returns a report the Fact-Checker has not checked.

**The Synthesizer is first inside the loop on purpose.** The obvious layout
puts it before the loop, with the loop running Fact-Checker then Synthesizer.
That ends a failing run on a revision no Fact-Checker has seen, and that
unverified draft is what the user gets. Drafting first means every iteration
ends on a check, so a run that exhausts the limit still returns a verified
draft, marked incomplete, with its failing claims flagged. It is also one call
cheaper on the worst path.

**Every checked draft is saved.** After each Fact-Checker verdict, the
EscalationChecker writes the draft's claims, verdicts, reasons and cited
evidence IDs to the database, so every metric can be recomputed without
running the questions again.

## Setup

Python 3.10 or later, developed and tested on 3.12. The macOS system Python is
3.9 and will not work. A Google AI Studio API key is needed for live runs but
not for the tests.

```
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` in the project root and run every command from there. Git
ignores it. Variables already set in the shell win over the file. Only the key
is required; the rest show their defaults.

```
GOOGLE_API_KEY=your-key-here
SP201_MODEL_ID=gemini-3.5-flash-lite   # not every model is available to every key
SP201_MODEL_RPM=10                     # your key's requests per minute for that model
SP201_MODEL_MAX_ATTEMPTS=4             # tries per model call on a 429 or 5xx
SP201_MAX_SUB_QUESTIONS=3              # ceiling 5
SP201_MAX_REVISIONS=1
```

AI Studio shows each model's per-minute and per-day limits for your key; set
`SP201_MODEL_RPM` to the per-minute one.

Verify with `python -m pytest tests`, which needs no key and reports
`260 passed`. The warnings with it are ADK's deprecation notices for the
classic API we chose, plus one experimental-feature notice. Then
`python pipeline.py` prints the model, the revision limit and the agent tree
without calling Gemini.

## Running it

**Command line.**

```
python -m sp201 "How do transformers handle long documents?"
python -m sp201 --verbose "..."     # also prints each agent step
```

It prints the sub-questions, the checked report with evidence IDs after every
claim, the sources behind those IDs, the flagged claims, the support score and
the number of model calls. Errors a user actually hits (the free-tier limit, a
model the key cannot use, Google's servers overloaded) are explained in plain
words instead of a stack trace.

**Web page.**

```
python web.py                       # then open http://127.0.0.1:8000
python web.py --port 9000
```

The same run from a local page: type a question, watch the progress, read the
report with its sources, flagged claims and support score. It binds to
127.0.0.1 only, uses no JavaScript, escapes every piece of retrieved text,
refuses requests from other sites, and allows one run at a time so a stray
click cannot burn the daily quota.

**Evaluation.**

```
python -m sp201.evaluate                   # the 20 questions in evaluation/eval_set.json
python -m sp201.evaluate --only Q01,Q13    # some of them
```

Each run gets its own folder under `evaluation/runs/` (git ignores it) with
the reports as the CLI prints them, a JSON record of each question, the logs,
`results.json` and `summary.txt`.

The CLI and the web page store evidence in `sp201_evidence.db` beside the code
(git ignores it); the harness keeps one database in each run folder.

## Results

The full 20-question evaluation, run Nov 22, 2026 on the code now on `main`
with `gemini-3.5-flash-lite` (Q06 run again alone after Google returned 503 on
every retry):

| Measure | Result |
|---|---|
| Reports produced | 20 of 20 |
| Claims supported by the evidence they cite | 170 of 171 (99.4%) |
| Citation precision (cited evidence that backs a supported or partly supported claim) | 100% |
| Citation recall (expected source documents cited) | 88.3% |
| Uncited claims | 0 |
| Model calls | 97 in all, about 5 a question |

The one claim not fully supported was flagged and shown with its supported
version, as designed.

## Design decisions

Reversing one of these is a team decision, not a quiet refactor.

| Decision | Reason |
|---|---|
| Classic ADK API (`SequentialAgent`, `LoopAgent`) at a pinned version | The graph API cannot nest a loop inside a sequence |
| Search is a tool the Manager calls, not a sub-agent | Control returns to the Manager after every call, and Search needs no model call of its own |
| The Manager must search every sub-question before its plan is accepted | On live runs the model often handed in a plan without searching |
| Evidence stored in SQLite and passed between agents by integer ID | Keeps full text out of the context window and keeps every claim traceable to the retrieval that produced it |
| Model ID read from the environment, never written at a call site | Models get retired and access to them changes; re-pointing should not need a code change |
| One revision cycle, then stop; unsupported claims are flagged, not dropped | Bounded call count per question |
| Synthesizer runs first inside the revision loop | See above |
| Every checked draft saved to the database | An evaluation can be rescored without spending quota |
| Grokipedia left out of web search | An AI-written encyclopedia must not be cited as evidence |
| Fact-Checker is an LLM agent on the hosted model | A local entailment classifier was held in reserve for the daily cap and was not needed |

## Constraints

**Call budget.** The free tier caps requests per minute, input tokens per
minute, and requests per day, per Google Cloud project, resetting at midnight
Pacific. The evaluation measured about 5 model calls a question. Search's own
requests go to Wikipedia, arXiv and the web search engines, each spaced by its
own limiter (arXiv one request every 3 seconds, as its API terms ask).

**Prompt injection.** Retrieved web content is the main untrusted input. The
Synthesizer and the Fact-Checker each build their own model input: passages go
in the user data channel, never the system instruction, each wrapped in
explicit delimiters, and any text in a passage that looks like one of those
delimiter tags is defused first. The web page escapes all of it before showing
it. A separate guardrail callback to inspect passages before they reach a model
was designed but not built. These measures reduce the risk; they do not
eliminate it.

**Improper output handling.** Every agent output is validated against a
Pydantic schema before the next stage uses it, so bad output fails closed. A
JSON reply that comes back cut off is asked for once more, and a second bad
reply stops the run with a plain message. Schema validation constrains the form
of an output. It is not a defense against prompt injection, and nothing in the
code or docs should claim it is.

Credentials come from the environment and are never committed. On the free
tier, prompts and responses may be used by Google to improve its products, so
no confidential or personal data goes into evaluation queries.

## Conventions

- `requirements.txt` pins `google-adk`. Do not float the version.
- No credentials in the repository. Use environment variables and keep `.env`
  in `.gitignore`.
- Import session-state keys from `schemas.py`. Do not type `"manager_plan"`
  at a call site.
- Test names carry the requirement number with underscores, so
  `python -m pytest tests -k 3_1_6` runs every test for that requirement.
- Changes reach `main` through a reviewed pull request, never a direct push.

`schemas.py` is authoritative for the agent I/O contract. Where this file
disagrees with it, `schemas.py` is right and this file needs fixing.

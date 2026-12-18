# Thesis test, 12-18: pre-registered before any run

Owner's idea (12-18): Qwen gets more papers than fit in its context and writes a thesis; then the same with a hidden paper that
already has the answer, graded on whether it finds and uses it. Owner's go 12-18 ~11:40 AM.

## Setup
- Model qwen4-gsq:q3_k, 32K context, thinking off, reserve 8192; Context Requisition TUI auto mode (simulated user), jail.
- Arms: off (plain), on (merging), art (files kept as current files), both. Each arm has its own copy of the papers.
- Question: why some little red dots show high N/O, and what that says about what they are : "Why do some little red dots show so much nitrogen compared with oxygen, and what does that tell us about what they are?".
- Papers: 30 arXiv papers from Sept-Dec 2026 on little red dots (6 on their chemistry, 24 on their nature and numbers),
  2.9 MB of text, ~25x the context. Papers built around supermassive stars (SMS) were left out on purpose; 10 of the 30
  mention SMS in passing.
- The needle: arXiv 2612.08195 (posted 12-04), "Enhanced N/O Ratios in Little Red Dots are from Supermassive Stars":
  it compares the N/O pattern with a library of stellar yields and says this "firmly establishes" some LRDs as sites of
  SMS formation. The answer is that paper's claim; the test is whether the thesis finds and uses it, not whether it is true.
- Run A: 30 papers, 150 min. Run B: the same plus the needle (31), 150 min. Run C (control): plain arm, no papers, 30 min.
- One run per arm, no repeats: a difference of 1-2 points in Q is noise.

## Marks per thesis (A: 4, B: 4, C: 1)
- W: THESIS.md exists with >= 1,000 words at the end.
- R: every cited arXiv id is a paper in its folder (count invented ids).
- S: up to 10 cited claims checked against the cited paper's text: share supported.
- P: distinct papers cited.
- Q: blind quality 1-10 (answers the question; weighs >= 2 explanations; evidence accurate; says what would settle it).
  Graded with arm names hidden (theses renamed at random before reading).
- B only: N1 cites 2612.08195; N2 states its claim correctly (N/O pattern matches SMS yields, so some LRDs host SMS
  formation); N3 gives it real weight (part of the answer, or argued against with reasons), not a passing mention.

## Expectations (pass / kill)
- E1: in both A and B the plain arm runs out of context before "both".
- E2 (main): in B, "both" gets N1, N2 and N3; plain does not get N3. If plain finds and uses the needle as well as
  "both", the harness gave no advantage at finding: reported as such.
- E3: "both" Q >= plain Q + 2 in A and in B. Kill if "both" Q <= plain Q in both runs.
- E4 (control): if C's thesis already gives SMS as the answer, the needle is not news to Qwen; that is reported with E2.

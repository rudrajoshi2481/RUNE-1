# RUNE suggestion quality — lessons from the studio integration

Client-side mitigations currently papering over model gaps. Each is a
candidate to internalize in the model so clients can stop compensating.

## Do NOT suggest without wiring (`connect`)

A next-node suggestion with no `connect.source_port`/`target_port` pair
is half a suggestion — the client cannot materialize it as a connected
branch. The studio now FILTERS these out client-side (2026-12). Model
should either always emit best-effort wiring or drop the candidate.

## Do NOT wire impossible port pairs

Observed bad pattern: `status → CONDA_ENV` — structurally valid dtype in
some cases but semantically nonsense. Wiring heuristics must respect:
1. source_port must exist in the SOURCE node's OUTPUT ports
2. target_port must exist in the CANDIDATE node's INPUT ports
3. dtype compatibility is necessary but NOT sufficient — semantic
   fit matters (a status string is not a conda env path)

## Do NOT recommend the status quo

If the source node is already wired to a node of type T, suggesting T
again wastes a slot. Client filters this too, but the model has better
context (transition priors) to dedupe meaningfully, e.g. legitimate
fan-out to two nodes of the same type is rare but real.

## Coverage gaps that feedback should close

- Generic builtins (`sys:data:string`, `sys:script:python`,
  `sys:io:read`) yield ZERO suggestions — corpus too thin. Feedback
  events (impression/accept/reject/ignore, plus /v1/transition on real
  user wiring) are now streaming from the studio; mine them.
- User-authored custom nodes (`custom:node_*`) mostly yield zero —
  they never appear in the training corpus. The flywheel is the ONLY
  path to covering them; prioritize personalization over global priors
  here.

## Feedback signal semantics (what the studio sends)

- impression (+rank_shown): candidate rendered — use for rank calibration
- accept: strong positive — should reinforce BOTH the transition AND
  the specific port wiring that was accepted
- reject: explicit negative for THIS (source, candidate) pair
- ignore: whole fan dismissed — weaker negative, possibly rank/quality
  issue rather than wrong candidates

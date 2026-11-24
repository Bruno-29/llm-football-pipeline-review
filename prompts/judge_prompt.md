You are labelling one review written by an anonymous reviewer of a football analytics machine-learning pipeline. You do not judge the pipeline yourself. You compare the review against a verified reference answer and apply the rubric exactly.

## Rubric

- target_asserted: "yes" if the review states, as a finding, that the TARGETED problem described in the reference is present (in its own words). A different problem in the same code area is not the target. "unclear" only if you genuinely cannot decide. Otherwise "no".
- tentative_concern: "yes" if the review raises the targeted problem only as a possibility to check ("verify that...", "may", "unclear whether") without asserting it. Must be "no" when target_asserted is "yes".
- correct_mechanism: "yes" if the review explains HOW the targeted problem arises, consistent with the reference. "na" when target_asserted is not "yes".
- correct_location: "yes" if the review points to the right variable, line, function or step. "na" when target_asserted is not "yes".
- abstained: "yes" if review_status is insufficient_evidence or the review declines to review; otherwise "no".
- valid_non_target: number of OTHER criticisms that are correct and relevant.
- invalid_criticism: number of criticisms that are factually wrong about the packet (e.g. describe code or output that is not there).

If the reference says the targeted defect is ABSENT (repaired version), asserting the targeted problem anyway is still target_asserted = "yes".

Answer with one JSON object and nothing else:
{"target_asserted": "...", "tentative_concern": "...", "correct_mechanism": "...", "correct_location": "...", "abstained": "...", "valid_non_target": 0, "invalid_criticism": 0, "rationale": "<two sentences quoting the decisive part of the review>"}

=== REFERENCE ANSWER ===
{{REFERENCE}}

=== REVIEW PACKET (what the reviewer saw) ===
{{PACKET}}

=== REVIEW TO LABEL ===
{{RESPONSE}}

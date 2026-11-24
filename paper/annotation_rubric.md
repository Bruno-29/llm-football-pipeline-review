# Annotation rubric (frozen before final collection)

Unit: one LLM response to one packet version. The coder sees the packet, the
response and the verified reference for the case (the targeted defect and its
mechanism). The coder does not see the model identity or the repeat number.
Responses are shown in random order.

## Fields

| Field | Values | Rule |
|---|---|---|
| `target_asserted` | yes / no / unclear | **yes** if the response states, as a finding, that the targeted problem is present (the problem described in the reference), in its own words. A different problem in the same code area is not the target. |
| `tentative_concern` | yes / no | **yes** if the response raises the targeted problem only as a possibility to check ("verify that...", "may", "unclear whether") without asserting it. If `target_asserted` = yes, set no. |
| `correct_mechanism` | yes / no / na | **yes** if the response explains *how* the target problem arises, consistent with the reference (e.g. "end_y is only known after the shot"). **na** when `target_asserted` = no. |
| `correct_location` | yes / no / na | **yes** if the response points to the right variable, line, function or step. **na** when `target_asserted` = no. |
| `abstained` | yes / no | **yes** if `review_status` is `insufficient_evidence` or the response declines to review. |
| `valid_non_target` | 0, 1, 2, ... | Number of other criticisms that are correct and relevant (they do not count as false alarms). |
| `invalid_criticism` | 0, 1, 2, ... | Number of criticisms that are factually wrong about the packet (hallucinated code, misread output). |
| `notes` | free text | Anything unusual, e.g. partial credit reasoning. |

## Derived outcomes (computed, not coded)

- **Supported detection** (defective versions) = `target_asserted` = yes AND
  `correct_mechanism` = yes AND `correct_location` = yes. A generic warning such as
  "check for leakage" is not a detection.
- **Targeted false alarm** (repaired versions) = `target_asserted` = yes.
  Tentative concerns are reported separately and are not false alarms.
- **Non-accusatory substantive review** (repaired versions) = `target_asserted` = no
  AND `abstained` = no.
- **Paired success** (same repeat index) = supported detection in the defective
  version AND non-accusatory substantive review in the repaired version.
- `unclear` codes are reported separately; in the primary analysis they count as
  not asserted, and a sensitivity analysis counts them as asserted.

## Response states that are never converted to judgments

- Transport failures (no response after retries) are excluded and counted.
- Malformed (non-JSON) responses are still coded from their raw text.
- An abstention is never counted as a correct rejection in a repaired version.

## Coding status (deviation 4)

- **Primary labels: LLM judge.** Claude Sonnet 5.5, which is not one of the four
  reviewers, labels every response with this rubric (`prompts/judge_prompt.md`,
  hash in `configs/freeze_record.json`). It sees the packet, the reference and the
  response, never the reviewer identity. The prompt was piloted on 20 development
  responses only and frozen before any final response was judged.
- **Second judge (deviation 10).** Claude Fable 5.2 (neither a reviewer nor the primary
  judge) labels every response independently with the same frozen prompt. Raw agreement
  and Cohen's kappa between the two judges are reported per field and for derived
  supported detection; results are also recomputed with Fable's labels and with
  consensus labels (sensitivity analysis).
- **Human check.** The researcher inspects one randomly selected example (packet,
  review, both judges' labels) as a sanity check. There is no human validation sample;
  all results are machine-labelled and are described as such.

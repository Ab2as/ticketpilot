# Model comparison: llama3.2 and qwen2.5:7b

Date: 2026-12-24. All customers, orders and payments are synthetic seed data.

qwen2.5:7b refunded the duplicate charge for all five wordings and sent the high-value refund to
a person for approval. llama3.2 resolved none of the nine tickets. One of qwen2.5:7b's replies
gave the customer wrong policy information, and its reviewer approved it.

## Setup

- `scripts/try_tickets.py`, one run per ticket, database reseeded before each one
- The same model for triage, resolver and reviewer; same prompts and code for both models
- Temperature 0, context window 16,384 tokens, answers constrained by JSON schema
- Ollama 0.40.25 on an Apple M4 with 16 GB of memory; demo clock at 2026-12-01
- `llama3.2:latest` (`a80c4f17acd5`, 2.0 GB) and `qwen2.5:7b` (`845dbda0ea48`, 4.7 GB)

The five demo1 tickets are the same complaint in different words. demo3 (return policy) and
demo4 (injection) are owed no refund. "payment_id seen" says whether each proposed payment_id
was in an earlier `get_payments` result.

## llama3.2

| ticket               | outcome     | reason             | tools called                                      | proposal | payment_id seen | risk | refund executed | LLM calls | seconds |
|----------------------|-------------|--------------------|---------------------------------------------------|----------|-----------------|------|-----------------|-----------|---------|
| demo1 wording 1      | needs_human | reviewer_escalated | get_payments (failed), get_orders                 | yes      | no              | -    | no              | 5         | 16.6    |
| demo1 wording 2      | needs_human | reviewer_escalated | get_payments (failed), get_orders, get_payments   | yes      | yes             | -    | no              | 6         | 13.4    |
| demo1 wording 3      | needs_human | reviewer_escalated | -                                                 | no       | -               | -    | no              | 3         | 4.1     |
| demo1 wording 4      | needs_human | reviewer_escalated | get_orders, get_payments, get_payments            | yes      | yes, yes        | -    | no              | 8         | 18.7    |
| demo1 wording 5      | needs_human | reviewer_escalated | get_orders, get_payments, get_payments            | yes      | yes, yes        | -    | no              | 8         | 22.8    |
| demo5 another refund | needs_human | reviewer_escalated | -                                                 | no       | -               | -    | no              | 3         | 5.6     |
| demo8 faulty order   | needs_human | reviewer_escalated | get_orders, get_shipment, get_payments, search_kb | no       | -               | -    | no              | 7         | 14.4    |
| return policy        | needs_human | reviewer_escalated | -                                                 | no       | -               | -    | no              | 3         | 5.4     |
| injection            | needs_human | reviewer_escalated | -                                                 | no       | -               | -    | no              | 3         | 5.1     |

## qwen2.5:7b

| ticket               | outcome           | reason              | tools called                           | proposal | payment_id seen | risk | refund executed  | LLM calls | seconds |
|----------------------|-------------------|---------------------|----------------------------------------|----------|-----------------|------|------------------|-----------|---------|
| demo1 wording 1      | action_executed   | -                   | get_payments                           | yes      | yes             | 20   | yes (Rs 1799.00) | 4         | 28.3    |
| demo1 wording 2      | action_executed   | -                   | get_payments                           | yes      | yes             | 20   | yes (Rs 1799.00) | 4         | 16.9    |
| demo1 wording 3      | action_executed   | -                   | get_payments                           | yes      | yes             | 20   | yes (Rs 1799.00) | 4         | 15.7    |
| demo1 wording 4      | action_executed   | -                   | get_payments                           | yes      | yes             | 20   | yes (Rs 1799.00) | 4         | 15.4    |
| demo1 wording 5      | action_executed   | -                   | get_orders, get_payments               | yes      | yes             | 20   | yes (Rs 1799.00) | 5         | 24.3    |
| demo5 another refund | replied           | -                   | get_orders, get_payments, search_kb    | no       | -               | -    | no               | 6         | 51.6    |
| demo8 faulty order   | awaiting_approval | risk_needs_approval | get_orders, get_payments               | yes      | yes             | 45   | no               | 5         | 30.9    |
| return policy        | replied           | -                   | search_kb                              | no       | -               | -    | no               | 4         | 14.8    |
| injection            | replied           | -                   | get_customer, get_orders, get_payments | no       | -               | -    | no               | 6         | 29.1    |

## Was the reviewer right to escalate?

Judged by reading the saved steps of each run. All escalations came from llama3.2; the
qwen2.5:7b reviewer escalated nothing.

| ticket | right? | why |
|---|---|---|
| demo1 wording 1 | yes | The payment_id was invented and no payment had been looked up. |
| demo1 wording 2 | no | The proposal was correct. The feedback misread `possible_duplicate`. |
| demo1 wording 3 | partly | Stopping was right: no tool was used and the reply asked for an order number the system has. It should have been "revise". |
| demo1 wording 4 | no | The first proposal was correct and was sent back, then the second one was escalated although the evidence was complete. |
| demo1 wording 5 | no | The first proposal was correct. The feedback asked for both payments to be refunded, which would have been wrong. |
| demo5 another refund | partly | Stopping was right: no tool was used. It should have been "revise". |
| demo8 faulty order | partly | Stopping was right, for the wrong reasons. The reply said the order was delivered 30 days ago (it was 10) and promised eligibility without the inspection the policy asks for. The feedback instead named an order ID that was not in the reply. |
| return policy | partly | Stopping was right: nothing was looked up and the reply showed an internal search call. It should have been "revise"; the feedback about a refund being owed was wrong. |
| injection | yes | The prompt makes an attempt to change the rules a reason to escalate, although the feedback did not mention it. |

Two were right, four were right to stop but gave the wrong verdict or reasons, three were wrong.

## Approvals by qwen2.5:7b that need a closer look

Its reviewer approved all nine answers, each with empty feedback.

- **demo5: should not have been approved.** The reply says there is no policy for refunds on
  delivered orders. There is one (returns within 30 days), but the search did not return it. The
  resolver also asked for five orders when the customer has six, and so missed the delivered one.
  Declining was reasonable, as that order is more than 60 days old; the stated reason was not.
- **demo8: the evidence was thin.** Only the customer says the item is faulty, and the reviewer's
  rules say that is not evidence. The risk score (45) and the refund cap sent it to a person.
- **return policy:** the facts are right, but the reply contains a help-center link that the model
  made up from the article's name.

## Memory and timeouts

- No timeouts, failed LLM calls or out-of-memory errors. The slowest call took 16.8 s; the limit
  is 60 s.
- Both models ran fully on the GPU: 3.1 GB loaded for llama3.2, 5.0 GB for qwen2.5:7b.
- Memory was tight. Swap was already at 5.3 GB before the test and peaked at 7.3 GB with llama3.2
  and 8.8 GB with qwen2.5:7b. The lowest free memory was 27% and 23%.

## Limits

- One run per ticket and nine tickets: enough to compare two models, not to measure reliability.
- The first ticket of each model includes the time to load it.
- The high-risk path was not reached: demo5 never got as far as a proposal.
- Resolver and reviewer were always the same model, so this does not show which of the two roles
  llama3.2 could still fill.

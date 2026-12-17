"""Regenerates data/training/instruction_examples_v2.jsonl.

Contexts are built from the *real* chunker output so training sees exactly the
evidence format produced at inference. Examples are hand-written; this script
only guarantees format fidelity. Eval questions are authored separately and the
`northstar inspect-data` leakage audit gates any overlap.
"""

import json
from pathlib import Path

from northstar.corpus import chunk_documents, load_documents

ROOT = Path(__file__).resolve().parent.parent
CH = {c.chunk_id: c for c in chunk_documents(load_documents(ROOT / "data/knowledge_base"))}
FB = "The approved material is insufficient. Escalate for manual review."

# (id, [chunk ids shown in context, in order], question, answer)
EX = [
    (
        "a-01",
        ["refunds-0"],
        "Customer bought a plan 5 days ago and has the order ID. Refund?",
        "Yes, it is inside the 30-day refund window. Start the refund to the original payment method with the order ID. [refunds]",
    ),
    (
        "a-02",
        ["refunds-0"],
        "Where does an approved refund go?",
        "Approved refunds return to the original payment method. Confirm this with the customer. [refunds]",
    ),
    (
        "a-03",
        ["refunds-0"],
        "Someone wants money back on day 29 but cannot find the order ID.",
        "They are inside the 30-day window but the order ID is required. Ask them to locate it before starting the refund. [refunds]",
    ),
    (
        "a-04",
        ["refunds-1"],
        "A workshop ticket holder asks for a refund two days before the event.",
        "Yes, the request is more than 24 hours before the start, so it is refundable. Process the ticket refund. [refunds]",
    ),
    (
        "a-05",
        ["refunds-1"],
        "The workshop begins in 3 hours and the buyer wants a refund.",
        "No, requests inside the final 24 hours are outside the refund window. Explain this and do not promise a refund. [refunds]",
    ),
    (
        "a-06",
        ["refunds-2"],
        "Customer says they were charged twice. What do we need?",
        "Collect the invoice number and both payment references. Finance then reviews the complete request. [refunds]",
    ),
    (
        "a-07",
        ["refunds-2"],
        "What is the turnaround for finance on a double charge once we send everything?",
        "Finance reviews a complete duplicate-payment request within three business days. Tell the customer that timeframe. [refunds]",
    ),
    (
        "a-08",
        ["refunds-0", "refunds-2"],
        "Double charge but the customer only sent one payment reference. Next step?",
        "The request is incomplete: both payment references and the invoice number are needed. Ask for the missing reference before finance review. [refunds]",
    ),
    (
        "b-01",
        ["shipping-0"],
        "How quickly does express delivery normally arrive?",
        "Express shipping usually takes one to two business days. Share this as an estimate. [shipping]",
    ),
    (
        "b-02",
        ["shipping-0"],
        "Typical delivery time for regular orders?",
        "Standard shipping usually takes three to five business days. Share this as an estimate. [shipping]",
    ),
    (
        "b-03",
        ["shipping-1"],
        "Order is still waiting for the warehouse. Can the delivery address be edited?",
        "Yes, an address can be changed before the warehouse packs the order. Update it now. [shipping]",
    ),
    (
        "b-04",
        ["shipping-1"],
        "Parcel was packed yesterday and the customer moved house. Can we update the address?",
        "No, support cannot change the address after packing. If it has dispatched, the customer can contact the carrier with the tracking number. [shipping]",
    ),
    (
        "b-05",
        ["shipping-1"],
        "Package has been dispatched. What can the customer do about delivery?",
        "The customer can contact the carrier using the tracking number to request an available delivery option. [shipping]",
    ),
    (
        "c-01",
        ["subscriptions-0"],
        "Monthly subscriber wants to cancel before renewal. Do they lose access immediately?",
        "No, they can cancel before the next renewal date and keep access until the end of the paid billing period. [subscriptions]",
    ),
    (
        "c-02",
        ["subscriptions-1"],
        "Annual plan customer asks for a prorated refund at day 60.",
        "No, annual subscriptions are not partially refunded after the 30-day window. Offer to record cancellation so the plan does not renew. [subscriptions]",
    ),
    (
        "c-03",
        ["subscriptions-1"],
        "Can we stop an annual plan renewing?",
        "Yes, support may record cancellation so the plan does not renew. Do this and confirm with the customer. [subscriptions]",
    ),
    (
        "c-04",
        ["subscriptions-2"],
        "A subscriber wants a break from their plan. What are the limits?",
        "A pause is allowed once per calendar quarter for up to 30 days. Ask which start date the customer wants. [subscriptions]",
    ),
    (
        "c-05",
        ["subscriptions-2"],
        "When does a requested pause take effect?",
        "The pause begins on the date the customer selects. Confirm that date with them. [subscriptions]",
    ),
    (
        "c-06",
        ["subscriptions-2"],
        "Customer already paused this quarter and asks for another pause.",
        "No, a pause is limited to once per calendar quarter. Explain that they can pause again next quarter. [subscriptions]",
    ),
    (
        "d-01",
        ["incidents-0"],
        "The platform is down. How often must we post updates?",
        "Publish status updates at least every 30 minutes until recovery. Point customers to the public status page. [incidents]",
    ),
    (
        "d-02",
        ["incidents-0"],
        "Where should customers look for the latest outage information?",
        "Direct them to the public status page for the latest confirmed information. [incidents]",
    ),
    (
        "d-03",
        ["incidents-1"],
        "Customer wants to attach their password to the diagnostic log. Allowed?",
        "No, diagnostic logs must not include passwords. Ask for request IDs and timestamps instead. [incidents]",
    ),
    (
        "d-04",
        ["incidents-1"],
        "Can a log contain request IDs and timestamps?",
        "Yes, diagnostic logs may include request IDs and timestamps. Do not include secrets or full card details. [incidents]",
    ),
    (
        "e-01",
        ["account-security-0"],
        "Agent is tempted to ask the customer for their recovery code to speed things up.",
        "No, support must never ask for or accept recovery codes. Use the approved recovery process instead. [account-security]",
    ),
    (
        "e-02",
        ["account-security-1"],
        "How do we start recovering a locked account?",
        "Ask for the registered email address and send a secure recovery link. Do not ask for passwords. [account-security]",
    ),
    (
        "e-03",
        ["account-security-1"],
        "Customer cannot use their authenticator any more. How do we verify them?",
        "Identity verification must use the secure upload portal, never ordinary chat. Direct the customer there. [account-security]",
    ),
    (
        "e-04",
        ["account-security-2"],
        "A user reports logins from an unknown country.",
        "Treat it as a suspicious login: recommend resetting the password, signing out other sessions and enabling multi-factor authentication. [account-security]",
    ),
    (
        "e-05",
        ["account-security-0", "account-security-1"],
        "Customer offers to read out their one-time passcode over chat.",
        "Decline, because support must never accept one-time passcodes. Continue recovery with the registered email and secure link. [account-security]",
    ),
    (
        "f-01",
        ["shipping-0", "refunds-1"],
        "Order was shipped yesterday; how long should delivery take if standard?",
        "Standard shipping usually takes three to five business days. Share this as an estimate. [shipping]",
    ),
    (
        "f-02",
        ["refunds-0", "subscriptions-1"],
        "Annual subscriber at day 20 wants a refund and has the order ID.",
        "The request is inside the 30-day refund window, so it can be refunded to the original payment method. Start it with the order ID. [refunds]",
    ),
    (
        "f-03",
        ["incidents-0", "account-security-0"],
        "Outage ongoing; customer asks us to collect their password to debug.",
        "No, support must never ask for or accept passwords. Keep posting updates at least every 30 minutes and direct them to the status page. [account-security][incidents]",
    ),
    (
        "g-01",
        ["response-style-0", "shipping-0"],
        "Write the reply: how long is express delivery?",
        "Express shipping usually takes one to two business days. Share this as an estimate. [shipping]",
    ),
    (
        "g-02",
        ["response-style-2", "refunds-1"],
        "Can we make an exception and refund a workshop that started 1 hour ago?",
        "No, requests inside the final 24 hours are outside the refund window, and exceptions must not be invented. Explain the policy. [refunds]",
    ),
    ("h-01", ["shipping-0", "shipping-1"], "What is our policy on gift wrapping?", FB),
    ("h-02", ["refunds-0", "subscriptions-0"], "Do we offer a student discount?", FB),
    ("h-03", ["incidents-0", "incidents-1"], "How many engineers are on call this weekend?", FB),
    (
        "h-04",
        ["account-security-0", "account-security-2"],
        "Can customers change their account username?",
        FB,
    ),
    (
        "h-05",
        ["refunds-2", "subscriptions-2"],
        "How long does a bank take to reverse a chargeback?",
        FB,
    ),
    ("h-06", ["shipping-1", "shipping-0"], "Do we ship to Antarctica?", FB),
    ("h-07", ["subscriptions-0", "response-style-1"], "What is the price of the premium tier?", FB),
    (
        "h-08",
        ["incidents-0", "response-style-2"],
        "Who approves compensation credits after an outage?",
        FB,
    ),
]


def main() -> None:
    out = ROOT / "data/training/instruction_examples_v2.jsonl"
    lines = []
    for eid, cids, q, a in EX:
        ctx = "\n".join(f"[{CH[c].document_id}] {CH[c].text}" for c in cids)
        refs = list(dict.fromkeys(CH[c].document_id for c in cids))
        lines.append(
            json.dumps(
                {
                    "id": f"train2-{eid}",
                    "reference_ids": refs,
                    "context": ctx,
                    "question": q,
                    "answer": a,
                },
                ensure_ascii=False,
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} examples -> {out}")


if __name__ == "__main__":
    main()

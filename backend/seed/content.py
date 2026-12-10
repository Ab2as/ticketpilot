"""Fixed text for the seed: help articles and ticket templates. All of it is fictional."""

from app.models.enums import TicketCategory

# (slug, title, body). Stored in kb_chunks as source "help/<slug>".
HELP_ARTICLES: tuple[tuple[str, str, str], ...] = (
    # Billing
    (
        "duplicate-charges",
        "I was charged twice for one order",
        "A duplicate charge happens when a payment is retried by the gateway. Support can refund "
        "the extra charge in full once we confirm both charges succeeded. Refunds reach your "
        "account in 5 to 7 working days.",
    ),
    (
        "refund-timelines",
        "How long do refunds take?",
        "Card and UPI refunds take 5 to 7 working days after we approve them. Net banking refunds "
        "can take up to 10 working days. You will get an email when the refund is issued.",
    ),
    (
        "refund-policy",
        "Refund policy",
        "Unused items can be returned within 30 days of delivery for a full refund. Opened items "
        "are refunded after inspection. Shipping fees are refunded only if the item was faulty.",
    ),
    (
        "partial-refunds",
        "Partial refunds explained",
        "If only some items in an order are returned, we refund those items only. The refund "
        "shows as a separate line on your statement.",
    ),
    (
        "payment-failed",
        "My payment failed but money was deducted",
        "If your bank deducted money for a failed payment, it is reversed automatically within "
        "48 hours. If it is not reversed, contact support with the payment reference.",
    ),
    (
        "invoice-download",
        "Downloading an invoice",
        "Invoices are available under Orders > Order details > Download invoice. GST invoices "
        "need a GSTIN saved on your account before the order is placed.",
    ),
    (
        "payment-methods",
        "Accepted payment methods",
        "We accept credit and debit cards, UPI, net banking and selected wallets. Cash on "
        "delivery is available for orders under Rs 5,000.",
    ),
    (
        "subscription-billing-date",
        "When is my plan billed?",
        "Basic and Pro plans are billed monthly on the date you first subscribed. If that date "
        "does not exist in a month, you are billed on the last day of the month.",
    ),
    # Delivery
    (
        "track-order",
        "Tracking your order",
        "Open Orders and select the order to see the carrier and tracking number. Tracking "
        "updates can take 24 hours to appear after the order ships.",
    ),
    (
        "delayed-shipment",
        "My shipment is delayed",
        "Delays are usually caused by weather or carrier backlogs. If there is no tracking update "
        "for 5 days, support can open a trace with the carrier or send a replacement.",
    ),
    (
        "lost-package",
        "My package is lost",
        "If the carrier marks a package as lost, we send a replacement at no cost or refund the "
        "order, whichever you prefer.",
    ),
    (
        "damaged-item",
        "My item arrived damaged",
        "Share a photo of the damaged item and packaging within 48 hours of delivery. We will "
        "send a replacement or refund the item.",
    ),
    (
        "wrong-item",
        "I received the wrong item",
        "If you received the wrong item, we arrange a free pickup and send the correct item. You "
        "do not need to pay for return shipping.",
    ),
    (
        "delivery-times",
        "Standard delivery times",
        "Metro cities: 2 to 4 working days. Other cities: 4 to 7 working days. Remote areas can "
        "take up to 10 working days.",
    ),
    (
        "change-address",
        "Changing the delivery address",
        "You can change the address until the order ships. After shipping, the carrier may allow "
        "a redirect for an extra fee.",
    ),
    (
        "reshipment",
        "How reshipments work",
        "A reshipment is a new shipment of the same items. It ships within 1 working day and has "
        "its own tracking number.",
    ),
    (
        "returns-pickup",
        "Scheduling a return pickup",
        "Start a return from Orders > Return item. Pickups are scheduled within 2 working days. "
        "Pack the item in its original packaging if you still have it.",
    ),
    # Plan changes
    (
        "plans-overview",
        "Free, Basic and Pro plans",
        "Free includes standard delivery. Basic adds free delivery on all orders. Pro adds "
        "priority support and early access to sales.",
    ),
    (
        "upgrade-plan",
        "Upgrading your plan",
        "Upgrades take effect immediately. You pay a prorated amount for the rest of the current "
        "billing month.",
    ),
    (
        "downgrade-plan",
        "Downgrading your plan",
        "Downgrades take effect at the end of the current billing month. You keep your current "
        "benefits until then.",
    ),
    (
        "cancel-plan",
        "Cancelling a paid plan",
        "You can cancel Basic or Pro at any time. Cancellation takes effect at the end of the "
        "billing month and your account moves to the Free plan.",
    ),
    (
        "plan-refund",
        "Refunds for plan charges",
        "Plan charges are refundable within 7 days if no plan benefits were used. After that, "
        "cancellation stops future charges but the current month is not refunded.",
    ),
    (
        "pause-plan",
        "Pausing your plan",
        "Pro members can pause their plan for up to 2 months once a year. You are not billed "
        "while the plan is paused.",
    ),
    # Account access
    (
        "reset-password",
        "Resetting your password",
        "Select Forgot password on the sign-in page. The reset link is valid for 30 minutes. "
        "Check your spam folder if it does not arrive.",
    ),
    (
        "account-locked",
        "My account is locked",
        "Accounts lock for 30 minutes after 5 failed sign-in attempts. Support can unlock it "
        "sooner after verifying your identity.",
    ),
    (
        "change-email",
        "Changing your email address",
        "Go to Account > Profile > Email. We send a confirmation link to the new address; the "
        "change applies after you confirm it.",
    ),
    (
        "two-factor",
        "Two-factor authentication",
        "Turn on two-factor authentication under Account > Security. If you lose your device, "
        "use a backup code or contact support to reset it.",
    ),
    (
        "delete-account",
        "Deleting your account",
        "Account deletion is permanent and removes your order history. Paid plans must be "
        "cancelled first. Deletion completes within 30 days.",
    ),
    (
        "suspicious-activity",
        "Suspicious activity on my account",
        "Change your password straight away and sign out of all devices from Account > Security. "
        "Contact support if you see orders you did not place.",
    ),
    (
        "otp-not-received",
        "I did not receive the OTP",
        "OTPs can take up to 2 minutes. Make sure your phone number is correct and that you have "
        "not blocked messages from our sender ID.",
    ),
    # Product questions
    (
        "warranty",
        "Product warranty",
        "Electronics come with a 1 year manufacturer warranty. Keep your invoice: it is needed "
        "for warranty claims.",
    ),
    (
        "size-guide",
        "Finding the right size",
        "Each clothing product page has a size chart. If you are between sizes, we suggest the "
        "larger size.",
    ),
    (
        "product-care",
        "Caring for your products",
        "Follow the care label on each product. Cotton items should be washed in cold water to "
        "avoid shrinking.",
    ),
    (
        "stock-alerts",
        "Out-of-stock items",
        "Select Notify me on an out-of-stock product to get an email when it is back. Restock "
        "dates are not guaranteed.",
    ),
    (
        "gift-cards",
        "Gift cards",
        "Gift cards are valid for 12 months and can be used across multiple orders. They cannot "
        "be exchanged for cash.",
    ),
    (
        "product-authenticity",
        "Are products genuine?",
        "All products are sourced from brands or their authorised distributors and come with "
        "the brand's warranty.",
    ),
    # Escalation and policy
    (
        "contact-support",
        "Contacting support",
        "Chat support is available 9 am to 9 pm every day. Pro members get priority in the queue.",
    ),
    (
        "escalation-process",
        "How escalations work",
        "If your issue needs a specialist, we escalate it to a senior agent who replies within "
        "24 hours. You keep the same ticket number.",
    ),
    (
        "high-value-refunds",
        "Refunds on high-value orders",
        "Refunds above Rs 50,000 are reviewed by a senior agent before they are issued. This "
        "usually adds 1 working day.",
    ),
    (
        "complaints",
        "Making a complaint",
        "If you are unhappy with how your ticket was handled, reply with 'complaint' and a "
        "manager will review it within 2 working days.",
    ),
)

# Subject and body templates for past tickets. Placeholders: {order_ref}, {first_name}.
TICKET_TEMPLATES: dict[TicketCategory, tuple[tuple[str, str], ...]] = {
    TicketCategory.BILLING_ISSUE: (
        (
            "Charged twice for order {order_ref}",
            "Hi, I see two charges for order {order_ref} on my card statement. Please refund one. "
            "Thanks, {first_name}",
        ),
        (
            "Refund not received for {order_ref}",
            "I returned order {order_ref} two weeks ago but the refund has not arrived yet.",
        ),
        (
            "Wrong amount charged",
            "The amount charged for order {order_ref} is higher than the price shown at checkout.",
        ),
    ),
    TicketCategory.DELIVERY_ISSUE: (
        (
            "Order {order_ref} is late",
            "My order {order_ref} was supposed to arrive last week. Tracking has not updated for "
            "days. Can you check? {first_name}",
        ),
        (
            "Damaged item in order {order_ref}",
            "The item in order {order_ref} arrived with a cracked case. "
            "I would like a replacement.",
        ),
        (
            "Package marked delivered but not received",
            "Tracking says order {order_ref} was delivered but nothing reached me.",
        ),
    ),
    TicketCategory.PLAN_CHANGE: (
        (
            "Cancel my Pro plan",
            "Please cancel my Pro subscription at the end of this month. Thanks, {first_name}",
        ),
        (
            "Upgrade to Pro",
            "I would like to upgrade from Basic to Pro. Will I be charged the full month?",
        ),
        (
            "Downgrade to Free",
            "I don't use the paid benefits anymore. Please move me to the Free plan.",
        ),
    ),
    TicketCategory.ACCOUNT_ACCESS: (
        (
            "Locked out of my account",
            "My account is locked after too many password attempts. Please help me get back in.",
        ),
        (
            "Password reset email not arriving",
            "I requested a password reset three times but no email arrived. {first_name}",
        ),
        (
            "Change my email address",
            "I no longer use my old email. How do I move my account to a new one?",
        ),
    ),
    TicketCategory.PRODUCT_QUESTION: (
        (
            "Warranty for item in {order_ref}",
            "Does the item in order {order_ref} come with a warranty, and for how long?",
        ),
        (
            "Size question",
            "I am between M and L for the jacket I ordered in {order_ref}. Which should I keep?",
        ),
        (
            "Is this product genuine?",
            "Can you confirm the headphones in order {order_ref} are an original product?",
        ),
    ),
    TicketCategory.ESCALATION: (
        (
            "Third time asking about {order_ref}",
            "This is my third ticket about order {order_ref} and nothing has been fixed. I want "
            "to speak to a manager.",
        ),
        (
            "Complaint about support",
            "I am unhappy with how my last ticket was handled. Please escalate. {first_name}",
        ),
        (
            "Large refund request for {order_ref}",
            "Order {order_ref} was a high-value purchase and it is faulty. I need a full refund.",
        ),
    ),
}

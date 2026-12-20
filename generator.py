"""Random test-email generator for SnareScan.

Builds a new email from random parts (scenario, sender, names, amounts, dates, links), so each one is a
combination the model has not seen in training. Templates are written by us, so this is a quick way to probe
the model, not a replacement for real phishing data.

    make_email(kind="phishing" | "legitimate" | "surprise", difficulty="subtle" | "obvious", seed=None)
    -> {"subject": ..., "body": ..., "label": 1 | 0, "scenario": ...}
"""
import random

FIRST = ["Maria", "John", "Ana", "Daniel", "Grace", "Paolo", "Sarah", "Michael", "Joy", "Kevin", "Liza", "Mark",
         "Patricia", "Carlo", "Bea", "Jorge", "Nina", "Ramon", "Tess", "Leah"]
LAST = ["Santos", "Reyes", "Cruz", "Garcia", "Tan", "Lim", "Mendoza", "Flores", "Ramos", "Gomez", "Villanueva", "Aquino"]
COMPANIES = [("Northwind Traders", "northwind"), ("Bluepeak Solutions", "bluepeak"), ("Riverstone Group", "riverstone"),
             ("Brightline Supplies", "brightline"), ("Oakridge Partners", "oakridge"), ("Harborview Logistics", "harborview")]
DEPTS = ["Finance", "Operations", "HR", "IT Services", "Marketing", "Procurement", "Accounts Payable", "Admin"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
MONTHS = ["January", "February", "March", "April", "June", "August", "October", "November"]
SERVICES = [("Microsoft 365", "microsoft"), ("Google Workspace", "google"), ("Dropbox", "dropbox"), ("DocuSign", "docusign"),
            ("Netflix", "netflix"), ("Spotify", "spotify"), ("PayPal", "paypal"), ("GCash", "gcash"), ("BDO", "bdo"),
            ("LBC Express", "lbcexpress"), ("Shopee", "shopee"), ("Lazada", "lazada")]
BAD_WORDS = ["secure", "verify", "login", "account", "update", "support", "portal", "billing", "auth", "online",
             "share", "docs", "review", "access", "notice", "service"]
BAD_TLDS = [".com", ".net", ".info", ".xyz", ".top", ".online", ".site", ".live", ".app", ".co"]
BAD_PATHS = ["/login", "/verify", "/account", "/signin", "/review", "/docs/view", "/pay", "/confirm", "/session", "/claim"]


class _Gen:
    def __init__(self, seed=None):
        self.r = random.Random(seed)

    def pick(self, xs):
        return self.r.choice(xs)

    def person(self):
        return f"{self.pick(FIRST)} {self.pick(LAST)}"

    def amount(self, lo=45, hi=48000):
        return f"PHP {self.r.randint(lo, hi):,}.{self.r.choice(['00', '50', '75'])}"

    def date(self):
        return f"{self.pick(MONTHS)} {self.r.randint(2, 28)}"

    def ref(self):
        return f"{self.r.randint(1000, 9999)} {self.r.randint(100, 999)} {self.r.randint(1000, 9999)}"

    def bad_url(self, brand):
        w, tld, path = self.pick(BAD_WORDS), self.pick(BAD_TLDS), self.pick(BAD_PATHS)
        style = self.r.random()
        if style < 0.4:
            host = f"{brand}-{w}{tld}"
        elif style < 0.65:
            host = f"{w}-{brand}-{self.pick(BAD_WORDS)}{tld}"
        elif style < 0.85:
            host = f"{brand}.com.{w}-{self.pick(BAD_WORDS)}{tld}"
        else:
            host = brand.replace("o", "0", 1).replace("l", "1", 1) + tld
        scheme = "http://" if self.r.random() < 0.3 else "https://"
        return f"{scheme}{host}{path}" + (f"?id={self.r.randint(10000, 99999)}" if self.r.random() < 0.4 else "")

    def good_url(self, domain):
        return self.pick([f"https://www.{domain}.com/account", f"https://www.{domain}.com/help",
                          f"https://www.{domain}.com/orders", f"https://{domain}.com/settings"])


# ------------------------------------------------------------------ phishing scenarios
def _ph_shared_doc(g, obvious):
    sender, dept = g.person(), g.pick(DEPTS)
    doc = g.pick(["Q4 budget draft", "updated org chart", "vendor contract", "project timeline", "salary adjustment list",
                  "annual review form", "client proposal"])
    link = g.bad_url(g.pick(["sharepoint", "onedrive", "docs", "office365", "drive"]))
    subj = g.pick([f"{doc.capitalize()} – please review", f"Shared with you: {doc}", f"{doc.capitalize()} for {g.pick(DAYS)}"])
    body = (f"Hi,\n\nI've shared the {doc} with you ahead of {g.pick(DAYS)}'s meeting. Could you take a look and add "
            f"your comments?\n\nOpen the document: {link}\n\nThanks,\n{sender}\n{dept}")
    if obvious:
        body = body.replace("Hi,", "Dear User,").replace("Could you take a look", "You must sign in with your email and "
                                                          "password immediately to view it, or access will expire in 24 hours. Could you take a look")
    return subj, body


def _ph_bank_change(g, obvious):
    company, _ = g.pick(COMPANIES)
    sender = g.person()
    subj = g.pick(["Updated remittance details", "Change in our bank account", "New payment instructions for open invoices"])
    body = (f"Hello,\n\nPlease note that {company} has moved its business banking to a new provider. From this month, "
            f"kindly send payments for all open invoices to the new account in the attached letter.\n\n"
            f"Our previous account closes on {g.date()}. Reply to this email if you have any questions.\n\n"
            f"Kind regards,\n{sender}\nAccounts Receivable, {company}")
    if obvious:
        body = body.replace("Reply to this email", "URGENT: payments sent to the old account will be lost. Reply to this email")
    return subj, body


def _ph_payroll(g, obvious):
    link = g.bad_url(g.pick(["payroll", "workday", "hr", "sprout"]))
    subj = g.pick([f"Confirm your direct deposit for {g.pick(MONTHS)} payroll", "Payroll system update",
                   "Action needed: salary account confirmation"])
    body = (f"Hi,\n\nPayroll is moving to a new processing system. To avoid a delay in your salary, please confirm "
            f"your direct deposit details before {g.date()}.\n\n{link}\n\nThanks,\nPayroll Team")
    if obvious:
        body = body.replace("please confirm", "you MUST enter your bank login and password to confirm")
    return subj, body


def _ph_delivery_fee(g, obvious):
    svc, dom = g.pick([("LBC Express", "lbc"), ("J&T Express", "jnt"), ("PHLPost", "phlpost"), ("Ninja Van", "ninjavan")])
    link = g.bad_url(dom)
    subj = g.pick(["Your parcel is on hold", "Delivery attempt failed", f"Parcel {g.r.randint(10**8, 10**9)} awaiting payment"])
    body = (f"Hello,\n\nYour parcel arrived at our sorting center but a handling fee of {g.amount(45, 180)} is unpaid. "
            f"Once settled, delivery will be scheduled within 2 working days.\n\nPay here: {link}\n\n{svc} Customer Care")
    if obvious:
        body = body.replace("Once settled", "If not paid within 12 hours your parcel will be destroyed. Once settled")
    return subj, body


def _ph_mfa(g, obvious):
    svc, dom = g.pick(SERVICES[:4])
    link = g.bad_url(dom)
    subj = g.pick(["Approve new sign-in", f"{svc}: confirm it's you", "Sign-in needs your approval"])
    body = (f"A new sign-in to your {svc} account needs your approval so you keep access to your files.\n\n"
            f"Review the sign-in: {link}\n\n{svc} account team")
    if obvious:
        body = body.replace("needs your approval", "was BLOCKED. Verify your password and code now or your account "
                                                   "will be suspended. It needs your approval")
    return subj, body


def _ph_payment_failed(g, obvious):
    svc, dom = g.pick([s for s in SERVICES if s[1] in ("netflix", "spotify", "shopee", "lazada", "paypal")])
    link = g.bad_url(dom)
    subj = g.pick(["We couldn't process your payment", f"Your {svc} payment didn't go through", "Update your payment method"])
    body = (f"Hi,\n\nWe tried to charge your card for this month but the payment didn't go through. Your account stays "
            f"active for now. Update your payment method to avoid an interruption.\n\n{link}\n\nThe {svc} Team")
    if obvious:
        body = body.replace("Hi,", "Dear Customer,").replace("Update your payment method", "Enter your full card number and "
                                                                                          "CVV within 24 hours to avoid suspension")
    return subj, body


def _ph_ceo(g, obvious):
    boss = g.pick(FIRST)
    subj = g.pick(["Quick favor", "Are you at your desk?", "Need your help today", "Confidential request"])
    body = (f"Hi,\n\nAre you free for a minute? I'm stuck in meetings until {g.r.randint(2, 5)} PM and need a small favor "
            f"for a client. Reply here when you see this and I'll explain.\n\nThanks,\n{boss}")
    if obvious:
        body = body.replace("I'll explain.", f"I need you to buy {g.r.randint(3, 6)} gift cards worth PHP 5,000 each and send "
                                              "me the codes ASAP. Keep this between us.")
    return subj, body


def _ph_scholarship(g, obvious):
    link = g.bad_url(g.pick(["scholarship", "student", "registrar", "ched"]))
    subj = g.pick(["Scholarship disbursement for 2nd semester", "Your financial aid is ready", "Allowance release confirmation"])
    body = (f"Dear Student,\n\nYour scholarship allowance is ready for release. To receive it on time, please confirm your "
            f"student information and payout account on the disbursement page by {g.date()}.\n\n{link}\n\n"
            f"Office of Student Affairs")
    if obvious:
        body = body.replace("please confirm", "you must immediately enter your bank login details to confirm")
    return subj, body


# ------------------------------------------------------------------ legitimate scenarios
def _lg_meeting(g, obvious):
    sender = g.person().split()[0]
    topic = g.pick(["project update", "sprint review", "client presentation", "budget planning", "thesis consultation"])
    subj = g.pick([f"Notes from {g.pick(DAYS)}'s {topic}", f"Re: {topic}", f"{topic.capitalize()} – next steps"])
    body = (f"Hi team,\n\nThanks for joining the {topic}. As agreed, {g.pick(FIRST)} will finish the first draft by "
            f"{g.pick(DAYS)}, and I'll update the slides. Next check-in is {g.pick(DAYS)} at {g.r.randint(1, 5)} PM in "
            f"Room {g.r.randint(101, 410)}.\n\nLet me know if I missed anything.\n\nBest,\n{sender}")
    return subj, body


def _lg_password_reset(g, obvious):
    svc, dom = g.pick(SERVICES)
    subj = g.pick(["Reset your password", f"Your {svc} password reset request"])
    body = (f"Hi {g.pick(FIRST)},\n\nWe received a request to reset the password for your {svc} account. If you made this "
            f"request, use the link below. It expires in 30 minutes.\n\n{g.good_url(dom)}\n\nIf you didn't request this, "
            f"you can ignore this email and your password will stay the same.\n\n{svc}")
    return subj, body


def _lg_login_alert(g, obvious):
    svc, _ = g.pick(SERVICES)
    city = g.pick(["Davao City", "Cebu City", "Quezon City", "Makati", "Iloilo City"])
    subj = g.pick([f"New login to your {svc} account", "Security alert: new sign-in", "Was this you?"])
    body = (f"Hi {g.pick(FIRST)},\n\nWe noticed a sign-in to your account from a new device: "
            f"{g.pick(['Chrome on Windows', 'Safari on iPhone', 'Edge on Windows', 'Android phone'])}, {city}.\n\n"
            f"If this was you, you don't need to do anything. If not, open the {svc} app and go to Settings > Security "
            f"to review your devices. We will never ask for your password by email.\n\n{svc} Security")
    return subj, body


def _lg_receipt(g, obvious):
    svc = g.pick(["GCash", "Maya", "BDO Online", "BPI"])
    subj = g.pick([f"You sent {g.amount(100, 9000)}", "Transaction receipt", "Payment confirmation"])
    body = (f"Hi {g.pick(FIRST)},\n\nYou sent {g.amount(100, 9000)} to {g.person()} on {g.date()} at "
            f"{g.r.randint(1, 11)}:{g.r.randint(10, 59)} {g.pick(['AM', 'PM'])}.\n\nReference no.: {g.ref()}\n\n"
            f"If you didn't make this transaction, call our hotline or chat with us in the app. Never share your MPIN "
            f"or OTP with anyone.\n\n{svc}")
    return subj, body


def _lg_shipping(g, obvious):
    svc, dom = g.pick([("Shopee", "shopee"), ("Lazada", "lazada"), ("LBC Express", "lbcexpress")])
    subj = g.pick(["Your order has shipped", f"Order #{g.r.randint(10000, 99999)} is on the way", "Out for delivery today"])
    body = (f"Hi {g.pick(FIRST)},\n\nGood news: your order of {g.r.randint(1, 4)} item(s) has shipped and should arrive "
            f"by {g.pick(DAYS)}. You can track it any time from your account.\n\n{g.good_url(dom)}\n\n"
            f"Thanks for shopping with us!\n{svc}")
    return subj, body


def _lg_it_notice(g, obvious):
    subj = g.pick([f"Scheduled maintenance this {g.pick(DAYS)}", "Please restart your laptop for an update",
                   "Action required: complete security training"])
    body = (f"Hi everyone,\n\nIT will perform scheduled maintenance on {g.pick(DAYS)} from {g.r.randint(6, 10)} PM to "
            f"{g.r.randint(1, 3)} AM. Some services may be unavailable during this window. No action is needed; please "
            f"save your work before you log off. If you see a message asking for your password, report it to us.\n\n"
            f"Questions? Visit the IT desk on the {g.pick(['2nd', '3rd', '4th'])} floor.\n\nIT Services")
    return subj, body


def _lg_invoice(g, obvious):
    company, _ = g.pick(COMPANIES)
    sender = g.person()
    subj = f"Invoice #{g.r.randint(1000, 9999)} for {g.pick(MONTHS)} services"
    body = (f"Hi {g.pick(FIRST)},\n\nAttached is our invoice for last month's services, as agreed in our contract. "
            f"Payment is due within 30 days to the same account as before.\n\nThanks,\n{sender}\n{company}")
    return subj, body


def _lg_school(g, obvious):
    subj = g.pick(["Final grades are now posted", "Enrollment schedule for next semester", "Class moved to online"])
    body = (f"Dear students,\n\nThis is a reminder that {g.pick(['final grades are now posted', 'enrollment opens next week', 'our class on ' + g.pick(DAYS) + ' will be held online'])}. "
            f"Please check the student portal as usual and raise any concerns with your instructor by {g.date()}.\n\n"
            f"{g.pick(['Registrar' + chr(39) + 's Office', 'Prof. ' + g.pick(LAST)])}")
    return subj, body


PHISHING = {"Shared document": _ph_shared_doc, "Bank details change": _ph_bank_change, "Payroll confirmation": _ph_payroll,
            "Delivery fee": _ph_delivery_fee, "Sign-in approval": _ph_mfa, "Failed payment": _ph_payment_failed,
            "Boss favor (CEO fraud)": _ph_ceo, "Scholarship payout": _ph_scholarship}
LEGITIMATE = {"Meeting notes": _lg_meeting, "Password reset (requested)": _lg_password_reset, "Login alert": _lg_login_alert,
              "Transaction receipt": _lg_receipt, "Order shipped": _lg_shipping, "IT notice": _lg_it_notice,
              "Vendor invoice": _lg_invoice, "School announcement": _lg_school}


def make_email(kind="surprise", difficulty="subtle", seed=None):
    g = _Gen(seed)
    if kind == "surprise":
        kind = g.pick(["phishing", "legitimate"])
    pool = PHISHING if kind == "phishing" else LEGITIMATE
    scenario = g.pick(list(pool))
    subject, body = pool[scenario](g, difficulty == "obvious")
    return {"subject": subject, "body": body, "label": 1 if kind == "phishing" else 0, "scenario": scenario}

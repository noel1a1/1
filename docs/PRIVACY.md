# Data and privacy

This lists what ADRIAN keeps and which controls exist. **It is not legal advice, and nobody has certified ADRIAN.** A lawyer should review it, along with the policies, before any real customer's data is used. Today it holds invented people only.

## What is kept

| Data | Why | How long | Who sees it |
|---|---|---|---|
| Messages and complaint, with contact and payment details removed | To decide the claim | 180 days after the case closes | The customer, reviewers and managers of that company |
| Photo, without location or other hidden details | Evidence, and to spot reused photos | Same | Same |
| Recording | To turn it into text | Deleted once the message is handled | Nobody |
| Bill picture | To read the total | Deleted once the message is handled. Only the total stays | Nobody |
| Decisions, amounts and rule results | Audit log | Not deleted. Holds no customer words | Managers and reviewers |
| A photo's description in numbers | To spot edited copies | Deleted with the photo | Nobody |
| A photo's fingerprint and its order number | So the same file cannot be used for a second claim | **Not deleted, even after erasure** | Nobody |
| Confirmed claim types, as numbers | Learning, if the company allows it | Deleted when the customer is erased | Nobody |

A model already trained keeps a faint influence of deleted lessons until it is trained again. A backup made before an erasure still holds the erased data, so old backups must be deleted too.

**Nothing leaves the computer.** Every model runs locally. Only a connected Shopify store is contacted.

## What the customer can do

- See a notice before the first claim, and accept it.
- Ask for a person at any time.
- Download everything kept about them.
- Erase it once no claim is open.

## Controls

- Three roles. Each request is tied to one company, and customers reach only their own orders.
- Passwords are stored with scrypt. Sessions last 8 hours, and their cookie cannot be read by scripts or sent from other sites.
- Limits: 10 sign-in tries per name in 15 minutes, 30 messages an hour, 10 MB photos, 15 MB recordings.
- Uploads are opened and saved again as new files. Only known picture types are read.
- Customer files are passed to models as data. Instructions inside them are ignored.
- Secrets come from environment variables.

## What is missing

- **No encryption on the wire by itself.** ADRIAN listens on this computer only. Anyone hosting it must put HTTPS in front and set `ADRIAN_HTTPS=1`.
- The database file is not encrypted.
- No process for reporting a data breach, and no way to check a customer's age.
- Names and street addresses typed into a message are not removed.

## Rules it was designed around

| Source | What it asks | In ADRIAN |
|---|---|---|
| Consumer Protection (E-Commerce) Rules, 2020, rule 4(5) | Acknowledge a complaint within 48 hours and settle it within one month | The first reply is immediate and gives the date. Claims waiting 24 hours move up the queue |
| Digital Personal Data Protection Rules, 2025 | Notice, consent, access, erasure, security. Notified on 14 November 2025 with 18 months to comply, so about mid-May 2027 | The notice, export, erasure and time limit above |

Sources, read on 1 January 2027:

- [Press Information Bureau on the 2025 Rules](https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc20251117695301.pdf), the government's own summary. Law firms give 13 November as the date.
- The government copy of the 2020 Rules could not be opened that day. The time limits here follow [Nyaaya's explanation](https://nyaaya.org/legal-explainer/consumer-complaints-against-e-commerce-platforms/). Check them against the official text.

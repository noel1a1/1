# Decisions

| # | Decision | Why | Rejected |
|---|---|---|---|
| 1 | All AI runs locally on open models | Owner's rule: no cost, no outside AI calls. Customer data stays in the product | Claude, Gemini and other hosted APIs |
| 2 | Code plans clear claims; Llama 3.2 3B sees only unclear ones | Faster, repeatable, and the small model gets fewer chances to be wrong | LLM plans everything |
| 3 | Llama decides only "can the customer fix this, or is a person needed?" Code picks the question | When Llama compared scores and chose among five actions, it picked a sensible step in 5 of 10 development cases. It misread numbers | Free choice of action, tried and measured |
| 4 | If the LLM fails, the claim goes to a person | Rule 4 | Falling back to a learned ranking that could pay out |
| 5 | Whisper and CLIP run on the CPU | Leaves the 4 GB GPU to Llama, and avoids a download of several GB | CUDA build of PyTorch. Revisit for Phase 2 training |
| 6 | One compensation row per order, enforced by a database key | Holds even when requests race | Checking first and then paying |
| 7 | An unconfirmed payment keeps its slot and goes to a person | It may have gone through, so a retry could pay twice | Automatic retry |
| 8 | Audit rows are protected by database triggers | Calling code cannot forget the rule. Someone with direct access to the database file could still remove the triggers | Convention only |
| 9 | Customer replies use fixed wording | Nothing untrue or unsafe can be generated | LLM-written replies |
| 10 | Question limits and "with a person" status count per order, not per case | Opening a new case must not reset them | Per case |
| 11 | SQLite now, PostgreSQL in Phase 5 | Nothing to install yet; SQLAlchemy keeps the move small | PostgreSQL from day one |
| 12 | PyAV held below version 17 | faster-whisper 1.2 crashed with 19.1, and 16.1 works | Newest version |
| 13 | Claims are collected from volunteers | No public dataset has real claims with our five types | Relabelling Bitext; testing on generated text |
| 14 | A writer's claims all stay in one split, chosen by a hash | People repeat their own phrases, which would inflate scores | Random split by claim |
| 15 | Amazon Berkeley Objects comes from Hugging Face's copy | Same image bytes, publishes checksums, much faster | Amazon's server, about 50 KB/s per connection |
| 16 | Usernames and links in tweets are masked on reading | They are real people's accounts | Using the tweets as published |
| 17 | English only for now: Indian English and other English | Owner's decision. All 400 claims go to one language, so results are firmer. Hindi and Hinglish data stay registered but paused | Hinglish alongside English, as first planned |

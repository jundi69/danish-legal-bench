Missing-texts test, 29 December 2026: scripts and scored output.
  texts_prompts.py   builds the prompt files            texts.sh       the GPU session
  texts_read.py      reads the test by the rule fixed before the run -> texts_read.txt
  texts_why.py       looks made afterwards                         -> texts_why.txt
  bills.py, guidance_quotes.py, match.py, store.py, dev_search.py  collect the added texts and choose the search settings
The scripts read files that are not in the repository: the collected texts, the prompts and the per-question answers.
"cited" in the output means all cited texts we hold, "found" what a keyword search returned, "unrelated" the texts found for another question.

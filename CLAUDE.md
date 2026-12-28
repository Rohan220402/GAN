# Working on this repository

This is the `/art` skill: tools in `studio/`, commands in `art.py`, method in `guides/`, image model in `model/`. `README.md` explains it to people.

**This repository is public. Rules that never bend:**
- No finished or unfinished work: no posters, videos, layers, photos, songs, logs or notes about a specific artist or client.
- No training pictures, captions or trained weights.
- No names, emails, keys, personal folder paths or private links, in files or in commit messages.
- Run `python art.py safe` before every commit. It checks files and history. It can't recognise names, so read your own diff too.

**Daily changes**
- A lesson from a job goes into one guide as one general line. If it only fits one artist it stays in `work/`.
- Code used once stays in `work/<name>/code/`. When a second job needs it, move it to `studio/`, make it general and add a test.
- Keep guides short. Replace an old rule when a new one beats it, don't stack them.
- Run `python -m pytest` when `studio/`, `art.py` or `install.py` changed. The image model has its own test, `model/test_model.py`, which needs its environment.
- Pinned versions in `requirements.txt` change together, with the tests run again.

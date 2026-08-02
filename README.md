# To Vec or Not To Vec

Nobody's completely sure what happened.

It wasn't a war, which annoyed several people who had been very confident about
a war. The power went out in stages over about eighteen months. The last plane
went over sometime after that. Somewhere in the middle everyone stopped agreeing
on what was going on, and then there was nobody left to disagree with.

What's left is two people: Michelle and Hariharan.

Michelle spoke English. Hariharan didn't, and Michelle didn't speak his language
either, so the evenings were quiet.

They started with objects, because objects are easy. Michelle pointed at a cup
and said "cup." She pointed at fire and said "fire." Within a month Hariharan
had four hundred words.

Then she ran out of things to point at.

---

## The problem

You can point at a cup. You can't point at "although."

You can't point at "meanwhile," or "instead," or "almost." Michelle tried to
teach "grief" by making a sad face. Hariharan learned it as the name of the face
and spent three weeks using it to mean "stomach ache."

The words you can point at are the easy ones. Everything else — every word doing
real work in a sentence — has nothing to point at.

---

## The idea

Then Michelle worked something out. She didn't have to tell him what a word
meant. She only had to show him the company it kept.

Hariharan had no idea what "sword" meant. But if he read enough, he'd notice
that "sword" shows up near "blade," "knife" and "drawn," and never near
"supper." He could watch which words hang around together and figure out where
each one belongs, without anyone telling him what any of them are.

That's not all of meaning. But it's a lot of it, and it's the part you can learn
on your own.

---

## The map

So they built one.

Every word gets a position — fifty numbers. The numbers mean nothing by
themselves. There's one rule: words that keep the same company end up close
together.

Two minutes of grinding and the words sort themselves out. Not into meanings —
the machine never learns what anything means — but into a shape, where every
word sits near its friends. The distances are the whole point.

![The words sorting themselves out over the course of training](expected/training_animation.gif)

The map has fifty dimensions. A page has two. So any picture of it is a shadow,
and two words can land on the same spot in a shadow while sitting nowhere near
each other in real life. Most of the shape doesn't survive the flattening —
worth remembering before you trust a picture of it.

---

## What survived

Most of the library went into the stove over two winters. The paperbacks went
first, because they caught easily. The complete works of Shakespeare survived on
the grounds that it was too thick to burn properly and too heavy to be worth
carrying anywhere — an undignified reason to end up as the last book on Earth,
but it's the reason.

Nine hundred thousand words. So that's where Hariharan learned English. All of
it, from that.

He's fluent now. He's also about four hundred years out of date and fairly
theatrical about it. He calls the generator "my lord." He doesn't ask why
there's no coffee, he asks wherefore. When the roof started leaking he called it
most grievous, and he wasn't joking.

---

## The love and hate problem

The map put "love" and "hate" in almost the same spot.

Michelle assumed it was broken. It wasn't. The two words keep identical company
— same speakers, same scenes, same words on either side. The machine can't tell
them apart, because in the book they aren't really apart.

Hariharan learned them as one word. He told Michelle he hated her on a Tuesday,
cheerfully, while handing her a cup of tea. He knows the difference now.

---

## The part that matters

When the map was wrong, it didn't look wrong. It looked great — colorful,
labelled, neat little clusters everywhere. All of it noise. Michelle couldn't
tell, because a picture of real structure and a picture of nothing look the
same.

The only thing that caught it was Hariharan saying something ridiculous out
loud.

So nothing here reports a number without the number it should be compared
against. The picture is never the proof.

---

## Running it

```bash
uv run python main.py            # ~2 minutes
uv run python -m pytest tests/
```

Results land in `artifacts/`. Two of them are web pages rather than pictures.
Open those ones. You can poke a web page. You can't poke a picture.

There's a reference run sitting in `expected/`, if you want something to hold
yours up against.

The rest is in the code. Go look.

---

## Submitting work

Reference the issue you are addressing in the pull request title or description.

For Issue #1, change only `preprocess.py` and include the requested before-and-after
evidence in the pull request description.

For Issue #2, do not change project source. Put the submission in
`submissions/<your-name>/` with this layout:

```text
submissions/<your-name>/
├── corpus.txt
├── categories.json
├── REPORT.md
└── artifacts/
    ├── embeddings.npz
    ├── embeddings_categories.html
    ├── embeddings_categories.png
    ├── embeddings_frequent.html
    ├── embeddings_frequent.png
    ├── loss_curve.png
    └── training_animation.gif
```

The report must identify the corpus source and include the silhouette, random
baseline, and global mean cosine from the run. Pull requests that change tests,
automation, dependencies, reference outputs, the original corpus, or unrelated
source files are rejected automatically.

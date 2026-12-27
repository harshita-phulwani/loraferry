"""48 small text tasks, one per tenant. The texts are generated, the models are real."""

from __future__ import annotations

import random

from loraferry.hf import Task

TOPICS = {
    "billing": "invoice refund charge payment receipt price discount subscription card tax",
    "delivery": "parcel courier shipment tracking address delay warehouse package driver depot",
    "login": "password account username email code lock reset profile session device",
    "travel": "flight hotel ticket airport luggage booking passport train visa seat",
    "food": "pizza menu restaurant dinner recipe cheese kitchen dessert coffee bread",
    "health": "doctor pain medicine clinic fever nurse vaccine allergy hospital tablet",
    "sport": "football coach goal match player team stadium race medal training",
    "weather": "rain storm wind snow cloud temperature forecast flood sunshine fog",
    "software": "bug crash update install server screen button browser database error",
    "housing": "rent landlord apartment window heating lease kitchen garage roof garden",
}
OPEN = ["hello,", "hi team,", "please help,", "good morning,", "quick question:", "to whom it may concern,", "hey"]
MID = [
    "i have an issue with the",
    "can someone look at the",
    "we need to talk about the",
    "what happened to my",
    "there is news about the",
    "nobody told me about the",
    "i am writing about the",
]
LINK = ["and the", "because of the", "as well as the", "but not only the", "together with the"]
GOOD = "great lovely excellent perfect pleasant wonderful fine helpful".split()
BAD = "terrible awful broken horrible useless poor nasty dreadful".split()
SOON = ["today", "right now", "before noon", "as soon as possible", "within the hour"]
LATER = ["some day", "next month", "when you have time", "no rush", "whenever it suits"]
WORDS = " alpha| beta| red| blue| green| north| south| east| west| gold| silver| one| two| three| four| yes| no".split(
    "|"
)


def topic(rng, names):
    """Which topic do most of the words belong to?"""
    y = rng.randrange(len(names))
    main = rng.sample(TOPICS[names[y]].split(), 2)
    other = rng.choice(TOPICS[rng.choice([n for n in names if n != names[y]])].split())
    words = [*main, other]
    rng.shuffle(words)
    return (
        f"{rng.choice(OPEN)} {rng.choice(MID)} {words[0]} {rng.choice(LINK)} {words[1]} {rng.choice(LINK)} {words[2]}",
        y,
    )


def mood(rng, names):
    """Good or bad, where "not" flips the meaning."""
    good, flip = rng.random() < 0.5, rng.random() < 0.35
    thing = rng.choice(TOPICS[rng.choice(names)].split())
    word = rng.choice(GOOD if good != flip else BAD)
    return f"{rng.choice(OPEN)} the {thing} was {'not ' if flip else ''}{word}", int(good)


def urgent(rng, names):
    """Urgent only when the topic is the watched one and the time is soon."""
    watched, soon = rng.random() < 0.65, rng.random() < 0.65
    name = names[0] if watched else rng.choice(names[1:])
    return (
        f"{rng.choice(OPEN)} {rng.choice(MID)} {rng.choice(TOPICS[name].split())}, "
        f"{rng.choice(SOON if soon else LATER)}"
    ), int(watched and soon)


def make_tasks(count: int = 48, train: int = 400, test: int = 1000, final: int = 2000, seed: int = 0):
    """Tasks for migration, and fresh examples that only the final score uses."""
    tasks, fresh = {}, {}
    for i in range(count):
        rng = random.Random(f"{seed}/{i}")
        kind = (topic, mood, urgent)[i % 3]
        names = rng.sample(list(TOPICS), rng.randint(2, 6) if kind is topic else 3)
        labels = [f" {w.strip()}" for w in rng.sample(WORDS, len(names) if kind is topic else 2)]
        seen, rows = set(), []
        while len(rows) < train + test + final:
            text, y = kind(rng, names)
            if text not in seen or rng.random() < 0.05:
                seen.add(text)
                rows.append((f"{text}\nLabel:", y))
        name = f"{kind.__name__}-{i:02}"
        tasks[name] = Task(labels, rows[:train], rows[train : train + test])
        fresh[name] = Task(labels, rows[:1], rows[train + test :])
    return tasks, fresh

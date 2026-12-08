"""Morning log: fill in BEFORE opening Whoop, the Muse app, or any night file.

One row per session in <trial_dir>/morning.csv. The guess + confidence columns are the
blinding check (Bang blinding index at unblinding).
"""
import csv, datetime as dt, os

from .blind import read_sessions

QUESTIONS = [
    ("quality", "Sleep quality last night, 0 (worst) to 10 (best)", int, range(0, 11)),
    ("refreshed", "How refreshed now, 0 to 10", int, range(0, 11)),
    ("kss", "Sleepiness now, Karolinska 1 (extremely alert) to 9 (fighting sleep)", int, range(1, 10)),
    ("heard", "Did you hear clicks at any point? y / n / unsure", str, ("y", "n", "unsure")),
    ("woke_by_sound", "Did a sound wake you? y / n / unsure", str, ("y", "n", "unsure")),
    ("guess", "Your guess for last night: stim / sham / dk", str, ("stim", "sham", "dk")),
    ("confidence", "Confidence in that guess, 50 (coin flip) to 100", int, range(50, 101)),
    ("alcohol", "Drinks after 18:00 yesterday (number)", int, range(0, 30)),
    ("late_caffeine", "Caffeine after 14:00 yesterday? y / n", str, ("y", "n")),
    ("headache", "Headache or ear discomfort this morning? y / n", str, ("y", "n")),
    ("looked_first", "Did you look at Whoop/Muse/night data before this form? y / n", str, ("y", "n")),
    ("note", "Anything unusual (free text, Enter to skip)", str, None),
]
FIELDS = ["session", "logged_local"] + [q[0] for q in QUESTIONS]


def path(trial_dir):
    return os.path.join(os.path.expanduser(trial_dir), "morning.csv")


def read(trial_dir) -> list[dict]:
    p = path(trial_dir)
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def pending_session(trial_dir) -> int | None:
    done = {int(r["session"]) for r in read(trial_dir)}
    todo = [int(r["session"]) for r in read_sessions(trial_dir) if int(r["session"]) not in done]
    return todo[-1] if todo else None


def record(trial_dir, session: int, answers: dict):
    row = {"session": session, "logged_local": dt.datetime.now().isoformat(timespec="seconds")}
    for k, _, typ, allowed in QUESTIONS:
        v = answers.get(k, "")
        if allowed is not None:
            v = typ(v)
            if v not in allowed:
                raise ValueError(f"{k}={v!r} not allowed")
        row[k] = v
    p = path(trial_dir)
    new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def interactive(trial_dir, session=None, ask=input):
    session = session or pending_session(trial_dir)
    if session is None:
        print("no session waiting for a morning log")
        return
    print(f"Morning log for session {session}. Answer before looking at any sleep data.")
    ans = {}
    for k, prompt, typ, allowed in QUESTIONS:
        while True:
            v = ask(f"{prompt}: ").strip().lower() if k != "note" else ask(f"{prompt}: ").strip()
            try:
                if allowed is not None:
                    v2 = typ(v)
                    if v2 not in allowed:
                        raise ValueError
                ans[k] = v
                break
            except ValueError:
                print("  not a valid answer, try again")
    record(trial_dir, session, ans)
    print("saved.")

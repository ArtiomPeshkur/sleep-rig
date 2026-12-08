"""python -m trial <command>  (trial dir defaults to ~/sleep-trial; keep it OUT of the public repo
and out of the synced vault: it holds your nightly health data)

  init      --blocks 12            create the sealed allocation + key, print the commitment hash
  start     [--note ...]           register tonight's session, print its stem (pass to the live runner)
  morning                          morning questionnaire (before looking at any sleep data)
  calibrate --runs DIR A01 A02 ..  fix the S2 threshold from adaptation nights (before session 1)
  compute   --runs DIR [--vault V] blind outcome table
  status                           counts only: sessions, valid nights, morning logs (no arms)
  lock                             hash the outcome files (then commit/post the hash)
  unblind                          after lock: reveal arms, run the preregistered analysis
"""
import argparse, json, os, sys

from .allocation import SealedAllocation, generate, DEFAULT_KEY


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trial")
    ap.add_argument("cmd")
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--dir", default="~/sleep-trial")
    ap.add_argument("--key", default=DEFAULT_KEY)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--vault", default=None)
    ap.add_argument("--channel", default="AF7")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    d = os.path.expanduser(a.dir)
    sealed = os.path.join(d, "allocation.sealed.json")
    alloc = SealedAllocation(sealed, a.key)
    if a.cmd == "init":
        com = generate(sealed, a.blocks, 4, a.key)
        print(f"{a.blocks * 4} sessions sealed in {sealed}\nkey: {a.key} (back it up; do not open it)\n"
              f"commitment (put this in the preregistration BEFORE session 1):\n{com}")
    elif a.cmd == "start":
        from .blind import open_session
        s = open_session(d, alloc, a.note)
        print(f"session {s.number}: stem {s.stem}")
    elif a.cmd == "morning":
        from .morning import interactive
        interactive(d)
    elif a.cmd == "calibrate":
        from .analysis import calibrate
        print(json.dumps(calibrate(d, a.runs, a.stems, a.channel), indent=1))
    elif a.cmd == "compute":
        from .analysis import compute
        rows = compute(d, a.runs, a.vault)
        print(f"{len(rows)} sessions, {sum(r.get('valid', 0) for r in rows)} valid -> {d}/outcomes.csv")
    elif a.cmd == "status":
        from .blind import read_sessions
        from .morning import read
        print(f"sessions started: {len(read_sessions(d))} of {alloc.n_sessions}; morning logs: {len(read(d))}")
    elif a.cmd == "lock":
        from .analysis import lock
        print(json.dumps(lock(d), indent=1))
    elif a.cmd == "unblind":
        from .analysis import unblind
        unblind(d, alloc)
        print(open(os.path.join(d, "results.md")).read())
    else:
        ap.error(f"unknown command {a.cmd}")


if __name__ == "__main__":
    sys.exit(main())

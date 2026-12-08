"""Sealed STIM/SHAM allocation: permuted blocks, encrypted at rest, hash-committed.

Scheme (stdlib only):
  plaintext  = JSON {"arms": [...], "salt": hex}
  keystream  = HMAC-SHA256(key, nonce || counter) blocks;  ciphertext = plaintext XOR keystream
  tag        = HMAC-SHA256(key, nonce || ciphertext)      (detects edits to the sealed file)
  commitment = SHA-256(canonical arms JSON || salt)       (publish before night 1, e.g. on OSF)

The key lives in a separate file outside the repo and outside the synced vault. Nothing here
prints an arm. This blinds against accidental reading, not against deliberate cheating by the
person who holds the key; the morning guess log measures how well blinding actually held.
"""
import hashlib, hmac, json, os, secrets
from dataclasses import dataclass

ARMS = ("STIM", "SHAM")
DEFAULT_KEY = os.path.join(os.path.expanduser("~"), ".sleep-trial", "allocation.key")


def _keystream(key: bytes, nonce: bytes, n: int) -> bytes:
    out, c = b"", 0
    while len(out) < n:
        out += hmac.new(key, nonce + c.to_bytes(8, "big"), hashlib.sha256).digest()
        c += 1
    return out[:n]


def _xor(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def commitment(arms, salt_hex: str) -> str:
    return hashlib.sha256(json.dumps(list(arms)).encode() + bytes.fromhex(salt_hex)).hexdigest()


def permuted_blocks(n_blocks: int, block: int = 4, rng=None) -> list[str]:
    """Each block holds block/2 STIM and block/2 SHAM in random order (CSPRNG by default)."""
    if block % 2:
        raise ValueError("block size must be even")
    rng = rng or secrets.SystemRandom()
    arms = []
    for _ in range(n_blocks):
        b = [ARMS[0]] * (block // 2) + [ARMS[1]] * (block // 2)
        rng.shuffle(b)
        arms += b
    return arms


def generate(path: str, n_blocks: int = 12, block: int = 4, key_path: str = DEFAULT_KEY,
             overwrite: bool = False) -> str:
    """Write the sealed allocation to `path` and a new key to `key_path`. Returns commitment."""
    for p in (path, key_path):
        if os.path.exists(p) and not overwrite:
            raise FileExistsError(f"{p} exists; refusing to re-randomize (would break the prereg)")
    arms = permuted_blocks(n_blocks, block)
    salt = secrets.token_hex(16)
    key, nonce = secrets.token_bytes(32), secrets.token_bytes(16)
    pt = json.dumps({"arms": arms, "salt": salt}).encode()
    ct = _xor(pt, _keystream(key, nonce, len(pt)))
    tag = hmac.new(key, nonce + ct, hashlib.sha256).hexdigest()
    com = commitment(arms, salt)
    os.makedirs(os.path.dirname(os.path.abspath(key_path)), exist_ok=True)
    with open(key_path, "w") as f:
        f.write(key.hex())
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({"scheme": "hmac-sha256-ctr/v1", "n_sessions": len(arms), "block": block,
                   "nonce": nonce.hex(), "ciphertext": ct.hex(), "tag": tag,
                   "commitment_sha256": com}, f, indent=1)
    return com


@dataclass
class SealedAllocation:
    path: str
    key_path: str = DEFAULT_KEY

    def _meta(self):
        with open(self.path) as f:
            return json.load(f)

    @property
    def n_sessions(self) -> int:
        return self._meta()["n_sessions"]

    @property
    def block(self) -> int:
        return self._meta()["block"]

    @property
    def commitment(self) -> str:
        return self._meta()["commitment_sha256"]

    def _open(self) -> dict:
        m = self._meta()
        with open(self.key_path) as f:
            key = bytes.fromhex(f.read().strip())
        nonce, ct = bytes.fromhex(m["nonce"]), bytes.fromhex(m["ciphertext"])
        if not hmac.compare_digest(hmac.new(key, nonce + ct, hashlib.sha256).hexdigest(), m["tag"]):
            raise ValueError("allocation file or key was modified")
        d = json.loads(_xor(ct, _keystream(key, nonce, len(ct))))
        if commitment(d["arms"], d["salt"]) != m["commitment_sha256"]:
            raise ValueError("allocation does not match its commitment")
        return d

    def _gain(self, session: int) -> float:
        """1.0 or 0.0 for session (1-based). Private: callers get a gain, never a label."""
        arms = self._open()["arms"]
        if not 1 <= session <= len(arms):
            raise IndexError(f"session {session} outside 1..{len(arms)}; extend the allocation")
        return 1.0 if arms[session - 1] == "STIM" else 0.0

    def reveal(self, _confirm: str = "") -> tuple[list[str], str]:
        """Arms + salt. Only trial.unblind should call this, after the analysis lock."""
        if _confirm != "I have locked the outcomes":
            raise PermissionError("use `python -m trial unblind` after `python -m trial lock`")
        d = self._open()
        return d["arms"], d["salt"]

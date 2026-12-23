"""Split serving: one engine reads the prompt, another makes the answer (issue #4000, idea and manual setup by @MarcoTool).

Two engines on the same PC, one card each, the same model files and the same session settings.  A long prompt is read by
the prefill engine, which saves the session (the engine's own session file: SAVE <path>) into RAM; the decode engine
restores it (RESTORE <path>) and makes the answer.  The server keeps its one HTTP front, its one Service and its one set of
endpoints; `SplitEngine` stands in for the engine, as `ReplicaEngine` does for replicas.

Opt-in, in the run config (nothing changes without it):

    "split_serve": {"prefill_gpu": 0, "decode_gpu": 1}

    prefill_gpu / decode_gpu   the card of each engine, numbered within its backend (required, different cards)
    min_prompt_tokens          hand a request over only when the decode engine would read at least this many new tokens
                               itself (default 2048); a shorter tail is read by the decode engine in place
    mirror_min_tokens          HIP/SYCL pipeline only: mirror the committed text session after decode and run
                               an exact continuation of at least this many new prefill tokens on HIP (off if absent)
    dir                        where the session files go (default /dev/shm when it has room, else the temp folder)
    shared_arena               true (default): one copy of the experts in RAM for both engines (Linux, a file in /dev/shm
                               when the experts fit there); false: each engine keeps its own copy; a path: that file
    prefill_args / decode_args extra engine arguments for one role (a bigger expert cache for the decode engine, say)

What must match between the two engines is what the session file checks (docs/SPLIT_SERVE.md): the model files, the engine
version, the backend, --kv, --max-context, --kv-resident, --mtp-window, the rope settings and the arithmetic switches.
The Linux HIP to SYCL path uses a separate pd_prefill config and a private DFlash2 handover format.
Every failure on the way (a prefill engine that died, a refused file) is not an error
for the client: the decode engine reads the prompt itself, as it would without the option.

Honest limit of this first version: one request at a time (the Service's FIFO), one conversation resident on the decode
engine (a restore replaces what it held), no parallel slots (--batch), no layer split in an engine, no pictures (a request
with pictures goes to the decode engine alone).
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time

MIN_TOKENS = 2048                    # the decode engine's own tail below this is read in place
KNOWN_KEYS = {"prefill_gpu", "decode_gpu", "min_prompt_tokens", "dir", "shared_arena", "prefill_args", "decode_args",
              "pipeline", "mirror_min_tokens"}
FORBIDDEN_ARGS = {                   # engine arguments that cannot be used in a split-serve engine, and why
    "--layer-split": "an engine of the split runs on one card",
    "--split-device": "an engine of the split runs on one card",
    "--peer-device": "session files do not support --peer-device",
    "--batch": "session files do not support --batch (parallel requests)",
    "--slots": "session files do not support parallel slots",
}
HEAL_COOLDOWN_S = 60.0               # a prefill engine that died is started again at most this often
HEARTBEAT_S = 5.0                    # a long file step sends a keep-alive this often


class SplitConfigError(ValueError):
    pass


def split_spec(cfg: dict) -> dict | None:
    """The checked "split_serve" section of the run config, or None when the option is off."""
    raw = cfg.get("split_serve")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise SplitConfigError('"split_serve" must be {"prefill_gpu": N, "decode_gpu": M}, not ' + repr(raw))
    unknown = sorted(set(raw) - KNOWN_KEYS)
    if unknown:
        raise SplitConfigError(f'"split_serve" has no key {unknown[0]!r} (keys: {", ".join(sorted(KNOWN_KEYS))})')
    cards = []
    for k in ("prefill_gpu", "decode_gpu"):
        v = raw.get(k)
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SplitConfigError(f'"split_serve" needs "{k}": the number of a card (0, 1, ...), not {v!r}')
        cards.append(v)
    if "pd_prefill" in cfg:
        prefill = cfg["pd_prefill"]
        if not isinstance(prefill, dict) or prefill.get("backend") != "hip" or cfg.get("backend") != "sycl":
            raise SplitConfigError('"pd_prefill" needs a HIP prefill config and a SYCL decode config')
        if not prefill.get("exe") or not isinstance(prefill.get("args"), list):
            raise SplitConfigError('"pd_prefill" needs the HIP engine "exe" and "args"')
    elif cards[0] == cards[1]:
        raise SplitConfigError(f'"split_serve": prefill_gpu and decode_gpu are both card {cards[0]}; each engine needs a '
                               "card of its own")
    out = {"prefill_gpu": cards[0], "decode_gpu": cards[1]}
    if "pipeline" in raw:
        pipe = raw["pipeline"]
        if "pd_prefill" not in cfg or not isinstance(pipe, dict) or set(pipe) != {"layers", "chunk"}:
            raise SplitConfigError('pipeline needs pd_prefill and {"layers": 16, "chunk": 2048}')
        layers, chunk = pipe["layers"], pipe["chunk"]
        if type(layers) is not int or layers not in (4, 8, 12, 16):
            raise SplitConfigError("pipeline layers must be 4, 8, 12 or 16 for Q4 Lite")
        if type(chunk) is not int or not 256 <= chunk <= 8192 or chunk % 256:
            raise SplitConfigError("pipeline chunk must be a multiple of 256 from 256 to 8192")
        out["pipeline"] = (layers, chunk)
    if "mirror_min_tokens" in raw:
        minimum = raw["mirror_min_tokens"]
        if "pipeline" not in out or type(minimum) is not int or minimum < 1:
            raise SplitConfigError("mirror_min_tokens needs a HIP/SYCL pipeline and a positive integer")
        out["mirror_min_tokens"] = minimum
    n = raw.get("min_prompt_tokens", MIN_TOKENS)
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise SplitConfigError(f'"split_serve": "min_prompt_tokens" must be a number of tokens (0 or more), not {n!r}')
    out["min_prompt_tokens"] = n
    d = raw.get("dir")
    if d is not None and (not isinstance(d, str) or not d.strip()):
        raise SplitConfigError(f'"split_serve": "dir" must be a folder name, not {d!r}')
    out["dir"] = d
    sa = raw.get("shared_arena", True)
    if not (isinstance(sa, bool) or (isinstance(sa, str) and sa.strip())):
        raise SplitConfigError(f'"split_serve": "shared_arena" must be true, false or a file name, not {sa!r}')
    out["shared_arena"] = sa
    for k in ("prefill_args", "decode_args"):
        a = raw.get(k, [])
        if not isinstance(a, list) or not all(isinstance(x, (str, int, float)) and not isinstance(x, bool) for x in a):
            raise SplitConfigError(f'"split_serve": "{k}" must be a list of engine arguments')
        out[k] = [str(x) for x in a]
    return out


def check_cfg(cfg: dict, spec: dict) -> None:
    """Refuse (with the reason, in plain words) a config the split cannot run."""
    if cfg.get("replicas") not in (None, False):
        raise SplitConfigError('"split_serve" and "replicas" cannot be used together: both start engines on the cards')
    args = [str(a) for a in cfg.get("args") or []] + spec["prefill_args"] + spec["decode_args"]
    if spec.get("pipeline"):
        from strata_control import user_args
        args = user_args.merge(args, user_args.capture(cfg))
        if _arg_value(args, "--conversation-cache-mib") != "0":
            raise SplitConfigError("pipeline needs --conversation-cache-mib 0 on both engines")
        cap = _arg_value(args, "--prefill")
        if cap and cap.isdigit() and int(cap) < spec["pipeline"][1]:
            raise SplitConfigError("pipeline chunk exceeds --prefill")
    for flag, why in FORBIDDEN_ARGS.items():
        if flag in args:
            raise SplitConfigError(f'"split_serve" cannot be used with {flag} in the engine arguments: {why}')
    for i, a in enumerate(args):
        if a == "--prompt-cache" and i + 1 < len(args) and args[i + 1].strip() == "0":
            raise SplitConfigError('"split_serve" needs the conversation cache (--prompt-cache 1 or more): the session '
                                   "file is made from it")
    if cfg.get("batch") or cfg.get("parallel"):
        raise SplitConfigError('"split_serve" does not run parallel requests ("parallel"/"batch"): remove it')


def _suffixed(path, tag: str):
    if not isinstance(path, str) or not path:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.{tag}{ext}"


def role_cfg(cfg: dict, spec: dict, role: str) -> dict:
    """The config of one engine of the split: its own card, log and learned-profile file; its role's extra arguments."""
    import copy
    base = cfg["pd_prefill"] if role == "prefill" and "pd_prefill" in cfg else cfg
    c = copy.deepcopy(base)
    c.pop("pd_prefill", None)
    c.pop("split_serve", None)
    c["gpu"] = spec[f"{role}_gpu"]
    c.pop("hip_ordinal", None)
    c.pop("gpu_roles", None)                      # the roles were for a layer split over several cards
    c["log"] = _suffixed(base.get("log"), role)
    if base.get("expert_profile_save"):
        c["expert_profile_save"] = _suffixed(base["expert_profile_save"], role)
    extra = spec[f"{role}_args"]
    if extra:
        c["args"] = list(c["args"]) + extra
    return c


def _arg_value(args: list, flag: str):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
    return None


def arena_path(cfg: dict, spec: dict) -> tuple[str | None, str]:
    """(file for --shared-expert-arena or None, a line for the log).  Only Linux can share the arena; the experts
    file must fit /dev/shm (a tmpfs is half of the RAM by default) unless the config names another file."""
    args = [str(a) for a in cfg.get("args") or []]
    if "--shared-expert-arena" in args:
        return None, "the config already names a shared expert arena"
    sa = spec["shared_arena"]
    if sa is False:
        return None, "shared_arena is off: each engine keeps its own copy of the experts in RAM"
    if os.name == "nt":
        return None, ("this OS cannot share the expert arena between two engines (Linux only): each engine keeps its own "
                      "copy of the experts in RAM, so the PC needs RAM for two")
    if isinstance(sa, str):
        return os.path.abspath(sa), f"shared expert arena in {os.path.abspath(sa)}"
    pack = _arg_value(args, "--pack")
    experts = os.path.join(pack, "experts.bin") if pack else None
    if not experts or not os.path.isfile(experts):
        return None, ("no experts.bin to size a shared arena from (a pack that reads the GGUF in place): each engine "
                      "keeps its own copy of the experts; name a file in \"shared_arena\" to share one")
    need = os.path.getsize(experts)
    try:
        free = shutil.disk_usage("/dev/shm").free
    except OSError:
        free = 0
    if free < need + (1 << 30):
        return None, (f"/dev/shm has {free / 2**30:.1f} GiB free and the experts are {need / 2**30:.1f} GiB: each engine "
                      "keeps its own copy of the experts in RAM (two copies). To share one copy name a file in "
                      "\"shared_arena\" (a file on disk works, it is written once) or make /dev/shm bigger")
    return "/dev/shm/strata-split-arena.bin", f"one shared expert arena in /dev/shm ({need / 2**30:.1f} GiB)"


def session_dir(spec: dict) -> str:
    d = spec.get("dir")
    if d:
        os.makedirs(d, exist_ok=True)
        return d
    shm = "/dev/shm"
    try:
        if os.name != "nt" and os.path.isdir(shm) and os.access(shm, os.W_OK) and shutil.disk_usage(shm).free > (6 << 30):
            return tempfile.mkdtemp(prefix="strata-split-", dir=shm)
    except OSError:
        pass
    return tempfile.mkdtemp(prefix="strata-split-")


def common_prefix(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class SplitEngine:
    """Stands in for one engine (the interface Service uses), over a prefill engine and a decode engine."""

    NOT_HERE = {"session_file", "vram", "ctl", "slot_cv"}       # not offered: one conversation file / VRAM resize / control line
    PROPAGATE = {"silence_s", "gpu_busy"}

    def __init__(self, prefill, decode, *, min_tokens: int = MIN_TOKENS, work_dir: str | None = None,
                 arena_file: str | None = None, say=print, pipeline=None, mirror_min_tokens=None):
        d = self.__dict__
        d["prefill"], d["decode"] = prefill, decode
        d["cur"] = decode                      # the engine the request is on now (progress, last)
        d["min_tokens"] = int(min_tokens)
        d["work_dir"] = work_dir or tempfile.mkdtemp(prefix="strata-split-")
        d["arena_file"] = arena_file
        d["pipeline"] = pipeline
        d["mirror_min_tokens"] = mirror_min_tokens
        d["mirrored"] = 0
        d["warmed"] = False
        d["replay"] = None
        d["mirror_thread"] = None
        d["mirror_closing"] = False
        d["say"] = say
        d["held"] = []                         # the tokens the decode engine's session holds (an estimate: ids + answer)
        d["seq"] = 0
        d["heal_at"] = 0.0
        d["healing"] = False
        d["lock"] = threading.Lock()
        d["stats"] = {"requests": 0, "handed_over": 0, "fallbacks": 0, "short": 0, "bytes": 0, "prefill_ms": 0.0,
                      "save_ms": 0.0, "restore_ms": 0.0, "last": None}

        if mirror_min_tokens:
            d["stats"].update(mirrors=0, mirror_failures=0, mirror_bytes=0, mirror_last=None, continuations=0,
                              compaction_saves=0, compaction_restores=0, compaction_failures=0, warmups=0)

    # ---- attribute plumbing
    def __getattr__(self, name):
        if name in self.NOT_HERE or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.decode, name)

    def __setattr__(self, name, value):
        if name in self.PROPAGATE:
            self.prefill.__setattr__(name, value)
            self.decode.__setattr__(name, value)
        else:
            self.__dict__[name] = value

    @property
    def last(self):
        return self.decode.last

    @last.setter
    def last(self, value):
        self.decode.last = value

    @property
    def progress(self):
        return self.cur.progress

    @property
    def prefill_tok_s_mean(self):
        return self.cur.prefill_tok_s_mean

    @property
    def reused(self):
        # #4636: the engine the request is on now. While the decode engine restores the hand-over's session (well under a second) cur is
        # already the decode engine, so the Monitor can show that engine's previous request for that moment; _hand_over is left as it is.
        return self.cur.reused

    @property
    def batch(self) -> int:
        return 0

    @property
    def max_context(self) -> int:
        v = [e.max_context for e in (self.prefill, self.decode) if getattr(e, "max_context", 0) and e.alive()]
        return min(v) if v else 0

    @property
    def unloaded(self) -> bool:
        return all(getattr(e, "unloaded", False) for e in (self.prefill, self.decode))

    @property
    def starting(self) -> bool:
        return not self.alive() and any(getattr(e, "starting", False) for e in (self.prefill, self.decode))

    @property
    def info(self) -> dict:
        i = dict(self.decode.info)
        i["split_serve"] = True
        i["split_prefill_alive"] = bool(self.prefill.alive())
        return i

    @info.setter
    def info(self, value):
        pass

    def alive(self) -> bool:
        return bool(self.decode.alive())

    def exit_code(self):
        return next((c for c in (e.exit_code() for e in (self.decode, self.prefill) if not e.alive()) if c is not None),
                    None)

    def death_note(self) -> str:
        return next((e.death_note() for e in (self.decode, self.prefill) if not e.alive()), "")

    def split_view(self) -> dict:
        """For /metrics: how the two engines are used."""
        s = dict(self.stats)
        s.update(prefill_alive=bool(self.prefill.alive()), decode_alive=bool(self.decode.alive()),
                 min_prompt_tokens=self.min_tokens)
        if self.mirror_min_tokens:
            pending = self.mirror_thread
            s.update(mirror_min_tokens=self.mirror_min_tokens, mirrored_tokens=self.mirrored,
                     mirror_busy=bool(pending and pending.is_alive()))
        return s

    # ---- life cycle
    def _join_mirror(self):
        thread = self.mirror_thread
        if thread is not None:
            thread.join()
            self.mirror_thread = None

    def restart(self, tries: int = 3):
        self._join_mirror()
        self.mirrored = 0
        self.replay = None
        errors = {}
        for name, e in (("decode", self.decode), ("prefill", self.prefill)):      # one at a time: the arena fills once
            if e.alive():
                continue
            try:
                e.restart(tries)
            except BaseException as x:           # noqa: BLE001
                errors[name] = x
        if "decode" in errors:
            raise errors["decode"]
        for name, x in errors.items():
            self.say(f"[strata] the {name} engine of the split did not start ({x}); the other one serves")
        self.__dict__["held"] = []

    def unload(self):
        self._join_mirror()
        self.mirrored = 0
        self.replay = None
        for e in (self.prefill, self.decode):
            e.unload()
        self.__dict__["held"] = []

    def close(self):
        with self.lock:
            self.mirror_closing = True
        self._join_mirror()
        self.mirrored = 0
        self.replay = None
        err = None
        for e in (self.prefill, self.decode):
            try:
                e.close()
            except BaseException as x:           # noqa: BLE001
                err = err or x
        shutil.rmtree(self.work_dir, ignore_errors=True)
        if self.arena_file and self.arena_file.startswith("/dev/shm/strata-split-"):
            try:
                os.unlink(self.arena_file)       # RAM until it is gone
            except OSError:
                pass
        if err:
            raise err

    def heal(self) -> None:
        """Start a prefill engine that died again, in the background (the decode engine serves meanwhile)."""
        e = self.prefill
        now = time.monotonic()
        if e.alive() or getattr(e, "unloaded", False) or getattr(e, "starting", False) or self.healing or now < self.heal_at:
            return
        self.__dict__["heal_at"] = now + HEAL_COOLDOWN_S
        self.__dict__["healing"] = True

        def run():
            try:
                self.say("[strata] split: the prefill engine had stopped; starting it again")
                e.restart()
                self.say("[strata] split: the prefill engine is running again")
            except BaseException as x:           # noqa: BLE001
                self.say(f"[strata] split: the prefill engine did not start again: {x}")
            finally:
                self.__dict__["healing"] = False
        threading.Thread(target=run, daemon=True).start()

    # ---- the request
    def wants_handover(self, ids) -> tuple[bool, int]:
        """Return whether to hand over and the estimated number of tokens to prefill."""
        n = len(ids)
        if n < 2:
            return False, 0
        threshold = max(1, self.min_tokens)
        # SAVE keeps only the deepest checkpoint. A summary can rewind well past
        # it even though nearly all the shorter prompt matches the old text.
        # Compare prompt lengths so a long answer alone never triggers a rewind.
        previous_prompt = (self.decode.last or {}).get("prompt_tokens", 0)
        if previous_prompt - n >= threshold:
            need = n - 1
        else:
            need = (n - 1) - min(common_prefix(self.held, ids), n - 1)
        if self.pipeline and (n - 1 <= self.pipeline[1] or n - 1 - need >= threshold):
            # A matching long prefix is more useful than starting a new cold pipeline.
            return False, need
        return need >= threshold and self.prefill.alive(), need

    def _wait(self, fn):
        """Run a blocking engine call on a thread; yields None as a keep-alive while it runs.  -> its result."""
        box = {}

        def run():
            try:
                box["r"] = fn()
            except BaseException as e:           # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=run, daemon=True)
        th.start()
        try:
            while th.is_alive():
                th.join(HEARTBEAT_S)
                if th.is_alive():
                    yield None
        finally:
            # Even a disconnected client must release the engine pipe in step.
            th.join()
        if "e" in box:
            raise box["e"]
        return box.get("r")

    def _pipeline(self, ids, cancel, rec):
        """Drive the two independent GEN streams. Drain both before another request can use either engine."""
        from serve.server import EngineDied
        self.__dict__["seq"] += 1
        self.__dict__["held"] = []
        plan = (self.seq, *self.pipeline)
        directory = os.path.join(self.work_dir, f"pipe-{self.seq}")
        os.mkdir(directory, 0o700)
        failed = threading.Event()
        errors = []
        started = time.monotonic()

        class Stop:
            def is_set(self):
                return failed.is_set() or cancel.is_set()

        def abort():
            failed.set()
            # Wake a peer still waiting for the socket handshake.
            try:
                with open(os.path.join(directory, "failed"), "ab"):
                    pass
            except OSError:
                pass  # The child also polls STOP while waiting for its peer.

        def stage(engine):
            previous = engine.last
            try:
                for token in engine.generate(ids, 0, {}, Stop(), prefill_only=True, pipeline=plan):
                    if token is not None:
                        raise ValueError("unexpected token during pipeline prefill")
                    yield None
                last = engine.last or {}
                if engine.last is previous or last.get("finish") != "prefill" or last.get("prompt_read") != len(ids) - 1:
                    raise ValueError("incomplete pipeline prefill")
            except (EngineDied, ValueError) as error:
                errors.append(error)
                abort()

        def produce():
            try:
                for _ in stage(self.prefill):
                    pass
            except Exception as error:
                errors.append(error)
                abort()

        thread = threading.Thread(target=produce, daemon=True)
        try:
            thread.start()
            yield from stage(self.decode)
            thread.join()
            if cancel.is_set():
                return
            if errors:
                if not self.decode.alive():
                    raise EngineDied(str(errors[0]))
                self.say(f"[strata] pipeline failed ({errors[0]}), retrying on decode")
                self.heal()
                return
            elapsed = (time.monotonic() - started) * 1000
            state = os.path.getsize(os.path.join(directory, "prefix.session"))
            residual = (len(ids) - 1) * 4 * 2048 * 4
            rec.update(ok=True, pipeline=True, p_last=self.prefill.last, prefill_ms=elapsed,
                       save_ms=0.0, restore_ms=0.0, bytes=state + residual, state_bytes=state)
        finally:
            if thread.is_alive():
                abort()
                thread.join()
            shutil.rmtree(directory, ignore_errors=True)

    def _session_path(self, kind=""):
        self.seq += 1
        return os.path.join(self.work_dir, f"handover-{kind}{os.getpid()}-{self.seq}.session")

    @staticmethod
    def _remove_session(path):
        for file in (path, path + ".df2"):
            try:
                os.unlink(file)
            except OSError:
                pass

    def _mirror(self, base, tokens):
        """After DONE, copy the decode engine's committed state while the client handles the reply."""
        started = time.monotonic()
        path = self._session_path("delta-" if base else "mirror-")
        try:
            saved = self.decode.session_file("save", path)
            committed = saved["tokens"]
            # The last sampled token can still be outside the verifier's KV.
            if not base < committed <= len(tokens):
                raise ValueError("unexpected committed token count")
            restored = self.prefill.session_file("restore", path)
            if restored["tokens"] != committed:
                raise ValueError("incomplete mirror restore")
            size = saved["bytes"] + os.path.getsize(path + ".df2")
            ms = (time.monotonic() - started) * 1000
            self.stats["mirrors"] += 1
            self.stats["mirror_bytes"] += size
            self.stats["mirror_last"] = dict(tokens=committed, base=base, bytes=size, ms=round(ms, 1),
                                             save_ms=saved["ms"], restore_ms=restored["ms"])
            self.held = tokens[:committed]
            self.mirrored = committed
            self.say(f"[PD] SYCL to HIP: base {base}, committed {committed}, {size / 2**20:.1f} MiB in {ms:.1f} ms")
        except Exception as error:
            # The just-finished reply was already committed. Only disable the next reuse.
            self.stats["mirror_failures"] += 1
            self.say(f"[PD] mirror unavailable: {error}")
        finally:
            self._remove_session(path)

    def _start_mirror(self, base):
        with self.lock:
            if self.mirror_closing or not self.prefill.alive() or not self.decode.alive() or self.healing:
                return
            thread = threading.Thread(target=self._mirror, args=(base, self.held), name="pd-mirror", daemon=True)
            try:
                thread.start()
                self.mirror_thread = thread
            except RuntimeError as error:
                self.stats["mirror_failures"] += 1
                self.say(f"[PD] mirror thread unavailable: {error}")

    def _hand_over(self, ids, cancel, rec: dict, base=0):
        """Prefill engine reads the prompt, saves the session; the decode engine restores it.  Yields keep-alives.
        rec['ok'] is True when the decode engine now holds the prompt's first n-1 tokens."""
        from serve.server import EngineDied, SessionRefused
        P, D = self.prefill, self.decode
        n = len(ids)
        path = self._session_path("delta-" if base else "")
        rec.update(ok=False)
        t0 = time.monotonic()
        self.__dict__["cur"] = P
        try:
            previous = P.last
            try:
                for _ in P.generate(ids, 0, {}, cancel, prefill_only=True):
                    yield None
            except (EngineDied, ValueError) as e:
                self.say(f"[strata] split: the prefill engine failed ({e}); the decode engine reads the prompt itself")
                self.heal()
                return
            if cancel.is_set():
                return
            p_last = dict(P.last or {})
            rec["prefill_ms"] = (time.monotonic() - t0) * 1000.0
            if base:
                if (P.last is previous or p_last.get("reused") != base or
                        p_last.get("finish") not in ("length", "prefill")):
                    self.say("[PD] HIP could not resume the committed prefix")
                    return
                # GEN 0 reports the prompt size including the last token reserved for decode.
                p_last["prompt_read"] = n - 1 - base
                rec["base"] = base
            rec["p_last"] = p_last
            try:
                saved = yield from self._wait(lambda: P.session_file("save", path))
                if base and saved["tokens"] != n - 1:
                    self.say("[PD] HIP did not commit the complete prompt prefix")
                    return
                if cancel.is_set():
                    return
                self.__dict__["cur"] = D
                restored = yield from self._wait(lambda: D.session_file("restore", path))
            except SessionRefused as e:
                self.say(f"[strata] split: the session file was refused ({e}); the decode engine reads the prompt itself")
                return
            except EngineDied as e:
                if not D.alive():
                    raise
                self.say(f"[strata] split: the prefill engine failed while saving ({e}); the decode engine reads the prompt "
                         "itself")
                self.heal()
                return
            ring_bytes = os.path.getsize(path + ".df2") if os.path.isfile(path + ".df2") else 0
            rec.update(save_ms=float(saved["ms"]), restore_ms=float(restored["ms"]),
                       bytes=int(saved["bytes"]) + ring_bytes, ring_bytes=ring_bytes,
                       tokens=int(restored["tokens"]), ok=restored["tokens"] == n - 1)
            if not rec["ok"]:
                self.say(f"[strata] split: the decode engine restored {restored['tokens']} tokens, not the {n - 1} the "
                         "prompt needs; it reads the rest itself")
                rec["ok"] = not base and restored["tokens"] > 0
        finally:
            self.__dict__["cur"] = D
            self._remove_session(path)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        ids = list(ids)
        st = self.stats
        st["requests"] += 1
        # The service owns one FIFO. Join the previous export before either engine
        # sees another command, even for a short prompt or a change of conversation.
        pending = self.mirror_thread
        if pending is not None:
            started = time.monotonic()
            while pending.is_alive():
                pending.join(HEARTBEAT_S)
                if pending.is_alive():
                    yield None
            self._join_mirror()
            st["mirror_wait_ms"] = round((time.monotonic() - started) * 1000, 1)
        if cancel.is_set():
            return
        if self.mirror_min_tokens and not self.prefill.alive():
            self.heal()
        purpose = getattr(cancel, "_strata_purpose", None) if self.mirror_min_tokens and embeddings is None else None
        if purpose == "compaction" and self.mirrored and self.prefill.alive():
            yield from self._compact(ids, max_new, sampling, cancel)
        else:
            yield from self._generate(ids, max_new, sampling, cancel, embeddings, purpose)

    def _compact(self, ids, max_new, sampling, cancel):
        """Protect the committed pair while a summary uses the same FIFO.

        A full HIP export can be loaded by SYCL even after a cold pipeline
        has overwritten both cards. SAVE also resets the native delta parent.
        """
        path = self._session_path("checkpoint-")
        tokens, replay = self.held, self.replay
        saved = False
        self.mirrored = 0
        try:
            try:
                info = yield from self._wait(lambda: self.prefill.session_file("save", path))
                if info["tokens"] != len(tokens):
                    raise ValueError("checkpoint length mismatch")
                saved = True
                self.stats["compaction_saves"] += 1
                self.say(f"[PD] compaction saved {len(tokens)} tokens in {info['ms']} ms")
            except (OSError, ValueError, RuntimeError) as error:
                self.stats["compaction_failures"] += 1
                self.say(f"[PD] compaction checkpoint unavailable: {error}")
                self.heal()
            if not cancel.is_set():
                yield from self._generate(ids, max_new, sampling, cancel, None, "compaction")
        finally:
            try:
                # DSH also rejects a summary that ran out of output tokens.
                if saved and (cancel.is_set() or not self.held or (self.decode.last or {}).get("finish") != "stop"):
                    self.held = []
                    self.replay = None
                    restored = self.decode.session_file("restore", path)
                    if restored["tokens"] != len(tokens):
                        raise ValueError("incomplete compaction restore")
                    self.held, self.replay = tokens, replay
                    self.stats["compaction_restores"] += 1
                    self.say(f"[PD] compaction restored {len(tokens)} tokens in {restored['ms']} ms")
                    # Re-establish a shared native parent before any delta.
                    self._start_mirror(0)
            except (OSError, ValueError, RuntimeError) as error:
                self.stats["compaction_failures"] += 1
                self.say(f"[PD] compaction restore unavailable: {error}")
            finally:
                self._remove_session(path)

    def _generate(self, ids, max_new, sampling, cancel, embeddings, purpose):
        D = self.decode
        st = self.stats
        rec: dict = {}
        base = self.mirrored
        warmed = self.warmed
        self.warmed = False
        self.mirrored = 0
        self.replay = None
        replay = getattr(cancel, "_strata_replay", None)
        if base and (embeddings is not None or not self.prefill.alive() or
                     len(ids) <= base or ids[:base] != self.held):
            base = 0
        if base:
            if replay is not None and replay.correction:
                self.say(f"[PD] replay {replay.correction}: exact mirror {base}, {len(ids) - base} new tokens")
            # The first continuation after a cache fill can abort rocBLAS on
            # gfx1103 even for an aligned batch. Finish it on the live SYCL
            # session, then mirror that answer for normal HIP continuations.
            use = not warmed and len(ids) - 1 - base >= self.mirror_min_tokens
            if warmed:
                self.say(f"[PD] warmup hit: {base} reused, {len(ids) - base} new on SYCL")
        else:
            use = embeddings is None and self.wants_handover(ids)[0]
        if not use:
            st["short"] += 1
        if use:
            if not self.prefill.alive():
                self.heal()
            if self.pipeline and not base:
                yield from self._pipeline(ids, cancel, rec)
            else:
                yield from self._hand_over(ids, cancel, rec, base)
            if cancel.is_set():
                self.__dict__["held"] = []
                return
            if rec.get("ok"):
                st["handed_over"] += 1
                st["bytes"] += rec["bytes"]
                st["prefill_ms"] += rec["prefill_ms"]
                st["save_ms"] += rec["save_ms"]
                st["restore_ms"] += rec["restore_ms"]
                self.__dict__["held"] = ids[:len(ids) - 1]
                if base:
                    st["continuations"] += 1
                    base = len(ids) - 1
            else:
                base = 0
                st["fallbacks"] += 1
        self.__dict__["cur"] = D
        produced: list[int] = []
        previous = D.last
        gen = None
        try:
            gen = D.generate(ids, max_new, sampling, cancel, embeddings=embeddings) if embeddings is not None \
                else D.generate(ids, max_new, sampling, cancel)
            for t in gen:
                if t is not None:
                    produced.append(t)
                yield t
        finally:
            # The HTTP layer closes the iterator immediately on EOS. Drain the
            # inner engine's DONE before accounting, including that early exit.
            self.__dict__["held"] = []
            if gen is not None:
                gen.close()
            if D.last is not previous and D.last:
                if not cancel.is_set() and D.last.get("finish") != "nonfinite":
                    self.__dict__["held"] = ids + produced
                sync = (self.mirror_min_tokens and self.held and embeddings is None and purpose != "compaction" and
                        D.last.get("finish") in ("stop", "length"))
                if base and D.last.get("reused") != base:
                    base = 0
                if rec.get("ok"):
                    self._account(ids, rec)
                elif self.mirror_min_tokens:
                    st["last"] = None
                if sync:
                    if purpose == "decision-warmup":
                        self.warmed = True
                        st["warmups"] += 1
                        self.say(f"[PD] warmed {len(ids)} prompt tokens")
                    if replay is not None and replay.capture(ids, produced):
                        self.replay = replay
                    self._start_mirror(base)

    def _account(self, ids, rec: dict) -> None:
        """The figures of the engine's last DONE, as the whole request: the prefill engine's read, the file steps and the
        decode engine's own start are the prompt time; what the prefill engine reused is the cached part."""
        D = self.decode
        last = dict(D.last or {})
        p = rec.get("p_last") or {}
        last_reused = last.get("reused")
        if rec.get("ring_bytes"):
            self.say(f"[PD] prefill {p.get('reused')} reused, {p.get('prompt_read')} read, {p.get('prompt_ms')} ms; "
                     f"decode {last.get('reused')} reused, {last.get('prompt_read')} read, {last.get('prompt_ms')} ms")
        total_prompt_ms = rec["prefill_ms"] + rec["save_ms"] + rec["restore_ms"] + float(last.get("prompt_ms") or 0.0)
        p_read = p.get("prompt_read")
        if p_read is None:
            p_read = len(ids) - int(p.get("reused") or 0)
        last.update(prompt_ms=total_prompt_ms, reused=int(p.get("reused") or 0),
                    prompt_read=max(0, min(len(ids), int(p_read) + int(last.get("prompt_read") or 0))),
                    split_prefill_ms=round(rec["prefill_ms"], 1), split_save_ms=round(rec["save_ms"], 1),
                    split_restore_ms=round(rec["restore_ms"], 1), split_bytes=rec["bytes"])
        if rec.get("pipeline"):
            last.update(split_pipeline_layers=self.pipeline[0], split_pipeline_chunk=self.pipeline[1],
                        split_state_bytes=rec["state_bytes"])
        if rec.get("base"):
            last.update(split_mirror_base=rec["base"], split_prefill_read=p_read)
        D.last = last
        self.stats["last"] = {k: last[k] for k in last if k.startswith("split_")}
        if rec.get("pipeline"):
            self.say(f"[strata] pipeline: {len(ids) - 1} tokens in {rec['prefill_ms'] / 1000:.2f} s, "
                     f"{rec['state_bytes'] / 2**20:.1f} MiB prefix, decode reused {last_reused} tokens")
            return
        self.say(f"[strata] split: {p_read} prompt tokens read on the prefill card in {rec['prefill_ms'] / 1000:.1f} s, "
                 f"session {rec['bytes'] / 2**20:.0f} MiB saved in {rec['save_ms'] / 1000:.2f} s and restored in "
                 f"{rec['restore_ms'] / 1000:.2f} s; the decode card makes the answer")

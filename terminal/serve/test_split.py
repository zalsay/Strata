"""Split serving (serve/split.py): the config, the decision, the hand-over with two fake engines, and every fallback.
The engine-side proof (the continuation after a hand-over equals a single engine's) is tests/split_serve_exact.py."""
import os
import tempfile
import threading
import unittest

from serve import qwen4_dialect as qwen, split as sp
from serve.frontend import ToolCall
from serve.responses import MirrorReplay
from serve.server import EngineDied, SessionRefused
from serve.split import SplitConfigError, SplitEngine, check_cfg, common_prefix, role_cfg, split_spec


class Config(unittest.TestCase):
    def test_off_without_the_key(self):
        self.assertIsNone(split_spec({}))
        self.assertIsNone(split_spec({"split_serve": False}))
        self.assertIsNone(split_spec({"split_serve": None}))

    def test_cards_and_defaults(self):
        s = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": "1"}})
        self.assertEqual((s["prefill_gpu"], s["decode_gpu"]), (0, 1))
        self.assertEqual(s["min_prompt_tokens"], sp.MIN_TOKENS)
        self.assertIs(s["shared_arena"], True)
        self.assertEqual((s["prefill_args"], s["decode_args"]), ([], []))

    def test_hip_and_sycl_have_separate_device_numbers(self):
        cfg = {"backend": "sycl", "exe": "decode", "args": ["--prefill", "128"],
               "pd_prefill": {"backend": "hip", "exe": "prefill", "args": ["--prefill", "auto"]},
               "split_serve": {"prefill_gpu": 0, "decode_gpu": 0, "shared_arena": False}}
        spec = split_spec(cfg)
        p, d = role_cfg(cfg, spec, "prefill"), role_cfg(cfg, spec, "decode")
        self.assertEqual((p["gpu"], d["gpu"]), (0, 0))
        self.assertEqual((p["exe"], d["exe"]), ("prefill", "decode"))
        self.assertEqual((p["args"][-1], d["args"][-1]), ("auto", "128"))
        self.assertNotIn("pd_prefill", d)
        cfg["pd_prefill"]["backend"] = "sycl"
        with self.assertRaises(SplitConfigError):
            split_spec(cfg)

    def test_pipeline_requires_a_compatible_stage_layout(self):
        cfg = {"backend": "sycl", "args": ["--prefill", 2048, "--conversation-cache-mib", 0],
               "pd_prefill": {"backend": "hip", "exe": "prefill", "args": ["--prefill", "auto"]},
               "split_serve": {"prefill_gpu": 0, "decode_gpu": 0, "shared_arena": False,
                               "pipeline": {"layers": 16, "chunk": 2048}}}
        spec = split_spec(cfg)
        self.assertEqual(spec["pipeline"], (16, 2048))
        check_cfg(cfg, spec)
        with self.assertRaises(SplitConfigError):
            check_cfg(cfg["pd_prefill"], spec)
        for layers, chunk in ((20, 2048), (0, 4096), (16, 129), (16, 0), (8, 4096)):
            cfg["split_serve"]["pipeline"] = {"layers": layers, "chunk": chunk}
            with self.assertRaises(SplitConfigError):
                check_cfg(cfg, split_spec(cfg))

    def test_mirror_requires_pipeline_and_positive_token_threshold(self):
        cfg = {"backend": "sycl", "pd_prefill": {"backend": "hip", "exe": "p", "args": []},
               "split_serve": {"prefill_gpu": 0, "decode_gpu": 0, "mirror_min_tokens": 512}}
        with self.assertRaises(SplitConfigError):
            split_spec(cfg)
        cfg["split_serve"]["pipeline"] = {"layers": 16, "chunk": 4096}
        self.assertEqual(split_spec(cfg)["mirror_min_tokens"], 512)
        for value in (True, 0, -1, 2.5, "8", None):
            cfg["split_serve"]["mirror_min_tokens"] = value
            with self.assertRaises(SplitConfigError):
                split_spec(cfg)

    def test_mistakes_are_said(self):
        bad = [{"split_serve": 1}, {"split_serve": {"prefill_gpu": 0}}, {"split_serve": {"prefill_gpu": 1, "decode_gpu": 1}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": -1}}, {"split_serve": {"prefill_gpu": True, "decode_gpu": 1}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "x": 1}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "min_prompt_tokens": "9"}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "prefill_args": "--x"}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": 3}}]
        for cfg in bad:
            with self.assertRaises(SplitConfigError, msg=cfg):
                split_spec(cfg)

    def test_check_cfg_refuses_what_cannot_run(self):
        spec = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1}})
        check_cfg({"args": ["--serve", "--prompt-cache", "3"]}, spec)
        for cfg in ({"args": ["--layer-split", "24"]}, {"args": ["--batch", "2"]}, {"args": ["--prompt-cache", "0"]},
                    {"args": [], "replicas": 2}, {"args": [], "parallel": 2}, {"args": ["--peer-device", "1"]}):
            with self.assertRaises(SplitConfigError, msg=cfg):
                check_cfg(cfg, spec)
        spec2 = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "decode_args": ["--batch", "2"]}})
        with self.assertRaises(SplitConfigError):
            check_cfg({"args": []}, spec2)

    def test_role_cfg(self):
        cfg = {"gpu": [0, 1], "args": ["--x"], "log": "/l/strata.log", "hip_ordinal": 1, "gpu_roles": {"0": "main"},
               "expert_profile_save": "/p/prof.bin",
               "split_serve": {"prefill_gpu": 2, "decode_gpu": 3, "decode_args": ["--expert-cache", "auto"]}}
        spec = split_spec(cfg)
        p, d = role_cfg(cfg, spec, "prefill"), role_cfg(cfg, spec, "decode")
        self.assertEqual((p["gpu"], d["gpu"]), (2, 3))
        self.assertEqual((p["log"], d["log"]), ("/l/strata.prefill.log", "/l/strata.decode.log"))
        self.assertEqual(p["args"], ["--x"])
        self.assertEqual(d["args"], ["--x", "--expert-cache", "auto"])
        self.assertEqual(d["expert_profile_save"], "/p/prof.decode.bin")
        for c in (p, d):
            self.assertNotIn("split_serve", c)
            self.assertNotIn("hip_ordinal", c)
            self.assertNotIn("gpu_roles", c)
        self.assertEqual(cfg["args"], ["--x"])                       # the original is untouched

    def test_arena_choice(self):
        spec = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1}})
        off = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": False}})
        named = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": "/data/a.bin"}})
        self.assertIsNone(sp.arena_path({"args": ["--shared-expert-arena", "/x"]}, spec)[0])
        self.assertIsNone(sp.arena_path({"args": []}, off)[0])
        if os.name != "nt":
            self.assertEqual(sp.arena_path({"args": []}, named)[0], os.path.abspath("/data/a.bin"))
            path, note = sp.arena_path({"args": ["--pack", "/no/such/pack"]}, spec)      # nothing to size it from
            self.assertIsNone(path)
            self.assertIn("experts.bin", note)

    def test_common_prefix(self):
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 9, 4]), 2)
        self.assertEqual(common_prefix([], [1]), 0)
        self.assertEqual(common_prefix([1, 2], [1, 2]), 2)


class ReplayTokenizer:
    # Both the two ordinary bytes and the merged token spell "ab".
    token_types = {**dict.fromkeys(range(257), 1), qwen.EOS_IDS[0]: 3, qwen.THINK_END_ID: 3,
                   qwen.TOOL_CALL_ID: 3, qwen.TOOL_CALL_END_ID: 3}

    @staticmethod
    def decode(ids, errors):
        words = {256: b"ab", qwen.TOOL_CALL_ID: b"<tool_call>", qwen.TOOL_CALL_END_ID: b"</tool_call>"}
        return b"".join(words[t] if t in words else bytes([t]) for t in ids).decode(errors=errors)


class Replay(unittest.TestCase):
    prompt = [8, 9]
    end = [qwen.EOS_IDS[0]]
    tok = ReplayTokenizer()

    def test_replayed_spelling_preserves_the_original_tokens_and_later_turns(self):
        first = MirrorReplay()
        first.prepare(self.tok, self.prompt, [], None, 100)
        generated = [97, 98] + self.end
        self.assertTrue(first.capture(self.prompt, generated))
        history = self.prompt + [256] + self.end + [12]
        second = MirrorReplay()
        self.assertIs(second.prepare(self.tok, history, [], first, 100), history)  # still streaming
        first.finish("", "ab", [], False)
        self.assertIs(second.prepare(self.tok, history, [], first, len(history)), history)
        self.assertIs(MirrorReplay("other").prepare(self.tok, history, [], first, 100), history)
        actual = second.prepare(self.tok, history, [], first, 100)
        self.assertEqual(actual, self.prompt + generated + [12])
        self.assertEqual(second.correction, "tokenization")
        self.assertTrue(second.capture(actual, [33] + self.end))
        second.finish("", "!", [], False)
        for next_answer in (33, 34):  # editing only the new turn keeps the earlier correction
            tail = [next_answer] + self.end + [13]
            third = MirrorReplay()
            self.assertEqual(third.prepare(self.tok, history + tail, [], second, 100), actual + tail)
            self.assertIsNone(third.correction)

    def test_rejects_changed_history_partial_generations_and_literal_controls(self):
        first = MirrorReplay()
        first.prepare(self.tok, self.prompt, [], None, 100)
        self.assertFalse(first.capture(self.prompt + [1], self.end))
        self.assertFalse(first.capture(self.prompt, [97, 98]))
        self.assertFalse(first.capture(self.prompt, [qwen.EOS_IDS[1]]))
        self.assertTrue(first.capture(self.prompt, [qwen.THINK_END_ID, 97, 98] + self.end))
        first.finish("", "ab", [], False)
        for prefix in ([8, 7, qwen.THINK_END_ID, 256], [8, 9, qwen.THINK_END_ID, 97, 99],
                       [8, 9, qwen.THINK_END_ID, 255], self.prompt + list(b"</think>ab")):
            history = prefix + self.end + [20]
            self.assertIs(MirrorReplay().prepare(self.tok, history, [], first, 100), history)

    def test_only_the_emitted_call_and_trailing_text_can_be_reordered(self):
        first = MirrorReplay()
        first.prepare(self.tok, self.prompt, [], None, 100)
        thought = [82, qwen.THINK_END_ID]
        call = [qwen.TOOL_CALL_ID, 70, qwen.TOOL_CALL_END_ID]
        tail = [qwen.TOOL_CALL_ID, 88, qwen.TOOL_CALL_END_ID]
        generated = thought + call + tail + self.end
        first.capture(self.prompt, generated)
        text = "<tool_call>X</tool_call>"
        first.finish("R", text, [ToolCall("F", {"n": 1}, id="c")], False)
        items = [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "R"}]},
                 {"type": "message", "role": "assistant", "content": text},
                 {"type": "function_call", "call_id": "c", "name": "F", "arguments": '{"n":1}'},
                 {"type": "function_call_output", "call_id": "c", "output": "ok"}]
        history = self.prompt + thought + tail + call + self.end + [42]
        second = MirrorReplay()
        actual = second.prepare(self.tok, history, items, first, 100)
        self.assertEqual(actual, self.prompt + generated + [42])
        self.assertEqual(second.correction, "tool_order")
        second.capture(actual, [33] + self.end)
        second.finish("", "!", [], False)
        later = history + [33] + self.end + [20]
        for i, edit in [(0, {"content": []}), (1, {"content": "X"}), (2, {"name": "G"}),
                        (2, {"arguments": '{"n":true}'}), (2, {"call_id": "d"}), (3, {"call_id": "d"})]:
            changed = items.copy()
            changed[i] = {**items[i], **edit}
            self.assertIs(MirrorReplay().prepare(self.tok, history, changed, first, 100), history)
            self.assertIs(MirrorReplay().prepare(self.tok, later, changed, second, 100), later)


class FakeEngine:
    """The part of StrataEngine the SplitEngine uses.  `session` is the token list its session holds (a file is a json-free
    list in a dict keyed by path, shared between the two fakes)."""
    files = {}

    def __init__(self, name, tokens_per_answer=3):
        self.name, self.up, self.max_context, self.info, self.last = name, True, 4096, {}, {}
        self.session, self.log, self.progress, self.prefill_tok_s_mean = [], [], None, None
        self.answer = tokens_per_answer
        self.fail_save = self.fail_restore = self.fail_prefill = None
        self.unloaded = False

    def alive(self):
        return self.up

    def restart(self, tries=3):
        self.up = True

    def exit_code(self):
        return None

    def death_note(self):
        return ""

    def unload(self):
        self.up = False

    def close(self):
        self.up = False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False, pipeline=None):
        if not self.up:
            raise EngineDied("down")
        if prefill_only:
            if self.fail_prefill:
                raise self.fail_prefill
            have = common_prefix(self.session, ids[:-1])
            self.log.append(("prefill", len(ids)))
            self.session = list(ids[:-1])
            self.last = {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 1000.0, "decode_ms": 0.0,
                         "finish": "length", "reused": have, "prompt_read": len(ids) - have}
            if pipeline:
                self.last.update(finish="prefill", prompt_read=len(ids) - 1)
            yield None
            return
        have = common_prefix(self.session, ids[:-1])
        out = [100 + i for i in range(min(max_new, self.answer))]
        self.log.append(("generate", len(ids), have))
        self.session = list(ids) + out[:-1]
        self.last = {"generated": len(out), "prompt_tokens": len(ids), "prompt_ms": 50.0, "decode_ms": 200.0,
                     "finish": "length", "reused": have, "prompt_read": len(ids) - have}
        for t in out:
            yield t

    def session_file(self, action, path):
        if action == "save":
            if self.fail_save:
                raise self.fail_save
            FakeEngine.files[path] = list(self.session)
            with open(path, "wb") as f:
                f.write(b"x" * 1000)
            return {"tokens": len(self.session), "bytes": 1000, "ms": 12.0}
        if self.fail_restore:
            raise self.fail_restore
        self.session = list(FakeEngine.files[path])
        return {"tokens": len(self.session), "bytes": 1000, "ms": 7.0}


class Handover(unittest.TestCase):
    def setUp(self):
        FakeEngine.files = {}
        self.dir = tempfile.mkdtemp(prefix="split-test-")
        self.p, self.d = FakeEngine("p"), FakeEngine("d")
        self.said = []
        self.e = SplitEngine(self.p, self.d, min_tokens=100, work_dir=self.dir, say=self.said.append)
        self.cancel = threading.Event()

    def run_one(self, ids, max_new=5):
        return [t for t in self.e.generate(ids, max_new, {}, self.cancel) if t is not None]

    def test_a_long_prompt_is_handed_over(self):
        ids = list(range(500))
        out = self.run_one(ids)
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(self.p.log, [("prefill", 500)])
        self.assertEqual(self.d.log, [("generate", 500, 499)])         # the decode engine read one token itself
        self.assertEqual(self.e.stats["handed_over"], 1)
        self.assertEqual(os.listdir(self.dir), [])                      # the session file is gone
        last = self.e.last
        self.assertEqual(last["reused"], 0)
        self.assertEqual(last["prompt_read"], 500)                     # 499 read by the prefill engine, 1 by the decode one... 500
        self.assertGreaterEqual(last["prompt_ms"], 12.0 + 7.0 + 50.0)                  # the file steps and the decode engine's start
        self.assertLess(last["prompt_ms"], 12.0 + 7.0 + 50.0 + 1000.0)
        self.assertEqual(last["split_bytes"], 1000)

    def test_closing_on_eos_preserves_the_prefix_and_handover_stats(self):
        ids = list(range(500))

        def decode(*args):
            try:
                yield 100
            finally:
                self.d.last = {"finish": "stop", "generated": 1, "prompt_read": 1}

        self.d.generate = decode
        stream = self.e.generate(ids, 5, {}, self.cancel)
        self.assertEqual(next(t for t in stream if t is not None), 100)
        stream.close()
        self.assertEqual(self.e.held, ids + [100])
        self.assertFalse(self.e.wants_handover(ids + [100, 101, 102])[0])
        self.assertEqual(self.d.last["split_bytes"], 1000)

    def test_cancel_after_save_cleans_up_the_dflash2_file(self):
        save = self.p.session_file

        def cancel_after_save(action, path):
            result = save(action, path)
            with open(path + ".df2", "wb") as f:
                f.write(b"ring")
            self.cancel.set()
            return result

        self.p.session_file = cancel_after_save
        self.assertEqual(self.run_one(list(range(500))), [])
        self.assertEqual(self.d.session, [])
        self.assertEqual(os.listdir(self.dir), [])

    def test_pipeline_drains_both_engines_and_keeps_the_live_suffix(self):
        self.e.pipeline = (16, 256)
        started = threading.Barrier(2, timeout=2)
        generate = self.p.generate
        decode = self.d.generate

        def producer(*args, **kw):
            started.wait()
            path = os.path.join(self.dir, "pipe-1", "prefix.session")
            with open(path, "wb") as f:
                f.write(b"prefix")
            yield from generate(*args, **kw)

        def consumer(*args, **kw):
            if kw.get("pipeline"):
                started.wait()
            yield from decode(*args, **kw)

        self.p.generate, self.d.generate = producer, consumer
        ids = list(range(600))
        out = self.run_one(ids)
        self.assertEqual(self.d.log, [("prefill", 600), ("generate", 600, 599)])
        self.assertEqual(self.e.last["prompt_read"], 600)
        self.assertEqual(self.e.last["split_state_bytes"], 6)
        self.assertEqual(os.listdir(self.dir), [])
        self.run_one(ids + out + list(range(321)))
        self.assertEqual(len(self.p.log), 1)

    def enable_mirror(self):
        self.e = SplitEngine(self.p, self.d, min_tokens=256, work_dir=self.dir, say=self.said.append,
                             pipeline=(16, 256), mirror_min_tokens=32)
        self.addCleanup(self.e.close)
        generate = self.p.generate

        def producer(*args, **kw):
            if kw.get("pipeline"):
                seq = kw["pipeline"][0]
                with open(os.path.join(self.dir, f"pipe-{seq}", "prefix.session"), "wb") as f:
                    f.write(b"prefix")
            yield from generate(*args, **kw)

        self.p.generate = producer
        save = self.d.session_file

        def session(action, path):
            if action == "save":
                with open(path + ".df2", "wb") as f:
                    f.write(b"ring")
            return save(action, path)

        self.d.session_file = session

    def test_mirror_pipeline_then_committed_tail_and_short_turn(self):
        self.enable_mirror()
        prompt = list(range(600))
        answer = self.run_one(prompt)
        self.e._join_mirror()
        self.assertEqual(self.e.last["split_pipeline_layers"], 16)
        self.assertEqual(self.e.held, prompt + answer[:-1])
        self.assertEqual(self.p.session, self.d.session)
        follow = prompt + answer + list(range(32))
        answer = self.run_one(follow)
        self.e._join_mirror()
        self.assertEqual(self.e.last["split_prefill_read"], 32)
        self.assertEqual(self.e.last["split_mirror_base"], 602)
        self.assertEqual(self.e.stats["mirror_last"]["base"], len(follow) - 1)
        self.assertEqual(self.d.log[-1], ("generate", len(follow), len(follow) - 1))
        self.assertEqual(self.p.session, self.d.session)
        self.run_one(follow + answer + [1, 2])
        self.e._join_mirror()
        self.assertEqual(len(self.p.log), 2)
        self.assertEqual(self.p.session, self.d.session)
        self.assertEqual(self.e.stats["mirrors"], 3)
        self.assertEqual(os.listdir(self.dir), [])

    def test_mirror_rejects_edited_tokens_and_rebuilds_after_failed_delta(self):
        self.enable_mirror()
        prompt = list(range(600))
        answer = self.run_one(prompt)
        self.e._join_mirror()
        self.d.fail_restore = SessionRefused("invalid", "stale parent", False)
        follow = prompt + answer + list(range(40))
        self.run_one(follow)
        self.e._join_mirror()
        self.assertEqual(self.e.stats["fallbacks"], 1)
        self.assertEqual(self.e.stats["mirror_last"]["base"], 0)
        self.assertEqual(self.p.session, self.d.session)
        self.d.fail_restore = None
        self.run_one(follow[:-2] + list(range(48)))
        self.e._join_mirror()
        self.assertEqual(self.e.stats["continuations"], 0)
        self.assertEqual(self.e.stats["mirror_last"]["base"], 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_cancelled_summary_restores_both_cards_and_replay_before_continuation(self):
        self.enable_mirror()
        prompt = list(range(900))
        answer = self.run_one(prompt)
        self.e._join_mirror()
        committed = self.e.held
        replay = self.e.replay = MirrorReplay()
        self.cancel._strata_purpose = "compaction"
        stream = self.e.generate(prompt[:550] + [321], 3, {}, self.cancel)
        self.assertIsNone(next(stream))  # pipeline has overwritten the old prompt
        self.cancel.set()
        stream.close()
        self.e._join_mirror()
        self.assertEqual(self.e.stats["compaction_restores"], 1)
        self.assertEqual(self.p.session, committed)
        self.assertEqual(self.d.session, committed)
        self.assertIs(self.e.replay, replay)
        self.cancel = threading.Event()
        self.run_one(prompt + answer + list(range(40)))
        self.e._join_mirror()
        self.assertEqual(self.e.last["split_mirror_base"], len(committed))
        self.assertEqual(os.listdir(self.dir), [])

    def test_completed_summary_drops_backup_and_warms_only_rebuilt_prefix(self):
        self.enable_mirror()
        self.run_one(list(range(900)))
        self.cancel._strata_purpose = "compaction"
        generate = self.d.generate

        def done(*args, **kwargs):
            yield from generate(*args, **kwargs)
            self.d.last["finish"] = "stop"

        self.d.generate = done
        self.run_one(list(range(550)) + [321])
        self.assertEqual(self.e.stats["compaction_saves"], 1)
        self.assertEqual(self.e.stats["compaction_restores"], 0)
        self.assertEqual(self.e.mirrored, 0)
        self.assertEqual(os.listdir(self.dir), [])
        self.cancel._strata_purpose = "decision-warmup"
        prefix = list(range(400, 970))
        self.run_one(prefix, max_new=1)
        self.e._join_mirror()
        self.assertEqual(self.e.stats["warmups"], 1)
        self.assertEqual(self.e.held, prefix)
        self.assertEqual(self.p.session, self.d.session)
        self.assertEqual(os.listdir(self.dir), [])

    def test_truncated_summary_restores_the_committed_mirror(self):
        self.enable_mirror()
        self.run_one(list(range(900)))
        self.e._join_mirror()
        committed = self.e.held
        self.cancel._strata_purpose = "compaction"
        self.run_one(list(range(550)), max_new=1)
        self.e._join_mirror()
        self.assertEqual(self.e.stats["compaction_restores"], 1)
        self.assertEqual(self.p.session, committed)
        self.assertEqual(self.d.session, committed)
        self.assertEqual(os.listdir(self.dir), [])

    def test_warmed_prefix_continues_once_on_decode_then_resumes_mirror_handover(self):
        self.enable_mirror()
        self.cancel._strata_purpose = "decision-warmup"
        prefix = list(range(600))
        self.run_one(prefix, max_new=1)
        self.cancel = threading.Event()
        follow = prefix + list(range(891))
        answer = self.run_one(follow)
        self.e._join_mirror()
        self.assertEqual(self.e.last["reused"], len(prefix))
        self.assertNotIn("split_prefill_read", self.e.last)
        self.assertEqual(self.e.last["prompt_read"], 891)
        self.assertEqual(self.d.log[-1], ("generate", len(follow), len(prefix)))
        self.assertEqual(self.d.session, follow + answer[:-1])
        self.assertEqual(self.p.session, self.d.session)
        self.run_one(follow + answer + list(range(890)))
        self.e._join_mirror()
        self.assertEqual(self.e.last["split_prefill_read"], 890)
        self.assertEqual(self.p.session, self.d.session)

    def test_failed_summary_restore_discards_stale_state(self):
        self.enable_mirror()
        self.run_one(list(range(900)))
        self.cancel._strata_purpose = "compaction"
        stream = self.e.generate(list(range(550)), 3, {}, self.cancel)
        next(t for t in stream if t is not None)
        self.d.fail_restore = SessionRefused("invalid", "broken checkpoint", False)
        self.cancel.set()
        stream.close()
        self.assertEqual(self.e.stats["compaction_failures"], 1)
        self.assertEqual(self.e.held, [])
        self.assertIsNone(self.e.replay)
        self.assertEqual(self.e.mirrored, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_corrected_ids_resume_the_committed_mirror_and_cancel_drops_replay(self):
        self.enable_mirror()
        original = self.d.generate

        def decode(ids, *args, **kwargs):
            list(original(ids, *args, **kwargs))
            self.d.session = ids + [97, 98]
            yield from [97, 98, qwen.EOS_IDS[0]]

        self.d.generate = decode
        prompt = [10, 11]
        first = self.cancel._strata_replay = MirrorReplay()
        first.prepare(ReplayTokenizer, prompt, [], None, 100)
        self.run_one(prompt)
        first.finish("", "ab", [], False)
        second = self.cancel._strata_replay = MirrorReplay()
        history = prompt + [256, qwen.EOS_IDS[0]] + list(range(32))
        ids = second.prepare(ReplayTokenizer, history, [], self.e.replay, 100)
        self.run_one(ids)
        self.assertEqual(self.e.last["split_mirror_base"], 4)
        self.assertEqual(self.e.last["split_prefill_read"], 32)
        self.assertEqual(self.d.log[-1], ("generate", len(ids), len(ids) - 1))
        stream = self.e.generate(ids, 3, {}, self.cancel)
        next(stream)
        self.cancel.set()
        stream.close()
        self.assertIsNone(self.e.replay)

    def test_mirror_does_not_block_response_and_drains_before_next_request(self):
        self.enable_mirror()
        started, release = threading.Event(), threading.Event()
        session = self.p.session_file

        def delayed_restore(action, path):
            if action == "restore":
                started.set()
                if not release.wait(3):
                    raise ValueError("mirror timed out")
            return session(action, path)

        self.p.session_file = delayed_restore
        prompt = list(range(600))
        answer = self.run_one(prompt)
        self.assertTrue(started.wait(1))
        self.assertTrue(self.e.split_view()["mirror_busy"])
        original = sp.HEARTBEAT_S
        sp.HEARTBEAT_S = 0.01
        try:
            second = self.e.generate(prompt + answer + [7], 3, {}, self.cancel)
            self.assertIsNone(next(second))
            self.assertEqual(len(self.d.log), 2)
        finally:
            release.set()
            sp.HEARTBEAT_S = original
        self.assertEqual(list(second), answer)
        self.e._join_mirror()
        self.assertEqual(self.p.session, self.d.session)
        self.assertEqual(os.listdir(self.dir), [])

    def test_mirror_failure_and_cancel_do_not_leave_a_usable_base(self):
        self.enable_mirror()
        self.p.fail_restore = SessionRefused("invalid", "broken ring", False)
        self.assertEqual(self.run_one(list(range(600))), [100, 101, 102])
        self.e._join_mirror()
        self.assertEqual(self.e.mirrored, 0)
        self.assertEqual(self.e.stats["mirror_failures"], 1)
        self.p.fail_restore = None
        self.run_one(list(range(20)))
        self.e._join_mirror()
        self.assertGreater(self.e.mirrored, 0)
        stream = self.e.generate(self.e.held + [0], 3, {}, self.cancel)
        next(stream)
        self.cancel.set()
        stream.close()
        self.assertEqual(self.e.mirrored, 0)
        self.assertIsNone(self.e.mirror_thread)
        self.assertEqual(os.listdir(self.dir), [])

    def test_pipeline_close_drains_both_stages_and_removes_the_attempt(self):
        self.e.pipeline = (16, 256)
        ready = threading.Event()
        stopped = threading.Event()

        def waiting(ids, max_new, sampling, cancel, **kw):
            ready.set()
            try:
                while not cancel.is_set():
                    stopped.wait(0.01)
                    yield None
            finally:
                stopped.set()

        self.p.generate = waiting
        gen = self.e.generate(list(range(600)), 2, {}, self.cancel)
        self.assertIsNone(next(gen))
        self.assertTrue(ready.wait(2))
        gen.close()
        self.assertTrue(stopped.is_set())
        self.assertFalse(self.cancel.is_set())
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(self.e.held, [])
        self.assertEqual(self.e.stats["handed_over"], 0)

    def test_pipeline_refusal_cleans_up_and_retries_on_decode(self):
        self.e.pipeline = (16, 256)
        self.d.fail_prefill = ValueError("bad state")
        self.assertEqual(self.run_one(list(range(600))), [100, 101, 102])
        self.assertEqual(self.e.stats["fallbacks"], 1)
        self.assertEqual(self.d.log, [("generate", 600, 0)])
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_short_prompt_stays_on_the_decode_engine(self):
        self.run_one(list(range(50)))
        self.assertEqual(self.p.log, [])
        self.assertEqual(self.e.stats["short"], 1)

    def test_the_next_turn_is_not_handed_over_when_the_decode_engine_holds_it(self):
        ids = list(range(500))
        out = self.run_one(ids)
        turn2 = ids + out + list(range(7000, 7040))                      # the answer and a short question
        self.run_one(turn2)
        self.assertEqual(len(self.p.log), 1)                            # only the first turn went through the prefill engine
        self.assertEqual(self.d.log[-1][0], "generate")
        self.assertGreater(self.d.log[-1][2], 490)                      # and the decode engine continued its own session

    def test_a_big_new_part_is_handed_over_again(self):
        ids = list(range(500))
        out = self.run_one(ids)
        self.run_one(ids + out + list(range(9000, 9400)))
        self.assertEqual(len(self.p.log), 2)

    def test_compaction_rewinds_before_the_restored_checkpoint(self):
        ids = list(range(500))
        self.run_one(ids)
        summary = ids[:300] + [9001, 9002]
        self.run_one(summary)
        self.assertEqual(self.p.log, [("prefill", 500), ("prefill", 302)])
        self.assertEqual(self.d.log[-1], ("generate", 302, 301))

    def test_small_edits_and_short_summaries_stay_on_decode(self):
        ids = list(range(500))
        self.run_one(ids)
        self.run_one(ids[:470] + [9001, 9002])
        self.run_one(ids[:50] + [9003])
        self.assertEqual(self.p.log, [("prefill", 500)])

    def test_pictures_go_to_the_decode_engine(self):
        list(self.e.generate(list(range(500)), 3, {}, self.cancel, embeddings="/tmp/x"))
        self.assertEqual(self.p.log, [])

    def test_a_dead_prefill_engine_is_not_an_error(self):
        self.p.up = False
        self.e.heal = lambda: None
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(self.d.log, [("generate", 500, 0)])            # the decode engine read all of it

    def test_a_prefill_engine_that_dies_midway_falls_back(self):
        self.p.fail_prefill = EngineDied("gone")
        self.e.heal = lambda: None
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(self.d.log, [("generate", 500, 0)])
        self.assertTrue(any("failed" in s for s in self.said))

    def test_a_refused_file_falls_back(self):
        for which in ("fail_save", "fail_restore"):
            FakeEngine.files = {}
            self.p.session, self.d.session = [], []
            setattr(self.p if which == "fail_save" else self.d, which, SessionRefused("invalid", "other model", False))
            self.d.log.clear()
            ids = list(range(500)) if which == "fail_save" else list(range(1000, 1500))
            out = self.run_one(ids)
            self.assertEqual(out, [100, 101, 102])
            self.assertEqual(self.d.log, [("generate", 500, 0)], which)
            setattr(self.p if which == "fail_save" else self.d, which, None)
        self.assertEqual(self.e.stats["fallbacks"], 2)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_decode_engine_that_dies_in_the_restore_is_an_error(self):
        def boom(*a):
            self.d.up = False
            raise EngineDied("transfer failed")
        self.d.fail_restore = None
        orig = self.d.session_file
        self.d.session_file = lambda action, path: boom() if action == "restore" else orig(action, path)
        with self.assertRaises(EngineDied):
            self.run_one(list(range(500)))
        self.assertEqual(os.listdir(self.dir), [])

    def test_cancel_during_the_prefill_ends_quietly(self):
        self.cancel.set()
        orig = self.p.generate

        def gen(*a, **k):
            for t in orig(*a, **k):
                yield t
        self.p.generate = gen
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [])
        self.assertEqual(self.d.log, [])
        self.assertEqual(self.e.held, [])

    def test_attributes_come_from_the_decode_engine(self):
        self.assertEqual(self.e.max_context, 4096)
        self.assertEqual(self.e.batch, 0)
        self.assertFalse(hasattr(self.e, "session_file"))
        self.assertTrue(self.e.alive())
        self.d.up = False
        self.assertFalse(self.e.alive())
        self.assertTrue(self.e.info["split_serve"])
        self.e.silence_s = 5
        self.assertEqual((self.p.silence_s, self.d.silence_s), (5, 5))

    def test_close_removes_the_work_dir(self):
        self.e.close()
        self.assertFalse(os.path.exists(self.dir))
        self.assertFalse(self.p.up or self.d.up)

    def test_reused_comes_from_the_side_serving_the_request(self):
        self.p.reused, self.d.reused = 400, 7
        self.e.__dict__["cur"] = self.p
        self.assertEqual(self.e.reused, 400)                        # the prompt is read on the prefill card
        self.e.__dict__["cur"] = self.d
        self.assertEqual(self.e.reused, 7)                          # on the decode side: that engine's count


if __name__ == "__main__":
    unittest.main()

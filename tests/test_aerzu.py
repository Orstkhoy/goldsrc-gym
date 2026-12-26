"""The learning bot with a language model inside, tested with a stand-in engine and a stand-in language model."""

from __future__ import annotations

from collections.abc import Callable
from email.message import EmailMessage
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import random
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import time
from typing import Any
import unittest

import numpy as np

from goldsrc_gym import EngineWorkerConfig
from goldsrc_gym.agents import is_torch_available, letters, talk
from goldsrc_gym.agents.inner_life import DECISION_S, PATIENCE_S, STICK_S, InnerLife
from goldsrc_gym.agents.mail import MailSettings
from goldsrc_gym.agents.mind import SELF, Mind, MindError, MindServer
from goldsrc_gym.envs.aerzu_file import Bed, last_state, write_state
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.map_things import Thing, read_things
from goldsrc_gym.envs.senses import Senses
from goldsrc_gym.panel import PanelServer, RunWatcher
from goldsrc_gym.types import LocomotionFlags
from test_campaign_env import FLAT_WORLD

STATE = 24  # numbers in the inner state of the stand-in model
DOOR = Thing("door_1", "door", (300.0, -40.0, -36.0), (316.0, 40.0, 60.0))


class FakeModel:
    """Answers like a llama.cpp server. `answer` decides what it says."""

    def __init__(self, answer: Callable[[str, str], str]) -> None:
        self.heard: list[tuple[str, str]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.headers.get("Authorization") != "Bearer secret":
                    self.send_response(401)
                    self.end_headers()
                    return
                if self.path == "/embedding":
                    out: Any = [{"index": i, "embedding": [[len(t) % 7 + 1.0] * STATE]} for i, t in enumerate(body["content"])][::-1]
                else:
                    system, user = (m["content"] for m in body["messages"])
                    fake.heard.append((system, user))
                    out = {"choices": [{"message": {"content": answer(system, user)}}]}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.mind = Mind(self.url, api_key="secret", timeout_s=5.0)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def look(x: float = 0.0, y: float = 0.0, yaw: float = 0.0, *, wall: float = 2000.0, flags: int = int(LocomotionFlags.ON_GROUND)) -> Any:
    return SimpleNamespace(
        origin_g=np.array([x, y, 0.0]), velocity_g=np.zeros(3), view_angles_deg=np.array([yaw, 0.0]), locomotion_flags=flags, health=80,
        ray_depth_q16=np.full((36, 64), round(wall / 4096.0 * 65535.0), np.uint16), ray_mat_entity=np.ones((36, 64), np.uint8),
    )  # fmt: skip


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def model(self, answer: Callable[[str, str], str]) -> FakeModel:
        fake = FakeModel(answer)
        self.addCleanup(fake.close)
        return fake


class TestWhatHeSees(Folder):
    def test_names_and_places_come_from_the_map_file(self) -> None:
        text = b'{"classname" "worldspawn"}{"classname" "func_door" "model" "*1" "origin" "10 0 0"}{"classname" "func_wall" "model" "*1"}'
        models = struct.pack("<9f", *[0.0] * 9) + bytes(28) + struct.pack("<9f", 1, 2, 3, 5, 6, 7, 0, 0, 0) + bytes(28)
        head = [(0, 0)] * 15
        head[0], head[14] = (124, len(text)), (124 + len(text), len(models))
        (self.dir / "a.bsp").write_bytes(struct.pack("<i", 30) + b"".join(struct.pack("<ii", *h) for h in head) + text + models)
        self.assertEqual(read_things(self.dir / "a.bsp"), [Thing("door_1", "door", (11.0, 2.0, 3.0), (15.0, 6.0, 7.0))])
        (self.dir / "b.bsp").write_bytes(b"broken")
        self.assertEqual((read_things(self.dir / "b.bsp"), read_things(self.dir / "c.bsp")), ([], []))

    def test_he_never_sees_through_walls_and_remembers_what_he_saw(self) -> None:
        senses = Senses(lambda _stem: [DOOR])

        def doors(obs: Any) -> list[bool]:
            return [o.seen_now for o in senses.look(obs, "c1a0", lambda *_: False) if o.word == "door"]

        self.assertEqual(doors(look(wall=150.0)), [], "a wall is in between")
        self.assertEqual(doors(look(yaw=180.0)), [], "it is behind him")
        self.assertEqual(doors(look()), [True])
        self.assertEqual(doors(look(yaw=180.0)), [False], "now he knows it, but does not see it")
        senses.new_life()
        self.assertEqual(doors(look(yaw=180.0)), [])

    def test_directions_and_unexplored_ways(self) -> None:
        senses = Senses(lambda _stem: [DOOR])
        options = {o.id: o for o in senses.look(look(yaw=30.0), "c1a0", lambda x, _y, _z: x > 0)}
        self.assertAlmostEqual(options["door_1"].angle, -30.0, places=3)
        self.assertEqual(options["door_1"].where, "ahead on the right")
        self.assertEqual(options["way_ahead"].note, "I know this way.")
        self.assertNotIn("way_ahead", [o.id for o in senses.look(look(wall=60.0), "c1a0", lambda *_: False)], "a wall is no way")


class TestInnerLife(unittest.TestCase):
    def setUp(self) -> None:
        self.life = InnerLife(lambda _stem: [DOOR])
        self.life.wake_up("c1a0")

    def notice(self, x: float = 0.0, *, use: bool = False, stem: str = "c1a0") -> None:
        self.life.notice(look(x), stem, {("c1a0", 0, 0, 0): 1}, pressed_use=use)

    def test_a_wish_ends_when_it_is_fulfilled(self) -> None:
        self.notice()
        self.assertFalse(self.life.want("door_9"), "there is no such thing")
        self.assertTrue(self.life.want("door_1"))
        self.assertFalse(self.life.want("door_1"), "not a new wish")
        self.notice(100.0, use=True)
        self.assertIsNotNone(self.life.wish, "pressing use far away does nothing")
        self.notice(260.0)
        self.assertIsNotNone(self.life.wish, "a door also has to be used")
        self.notice(260.0, use=True)
        self.assertIsNone(self.life.wish)
        self.assertEqual((self.life.counts["reached"], self.life.counts["gave_up"]), (1, 0))
        self.assertIn("I pressed use on door_1.", self.life.situation(look(260.0))[0])

    def test_he_does_not_change_his_mind_all_the_time(self) -> None:
        self.notice()
        self.assertTrue(self.life.want("way_back"))
        self.assertFalse(self.life.want("door_1"))
        self.assertEqual(self.life.counts["wishes"], 0, "a direction is no goal")
        for _ in range(int(STICK_S / DECISION_S) + 2):
            self.notice()
        self.assertTrue(self.life.want("door_1"))
        self.assertEqual(self.life.counts["wishes"], 1)

    def test_he_gives_up_after_a_while_and_forgets_wishes_on_a_new_map(self) -> None:
        self.notice()
        self.life.want("door_1")
        for _ in range(int(PATIENCE_S / DECISION_S) + 2):
            self.notice()
        self.assertIsNone(self.life.wish)
        self.assertEqual(self.life.counts["gave_up"], 1)
        self.life.want("door_1")
        self.notice(stem="c1a1")
        self.assertIsNone(self.life.wish)
        self.assertIn("I came to c1a1.", self.life.senses.events)


class TestMind(Folder):
    def test_only_a_model_on_this_computer_is_allowed(self) -> None:
        for url in ("http://example.com:80", "https://127.0.0.1:1", "http://192.168.1.5:8080", "http://127.0.0.1.example.com"):
            with self.assertRaises(ValueError):
                Mind(url)

    def test_what_a_model_says_is_only_text(self) -> None:
        answers = iter(['Sure! {"thought": "A  door!", "want": "door_1"}', '{"thought": "x", "want": "rm -rf"}', "no json", "[1]", '{"thought": 5}'])
        mind = self.model(lambda _s, _u: next(answers)).mind
        got = [(t.text, t.want) for t in (mind.think("I see a door", {"door_1"}) for _ in range(5))]
        self.assertEqual(got, [("A door!", "door_1"), ("x", ""), ("", ""), ("", ""), ("5", "")])

    def test_inner_states_keep_their_order_and_need_the_key(self) -> None:
        fake = self.model(lambda _s, _u: "")
        self.assertEqual(fake.mind.feel(["a", "abc"])[:, 0].tolist(), [2.0, 4.0])
        with self.assertRaises(MindError):
            Mind(fake.url, api_key="wrong").feel(["a"])

    def test_a_running_model_is_shared_and_not_stopped(self) -> None:
        fake, model = self.model(lambda _s, _u: ""), self.dir / "model.gguf"
        model.write_bytes(b"")
        note = {"url": fake.url, "key": "secret", "model": str(model.resolve())}
        (self.dir / "mind.json").write_text(json.dumps(note), encoding="utf-8")
        server = MindServer(model, folder=self.dir, program="there-is-no-such-program")
        self.assertEqual(server.wait().url, fake.url)
        server.close()
        self.assertEqual(len(fake.mind.feel(["still there"])), 1)
        self.assertTrue((self.dir / "mind.json").is_file())
        # Another model or a wrong key means that he needs his own
        for change in ({"key": "wrong"}, {"model": "other"}):
            (self.dir / "mind.json").write_text(json.dumps(note | change), encoding="utf-8")
            with self.assertRaisesRegex(MindError, "missing"):
                MindServer(model, folder=self.dir, program="there-is-no-such-program")


class TestLetters(Folder):
    FACTS = "I found 205 places. I thought 141 times."

    def test_invented_numbers_are_found_also_as_words(self) -> None:
        self.assertEqual(letters.invented_numbers("I found 205 places and thought one hundred and forty-one times", self.FACTS), set())
        self.assertEqual(letters.invented_numbers("I found twenty places, 300 doors and one crate", self.FACTS), {20, 300})

    def test_a_letter_is_cleaned_and_signed_once(self) -> None:
        said = "Subject: Subject: My day \u2014 so far\nHi,\n\nI found 205 places \u2013 great! I died 77 times. See https://example.com/x now, that was a long day with many doors.\n\nYour friend,\nAerzu"
        subject, body = letters.write_letter(self.model(lambda _s, _u: said).mind, self.FACTS)
        self.assertEqual(subject, "My day, so far")
        self.assertEqual(body, "Hi,\n\nI found 205 places, great! See now, that was a long day with many doors.")
        mail: EmailMessage = letters.letter_mail(MailSettings("me@example.com"), subject, body, "205 places")
        self.assertEqual(mail["To"], "me@example.com")
        text = mail.get_content()
        self.assertEqual(text.count(letters.NAME), 1)
        self.assertIn("P.S. My program measured this:\n205 places", text)

    def test_a_subject_is_not_used_twice(self) -> None:
        body = "Hi,\nI walked through a very long corridor and wondered about all the doors in it."
        subjects = iter(["Doors", "Doors", "Corridors"])
        fake = self.model(lambda _s, _u: f"Subject: {next(subjects)}\n{body}")
        self.assertEqual(letters.write_letter(fake.mind, self.FACTS, used=["doors"])[0], "Corridors")
        self.assertIn("find another one: doors", fake.heard[0][1])

    def test_he_can_have_nothing_to_say(self) -> None:
        with self.assertRaises(MindError):
            letters.write_letter(self.model(lambda _s, _u: "Subject: 99 bugs\nI found 99 bugs.").mind, self.FACTS)


class TestTalk(unittest.TestCase):
    def test_he_knows_when_a_letter_is_wanted(self) -> None:
        for text in ("Send me an email", "please write me a letter about doors", "email me!", "can you send me an email?", "Schick mir eine Mail"):
            self.assertTrue(talk.asks_for_letter(text), text)
        for text in ("Can you send emails?", "do you write letters", "did you send me an email?", "don't send me an email", "stop, no more mails", "I got your mail", "who are you?"):
            self.assertFalse(talk.asks_for_letter(text), text)


class TestPanelTab(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.bed = Bed(self.dir / "live.json")

    def serve(self, key: str | None = None) -> Callable[..., tuple[int, Any]]:
        server = PanelServer(RunWatcher(self.dir, Atlas(self.dir / "maps")), port=0, key=key)
        server.bed = self.bed
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def ask(method: str, path: str, body: str = "") -> tuple[int, Any]:
            c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            headers = {"X-GoldSrc-Panel": "1"} | ({"Cookie": f"gsr_panel={key}"} if key else {})
            c.request(method, path, body.encode() if body else None, headers)
            r = c.getresponse()
            data = r.read()
            c.close()
            return r.status, json.loads(data) if r.headers["Content-Type"].startswith("application/json") else data

        return ask

    def test_it_shows_him_only_while_he_is_awake(self) -> None:
        ask = self.serve()
        self.assertEqual(ask("GET", "/api/aerzu")[1], {"active": False, "waking": False, "can_wake": False, "lesson": None, "phone": False})
        write_state(self.bed.live, {"status": "awake", "map": "c1a0"})
        state = ask("GET", "/api/aerzu")[1]
        self.assertEqual((state["active"], state["map"]), (True, "c1a0"))
        write_state(self.bed.live, {"status": "asleep"})
        self.assertFalse(ask("GET", "/api/aerzu")[1]["active"])
        self.assertIn(b"/api/aerzu", ask("GET", "/aerzu.js")[1])

    def test_the_button_starts_him_the_way_he_was_started_before(self) -> None:
        ask = self.serve()
        self.assertEqual(ask("POST", "/api/aerzu/wake")[0], 409, "nobody has ever started him")
        self.bed.remember(["--help"])  # ends at once, and starts no engine
        self.assertEqual(ask("POST", "/api/aerzu/wake")[0], 200)
        assert self.bed._process is not None
        self.assertEqual(self.bed._process.args[-2:], ["aerzu", "--help"])  # type: ignore[index]
        self.assertEqual(self.bed._process.wait(60), 0)

    def test_sleep_rings_once(self) -> None:
        ask = self.serve()
        self.assertEqual(ask("POST", "/api/aerzu/sleep")[0], 409, "he already sleeps")
        write_state(self.bed.live, {"status": "awake"})
        self.assertEqual(ask("POST", "/api/aerzu/sleep")[0], 200)
        self.assertEqual([self.bed.bell_rings(), self.bed.bell_rings()], [True, False])

    def test_he_hears_everything_once_and_only_while_awake(self) -> None:
        ask = self.serve(key="k" * 20)  # also from a phone
        self.assertEqual(ask("POST", "/api/aerzu/say", "Hello?")[0], 409)
        write_state(self.bed.live, {"status": "awake"})
        self.assertEqual([ask("POST", "/api/aerzu/say", t)[0] for t in ("Who are\nyou?", "  ", "x" * 5000, "Wer bist du, \u00c4rzu?")], [200, 409, 409, 200])
        self.assertEqual(self.bed.listen(), ["Who are you?", "Wer bist du, \u00c4rzu?"])
        self.assertEqual(self.bed.listen(), [])

    def test_a_phone_can_look_but_not_wake_him(self) -> None:
        ask = self.serve(key="k" * 20)
        self.bed.remember(["--help"])
        self.assertTrue(ask("GET", "/api/aerzu")[1]["phone"])
        for what in ("wake", "sleep"):
            self.assertEqual(ask("POST", f"/api/aerzu/{what}")[0], 403)
        self.assertIsNone(self.bed._process)


@unittest.skipUnless(is_torch_available(), "needs PyTorch")
class TestOneBrain(Folder):
    def setUp(self) -> None:
        super().setUp()
        import torch

        from goldsrc_gym.agents.one_brain import OneBrain

        torch.manual_seed(3)
        self.torch = torch
        self.brain = OneBrain(STATE)
        n = 16
        self.seen = (torch.rand(n, 4, 18, 32), torch.rand(n, 1, 11, 11), torch.rand(n, 14))

    def test_a_new_mind_changes_nothing_at_first_and_everything_can_grow(self) -> None:
        from goldsrc_gym.agents.one_brain import WISH_SIZE, moved_by_mind

        torch = self.torch
        state, wish = torch.rand(16, STATE), torch.rand(16, WISH_SIZE)
        alone, worth = self.brain(*self.seen)
        together, worth_too = self.brain(*self.seen, state, wish)
        self.assertEqual(moved_by_mind(alone, together), 0.0)
        self.assertEqual(moved_by_mind(together, self.brain(*self.seen, -state, wish)[0]), 0.0)
        self.assertTrue(torch.equal(worth, worth_too))
        # Learning reaches the nerve, and then other thoughts mean other moves
        optimizer = torch.optim.Adam(self.brain.parameters(), lr=0.01)
        for _ in range(3):
            optimizer.zero_grad()
            (-self.brain(*self.seen, state, wish)[0][0][:, 1].mean()).backward()
            optimizer.step()
        self.assertTrue(self.brain.has_nerve)
        a, b = (self.brain(*self.seen, s, wish)[0] for s in (state, -state))
        self.assertGreater(moved_by_mind(a, b), 1e-5)  # it was exactly 0 before

    def test_the_nerve_learns_to_follow_a_wish(self) -> None:
        from goldsrc_gym.agents.one_brain import _any_wish, grow_nerve, moved_by_mind, will, wish_vector
        from goldsrc_gym.envs.senses import Option

        torch = self.torch
        torch.nn.init.orthogonal_(self.brain.actor.weight, 0.5)
        before = {k: v.clone() for k, v in self.brain.state_dict().items()}
        rng = random.Random(7)
        pulls = [will(_any_wish(rng), 1.6) for _ in range(400)]
        size = sum(float((p - p.mean()).abs().mean()) for pull in pulls for p in pull) / (5 * len(pulls))
        self.assertLess(grow_nerve(self.brain, steps=1500), 0.12 * size, "the nerve does what the teacher does, up to a small rest")
        changed = {k.split(".")[0] for k, v in self.brain.state_dict().items() if not torch.equal(v, before[k])}
        self.assertEqual(changed, {"wish", "nerve"}, "what he could already do stays")

        def moves(angle: float | None) -> list[Any]:
            option = None if angle is None else Option("door_1", "door", (0.0, 0.0, 0.0), angle, 0.0, 300.0, True, "")
            wish = torch.from_numpy(wish_vector(option)).repeat(16, 1)
            return self.brain(*self.seen, torch.rand(16, STATE), wish)[0]

        alone = self.brain(*self.seen)[0]
        self.assertLess(moved_by_mind(alone, moves(None)), 0.02, "without a wish he plays as before")
        left, right = (moves(a)[2].exp().mean(0) for a in (90.0, -90.0))
        self.assertGreater(float(left[3]), 2 * float(right[3]))  # 30 degrees to the left
        self.assertGreater(float(right[4]), 2 * float(left[4]))

    def test_an_older_brain_gets_a_mind_and_a_stranger_is_refused(self) -> None:
        from goldsrc_gym.agents.campaign_ppo import CampaignPolicy
        from goldsrc_gym.agents.one_brain import OneBrain

        old = CampaignPolicy()
        self.torch.save(old.state_dict(), self.dir / "old.pt")
        self.torch.save({"schema": "x", "policy": old.state_dict(), "rounds": 3}, self.dir / "hunter.pt")
        self.torch.save({"foo": self.torch.zeros(1)}, self.dir / "stranger.pt")
        for name in ("old.pt", "hunter.pt"):
            brain = OneBrain.load(self.dir / name)
            self.assertTrue(self.torch.equal(brain(*self.seen)[1], old(*self.seen)[1]))
        for name in ("stranger.pt", "nothing.pt"):
            with self.assertRaises(ValueError):
                OneBrain.load(self.dir / name)

    def test_he_lives_thinks_and_writes(self) -> None:
        from goldsrc_gym.agents import aerzu

        engine = self.dir / "engine.py"
        engine.write_text(FLAT_WORLD, encoding="utf-8")
        hall = "Hi,\nI ran through a big empty hall and there was nobody in it. I liked the echo very much."
        fake = self.model(
            lambda system, _u: f"Subject: Hall\n{hall}" if system == letters.TASK else "You: I am Aerzu \u2014 it is me!" if system.startswith(talk.WHO) else '{"thought": "So much space!", "want": "way_back"}'
        )
        posted: list[tuple[str, str, str]] = []
        said: list[str] = []
        life = aerzu.Life(
            self.brain, fake.mind, EngineWorkerConfig(custom_command=[sys.executable, str(engine)]), ["c1a0"],
            lambda _stem: [], seed=1, out=self.dir / "live.json", say=said.append,
            letters=aerzu.Letters(lambda *letter: posted.append(letter) or "ok", every_s=0.5),
        )  # fmt: skip
        (self.dir / "friend.txt").write_text("Somebody who likes\ncrates.", encoding="utf-8")
        body = threading.Thread(target=life.run, args=(40.0,), daemon=True)
        body.start()
        end = time.monotonic() + 20.0
        while time.monotonic() < end and not (posted and life.counts["thoughts"] > 3 and any(t["new"] for t in list(life.thoughts))):
            time.sleep(0.05)
        self.assertTrue(any(t["new"] for t in list(life.thoughts)), "he follows a thought")
        self.assertTrue(life.bed.say("Who are you?"))
        while time.monotonic() < end and not (life.talk and life.talk[-1]["he"] and any("Who are you?" in u for s, u in fake.heard if s == SELF)):
            time.sleep(0.05)
        self.assertEqual([(t["you"], t["he"]) for t in life.talk][:1], [("Who are you?", f"I am {letters.NAME}, it is me!")])
        question = next(s for s, u in fake.heard if s.startswith(talk.WHO))
        self.assertIn("Right now I am on the map c1a0", question)
        self.assertIn("Somebody who likes crates.", question)
        self.assertIn("I can send emails, but only to my friend.", question)
        life.letters.every_s = 1000.0
        self.assertTrue(life.bed.say("Send me an email about crates"))
        while time.monotonic() < end and not any("Send me an email about crates" in u for s, u in fake.heard if s == letters.TASK):
            time.sleep(0.05)
        self.assertTrue(any("so I answer them: Send me an email about crates" in u for s, u in fake.heard if s == letters.TASK))
        self.assertTrue(any("My friend said to me: Who are you?" in u for s, u in fake.heard if s == SELF), "he also hears it while he plays")
        awake = last_state(self.dir / "live.json")
        assert awake is not None
        self.assertEqual([s for s in said if "does not work" in s], [])
        (self.dir / "sleep.json").write_text("{}", encoding="utf-8")
        body.join(15.0)
        self.assertFalse(body.is_alive(), "the bell sends him to sleep")
        self.assertEqual((awake["status"], awake["map"], awake["thoughts"][0]["text"]), ("awake", "c1a0", "So much space!"))
        self.assertEqual((posted[0][0], posted[0][1]), ("Hall", hall))
        self.assertGreater(float(life._state.abs().sum()), 0.0, "the inner state of the model reaches his network")
        asleep = last_state(self.dir / "live.json")
        assert asleep is not None
        self.assertEqual(asleep["status"], "asleep")


if __name__ == "__main__":
    unittest.main()

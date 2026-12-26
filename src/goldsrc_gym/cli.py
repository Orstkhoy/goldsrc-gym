"""
Rank 7 — `goldsrc-gym` Command-Line Interface:
  `doctor`, `list-gyms`, `verify-abi`, `bench`, `train`, `train-priors`, `eval`, `ingest-video`.
"""

from __future__ import annotations

import argparse
import ctypes
from email.message import EmailMessage
import getpass
import pathlib
import platform
import smtplib
import sys
import threading
import time
from typing import TYPE_CHECKING
import webbrowser
import numpy as np

from goldsrc_gym.agents import compare_original, mail, replies
from goldsrc_gym.agents.bug_hunt import HuntResult, hunt, single_player_maps
from goldsrc_gym.agents.evaluation import evaluate_checkpoint
from goldsrc_gym.agents.exam import run_exam
from goldsrc_gym.agents.players import Chooser, play, random_player, scripted_player
from goldsrc_gym.agents.ppo_lstm_torch import is_torch_available
from goldsrc_gym.agents.trainer import CampaignRLTrainer, TrainerConfig
from goldsrc_gym.envs.aerzu_file import live_file
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.classroom import Classroom
from goldsrc_gym.envs.bug_lab import REPLAYS, engine_build_id, times_it_happens
from goldsrc_gym.envs.bug_store import BugStore
from goldsrc_gym.envs.campaign_env import CampaignEnv
from goldsrc_gym.envs.exam_engine import build_exam_engine
from goldsrc_gym.envs.live_run import LiveRun
from goldsrc_gym.envs.single_env import GoldSrcGymEnv
from goldsrc_gym.envs.vec_env import GoldSrcVectorEnv
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig, EngineWorkerPool, split_game_dir
from goldsrc_gym.oracle.issue_exporter import format_issue_bundle_json
from goldsrc_gym.procedural_gyms.specs import PROCEDURAL_GYM_SPECS, list_procedural_gyms
from goldsrc_gym.protocol.shm_layout import (
    EXPECTED_BLOCK_OFFSETS,
    EXPECTED_SLOT_SIZE,
    QaShmSlot,
)
from goldsrc_gym.types import ActionCmd, Observation
from goldsrc_gym.video_priors.ingest_longplay import default_video_cache_dir, encode_frames_to_cache
from goldsrc_gym.video_priors.train_priors import TrainedVideoPriors, fit_video_priors_from_transitions

if TYPE_CHECKING:
    from goldsrc_gym.agents.hunt_learner import HuntLearner


def _default_cache_root() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym"


def _default_priors_path() -> pathlib.Path:
    return _default_cache_root() / "priors" / "vpt_rayclip_priors.npz"


def _resolve_priors(arg: str | None) -> pathlib.Path | None:
    """The given priors file, or the one `train-priors` writes by default. Prints why if there is none."""
    path = pathlib.Path(arg).expanduser().resolve() if arg else _default_priors_path()
    if path.is_file():
        return path
    print(f"[ERROR] No trained priors at {path}. Run `goldsrc-gym train-priors` first.", file=sys.stderr)
    return None


def _cmd_doctor() -> int:
    print("GoldSrc Gym Environment Diagnostics")
    print(f"  Python          : {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"  NumPy           : {np.__version__}")
    print(f"  PyTorch (opt)   : {'installed' if is_torch_available() else 'not installed (NumPy Recurrent-PPO active)'}")
    print(f"  QaShmSlot Size  : {ctypes.sizeof(QaShmSlot)} bytes (expected {EXPECTED_SLOT_SIZE})")
    print(f"  Video Cache Dir : {default_video_cache_dir()}")
    print(f"  Procedural Gyms : {len(list_procedural_gyms())} clean-room chambers ready")
    return 0


def _cmd_list_gyms() -> int:
    for spec in list_procedural_gyms():
        print(f"  {spec.gym_id:<22} | max_steps={spec.max_episode_steps:<3} | {spec.title}: {spec.mechanic}")
    return 0


def _cmd_verify_abi() -> int:
    actual = ctypes.sizeof(QaShmSlot)
    if actual != EXPECTED_SLOT_SIZE or actual % 64 != 0:
        print(f"[FAIL] QaShmSlot sizeof={actual}, expected {EXPECTED_SLOT_SIZE}", file=sys.stderr)
        return 1
    for fname, expected_off in EXPECTED_BLOCK_OFFSETS.items():
        got = getattr(QaShmSlot, fname).offset
        if got != expected_off:
            print(f"[FAIL] Field {fname} offset={got}, expected {expected_off}", file=sys.stderr)
            return 1
    print(f"[PASS] QaShmSlot ABI verified ({actual} bytes, 64B cache-line aligned).")
    return 0


def _cmd_bench(workers: int, steps: int, gym_id: str) -> int:
    vec = GoldSrcVectorEnv(num_envs=workers, gym_id=gym_id, seed=42)
    try:
        vec.reset()
        actions = vec.sample_random_actions()
        t0 = time.perf_counter()
        rounds = max(1, steps // workers)
        for _ in range(rounds):
            vec.step(actions)
        elapsed = max(1e-6, time.perf_counter() - t0)
        total_agent_steps = rounds * workers
        sps = total_agent_steps / elapsed
        sim_hz = sps * 4.0
        print(
            f"[BENCH] gym={gym_id} workers={workers} agent_steps={total_agent_steps} "
            f"elapsed={elapsed:.3f}s -> {sps:,.0f} agent_steps/s ({sim_hz:,.0f} physics_ticks/s)"
        )
    finally:
        vec.close()
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    priors_path: pathlib.Path | None = None
    if args.video_latents or args.priors:
        priors_path = _resolve_priors(args.priors)
        if priors_path is None:
            return 1
    ckpt_out = (
        pathlib.Path(args.checkpoint_out).expanduser().resolve()
        if args.checkpoint_out
        else (_default_cache_root() / "checkpoints" / f"{args.gym}_policy.npz")
    )
    repro_dir = (
        pathlib.Path(args.repro_dir).expanduser().resolve()
        if args.repro_dir
        else (_default_cache_root() / "repro_bundles")
    )

    if args.engine_bin:
        wcfg = EngineWorkerConfig(
            engine_binary=pathlib.Path(args.engine_bin),
            game_dir=pathlib.Path(args.game_dir) if args.game_dir else None,
            initial_map=args.map_stem,
            rhi_backend=args.rhi_backend,
            strict_scripts=True,
        )
        vec: GoldSrcVectorEnv | EngineWorkerPool = EngineWorkerPool(args.workers, wcfg, seed=args.seed)
    else:
        vec = GoldSrcVectorEnv(num_envs=args.workers, gym_id=args.gym, seed=args.seed)

    try:
        tcfg = TrainerConfig(
            iterations=args.iterations,
            steps_per_iter=args.steps_per_iter,
            learning_rate=args.lr,
            seed=args.seed,
            video_latents_npz=pathlib.Path(args.video_latents) if args.video_latents else None,
            priors_npz=priors_path,
            checkpoint_out=ckpt_out,
            repro_dir=repro_dir,
        )
        trainer = CampaignRLTrainer(vec, tcfg)
        summary = trainer.train()
        print(
            f"[TRAIN] iters={summary.iterations_completed} total_steps={summary.total_agent_steps} "
            f"reward_first={summary.mean_extrinsic_reward_first:.3f} -> reward_last={summary.mean_extrinsic_reward_last:.3f} "
            f"frontier_cells={summary.frontier_cells_archived} bugs={len(summary.bugs_discovered)} "
            f"ckpt={summary.checkpoint_path}"
        )
    finally:
        vec.close()
    return 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    """Train on a real map, or only evaluate with `--steps 0 --policy <file>`."""
    if not is_torch_available():
        print('[ERROR] This needs PyTorch: pip install "goldsrc-gym[rl]"', file=sys.stderr)
        return 1
    from goldsrc_gym.agents import campaign_ppo as ppo

    root = _default_cache_root() / "campaign"
    policy_path = pathlib.Path(args.policy).expanduser() if args.policy else root / f"{args.map_stem}.pt"
    config = EngineWorkerConfig(
        engine_binary=pathlib.Path(args.engine_bin),
        game_dir=pathlib.Path(args.game_dir),
        initial_map=args.map_stem,
    )
    pool = EngineWorkerPool(args.workers, config, seed=args.seed)
    live = LiveRun([w.shm_name for w in pool.workers], map=args.map_stem, total_steps=args.steps, records_maps=True)
    atlas = Atlas()
    env = CampaignEnv(pool, episode_steps=args.episode_steps, live=live, atlas=atlas)
    print("[INFO] Watch it live with: goldsrc-gym panel", flush=True)

    def score(status: str, label: str, choose: Chooser) -> float:
        live.publish(status=status)
        episodes = play(env, choose, rounds=args.eval_rounds)
        if live.stop_requested:
            return 0.0
        places = [e.cells for e in episodes]
        print(
            f"[EVAL] {label:<18} places={np.mean(places):.0f} (min {min(places)}, max {max(places)}) "
            f"maps={np.mean([len(e.maps) for e in episodes]):.2f} deaths={sum(e.died for e in episodes)}",
            flush=True,
        )
        return float(np.mean(places))

    try:
        policy = ppo.load_policy(policy_path) if policy_path.is_file() and (args.resume or args.steps == 0) else None
        if args.steps == 0 and policy is None:
            print(f"[ERROR] No trained policy at {policy_path}", file=sys.stderr)
            return 1
        baselines = {"random input": score("random baseline", "random input", random_player(args.seed + 1))}
        live.publish(baselines=baselines)
        baselines["scripted explorer"] = score("scripted baseline", "scripted explorer", scripted_player(args.seed + 1))
        live.publish(baselines=baselines)
        if live.stop_requested:
            print("[INFO] Stopped before training. Nothing was saved.")
            return 0
        if args.steps > 0:
            live.publish(status="training")
            policy = ppo.train_campaign(
                env,
                ppo.CampaignPpoConfig(total_steps=args.steps, seed=args.seed),
                policy=policy,
                on_progress=lambda p: print(
                    f"[TRAIN] decisions={p['steps']:,.0f} places={p['cells']:.0f} maps={p['maps']:.2f} "
                    f"deaths={p['deaths']:.2f} ({p['steps_per_s']:,.0f}/s)",
                    flush=True,
                ),
            )
            if policy_path.is_file():
                policy_path.replace(policy_path.with_suffix(".previous.pt"))
            print(f"[TRAIN] saved {ppo.save_policy(policy, policy_path)}")

        reached = 0.0 if live.stop_requested else score("final test", "policy", ppo.policy_player(policy, args.seed + 1))
        if not live.stop_requested:
            print(f"[EVAL] beats both baselines: {'yes' if reached > max(baselines.values()) else 'no'}")
        for finding, trace in env.findings.values():
            out = root / "findings" / f"{finding.map_stem}_{finding.rule_id}.json".lower()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(format_issue_bundle_json(finding, seed=args.seed, minimal_trace=trace), encoding="utf-8")
            print(f"[BUG] {finding.rule_id} on {finding.map_stem}: {finding.summary} -> {out}")
    finally:
        atlas.save(force=True)
        live.close()
        env.close()
    return 0


def _trained_player(path: str) -> Callable[[int], Chooser] | None:
    if not is_torch_available():
        print('[ERROR] --policy needs PyTorch: pip install "goldsrc-gym[rl]"', file=sys.stderr)
        return None
    from goldsrc_gym.agents import campaign_ppo as ppo

    trained = ppo.load_policy(pathlib.Path(path))
    return lambda seed: ppo.policy_player(trained, seed)


def _cmd_exam(args: argparse.Namespace) -> int:
    """Put fixed bugs back into a private engine build and count how many the bots find again."""
    policy = None
    if args.policy:
        policy = _trained_player(args.policy)
        if policy is None:
            return 1
    folder = _default_cache_root() / "exam"
    say = lambda text: print(text, flush=True)  # noqa: E731
    try:
        worker, commit = build_exam_engine(pathlib.Path(args.engine_src), folder, say)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    result = run_exam(
        EngineWorkerConfig(engine_binary=worker, game_dir=pathlib.Path(args.game_dir)), folder, engine=commit,
        rounds=args.rounds, workers=args.workers, seed=args.seed, policy=policy, judged=BugStore(), say=say,
    )
    print("\n".join(result.lines()))
    return 0 if result.valid else 1


def _cmd_hunt(args: argparse.Namespace) -> int:
    game_dir = pathlib.Path(args.game_dir)
    maps = [m.strip() for m in args.maps.split(",")] if args.maps else single_player_maps(game_dir)
    if not maps:
        print(f"[ERROR] No single-player maps found in {game_dir}", file=sys.stderr)
        return 1
    store = BugStore(pathlib.Path(args.bugs_dir) if args.bugs_dir else None)
    config = EngineWorkerConfig(engine_binary=pathlib.Path(args.engine_bin), game_dir=game_dir)
    policy = None
    if args.policy:
        policy = _trained_player(args.policy)
        if policy is None:
            return 1
    learner = None if args.no_learn else _learner(args)
    live = LiveRun([], map=maps[0], kind="hunt", records_maps=True)
    print(f"[HUNT] {len(maps)} maps, {args.workers} engines, {args.minutes:g} minutes. Bugs go to {store.folder}", flush=True)
    try:
        result = hunt(
            config, maps, store, seconds=args.minutes * 60, workers=args.workers, seed=args.seed,
            policy=policy, learner=learner, live=live, atlas=Atlas(), say=lambda text: print(text, flush=True),
            on_new_bug=lambda bug: _send_mail(lambda settings: mail.bug_mail(settings, bug)),
        )
    finally:
        live.close()
    print(
        f"[HUNT] {result.maps_played} maps played, {result.game_seconds / 3600:.1f} hours of game time, "
        f"{result.alarms} alarms: {len(result.new_bugs)} new bugs, {result.known_again} known bugs seen again, "
        f"{len(result.discarded)} thrown away, {len(result.failed_maps)} maps failed"
    )
    learned = learner.end_of_hunt(result.places) if learner is not None else ""
    if learned:
        print(f"[LEARN] {learned}")
    _mail_summary(store, result, learned)
    return 0


def _learner(args: argparse.Namespace) -> HuntLearner | None:
    """The bot that learns from every hunt. Without PyTorch, the hunt simply goes on without it."""
    if not is_torch_available():
        print('[LEARN] Nobody learns from this hunt, because that needs PyTorch: pip install "goldsrc-gym[rl]"', flush=True)
        return None
    from goldsrc_gym.agents.campaign_ppo import load_policy
    from goldsrc_gym.agents.hunt_learner import HuntLearner

    learner = HuntLearner(seed=args.seed)
    if learner.problem is not None:
        print(f"[LEARN] {learner.problem}", flush=True)
    if learner.rounds == 0 and args.policy:
        learner.start_from(load_policy(pathlib.Path(args.policy)))
    print(f"[LEARN] A bot that learned from {learner.rounds} rounds so far plays along: {learner.path}", flush=True)
    return learner


def _send_mail(write: Callable[[mail.MailSettings], EmailMessage]) -> None:
    """Send a mail if the user has set it up. A mail problem never spoils a hunt."""
    settings, password = mail.load_settings(), mail.load_password()
    if settings is None or password is None:
        return
    message = write(settings)
    try:
        mail.send(message, settings, password)
        print(f"[MAIL] Sent: {message['Subject']}", flush=True)
    except (OSError, smtplib.SMTPException) as exc:
        print(
            f"[MAIL] Not sent: {type(exc).__name__}. The bugs are in the inbox. Try `goldsrc-gym mail setup` again.", flush=True
        )


def _mail_summary(store: BugStore, result: HuntResult, learned: str = "") -> None:
    bugs = [b for bug_id in dict.fromkeys(result.new_bugs) if (b := store.get(bug_id)) is not None]
    _send_mail(
        lambda settings: mail.summary_mail(
            settings, bugs, maps_played=result.maps_played, hours=result.game_seconds / 3600,
            known_again=result.known_again, thrown_away=len(result.discarded), learned=learned,
        )
    )


def _cmd_mail(action: str, address: str | None) -> int:
    if action == "off":
        mail.forget_password()
        mail.settings_path().unlink(missing_ok=True)
        mail.reply_key_path().unlink(missing_ok=True)
        print("[MAIL] Switched off. The stored password is deleted.")
        return 0
    if action == "status":
        settings = mail.load_settings()
        ready = settings is not None and mail.load_password() is not None
        print(f"[MAIL] {'On, reports go to ' + settings.address if ready and settings else 'Off'}")
        return 0
    if action == "replies":
        settings, stored = mail.load_settings(), mail.load_password()
        if settings is None or stored is None:
            print("[ERROR] Set up mail first: goldsrc-gym mail setup you@gmail.com", file=sys.stderr)
            return 1
        key = mail.load_reply_key(create=True)
        assert key is not None
        reader = replies.ReplyReader(settings, stored, key, BugStore(), mail.settings_path().with_name("mail-replies-seen.json"))
        print("[MAIL] Waiting for replies to the bots' mails (Ctrl+C to stop). The mailbox is only read, never changed", flush=True)
        try:
            replies.listen(reader, threading.Event(), say=lambda text: print(text, flush=True))
        except KeyboardInterrupt:
            reader.close()
        return 0
    if not address:
        print("[ERROR] Give your Gmail address: goldsrc-gym mail setup you@gmail.com", file=sys.stderr)
        return 1
    try:
        settings = mail.MailSettings(address)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print("This needs a Google app password, not your normal password.")
    print("Create one at https://myaccount.google.com/apppasswords (2-Step Verification must be on).")
    password = getpass.getpass("App password (stays invisible while you type): ").strip()
    try:
        mail.send(mail.setup_mail(settings), settings, password)
        mail.store_password(password)
        mail.save_settings(settings)
    except smtplib.SMTPAuthenticationError:
        print("[ERROR] Google refused the password. Use an app password. Nothing was saved.", file=sys.stderr)
        return 1
    except (OSError, smtplib.SMTPException) as exc:
        print(f"[ERROR] {exc}. Nothing was saved.", file=sys.stderr)
        return 1
    print(f"[MAIL] Done. A test mail is on its way to {settings.address}.")
    return 0


def _cmd_check_bugs(args: argparse.Namespace) -> int:
    """Replay every stored bug on an engine build. Shows what is still broken, and what is fixed."""
    store = BugStore(pathlib.Path(args.bugs_dir) if args.bugs_dir else None)
    failures = 0
    for report in store.all():
        config = EngineWorkerConfig(engine_binary=pathlib.Path(args.engine_bin), game_dir=pathlib.Path(args.game_dir))
        count = times_it_happens(config, report)
        failures += count != REPLAYS
        print(f"[CHECK] {report.id}: happened in {count} of {REPLAYS} replays", flush=True)
    print(f"[CHECK] {failures} of the stored bugs did not happen every time")
    return 1 if failures else 0


def _cmd_aerzu(args: argparse.Namespace, typed: list[str]) -> int:
    """Let the learning bot live in real time, with a language model as a part of him."""
    from goldsrc_gym.agents.aerzu import Letters, Life
    from goldsrc_gym.agents.hunt_learner import default_hunter_path
    from goldsrc_gym.agents.letters import letter_mail
    from goldsrc_gym.agents.mind import MindError, MindServer
    from goldsrc_gym.agents.one_brain import OneBrain, grow_nerve
    from goldsrc_gym.envs.map_things import read_things

    game_dir, brain = pathlib.Path(args.game_dir), pathlib.Path(args.brain) if args.brain else default_hunter_path()
    base, mod = split_game_dir(game_dir)
    maps = args.maps.split(",") if args.maps else single_player_maps(game_dir)
    letters, server = None, None
    if args.letters:
        settings, password = mail.load_settings(), mail.load_password()
        if not args.model or settings is None or password is None:
            print("[ERROR] He needs --model to write letters, and mail: goldsrc-gym mail setup you@gmail.com", file=sys.stderr)
            return 1

        def post(subject: str, text: str, measured: str) -> str:
            try:
                mail.send(letter_mail(settings, subject, text, measured), settings, password)
            except (OSError, smtplib.SMTPException) as exc:
                return f"The letter was not sent: {type(exc).__name__}"
            return f"Letter sent: {subject}"

        letters = Letters(post, args.letters * 60.0, pathlib.Path(args.news) if args.news else None)
    try:
        body = OneBrain.load(brain)
        if args.model:
            print("[AERZU] His mind wakes up. The first time takes up to a minute", flush=True)
            server = MindServer(pathlib.Path(args.model), device=args.device)
            if not body.has_nerve:
                print("[AERZU] The nerve between his mind and his body grows", flush=True)
                grow_nerve(body)
        life = Life(
            body, server.wait() if server else None, EngineWorkerConfig(engine_binary=pathlib.Path(args.engine_bin), game_dir=game_dir),
            maps, lambda stem: read_things(base / mod / "maps" / f"{stem}.bsp"), atlas=Atlas(), letters=letters,
        )
        life.bed.remember(typed[typed.index("aerzu") + 1 :])  # for the button in the control panel
        print("[AERZU] He is awake. Open the control panel and choose his tab. Ctrl+C puts him to sleep", flush=True)
        life.run(args.minutes * 60.0 if args.minutes else None)
    except (MindError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.close()
    print("[AERZU] He sleeps", flush=True)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Repeat what a person did in the original game, and tell where the engine moves the player differently."""
    demos = compare_original.find_demos([pathlib.Path(p) for p in args.demos])
    if not demos:
        print("[ERROR] No .dem files found there", file=sys.stderr)
        return 1
    engine = pathlib.Path(args.engine_bin)
    try:
        result = compare_original.compare(
            demos, EngineWorkerConfig(engine_binary=engine, game_dir=pathlib.Path(args.game_dir)),
            workers=args.workers, say=lambda text: print(text, flush=True),
        )
    except (RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    text = compare_original.report(result, engine_build=engine_build_id(engine))
    out = compare_original.save(result, text, pathlib.Path(args.out) if args.out else compare_original.default_folder())
    print(text)
    print(f"[COMPARE] Saved: {out}")
    return 0


def _mail_phone_link(link: str) -> None:
    """Mail the link to the user's own address, because nobody wants to type a key on a phone."""
    settings, password = mail.load_settings(), mail.load_password()
    if settings is None or password is None:
        print("[PANEL] No mail sent. Set it up first: goldsrc-gym mail setup you@gmail.com", file=sys.stderr)
        return
    message = EmailMessage()
    message["Subject"] = "Debug bots: the control panel on your phone"
    message["From"] = message["To"] = settings.address
    message.set_content(
        f"Open this on your phone, in the same Wi-Fi as your PC:\n\n{link}\n\n"
        "If it does not open, Windows Firewall on your PC is still in the way. The README shows how to allow it.\n\n"
        "Keep the link to yourself. Whoever has it and is in your network can see and judge the bugs.\n"
        "To lock out every phone, start the panel once with --phone --new-key.\n"
    )
    try:
        mail.send(message, settings, password)
        print(f"[PANEL] The link for your phone was mailed to {settings.address}", flush=True)
    except (OSError, smtplib.SMTPException) as exc:
        print(f"[PANEL] The link was not mailed: {type(exc).__name__}", file=sys.stderr)


def _cmd_panel(args: argparse.Namespace) -> int:
    from goldsrc_gym.panel import BugInbox, IssueTracker, PanelServer, RunWatcher, home_address, load_key

    port, game_bin, game_dir, issue_repo = args.port, args.game_bin, args.game_dir, args.issue_repo
    watcher = RunWatcher()
    inbox = BugInbox(
        BugStore(),
        game_bin=pathlib.Path(game_bin).resolve() if game_bin else None,
        game_dir=pathlib.Path(game_dir) if game_dir else None,
        issues=IssueTracker(issue_repo) if issue_repo else None,
    )
    classroom, school_is_over = None, threading.Event()
    if game_dir:
        base, mod = split_game_dir(pathlib.Path(game_dir))
        classroom = Classroom(
            live_file().parent, base, mod, single_player_maps(pathlib.Path(game_dir)),
            game_bin=pathlib.Path(game_bin).resolve() if game_bin else None,
        )  # fmt: skip
    try:
        server = PanelServer(watcher, port, inbox=inbox, classroom=classroom)
    except OSError as exc:
        print(f"[ERROR] Port {port} cannot be used ({exc}). Try another one with --port.", file=sys.stderr)
        return 1
    phones = None
    if args.phone:
        host = home_address()
        try:
            if host is None:
                raise OSError("this computer is not in a home network")
            phones = PanelServer(watcher, server.server_port, inbox=inbox, classroom=classroom, host=host, key=load_key(new=args.new_key))
        except OSError as exc:
            print(f"[ERROR] Phones cannot be served: {exc}", file=sys.stderr)
            server.server_close()
            return 1
        threading.Thread(target=phones.serve_forever, name="gsr-phones", daemon=True).start()
    watcher.start()
    if classroom is not None:
        threading.Thread(target=classroom.keep_looking, args=(school_is_over,), name="gsr-classroom", daemon=True).start()
    print(f"[PANEL] {server.url} (Ctrl+C to close, training goes on)", flush=True)
    if phones is not None:
        if args.mail_link:
            _mail_phone_link(phones.phone_link)
        else:
            print(f"[PANEL] For your phone, in the same Wi-Fi: {phones.phone_link}", flush=True)
        if sys.platform == "win32":
            print("[PANEL] If the phone cannot open it, Windows Firewall is in the way. The README shows how to allow it", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if phones is not None:
            phones.shutdown()
            phones.server_close()
        school_is_over.set()
        server.server_close()
        watcher.close()
    return 0


def _cmd_train_priors(episodes_per_gym: int, out_path: str | None, seed: int) -> int:
    prev_list: list[Observation] = []
    act_list: list[ActionCmd] = []
    next_list: list[Observation] = []

    for gym_idx, gym_id in enumerate(PROCEDURAL_GYM_SPECS):
        env = GoldSrcGymEnv(gym_id=gym_id, seed=seed + gym_idx * 31, render_rgb=True)
        try:
            for ep in range(max(1, episodes_per_gym)):
                obs, _ = env.reset(seed=seed + gym_idx * 100 + ep)
                for _ in range(16):
                    act = env.sample_random_action()
                    nxt, _, done, _ = env.step(act)
                    prev_list.append(obs)
                    act_list.append(act)
                    next_list.append(nxt)
                    obs = nxt
                    if done:
                        break
        finally:
            env.close()

    priors = fit_video_priors_from_transitions(prev_list, act_list, next_list, seed=seed)
    dest = (
        pathlib.Path(out_path).expanduser().resolve()
        if out_path
        else _default_priors_path()
    )
    saved = priors.save_npz(dest)
    print(
        f"[PRIORS] transitions={len(prev_list)} mean_ray_rgb_cosine={priors.mean_alignment_cosine:.3f} "
        f"saved={saved}"
    )
    return 0


def _cmd_eval(checkpoint: str, gym_id: str, episodes: int, seed: int) -> int:
    res = evaluate_checkpoint(pathlib.Path(checkpoint), gym_id=gym_id, episodes=episodes, seed=seed)
    print(f"[EVAL] gym={res['gym_id']} episodes={res['episodes']}")
    for score in (res["score"], *res["baselines"]):
        steps = "-" if score.mean_steps_to_goal is None else f"{score.mean_steps_to_goal:.0f}"
        print(
            f"  {score.label:<16} goals={score.goals_cleared}/{score.episodes} "
            f"steps_to_goal={steps:<4} mean_reward={score.mean_reward:.3f}"
        )
    print(f"  beats both baselines: {'yes' if res['beats_baselines'] else 'no'}")
    return 0


def _cmd_ingest_video(video_path: str, stride: int, cache_dir: str | None, priors: str | None) -> int:
    src = pathlib.Path(video_path).expanduser().resolve()
    if not src.exists():
        print(f"[ERROR] Video file not found: {src}", file=sys.stderr)
        return 1
    priors_path = _resolve_priors(priors)
    if priors_path is None:
        return 1
    bridge = TrainedVideoPriors.load_npz(priors_path).to_rayclip_space()
    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[ERROR] PyAV (`av`) is required to decode MP4 video files. Install `pip install \"goldsrc-gym[video]\"`.",
            file=sys.stderr,
        )
        return 1

    frames: list[np.ndarray] = []
    with av.open(str(src)) as container:
        for frame in container.decode(video=0):
            rgb = frame.reformat(width=160, height=120, format="rgb24").to_ndarray()
            frames.append(rgb)

    arr = np.stack(frames, axis=0)
    out_dir = pathlib.Path(cache_dir).expanduser().resolve() if cache_dir else None
    pacing, npz_path = encode_frames_to_cache(arr, clip_label=src.stem, cache_dir=out_dir, stride=stride, bridge=bridge)
    if not pacing.accepted or npz_path is None:
        print(f"[REJECTED] {pacing.reason}", file=sys.stderr)
        return 1
    print(f"[OK] Encoded {arr.shape[0]} frames -> {npz_path} ({pacing.reason})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="goldsrc-gym", description="GoldSrc Gym RL & Automated QA CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect Python, SHM ABI, and optional ML dependencies")
    sub.add_parser("list-gyms", help="List all 8 clean-room procedural Half-Life skill gyms")
    sub.add_parser("verify-abi", help="Verify QaShmSlot 64-byte cache-aligned binary layout")

    p_bench = sub.add_parser("bench", help="Benchmark vectorized Shared-Memory procedural gym throughput")
    p_bench.add_argument("--workers", type=int, default=8)
    p_bench.add_argument("--steps", type=int, default=2000)
    p_bench.add_argument("--gym", default="crouch_jump")

    p_train = sub.add_parser("train", help="Train Recurrent PPO + RND/E3B + Taint-Gated Go-Explore policy")
    p_train.add_argument("--gym", default="crouch_jump")
    p_train.add_argument("--workers", type=int, default=4)
    p_train.add_argument("--iterations", type=int, default=8)
    p_train.add_argument("--steps-per-iter", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=0.015)
    p_train.add_argument("--seed", type=int, default=2026)
    p_train.add_argument("--checkpoint-out", default=None)
    p_train.add_argument("--repro-dir", default=None)
    p_train.add_argument("--video-latents", default=None, help="Ingested video. Uses --priors (default: train-priors output)")
    p_train.add_argument("--priors", default=None)
    p_train.add_argument("--engine-bin", default=None, help="Path to an engine QA worker build (the normal game cannot be used)")
    p_train.add_argument("--game-dir", default=None, help="Local mod folder (.../Half-Life/valve) or the Half-Life folder itself")
    p_train.add_argument("--map-stem", default="c0a0")
    p_train.add_argument("--rhi-backend", default="null")

    p_camp = sub.add_parser("campaign", help="Learn to explore a real Half-Life map in the engine (needs PyTorch)")
    p_camp.add_argument("--engine-bin", required=True, help="Path to gsr_qa_worker")
    p_camp.add_argument("--game-dir", required=True, help="Your Half-Life folder")
    p_camp.add_argument("--map-stem", default="c1a0")
    p_camp.add_argument("--steps", type=int, default=1_000_000, help="Decisions to train for. 0 only evaluates")
    p_camp.add_argument("--workers", type=int, default=16)
    p_camp.add_argument("--episode-steps", type=int, default=750, help="Decisions per episode (750 = 60 s of game time)")
    p_camp.add_argument("--eval-rounds", type=int, default=2)
    p_camp.add_argument("--policy", default=None, help="Policy file to write, and to read with --resume or --steps 0")
    p_camp.add_argument("--resume", action="store_true", help="Continue training the existing policy file")
    p_camp.add_argument("--seed", type=int, default=0)

    p_hunt = sub.add_parser("hunt", help="Let debug bots look for engine bugs and prove what they find")
    p_check = sub.add_parser("check-bugs", help="Replay every stored bug on an engine build")
    for p in (p_hunt, p_check):
        p.add_argument("--engine-bin", required=True, help="Path to gsr_qa_worker")
        p.add_argument("--game-dir", required=True, help="Your Half-Life folder")
        p.add_argument("--bugs-dir", default=None, help="Where bug reports are kept (default: the local cache folder)")
    p_hunt.add_argument("--maps", default=None, help="Comma-separated map names (default: all single-player maps)")
    p_hunt.add_argument("--minutes", type=float, default=60.0)
    p_hunt.add_argument("--workers", type=int, default=16)
    p_hunt.add_argument(
        "--policy", default=None, help="Trained policy that plays alongside. The learning bot starts from it in its first hunt"
    )
    p_hunt.add_argument("--no-learn", action="store_true", help="Hunt without the bot that learns from every hunt")
    p_hunt.add_argument("--seed", type=int, default=0)

    p_aerzu = sub.add_parser("aerzu", help="Let the learning bot live in real time, and think with a language model")
    p_aerzu.add_argument("--engine-bin", required=True, help="Path to gsr_qa_worker")
    p_aerzu.add_argument("--game-dir", required=True, help="Your Half-Life folder")
    p_aerzu.add_argument("--model", default=None, help="Language model as a .gguf file. Without it, he only has his reflexes")
    p_aerzu.add_argument("--device", default="", help="Graphics card for the model, see llama-server --list-devices")
    p_aerzu.add_argument("--brain", default=None, help="His network (default: the bot that learns in hunts)")
    p_aerzu.add_argument("--maps", default=None, help="Map names, separated by commas (default: all)")
    p_aerzu.add_argument("--letters", type=float, default=0.0, metavar="MINUTES", help="He mails you a letter every so many minutes")
    p_aerzu.add_argument("--news", default=None, help="Text file with facts about his training, which he may write about")
    p_aerzu.add_argument("--minutes", type=float, default=0.0, help="How long he is awake (default: until Ctrl+C)")

    p_comp = sub.add_parser("compare", help="Compare the movement with recordings of the original game")
    p_comp.add_argument("demos", nargs="+", help="Demo files of the original game, or folders with them")
    p_comp.add_argument("--engine-bin", required=True, help="Path to gsr_qa_worker")
    p_comp.add_argument("--game-dir", required=True, help="Your Half-Life folder")
    p_comp.add_argument("--workers", type=int, default=8)
    p_comp.add_argument("--out", default=None, help="Folder for the report (default: the local cache folder)")

    p_exam = sub.add_parser("exam", help="Put fixed bugs back into a private engine build and score the debug bots")
    p_exam.add_argument("--engine-src", required=True, help="Your goldsrc-reborn folder. It is only read")
    p_exam.add_argument("--game-dir", required=True, help="Your Half-Life folder")
    p_exam.add_argument("--rounds", type=int, default=3, help="How often each map is played per bug")
    p_exam.add_argument("--workers", type=int, default=16)
    p_exam.add_argument("--policy", default=None, help="Trained policy that plays alongside the untrained players")
    p_exam.add_argument("--seed", type=int, default=0)

    p_mail = sub.add_parser("mail", help="Get a mail for every new bug, and a summary when a hunt ends")
    p_mail.add_argument("action", choices=["setup", "status", "off", "replies"])
    p_mail.add_argument("address", nargs="?", help="Your own Gmail address. Reports only ever go there")

    p_panel = sub.add_parser("panel", help="Open the control panel for a running campaign training")
    p_panel.add_argument("--port", type=int, default=8765)
    p_panel.add_argument("--game-bin", default=None, help="Path to goldsrc_reborn, to watch bugs in the game window")
    p_panel.add_argument("--game-dir", default=None, help="Your Half-Life folder, needed with --game-bin")
    p_panel.add_argument(
        "--issue-repo", default="Orstkhoy/goldsrc-reborn", help="Where 'Create issue' posts. An empty name removes the button"
    )
    p_panel.add_argument("--no-browser", action="store_true", help="Only print the address")
    p_panel.add_argument("--phone", action="store_true", help="Also serve phones in your home network that have the link")
    p_panel.add_argument("--mail-link", action="store_true", help="With --phone: mail the link to yourself instead of printing it")
    p_panel.add_argument("--new-key", action="store_true", help="With --phone: lock out every phone that had an old link")

    p_priors = sub.add_parser("train-priors", help="Fit cross-modal RayCLIP + VPT Inverse Dynamics priors")
    p_priors.add_argument("--episodes-per-gym", type=int, default=2)
    p_priors.add_argument("--out", default=None)
    p_priors.add_argument("--seed", type=int, default=2026)

    p_eval = sub.add_parser("eval", help="Evaluate a saved policy .npz checkpoint against simple baselines")
    p_eval.add_argument("checkpoint", help="Path to saved policy .npz")
    p_eval.add_argument("--gym", default="crouch_jump")
    p_eval.add_argument("--episodes", type=int, default=4)
    p_eval.add_argument("--seed", type=int, default=2026)

    p_vid = sub.add_parser("ingest-video", help="Decode casual longplay MP4 into untracked ~/.cache/goldsrc-gym/videos/")
    p_vid.add_argument("video_path", help="Local path to casual playthrough .mp4")
    p_vid.add_argument("--stride", type=int, default=4)
    p_vid.add_argument("--cache-dir", default=None)
    p_vid.add_argument("--priors", default=None, help="Priors to encode with (default: train-priors output)")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "list-gyms":
        return _cmd_list_gyms()
    if args.command == "verify-abi":
        return _cmd_verify_abi()
    if args.command == "bench":
        return _cmd_bench(args.workers, args.steps, args.gym)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "campaign":
        return _cmd_campaign(args)
    if args.command == "panel":
        return _cmd_panel(args)
    if args.command == "exam":
        return _cmd_exam(args)
    if args.command == "hunt":
        return _cmd_hunt(args)
    if args.command == "mail":
        return _cmd_mail(args.action, args.address)
    if args.command == "aerzu":
        return _cmd_aerzu(args, list(sys.argv[1:] if argv is None else argv))
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "check-bugs":
        return _cmd_check_bugs(args)
    if args.command == "train-priors":
        return _cmd_train_priors(args.episodes_per_gym, args.out, args.seed)
    if args.command == "eval":
        return _cmd_eval(args.checkpoint, args.gym, args.episodes, args.seed)
    if args.command == "ingest-video":
        return _cmd_ingest_video(args.video_path, args.stride, args.cache_dir, args.priors)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

# Control panel

The control panel is a local web page. It shows what the bots are doing and collects the bugs they found.

```bash
goldsrc-gym panel
```

This opens `http://127.0.0.1:8765/` in your browser. The panel finds a running [hunt](BUG_HUNTING.md) or [training](TRAINING.md) by itself, and you can open and close it at any time. Closing it does not stop the run.

## What it shows

- **Engines:** what each bot sees, which keys it presses, and whether it is exploring or stuck.
- **Maps:** a floor plan of every map, drawn from what the bots have seen so far.
- **Progress:** maps played and time left for a hunt, or the learning curve for a training.
- **Bug inbox:** all proven bugs, sorted by your verdict.
- **What Ärzu sees:** the view, thoughts, goal, map and diary of [Ärzu](AERZU.md), live. You can talk to him, [teach him](AERZU.md#teach-him), wake him up and let him sleep.

You can pause, resume and stop the run. When you stop a training, what the bot has learned so far is saved. When you stop a hunt, all bugs in the inbox stay.

## Judge bugs

Each report says what happened, where, how bad it is and how to repeat it. Mark it as **Real bug** or **False alarm**. You can undo a verdict until the bug has become a GitHub issue. The share of real bugs among all judged reports shows how far you can trust the bots.

To watch a bug, start the panel with the path of the normal game:

```bash
goldsrc-gym panel --game-bin path/to/goldsrc_reborn --game-dir "path/to/Half-Life"
```

**Watch in game** then plays the recording in the game window and gives you control at the end. It needs GoldSrc Reborn `v0.11.4.2` or newer.

## Create a GitHub issue

Bugs that you marked as real have a **Create issue** button. The panel first shows the full text, and nothing is posted before you confirm. The same bug is never posted twice.

This uses the [GitHub CLI](https://cli.github.com) (`gh`) and its sign-in. Issues go to `Orstkhoy/goldsrc-reborn` and get the label `debug-bot`. Use `--issue-repo owner/name` for another repository, or `--issue-repo=` to remove the button.

## Use the panel on your phone

```bash
goldsrc-gym panel --phone
```

The panel then also runs on the address of your computer in the home network, and prints a link with a secret key. Open the link once on a phone in the same Wi-Fi. The phone remembers the key for 180 days.

If you have set up [mail](MAIL.md), add `--mail-link` to send the link to yourself instead of printing it.

| On the phone you can | Only on the computer |
| :--- | :--- |
| Watch the bots | Stop a run |
| Judge bugs | Start the game |
| Pause and resume | Create issues |
| Look through the eyes of Ärzu and talk to him | Wake him up, let him sleep or start a lesson |

The connection is not encrypted, so only use it in a network you trust. Everyone who has the link and is in your network can do the same as your phone. To lock out all phones that used an old link, start the panel once with a new key:

```bash
goldsrc-gym panel --phone --new-key
```

### Allow the panel in Windows Firewall

Windows usually blocks other devices at first. Run this once in a PowerShell window that you opened as administrator. It allows the panel only in networks that are marked as private, and only for devices in the same network:

```powershell
New-NetFirewallRule -DisplayName "GoldSrc Gym panel" -Direction Inbound -Protocol TCP -LocalPort 8765 -Profile Private -RemoteAddress LocalSubnet -Action Allow
```

If you use `--port`, change the number in the command too. This removes the rule again:

```powershell
Remove-NetFirewallRule -DisplayName "GoldSrc Gym panel"
```

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--port` | `8765` | Port of the web page |
| `--no-browser` | off | Only print the address |
| `--game-bin` | none | Path to `goldsrc_reborn`, for **Watch in game** |
| `--game-dir` | none | Your Half-Life folder, needed with `--game-bin` |
| `--issue-repo` | `Orstkhoy/goldsrc-reborn` | Where issues are created |
| `--phone` | off | Also serve phones in your home network |
| `--mail-link` | off | With `--phone`: mail the link to yourself |
| `--new-key` | off | With `--phone`: make a new key |

## Who can open the panel

Without `--phone`, the panel only answers on `127.0.0.1`, which no other device can reach. It also refuses requests that come from other websites in your browser.

With `--phone`, it listens on one private address as well, never on all addresses. Without the key, a visitor only gets an empty page.

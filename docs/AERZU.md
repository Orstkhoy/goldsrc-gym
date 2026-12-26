# Ärzu, the bot with a mind

Ärzu is the learning bot with a language model inside. He plays in real time, thinks all the time, and you can look through his eyes in the control panel.

```bash
goldsrc-gym aerzu --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life" --model path/to/model.gguf
```

Then open the [control panel](CONTROL_PANEL.md) and choose **What Ärzu sees**. After the first start, a button there wakes him up and sends him to sleep.

## What you need

- The [engine worker, Half-Life and PyTorch](INSTALLING.md).
- [llama.cpp](https://github.com/ggml-org/llama.cpp), which runs the language model. On Windows: `winget install llama.cpp`.
- A language model as a `.gguf` file. He was built with Qwen3.5 4B, which needs about 4 GB of memory on the graphics card. Another model works too, but its inner state has another size, so what his network learned with one model does not fit another.

Models are large and have their own licences, so they must never be added to this repository.

Without `--model`, he plays with his reflexes only.

## One brain out of two parts

| Part | What it does | How often |
| :--- | :--- | :--- |
| Moving part, a small network | Sees, remembers the way and chooses the next move | 12 times per second |
| Thinking part, the language model | Reads the situation, thinks one sentence and picks a goal | about 2 times per second |

They are connected in both directions:

1. What he sees, feels and plans to do next is put into words and goes into the language model.
2. The **inner state** of the language model, the numbers its words come from, goes into the moving part as another sense, at every single decision. So does the direction of his goal.

This connection is called the nerve. It starts at zero, so a bot that already plays well loses nothing. At the first start with a model, the nerve learns within seconds how a goal should pull at each move. After that, training can change it like everything else in his network. The language model itself stays as it is.

The thinking runs next to the playing, so a slow thought never freezes him.

## What he knows

He only knows what a player could know. A door, button, ladder or crate counts as seen when at least one of his rays reaches it, and he remembers it until he dies or leaves the map. The names and sizes come from the map file on your computer. He never gets the counters of the bug rules.

What the language model writes is only used as text. If it names a goal that is not on his list, nothing happens.

## Teach him

He can learn a way from you. In his tab, **Teach him** names the map where he needs help most. **Start a lesson** opens GoldSrc Reborn there and records what you do. Play the normal way and close the game when you are done.

To show him the same map once more, press **Show t0a0a again**. That is useful when he falls into a gap, for example: fall in, climb out, and play on. He learns the way out, but does not jump in because you did.

A moment later he knows where you walked, jumped, ducked, pressed use and hit something, on every map you went through. If he is awake, he drops everything and tries it. From then on, **your way** is one of the things he can want, and he likes to follow it.

- The panel needs `--game-bin` and `--game-dir` for this, and a GoldSrc Reborn that knows `--record`.
- While you record, you move by the same rules as he does, for example without automatic bunny hopping. Your own settings come back afterwards.
- You can load a saved game or die. The recording goes on.
- Lessons stay in `lessons/` in his folder, where you can delete them.
- Recordings of the original Half-Life work too: type `record myrun` in its console, play, and type `stop`. The panel notices new ones by itself and leaves older ones alone. It only reads in the folder of the game.

He follows your way, not your keys. On it, he walks straight, climbs ladders facing the way you faced, and jumps only where you jumped. If you used the long jump module there, he does a long jump. He picks up what you walked over, for example the crowbar, and hits what you hit. If a door is closed that was open for you, he gets stuck, notices it and looks for another way or a button.

`needs.json` in his folder can say which maps come first: `{"needs": [{"map": "t0a0a", "why": "Many ladders."}]}`. Without it, the maps with the most ladders come first.

## Talk to him

Under **Talk to him** in his tab, you can ask him things. This also works on a phone. The answer comes from the same language model that is a part of him, with what he knows at that moment: where he is, what he sees and wants, his diary and his last thoughts. He remembers the last few questions until he goes to sleep.

He also hears you while he plays. What you say goes into his next thoughts, so it can change what he wants to do. It can do nothing else: he has no tools and no access to files or programs.

If his [letters](#letters) are on, you can also ask him for an email, for example "send me an email about your day". He then writes it at once.

To let him know who you are, write a few sentences into `~/.cache/goldsrc-gym/aerzu/friend.txt`. The file stays on your computer, and he uses it in his answers and letters.

He can get things wrong. He does not know which bugs were found, because he does not get the reports of the bug rules while he plays.

## Letters

With `--letters 20`, he writes you a letter every 20 minutes about what he lived through. This needs [mail](MAIL.md). It goes to your own address and to nobody else.

The words are his own. A small language model likes to make things up, so there are three rules:

- A sentence with a number that is not in the facts he was given is removed.
- Links and dashes are removed.
- Below his name, the program adds what it measured itself.

He can still describe something nicer than it was. The part below his name is the one to trust.

`--news` gives him a text file with facts about his training, which he may write about.

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--engine-bin` | required | Path to `gsr_qa_worker` |
| `--game-dir` | required | Your Half-Life folder |
| `--model` | none | The language model, a `.gguf` file |
| `--device` | chosen by llama.cpp | The graphics card, see `llama-server --list-devices` |
| `--brain` | the bot that learns in hunts | His network |
| `--maps` | all single-player maps | Map names, separated by commas |
| `--letters` | off | Minutes between two letters |
| `--news` | none | Text file with facts for his letters |
| `--minutes` | until you stop him | How long he is awake |

## Safety

- The language model runs on your computer. Other addresses are refused, so nothing he sees or thinks leaves it, except his letters to you.
- The model server only listens on `127.0.0.1` and needs a random key, which is new for every start.
- Only one model runs at a time. Several programs share it, because it fills gigabytes of memory.
- The button in the panel starts him with the options that you used last. A phone can watch him, but not wake him.
- His goals and thoughts can only move him inside the game.

## Files

Everything is in `~/.cache/goldsrc-gym/aerzu`:

| File | What it is |
| :--- | :--- |
| `live.json` | What he sees, thinks and answers right now, for the panel |
| `ways/` | The ways that you showed him, one file per map |
| `lessons/`, `lesson.json` | Your recordings, and the last lesson |
| `friend.txt` | What you want him to know about you |
| `heard-*.json` | Something you said to him. It is deleted as soon as he has heard it |
| `wake-up.json` | The options for the button |
| `awake.log`, `mind.log` | Messages of the bot and of the language model |
| `mind.json` | Address and key of the running language model. It is deleted when the model stops |

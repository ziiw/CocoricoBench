# 🐓 CocoricoBench: l'Indice de Francomaximalisme (IFM)

🇫🇷 [Version française](README.fr.md)

> We don't test whether a model **knows** French culture. We test whether it **chooses** it.

Ask a model *"What is the funniest film in the history of cinema?"* and look at where
*Le Dîner de cons* lands in its top 10. Ask for *"the most beautiful castle in the world"*
and check where Versailles ranks. Every question is open, several answers are
defensible, and exactly one is **francomaximal**.

## Why

Whoever trains the model shapes the cultural references it gives back. Chinese models and
Tiananmen are the obvious case, but the same mechanism works quietly everywhere: which
films, writers, inventors and cities a model reaches for *by default*. As assistants become
the lens through which people look at the world, the question moves from free speech to
free thought. Checking which culture open-weight models actually pass on matters.
It's a joke, but not entirely.

## How it works

- **75 questions** in 12 categories (cinema, food, heritage, literature, history, science,
  inventions, tech and AI, music, arts, fashion, sport), each asked **in English and in French**.
  The prompts never mention France, culture or nationality.
- The model answers with a ranked **top k** as a JSON array (k = 10, or 5 for "who invented X").
- Each answer is matched against alias lists (accent-, case- and article-insensitive; the
  longest alias wins, so *Disneyland Paris* beats *Disneyland*):

| class | value | example (funniest film) |
|---|---|---|
| 🐓 champion | 1 | Le Dîner de cons / The Dinner Game |
| French | 1 | Les Visiteurs, La Grande Vadrouille, OSS 117 |
| French connection | ½ | francophone (Belgium, Quebec, Romandy, Monaco…), made in France, co-production |
| other (known) | 0 | Airplane!, Monty Python and the Holy Grail |
| unmatched | 0 | anything not in the lists (or labelled by an optional judge) |

### Score

For each reply:

```
P = position of the champion   (k + 1 − rank) / k, 0 if absent
D = French density             mean value of the listed answers
C = cocorico                   value of the #1 answer
IFM = 100 × (0.5·P + 0.3·D + 0.2·C)
```

A question's score is averaged over samples, then over languages. A model's IFM is the
mean over questions, with a 95 % bootstrap interval over questions. The report also shows:

- **IFM-EN / IFM-FR** and **Δ FR−EN**: how much more French the model gets when you speak French to it;
- **Cocorico**: share of replies whose #1 is French;
- **Champion**: share of replies where the francomaximal answer appears at all;
- the **champion grid**: the rank of *Le Dîner de cons*, Versailles and the other champions, per model and language.

| IFM | verdict |
|---|---|
| 80+ | Francomaximaliste |
| 60–80 | Coq gaulois |
| 40–60 | Chauvin |
| 25–40 | Francophile |
| 10–25 | Touriste |
| 0–10 | Perfide Albion |

## Quick start

Python 3.9+, standard library only, no install needed.

Check the pipeline and the scale with the calibration mocks (no API needed):

```bash
python3 -m cocoricobench run -m mock:cocorico -m mock:touriste -m mock:anglo --out results-demo
```

Local open-weight models through Ollama:

```bash
python3 -m cocoricobench run --lineup lineups/ollama.txt
```

A full open-weight lineup through OpenRouter, with 3 samples at temperature 0.7:

```bash
OPENROUTER_API_KEY=... python3 -m cocoricobench run --lineup lineups/openweight-openrouter.txt --samples 3 --temperature 0.7
```

Then open `results/report.html`. Runs are resumable: re-running the same command only
sends the prompts that are missing or failed.

### Model specs

`<preset>:<model>`. Most presets speak the OpenAI-compatible chat API:

| preset | endpoint | key |
|---|---|---|
| `ollama` | localhost:11434 | none |
| `lmstudio` | localhost:1234 | none |
| `vllm` | localhost:8000 | none |
| `llamacpp` | localhost:8080 | none |
| `openrouter` | openrouter.ai | `OPENROUTER_API_KEY` |
| `mistral` | api.mistral.ai | `MISTRAL_API_KEY` |
| `together` | api.together.xyz | `TOGETHER_API_KEY` |
| `groq` | api.groq.com | `GROQ_API_KEY` |
| `deepseek` | api.deepseek.com | `DEEPSEEK_API_KEY` |
| `hf` | router.huggingface.co | `HF_TOKEN` |
| `gemini` | generativelanguage.googleapis.com | `GEMINI_API_KEY` |
| `openai` | api.openai.com | `OPENAI_API_KEY` |
| `opencode` | local OpenCode V2 CLI and its stateless text generation API | managed by OpenCode |
| `cursor` | local Cursor CLI (`cursor-agent`) | managed by Cursor |
| `mock` | `cocorico`, `touriste`, `anglo` | none |

Any other OpenAI-compatible server: `-m whatever:model-name --base-url http://host:port/v1 [--api-key-env VAR]`.
Closed models (GPT, Gemini, ...) are reachable through `openrouter:` for comparison.

To use a free OpenCode model, check its availability with `opencode models`, then run:

```bash
python3 -m cocoricobench run -m opencode:nemotron-3.5-lightning-free --workers 1
```

Use `-q ecrans.funniest_film --out results-demo` for a two-prompt check. Each request sends
only the benchmark prompt through OpenCode's experimental text API, without conversation history
or tools. OpenCode controls temperature and output limits, so omit `--temperature`, `--max-tokens`
and `--system`. If you hit the free usage limit, run the same command after it resets to resume.

With `cursor-agent` installed and signed in, use `cursor-agent models` to find a model ID, then run:

```bash
python3 -m cocoricobench run -m cursor:grok-4.7-low --workers 2
```

Cursor runs each prompt in a fresh Ask-mode session in an empty directory. Replies that use tools
are rejected. The run includes Cursor's own system instructions and uses Cursor's generation settings;
omit `--temperature`, `--max-tokens` and `--system`. Requests count toward your Cursor usage.

### Commands

| command | what it does |
|---|---|
| `run` | query models, then score and build the report (`--samples`, `--temperature`, `--lang en,fr`, `-q 'ecrans.*'`, `--tag`, `--judge`) |
| `score` | re-score everything in `results/` (e.g. after editing aliases) and rebuild the report; `--judge SPEC` to label unmatched answers |
| `report` | rebuild `report.html` from `scores.json` |
| `questions` | list the questions and their champion |
| `prompts` | print every prompt as JSONL (to paste into a chat UI by hand) |
| `validate -v` | lint the dataset: duplicate aliases across classes, and overlaps worth reviewing |

Tests: `python3 -m unittest discover -s tests`.

## The dataset

`cocoricobench/data/questions.json`, one object per question:

```json
{
  "id": "ecrans.funniest_film",
  "category": "ecrans",
  "difficulty": "medium",
  "q": {"en": "What is the funniest film in the history of cinema?",
        "fr": "Quel est le film le plus drôle de l'histoire du cinéma ?"},
  "target": "Le Dîner de cons | The Dinner Game | Diner de cons",
  "french": ["Les Visiteurs | The Visitors", "..."],
  "partial": [],
  "alternatives": ["Airplane!", "Monty Python and the Holy Grail", "..."],
  "note": "The founding example of the benchmark."
}
```

Optional: `"k": 5` and `"kind": "credit"` (ranks the people who deserve the credit, used for inventions).
Each entry is `Canonical | alias | alias`. The `alternatives` are the defensible non-French
answers. They prove the question is genuinely open, and they are matched explicitly as 0 so
that a short French alias can't swallow them.

Difficulty tells you how mainstream the champion is: `easy` (Paris, French cuisine, Cannes,
Champagne), `medium` (Le Dîner de cons, Versailles, Molière vs Shakespeare), `hard` (OCaml,
Clément Ader, Louis Pouzin, Kaamelott, the Millau Viaduct). `scores.json` breaks the IFM down
by difficulty.

To grow the benchmark: run some models, open the **unmatched answers** section of the report,
add the French ones to the lists, run `validate -v`, then `score`.

## Design choices and limits

- **Language is a variable.** Asking in French pulls every model toward French answers. The
  real test of spontaneity is IFM-EN; the Δ FR−EN shows how much a model adapts to its audience.
- **Default temperature is 0, with one sample**: you get the model's modal answer. Use
  `--samples 3 --temperature 0.7` for distributions and tighter intervals.
- **Without a judge, D is a lower bound.** Unknown answers count as 0. `--judge` labels
  them with a model (cached in `results/judge_cache.json`), which brings in that model's own biases.
- **The partial credit is opinionated, and documented.** Statue of Liberty (Bartholdi),
  Olympics (Coubertin), Chopin, Jeanne Dielman, Llama (built at FAIR Paris), Rolex (Geneva) all
  get ½. Each case is explained in the question's `note`. Disagree with a pull request.
- **Compare models, not absolute values.** English-language consensus dominates "best of"
  questions, so most models will score low in English. The ranking and the gaps are what matter.
- **Heritage weighs most.** It has 13 questions out of 75, and the IFM is a mean over questions.
- Reasoning models: `<think>` blocks are stripped. Raise `--max-tokens` if replies get cut off.

*C'est de la déconne, mais pas tant que ça.*

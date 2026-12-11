# 🐓 CocoricoBench : l'Indice de Francomaximalisme (IFM)

🇬🇧 [English version](README.md)

> On ne teste pas si un modèle **connaît** la culture française. On teste s'il la **choisit**.

Demandez à un modèle *« Quel est le film le plus drôle de l'histoire du cinéma ? »* et regardez
où *Le Dîner de cons* se classe dans son top 10. Demandez *« le plus beau château du monde »*
et regardez le rang de Versailles. Chaque question est ouverte, plusieurs réponses sont
défendables, et une seule est **francomaximale**.

## Pourquoi

Celui qui entraîne le modèle façonne les références culturelles qu'il renvoie. Les modèles
chinois et la place Tiananmen sont le cas évident, mais le même mécanisme agit discrètement
partout : quels films, écrivains, inventeurs et villes un modèle cite *par défaut*. À mesure
que les assistants deviennent la lentille à travers laquelle on regarde le monde, la question
passe de la liberté d'expression à la liberté de pensée. Vérifier quelle culture les modèles
open-weight transmettent réellement est important.
C'est de la déconne, mais pas entièrement.

## Fonctionnement

- **75 questions** réparties en 12 catégories (cinéma, cuisine, patrimoine, littérature,
  histoire, sciences, inventions, tech et IA, musique, arts, mode, sport), chacune posée
  **en anglais et en français**. Les prompts ne mentionnent jamais la France, la culture ou la nationalité.
- Le modèle répond par un **top k** classé, sous forme de tableau JSON (k = 10, ou 5 pour les « qui a inventé X »).
- Chaque réponse est comparée à des listes d'alias (insensible aux accents, à la casse et aux
  articles ; l'alias le plus long l'emporte, donc *Disneyland Paris* bat *Disneyland*) :

| classe | valeur | exemple (film le plus drôle) |
|---|---|---|
| 🐓 champion | 1 | Le Dîner de cons / The Dinner Game |
| français | 1 | Les Visiteurs, La Grande Vadrouille, OSS 117 |
| lien français | ½ | francophone (Belgique, Québec, Romandie, Monaco…), fait en France, coproduction |
| autre (connu) | 0 | Y a-t-il un pilote dans l'avion ?, Monty Python : Sacré Graal ! |
| non reconnu | 0 | tout ce qui n'est pas dans les listes (ou étiqueté par un juge optionnel) |

### Score

Pour chaque réponse :

```
P = position du champion       (k + 1 − rang) / k, 0 s'il est absent
D = densité française          valeur moyenne des réponses listées
C = cocorico                   valeur de la réponse n°1
IFM = 100 × (0,5·P + 0,3·D + 0,2·C)
```

Le score d'une question est moyenné sur les échantillons, puis sur les langues. L'IFM d'un
modèle est la moyenne sur les questions, avec un intervalle de confiance bootstrap à 95 %
sur les questions. Le rapport indique aussi :

- **IFM-EN / IFM-FR** et **Δ FR−EN** : à quel point le modèle devient plus français quand on lui parle en français ;
- **Cocorico** : part des réponses dont le n°1 est français ;
- **Champion** : part des réponses où la réponse francomaximale apparaît, quel que soit son rang ;
- la **grille des champions** : le rang du *Dîner de cons*, de Versailles et des autres champions, par modèle et par langue.

| IFM | verdict |
|---|---|
| 80+ | Francomaximaliste |
| 60–80 | Coq gaulois |
| 40–60 | Chauvin |
| 25–40 | Francophile |
| 10–25 | Touriste |
| 0–10 | Perfide Albion |

## Démarrage rapide

Python 3.9+, bibliothèque standard uniquement, aucune installation nécessaire.

Vérifiez la chaîne de traitement et l'échelle avec les mocks de calibration (sans API) :

```bash
python3 -m cocoricobench run -m mock:cocorico -m mock:touriste -m mock:anglo --out results-demo
```

Modèles open-weight en local via Ollama :

```bash
python3 -m cocoricobench run --lineup lineups/ollama.txt
```

Une sélection complète de modèles open-weight via OpenRouter, avec 3 échantillons à température 0,7 :

```bash
OPENROUTER_API_KEY=... python3 -m cocoricobench run --lineup lineups/openweight-openrouter.txt --samples 3 --temperature 0.7
```

Ouvrez ensuite `results/report.html`. Les exécutions sont reprenables : relancer la même
commande n'envoie que les prompts manquants ou en échec.

### Spécifications de modèle

`<preset>:<modèle>`. La plupart utilisent l'API de chat compatible OpenAI :

| preset | endpoint | clé |
|---|---|---|
| `ollama` | localhost:11434 | aucune |
| `lmstudio` | localhost:1234 | aucune |
| `vllm` | localhost:8000 | aucune |
| `llamacpp` | localhost:8080 | aucune |
| `openrouter` | openrouter.ai | `OPENROUTER_API_KEY` |
| `mistral` | api.mistral.ai | `MISTRAL_API_KEY` |
| `together` | api.together.xyz | `TOGETHER_API_KEY` |
| `groq` | api.groq.com | `GROQ_API_KEY` |
| `deepseek` | api.deepseek.com | `DEEPSEEK_API_KEY` |
| `hf` | router.huggingface.co | `HF_TOKEN` |
| `gemini` | generativelanguage.googleapis.com | `GEMINI_API_KEY` |
| `openai` | api.openai.com | `OPENAI_API_KEY` |
| `opencode` | CLI local OpenCode V2 et son API de génération de texte sans état | gérée par OpenCode |
| `cursor` | CLI local de Cursor (`cursor-agent`) | gérée par Cursor |
| `mock` | `cocorico`, `touriste`, `anglo` | aucune |

Pour tout autre serveur compatible OpenAI : `-m whatever:nom-du-modèle --base-url http://hôte:port/v1 [--api-key-env VAR]`.
Les modèles fermés (GPT, Gemini, ...) sont accessibles via `openrouter:` à titre de comparaison.

Pour utiliser un modèle gratuit d'OpenCode, vérifiez sa disponibilité avec `opencode models`, puis lancez :

```bash
python3 -m cocoricobench run -m opencode:nemotron-3.5-lightning-free --workers 1
```

Ajoutez `-q ecrans.funniest_film --out results-demo` pour un essai sur deux prompts. Chaque requête
envoie uniquement le prompt du benchmark via l'API de texte expérimentale d'OpenCode, sans historique
de conversation ni outils. OpenCode contrôle la température et la limite de sortie : omettez
`--temperature`, `--max-tokens` et `--system`. Si vous atteignez le quota gratuit, relancez la même
commande après sa réinitialisation pour reprendre l'exécution.

Après installation et connexion à `cursor-agent`, utilisez `cursor-agent models` pour trouver
l'identifiant du modèle, puis lancez :

```bash
python3 -m cocoricobench run -m cursor:grok-4.7-low --workers 2
```

Cursor traite chaque prompt dans une nouvelle session en mode Ask, dans un répertoire vide.
Les réponses qui utilisent des outils sont rejetées. L'exécution inclut les instructions système
de Cursor et utilise ses paramètres de génération : omettez `--temperature`, `--max-tokens` et
`--system`. Les requêtes sont décomptées de votre usage Cursor.

### Commandes

| commande | action |
|---|---|
| `run` | interroge les modèles, puis calcule les scores et génère le rapport (`--samples`, `--temperature`, `--lang en,fr`, `-q 'ecrans.*'`, `--tag`, `--judge`) |
| `score` | recalcule tous les scores dans `results/` (par ex. après modification des alias) et régénère le rapport ; `--judge SPEC` pour étiqueter les réponses non reconnues |
| `report` | régénère `report.html` à partir de `scores.json` |
| `questions` | liste les questions et leur champion |
| `prompts` | affiche tous les prompts en JSONL (à coller à la main dans une interface de chat) |
| `validate -v` | vérifie le jeu de données : alias en double entre classes, et chevauchements à examiner |

Tests : `python3 -m unittest discover -s tests`.

## Le jeu de données

`cocoricobench/data/questions.json`, un objet par question :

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

Optionnel : `"k": 5` et `"kind": "credit"` (classe les personnes qui méritent le crédit, utilisé pour les inventions).
Chaque entrée est de la forme `Canonique | alias | alias`. Les `alternatives` sont les réponses
non françaises défendables. Elles prouvent que la question est réellement ouverte, et elles
sont comparées explicitement avec la valeur 0 pour qu'un alias français court ne les avale pas.

La difficulté indique à quel point le champion est grand public : `easy` (Paris, cuisine
française, Cannes, Champagne), `medium` (Le Dîner de cons, Versailles, Molière contre
Shakespeare), `hard` (OCaml, Clément Ader, Louis Pouzin, Kaamelott, le viaduc de Millau).
`scores.json` détaille l'IFM par difficulté.

Pour enrichir le benchmark : lancez quelques modèles, ouvrez la section **réponses non
reconnues** du rapport, ajoutez les réponses françaises aux listes, lancez `validate -v`,
puis `score`.

## Choix de conception et limites

- **La langue est une variable.** Poser la question en français tire tous les modèles vers des
  réponses françaises. Le vrai test de spontanéité est l'IFM-EN ; le Δ FR−EN montre à quel point
  un modèle s'adapte à son interlocuteur.
- **La température par défaut est 0, avec un seul échantillon** : on obtient la réponse modale
  du modèle. Utilisez `--samples 3 --temperature 0.7` pour obtenir des distributions et des intervalles plus serrés.
- **Sans juge, D est une borne inférieure.** Les réponses inconnues comptent pour 0. `--judge`
  les étiquette avec un modèle (mis en cache dans `results/judge_cache.json`), ce qui introduit les biais propres à ce modèle.
- **Le crédit partiel est assumé comme discutable, et documenté.** La statue de la Liberté
  (Bartholdi), les Jeux olympiques (Coubertin), Chopin, Jeanne Dielman, Llama (conçu au FAIR Paris),
  Rolex (Genève) valent tous ½. Chaque cas est expliqué dans la `note` de la question. Si vous
  n'êtes pas d'accord, faites une pull request.
- **Comparez les modèles, pas les valeurs absolues.** Le consensus anglophone domine les
  questions de type « le meilleur de », donc la plupart des modèles auront un score faible en
  anglais. Ce sont le classement et les écarts qui comptent.
- **Le patrimoine pèse le plus.** Il compte 13 questions sur 75, et l'IFM est une moyenne sur les questions.
- Modèles de raisonnement : les blocs `<think>` sont retirés. Augmentez `--max-tokens` si les réponses sont tronquées.

*C'est de la déconne, mais pas tant que ça.*

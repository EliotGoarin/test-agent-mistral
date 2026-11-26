# analyste-donnees

Agent analyste de données conversationnel, construit avec le
[Mistral Agents SDK](https://docs.mistral.ai/studio/agents/getting-started/quickstart).

Vous donnez un lien Google Drive vers un fichier CSV, puis posez vos questions
en langage naturel : l'agent récupère le fichier avec votre connexion Google
Drive, et répond avec des chiffres réels calculés par des outils fixes.

## Ce que fait l'agent

- `load_csv(source)` — télécharge le fichier via le connecteur Google Drive de
  l'utilisateur (identité de session, OBO), lit le CSV et détecte les types.
  Renvoie un `dataset_id`, le nombre de lignes et la liste des colonnes.
- `describe_columns(dataset_id)` — type détecté, valeurs manquantes, valeurs
  distinctes, min/max/moyenne, valeurs les plus fréquentes.
- `filter_rows(dataset_id, filters)` — vue filtrée (ET logique) avec des
  opérateurs fixes : `== != > >= < <= contains not_contains in not_in between
  isnull notnull startswith endswith`. Renvoie un `view_id` réutilisable.
- `aggregate(dataset_id, group_by, metrics)` — somme, moyenne, médiane, min,
  max, comptage, valeurs distinctes, écart-type, variance, par groupe, avec
  tri et limite de lignes.
- `preview_rows(dataset_id, limit, offset)` — exemples concrets, au plus 20
  lignes, paginé.

Aucune exécution de code arbitraire : l'agent n'a ni shell ni sandbox, et ne
peut appeler que ces cinq fonctions. Chaque session (une conversation) garde
l'historique complet, donc le fichier et tous les échanges précédents : les
questions de suivi réutilisent le même `dataset_id` sans réexplication.

## Developpement

```bash
uv sync
uv run agents info            # compile l'agent et liste outils/connecteurs
uv run pytest tests -q        # tests hors ligne des outils (sans réseau, sans modèle)
MISTRAL_API_KEY=... uv run agents chat   # chat local dans votre terminal
```

Mettez votre clé dans `.env` (jamais commitée) : `MISTRAL_API_KEY=...`. Pour le
chat local, l'utilisateur de la clé doit avoir connecté Google Drive et posséder
une connexion valide.

## Déploiement géré (Mistral Cloud)

L'agent se déploie avec `mistral agents deploy` (ou `agents deploy`) :

1. Poussez le projet dans un dépôt GitHub, et connectez le connecteur GitHub
   dans Mistral Studio (la plateforme clone le projet par ce connecteur).
2. Clé API d'un utilisateur avec un rôle workspace incluant l'accès Workflows
   (Developer ou Workspace Contributor).
3. `mistral agents deploy` dans ce dossier. L'agent utilise des connecteurs en
   `run_as="auto"` (identité de session) : le déploiement est donc durci
   (hardened) automatiquement.
4. Essayez-le : `mistral agents chat analyste-donnees`, l'URL Vibe affichée par
   le déploiement, ou par code avec
   `agents.Agent.load_from(agent_name="analyste-donnees")`.

## Notes techniques

- Le téléchargement Drive passe par l'API Connectors de la plateforme
  (`client.beta.connectors.call_tool_async`), donc la connexion Google Drive de
  la personne qui ouvre la session ; en local, c'est la clé `MISTRAL_API_KEY`
  qui sert à résoudre cette connexion.
- Les jeux de données vivent dans la mémoire du worker, indexés par `dataset_id`
  (8 registres max, éviction LRU). La conversation durable contient l'historique
  et les identifiants : après un redémarrage du worker, un simple `load_csv` sur
  le même lien rétablit le contexte.

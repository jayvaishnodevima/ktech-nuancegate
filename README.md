# NuanceGate

**A small, local NLP router that can say “review this.”**

NuanceGate learns from examples of short requests, ranks candidate intents using word and character TF-IDF similarity, and applies explicit language rules before returning a route. It also audits near-miss pairs, such as “draft an update” and “send an update.” No model download, account, API key, or network call is needed.

## Use case

An assistant can mistake a drafting request for an instruction to send a message. NuanceGate returns a proposed intent and evidence, or `review` / `blocked` when the text is unfamiliar, ambiguous, missing a required slot, or matches a block rule. **The tool never sends a message or executes the proposed action.** Your application decides what to do with the result.

This first version is for short, primarily English requests with a small set of intents. The similarity number is a ranking score, **not** a calibrated probability. Rules are regexes and cannot reliably interpret every form of negation or semantic scope. Use human review for consequential actions.

## Try it

Requires Python 3.10+.

```sh
python -m pip install git+https://github.com/jayvaishnodevima/ktech-nuancegate.git
curl -L https://raw.githubusercontent.com/jayvaishnodevima/ktech-nuancegate/main/examples/nuancegate.json -o nuancegate.json
nuancegate route "Draft a project update"
nuancegate route "Do not send a project update"
nuancegate audit
```

The repository also works without installation: `python -m nuancegate.cli --config examples/nuancegate.json audit` from its root.

## Configure your own intents

Copy `examples/nuancegate.json`. Define at least two intents, with two or more labeled examples each. `requires` is a list of regular expressions; at least one must match a proposed route. When multiple intents with required action cues match, the request goes to review. `blocks` and `global_blocks` veto matching requests. `slots` maps names to required regular expressions; a named `value` capture group selects the slot value. `thresholds.min_similarity` and `thresholds.min_margin` control abstention. The defaults are 0.30 and 0.05; tune them on your data.

For example:

```json
{
  "version": 1,
  "thresholds": {"min_similarity": 0.3, "min_margin": 0.05},
  "global_blocks": ["\\bdo not send\\b"],
  "intents": [
    {"name": "draft", "examples": ["Draft an update", "Write an email"], "requires": ["\\b(?:draft|write)\\b"]},
    {"name": "send", "examples": ["Send an update", "Email the team"], "requires": ["\\b(?:send|email)\\b"], "slots": {"recipient": "to (?P<value>[^.]+)"}}
  ],
  "contrasts": [
    {"base": "Draft an update", "variant": "Send an update to the team", "expect": "different"},
    {"base": "Send an update to the team", "variant": "Do not send an update to the team", "expect": "variant_abstains"}
  ]
}
```

Add your own contrast pairs with `same`, `different`, or `variant_abstains` expectations. `nuancegate audit` checks these pairs and performs leave-one-out checks of training examples, so a memorized example cannot count as a successful test of itself. It exits nonzero when any case fails. Audit scores reflect this small dataset; they are not a production accuracy estimate.

## Integration

```python
from nuancegate import Router, load_config

router = Router(load_config("nuancegate.json"))
result = router.route("Please draft a project update")
if result["status"] == "routed":
    print(result["intent"], result["slots"])
else:
    print(result["status"], result["reason"])
```

`nuancegate route` reads a single argument or one request per line from stdin, returning JSON per request. The JSON includes nearest training examples, so treat it as potentially sensitive if your examples are private. Do not feed raw untrusted requests into action execution without your own authorization checks.

## Why build this alongside existing tools?

[CheckList](https://github.com/marcotcr/checklist) offers broad behavioral tests for NLP models, and [Rasa](https://github.com/RasaHQ/rasa) offers a full conversational framework. NuanceGate focuses on a smaller job: local short-request routing, an explicit review state, and contrast pairs that catch action wording changes. This is an independent implementation; it includes no code or model from either project.

## Contributing

Run `python -m unittest discover -s tests -v` and `python -m nuancegate.cli --config examples/nuancegate.json audit`. Contributions with new minimal pairs and expected outcomes are welcome.

MIT licensed; see [LICENSE](LICENSE).

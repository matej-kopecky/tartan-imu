# Experiment log

One row per run. Val scores come from `timu.metric.score_detailed` on the val split (see CLAUDE.md:
not normalized to all-zeros = 1.0). Run outputs (checkpoints, OOF predictions) go in
`experiments/<run-name>/` (gitignored).

| date | run | model / change | val score | AVE car/dog/drone/human | ATE20 car/dog/drone/human | LB public / private | notes |
|---|---|---|---|---|---|---|---|

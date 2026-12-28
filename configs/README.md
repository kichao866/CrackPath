# Experiment settings

- [training-environment.json](training-environment.json) records the software and GPU environment.
- [training](training/) contains seed-specific configurations and epoch histories.
- [search.json](search.json) sets the deployed local search weights.
- [gate.json](gate.json) stores the selected coefficients for restoration ranking.
- [replay_choice.json](replay_choice.json) records the comparison with a separately refitted ranking network. The deployed policy comes from the joint checkpoint.
- [release.json](release.json) records the frozen study design and original artifact digests. The digest inventory for the distributed weights is in [checkpoints/manifest.json](../checkpoints/manifest.json).


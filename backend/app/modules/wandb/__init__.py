"""Developer 5: Weights & Biases experiment analysis (``ExperimentService`` provider).

    service.py   WandbExperimentService - the provider the backend loads
    client.py    blocking wandb.Api wrapper -> contract models
    analysis.py  pure helpers: cleaning, downsampling, trends, config diff, summaries

Importing this package does not import ``wandb`` (it is loaded on first use).
"""

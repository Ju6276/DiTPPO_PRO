import wandb
wandb.init(project="test-project")
wandb.log({"accuracy": 0.9})
wandb.finish()

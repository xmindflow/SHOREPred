from torch import nn
import torch
import tqdm
import utils
import os
import logging
import time
import json
from torch.utils.tensorboard import SummaryWriter
join = os.path.join


# torch.backends.cuda.enable_cudnn_sdp(False)

args = utils.arg_parser()

experiment_name, args.checkpoint_path = utils.get_experiment_name(args)
os.makedirs(join(args.checkpoint_path, experiment_name, "logs"), exist_ok=True)

################ LOGGER SETUP ################
if os.path.exists(join(args.checkpoint_path, experiment_name, "logs", "train.log")):
    # go iteratively until the file does not exist
    print(f"Log file already exists, creating a new one with a different name.")
    i = 1
    while os.path.exists(
        join(args.checkpoint_path, experiment_name, "logs", f"train_{i}.log")
    ):
        i += 1
    utils.setup_logging(
        join(args.checkpoint_path, experiment_name, "logs", f"train_{i}.log")
    )
else:
    print(f"Log file does not exist, creating a new one.")
    utils.setup_logging(
        join(args.checkpoint_path, experiment_name, "logs", "train.log")
    )

utils.print_args(args)

if args.seed is not None and args.seed >= 0:
    utils.seed_everything(args.seed)
    logging.info(f"Set random seed to {args.seed}")
    
train_dataset, val_dataset, test_dataset = utils.get_datasets(args)

writer = SummaryWriter(
    os.path.join(args.checkpoint_path, experiment_name, "tensorboard")
)

trainer = utils.get_trainer_class(args, [train_dataset, val_dataset, test_dataset], writer, experiment_name)

metadata_path = os.path.join(args.checkpoint_path, experiment_name, "experiment.json")
with open(metadata_path, "w") as metadata_file:
    json.dump(
        {
            "arguments": vars(args),
            "model": trainer.model_metadata,
            "created_at_unix": time.time(),
        },
        metadata_file,
        indent=2,
    )

trainer.start_training()

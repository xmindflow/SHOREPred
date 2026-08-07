#!/usr/bin/env bash
# Train the spatial masked-set SHORE predictor.
#
# This is the exact configuration reported in the paper: sparse-input,
# dense-output training with shell-wise gradient dropping, rotation-consistent
# SHORE supervision, and combined coefficient + signal losses.
#
# Update `data_path` and `checkpoint_path` for your machine before running.

set -euo pipefail

############################
# Paths
############################
data_path="./data/HCP100_compact"          # output of preprocess_raw_to_compact.py
checkpoint_path="./checkpoints"            # experiment outputs are written here
load_checkpoint_path="None"                # set to a .pth file to resume

############################
# Training
############################
n_epochs=40                                # unused when step_training=1
n_steps=250000                             # paper: 250,000 optimization steps
step_training=1
epoch_step_interval=10000                  # steps per logical epoch (validation/scheduler)
train_batch_size=512                       # paper: batch size 512
val_batch_size=256
train_num_workers=16
train_prefetch_factor=2
seed=12345
lr=0.001                                   # paper: 1e-3
optimizer="adam"
weight_decay=0.0001                        # paper: 1e-4
scheduler="decay"                          # polynomial decay, power 0.9
amp=0
compile=0
save_interval=1
grad_clip_norm=12

############################
# Model
############################
network="spatial_invariant_att_set_lite_strong"
trainer="BaseTrainerFinalMask"             # sparse-input, dense-output training
device="cuda"
use_bval_as_input=1                        # measurement feature D = 5
use_spatial_context=1                      # 3x3x3 spatial neighbor attention

############################
# Dataset
############################
dataset_type="base_final_ram_compact_neighbor"
patient_list="whole"                       # 80 train / 10 val / 10 test subjects
rand_drop=0.25                             # paper: rotation augmentation probability 0.25
shuffle=0                                  # gradient order is never permuted
rotate_bvecs=1                             # rotation-consistent SHORE augmentation
signal_drop=1                              # shell-wise gradient dropping
center_only=0
whole_brain=1
eval_data_in_ram=1

############################
# Loss
############################
loss_function="combined"
shore_coeff_loss="mse"
shore_huber_delta=1.0
reconstructed_signal_loss="mse"
signal_huber_delta=1.0
shore_loss_weight=1.0                      # paper: lambda_c = 1
signal_loss_weight=10.0                    # paper: lambda_s = 10
query_based_loss=0
all_signals_masked=1                       # supervise the full dense signal

############################
# Evaluation
############################
selection_metric="MSE_signal_patient_macro"
deterministic_rotated_val_count=0
eval_num_workers=16

############################
# Misc
############################
name="None"
show_progress=1
progress_loss_interval=1

args=(
    --checkpoint_path "$checkpoint_path"
    --load_checkpoint_path "$load_checkpoint_path"
    --data_path "$data_path"

    --n_epochs "$n_epochs"
    --n_steps "$n_steps"
    --step_training "$step_training"
    --epoch_step_interval "$epoch_step_interval"
    --train_batch_size "$train_batch_size"
    --val_batch_size "$val_batch_size"
    --train_num_workers "$train_num_workers"
    --train_prefetch_factor "$train_prefetch_factor"
    --seed "$seed"
    --lr "$lr"
    --optimizer "$optimizer"
    --weight_decay "$weight_decay"
    --scheduler "$scheduler"
    --amp "$amp"
    --compile "$compile"
    --save_interval "$save_interval"
    --grad_clip_norm "$grad_clip_norm"

    --network "$network"
    --trainer "$trainer"
    --device "$device"
    --use_bval_as_input "$use_bval_as_input"
    --use_spatial_context "$use_spatial_context"

    --dataset_type "$dataset_type"
    --patient_list "$patient_list"
    --rand_drop "$rand_drop"
    --shuffle "$shuffle"
    --rotate_bvecs "$rotate_bvecs"
    --signal_drop "$signal_drop"
    --center_only "$center_only"
    --whole_brain "$whole_brain"
    --eval_data_in_ram "$eval_data_in_ram"

    --loss_function "$loss_function"
    --shore_coeff_loss "$shore_coeff_loss"
    --shore_huber_delta "$shore_huber_delta"
    --reconstructed_signal_loss "$reconstructed_signal_loss"
    --signal_huber_delta "$signal_huber_delta"
    --shore_loss_weight "$shore_loss_weight"
    --signal_loss_weight "$signal_loss_weight"
    --query_based_loss "$query_based_loss"
    --all_signals_masked "$all_signals_masked"

    --selection_metric "$selection_metric"
    --deterministic_rotated_val_count "$deterministic_rotated_val_count"
    --eval_num_workers "$eval_num_workers"

    --name "$name"
    --show_progress "$show_progress"
    --progress_loss_interval "$progress_loss_interval"
)

python main.py "${args[@]}" "$@"

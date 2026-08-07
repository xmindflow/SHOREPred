import io
import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler
import os
import logging
from torchinfo import summary
from glob import glob
from tqdm.auto import tqdm
import json
import time
from contextlib import redirect_stderr
from fvcore.nn import FlopCountAnalysis

from evaluation import evaluate_model_final, evaluate_model_rotation_suite
from utils import batch_to_device, build_inputs
from dataset import SPATIAL_DIM
from models import StrongLiteSpatialInvariantAttentionSet3D
from losses import *


class BaseTrainerFinal(nn.Module):
    NAME = "BaseTrainerFinal"
    CHECKPOINT_VERSION = 1

    def __init__(self, args, datasets, writer, experiment_name):
        super(BaseTrainerFinal, self).__init__()
        self.args = args

        neighbor_dataset_types = {
            "base_final_mmap_neighbor",
            "base_final_mmap_compact_neighbor",
            "base_final_ram_compact_neighbor",
        }
        if self.args.dataset_type in neighbor_dataset_types and not self.args.center_only:
            self.spatial_dim = SPATIAL_DIM
        else:
            self.spatial_dim = None

        self.train_dataset = datasets[0]
        self.val_dataset = datasets[1]
        self.test_dataset = datasets[2]
        self.device = torch.device(args.device)

        self.shore_mu = self.train_dataset.shore_mu.to(
            self.device, dtype=torch.float32)
        self.shore_std = self.train_dataset.shore_std.to(
            self.device, dtype=torch.float32)

        self.net: nn.Module = self._get_network()
        self.model_metadata = {}
        self._log_model_summary()

        self.loss_func = self._get_loss_function()

        self.writer = writer
        self.experiment_name = experiment_name
        self.epoch_counter = 0
        self.step_counter = 0
        self.grad_scaler = GradScaler(
            self.device.type, enabled=True) if args.amp else None
        self.opt: torch.optim.Optimizer = self._get_optimizer()
        self.scheduler: torch.optim.lr_scheduler._LRScheduler = self._get_scheduler()
        logging.info(
            f"Initialized trainer {self.NAME}"
        )
        self.best_mse_val = float('inf')

    def forward(self, voxels, *args, **kwargs):
        return self.net(voxels, *args, **kwargs)

    def save_checkpoint(self, delete_old=False, save_best=False):
        save_path_name = f"checkpoint_epoch_{self.epoch_counter}.pth" if not save_best else f"best_checkpoint_epoch_{self.epoch_counter}_MSE_{self.best_mse_val:.6f}.pth"
        old_glob_phrase = "best_checkpoint_epoch_*" if save_best else "checkpoint_epoch_*"
        if delete_old:
            old_checkpoint_path = sorted(
                glob(
                    os.path.join(
                        self.args.checkpoint_path,
                        self.experiment_name,
                        "checkpoints",
                        old_glob_phrase,
                    )
                )
            )
            for old_checkpoint in old_checkpoint_path:
                os.remove(old_checkpoint)

        checkpoint = {
            "checkpoint_version": self.CHECKPOINT_VERSION,
            "epoch": self.epoch_counter,
            "model_state_dict": self._module_state_dict(self.net),
            "optimizer_state_dict": self.opt.state_dict(),
            "step": self.step_counter,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "grad_scaler_state_dict": self.grad_scaler.state_dict() if self.grad_scaler else None,
            "best_mse_val": self.best_mse_val,
        }
        checkpoint.update(self._checkpoint_extra_state())
        checkpoint_path = os.path.join(
            self.args.checkpoint_path, self.experiment_name, "checkpoints"
        )
        os.makedirs(checkpoint_path, exist_ok=True)
        torch.save(
            checkpoint,
            os.path.join(
                checkpoint_path, save_path_name
            ),
        )
        logging.info(
            f"Checkpoint saved at epoch {self.epoch_counter}, step {self.step_counter}"
        )

    def load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No checkpoint found at {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if checkpoint.get("checkpoint_version") != self.CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint version in {checkpoint_path}; "
                f"expected {self.CHECKPOINT_VERSION}."
            )

        self.net.load_state_dict(checkpoint["model_state_dict"])
        self.opt.load_state_dict(checkpoint["optimizer_state_dict"])
        self._load_optional_state(
            "scheduler", self.scheduler, checkpoint["scheduler_state_dict"]
        )
        self._load_optional_state(
            "grad scaler", self.grad_scaler, checkpoint["grad_scaler_state_dict"]
        )

        self.epoch_counter = checkpoint["epoch"]
        self.step_counter = checkpoint["step"]
        self.best_mse_val = checkpoint["best_mse_val"]
        self._load_checkpoint_extra_state(checkpoint)
        self._move_optimizer_state_to_device()
        logging.info(
            f"Checkpoint loaded from {checkpoint_path} at epoch "
            f"{self.epoch_counter}, step {self.step_counter}"
        )

    def _checkpoint_extra_state(self):
        return {}

    def _load_checkpoint_extra_state(self, checkpoint):
        return None

    @staticmethod
    def _module_state_dict(module):
        original_module = getattr(module, "_orig_mod", module)
        return original_module.state_dict()

    @staticmethod
    def _load_optional_state(name, component, state):
        if (component is None) != (state is None):
            raise ValueError(
                f"Checkpoint {name} state does not match the current configuration."
            )
        if component is not None:
            component.load_state_dict(state)

    def _move_optimizer_state_to_device(self):
        for state in self.opt.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(self.device)

    def begin_initialization(self):
        """
        This method is called at the beginning of the trainer.
        It can be used to initialize the optimizer, scheduler, etc.
        """
        self.net = self.net.to(self.device)

        if self.args.load_checkpoint_path:
            self.load_checkpoint(self.args.load_checkpoint_path)

        if self.args.compile:
            self.net = torch.compile(self.net)

        logging.info(
            f"Trainer {self.NAME} initialized with optimizer {self.args.optimizer} and learning rate {self.args.lr}"
        )

    def _create_seeded_dataloader(self, dataset, batch_size, shuffle=True, num_workers=4):
        """
        Creates a DataLoader for the a dataset.
        """
        from utils import create_seeded_dataloader

        dataloader_args = dict(
            shuffle=shuffle,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=True,
            batch_size=batch_size,
        )
        if num_workers > 0:
            dataloader_args["persistent_workers"] = True
            dataloader_args["prefetch_factor"] = self.args.train_prefetch_factor
        return create_seeded_dataloader(self.args, dataset, **dataloader_args)

    def _create_infinite_uniform_dataloader(self, dataset, batch_size, seed=0, num_workers=4):
        """
        Creates a DataLoader for the a dataset using the InfiniteUniformSampler.
        """
        from utils import make_infinite_uniform_dataloader

        return make_infinite_uniform_dataloader(
            dataset,
            seed=seed,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=self.args.train_prefetch_factor,
        )

    def begin_task(self):
        """
        This method is called at the beginning of the task.
        It can be used to initialize the dataloaders, schedulers, etc.
        """
        if self.args.step_training:
            logging.info(
                f"Creating dataloaders using step based method."
            )
            self.train_dataloader = self._create_infinite_uniform_dataloader(
                self.train_dataset,
                batch_size=self.args.train_batch_size,
                seed=self.args.seed,
                num_workers=self.args.train_num_workers,
            )
            self.pbar = tqdm(
                total=(self.args.n_steps - self.step_counter),
                desc="Step Training",
                disable=not self.args.show_progress,
                mininterval=0.2,
            )
        else:
            logging.info(
                f"Creating dataloaders using epoch based method."
            )
            self.train_dataloader = self._create_seeded_dataloader(
                self.train_dataset,
                batch_size=self.args.train_batch_size,
                shuffle=True,
                num_workers=self.args.train_num_workers,
            )
            self.pbar = tqdm(
                self.train_dataloader,
                total=(self.args.n_epochs-self.epoch_counter) *
                len(self.train_dataloader),
                desc="Epoch Training",
                disable=not self.args.show_progress,
                mininterval=0.2,
            )

        if not self.args.show_progress:
            logging.info(
                f"Dataloaders created for training."
            )

    def train_single_epoch(self):
        self.net.train()
        loss_stats = self._new_loss_stats()

        self.pbar.set_description(f"Epoch {self.epoch_counter} Training")

        for batch in self.train_dataloader:
            inputs, batch = self._before_forward(batch)
            loss, loss_weights, output = self._inside_amp_context(
                inputs, batch)
            self._backward_and_log(loss, loss_weights, loss_stats)
            self.step_counter += 1

        return loss_stats

    @torch.inference_mode()
    def validate(self, mode="val", best=False, save_best=True):
        was_training = self.net.training
        self.net.eval()
        try:
            results = self._evaluate(mode)
            metric = self._validation_metric(results)

            if mode == "val" and save_best:
                self._save_best_checkpoint(metric)

            self._log_validation_results(results, mode)
            if mode == "test":
                self._write_test_results(results, best)
            return metric
        finally:
            self.net.train(was_training)

    def _evaluate(self, mode):
        evaluation_fn = (
            evaluate_model_rotation_suite
            if mode == "val"
            and getattr(self.args, "deterministic_rotated_val_count", 0) > 0
            else evaluate_model_final
        )
        kwargs = dict(
            dataset=self.val_dataset if mode == "val" else self.test_dataset,
            model=self.net,
            device=self.device,
            verbose=self.args.show_progress,
            amp=self.args.amp,
            batch_size=self.args.val_batch_size,
            mode=mode,
            use_bval_as_input=self.args.use_bval_as_input,
            dim=self.spatial_dim,
            num_workers=getattr(self.args, "eval_num_workers", 8),
        )
        if evaluation_fn is evaluate_model_rotation_suite:
            kwargs["rotation_count"] = getattr(
                self.args, "deterministic_rotated_val_count", 0
            )
        return evaluation_fn(**kwargs)

    def _validation_metric(self, results):
        metric = getattr(self.args, "selection_metric", "MSE_signal_patient_macro")
        return results[metric] if metric in results else results["MSE_signal"]

    def _save_best_checkpoint(self, metric):
        if metric >= self.best_mse_val:
            return
        self.best_mse_val = metric
        self.save_checkpoint(delete_old=True, save_best=True)
        logging.info(
            f"New best model found at epoch {self.epoch_counter} "
            f"with MSE {self.best_mse_val:.6f}. Checkpoint saved."
        )

    def _log_validation_results(self, results, mode):
        step = self.epoch_counter if mode == 'val' else 1
        for key, value in results.items():
            if key == "patient_metrics":
                continue
            self.writer.add_scalar(
                f"{mode}_metrics/{key}", value, step)

        for subject_name, patient_result in results.get(
            "patient_metrics", {}
        ).items():
            for key, value in patient_result.items():
                self.writer.add_scalar(
                    f"{mode}_patient_metrics/{subject_name}/{key}",
                    value,
                    step,
                )

    def _write_test_results(self, results, best):
        json_path = os.path.join(
            self.args.checkpoint_path, self.experiment_name, "results")
        os.makedirs(json_path, exist_ok=True)
        json_name = f"test_results_epoch_{self.epoch_counter}.json" if not best else f"test_results_best_model_epoch_{self.epoch_counter}_MSE_val_{self.best_mse_val:.6f}.json"
        with open(os.path.join(json_path, json_name), "w") as f:
            json.dump(results, f, indent=4)

    def _before_forward(self, batch):
        batch = batch_to_device(batch, self.device)
        # if it is rotated a new shore matrix and coeff needs to be calculated for the loss
        batch = self._shore_matrix_update(batch)
        inputs = build_inputs(
            batch, self.args.use_bval_as_input, self.spatial_dim)
        # self.check_finite("inputs", inputs)
        # self.check_true_reconstruction(batch)

        self.opt.zero_grad(set_to_none=True)
        return inputs, batch

    # def check_finite(self, name: str, x: torch.Tensor):
    #     if not torch.isfinite(x).all():
    #         bad = ~torch.isfinite(x)
    #         raise RuntimeError(
    #             f"{name} contains non-finite values. "
    #             f"bad={bad.sum().item()}, shape={tuple(x.shape)}"
    #         )

    # @torch.no_grad()
    # def check_true_reconstruction(self, batch):
    #     phi = batch["shore_phi_matrix"].float()        # (B, G, 50)
    #     coeff = batch["shore_coeff"].float()           # (B, 50)
    #     signal = batch["norm_sig"].float().squeeze(-1)  # (B, G)

    #     signal_from_coeff = torch.bmm(
    #         phi,
    #         coeff.unsqueeze(-1),
    #     ).squeeze(-1)

    #     mse = torch.mean((signal_from_coeff - signal) ** 2, dim=1)

    #     print("true recon mse mean:", mse.mean().item())
    #     print("true recon mse max:", mse.max().item())
    #     print("signal_from_coeff min/max:",
    #           signal_from_coeff.min().item(),
    #           signal_from_coeff.max().item())
    #     print("signal target min/max:",
    #           signal.min().item(),
    #           signal.max().item())

    # @torch.no_grad()
    # def monitor_signal_loss(self, pred_z, target_z, phi, shore_mu, shore_scale):
    #     pred_c = pred_z.float() * shore_scale.float() + shore_mu.float()
    #     true_c = target_z.float() * shore_scale.float() + shore_mu.float()

    #     pred_signal = torch.bmm(phi.float(), pred_c.unsqueeze(-1)).squeeze(-1)
    #     true_signal = torch.bmm(phi.float(), true_c.unsqueeze(-1)).squeeze(-1)

    #     print("pred_z min/max:", pred_z.min().item(), pred_z.max().item())
    #     print("pred_c min/max:", pred_c.min().item(), pred_c.max().item())
    #     print("pred_signal min/max:", pred_signal.min().item(),
    #           pred_signal.max().item())
    #     print("signal MSE to fitted target:",
    #           torch.mean((pred_signal - true_signal) ** 2).item())

    def _inside_amp_context(self, inputs, batch):
        with torch.autocast(self.device.type, enabled=bool(self.args.amp)):
            output = self.net(inputs)
            loss, loss_weights = self.loss_func(output, batch)
        return loss, loss_weights, output

    def _new_loss_stats(self):
        return {"count": 0, "total": None, "details": {}}

    def _backward_and_log(self, loss, loss_weights, loss_stats):
        main_loss = 0.0
        for key, value in loss.items():
            main_loss += loss_weights[f"{key}_weight"] * value
            detached_value = value.detach().float()
            if key in loss_stats["details"]:
                loss_stats["details"][key].add_(detached_value)
            else:
                loss_stats["details"][key] = detached_value.clone()

        detached_main_loss = main_loss.detach().float()
        if loss_stats["total"] is None:
            loss_stats["total"] = detached_main_loss.clone()
        else:
            loss_stats["total"].add_(detached_main_loss)
        loss_stats["count"] += 1
        current_step = self.step_counter + 1

        if self.grad_scaler:
            self.grad_scaler.scale(main_loss).backward()
            self.grad_scaler.unscale_(self.opt)
            # clip if you see instabilities in training (make it lower)
            torch.nn.utils.clip_grad_norm_(
                self.net.parameters(), self.args.grad_clip_norm)
            self.grad_scaler.step(self.opt)
            self.grad_scaler.update()
        else:
            main_loss.backward()
            # clip if you see instabilities in training (make it lower)
            torch.nn.utils.clip_grad_norm_(
                self.net.parameters(), self.args.grad_clip_norm)
            self.opt.step()

        if self.args.show_progress:
            progress_interval = max(
                1, int(getattr(self.args, "progress_loss_interval", 50))
            )
            if current_step == 1 or current_step % progress_interval == 0:
                postfix_dict = self._loss_stats_for_logging(loss_stats)
                postfix_dict["lr"] = self.opt.param_groups[0]["lr"]
                self.pbar.set_postfix(
                    postfix_dict,
                    refresh=False,
                )
            self.pbar.update()

        elif self.step_counter % 250 == 0:  # Log every 250 steps
            logged_losses = self._loss_values_for_logging(main_loss, loss)
            other_loss_str = ", ".join(
                [f"{key}: {logged_losses[key]:.4f}" for key in loss]
            )
            logging.info(
                f"Step {self.step_counter}/{self.args.n_steps}, "
                f"Loss: {logged_losses['total']}, {other_loss_str}"
            )

    @staticmethod
    def _loss_stats_for_logging(loss_stats):
        count = loss_stats["count"]
        keys = list(loss_stats["details"])
        totals = [loss_stats["total"], *
                  (loss_stats["details"][key] for key in keys)]
        values = torch.stack(totals).float().div(count).cpu().tolist()
        return {
            "loss": values[0],
            **{f"loss_{key}": value for key, value in zip(keys, values[1:])},
        }

    @staticmethod
    def _loss_values_for_logging(main_loss, loss):
        keys = list(loss)
        values = torch.stack(
            [main_loss.detach(), *(loss[key].detach() for key in keys)]
        ).float().cpu().tolist()
        return {"total": values[0], **dict(zip(keys, values[1:]))}

    def _log_loss_stats(self, loss_stats):
        count = loss_stats["count"]
        if count == 0:
            return
        for key, total in loss_stats["details"].items():
            self.writer.add_scalar(
                f"train/epoch_loss_{key}", (total /
                                            count).item(), self.epoch_counter
            )
        self.writer.add_scalar(
            "train/total_loss", (loss_stats["total"] /
                                 count).item(), self.epoch_counter
        )

    def _step_scheduler(self, validation_metric):
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(validation_metric)
        else:
            self.scheduler.step()

    def step_training_loop(self):
        """
        This method implements the step wise training loop.
        """
        self.net.train()
        it = iter(self.train_dataloader)
        start_time = time.time()
        loss_stats = self._new_loss_stats()

        while self.step_counter < self.args.n_steps:
            batch = next(it)
            inputs, batch = self._before_forward(batch)

            loss, loss_weights, output = self._inside_amp_context(
                inputs, batch)
            # self.monitor_signal_loss(output, batch["shore_coeff_norm"], batch["shore_phi_matrix"], self.shore_mu, self.shore_std)

            self._backward_and_log(loss, loss_weights, loss_stats)
            self.step_counter += 1

            completed_interval = self.step_counter % self.args.epoch_step_interval == 0
            final_partial_interval = self.step_counter == self.args.n_steps
            if completed_interval or final_partial_interval:
                self.epoch_counter += 1
                validation_metric = self.validate(mode="val", save_best=False)
                self._step_scheduler(validation_metric)
                self._save_best_checkpoint(validation_metric)
                self._log_loss_stats(loss_stats)
                if self.epoch_counter % self.args.save_interval == 0:
                    self.save_checkpoint()
                logging.info(
                    f"Finished epoch {self.epoch_counter} at step {self.step_counter} which completed in {time.time() - start_time:.2f} seconds. "
                )
                loss_stats = self._new_loss_stats()
                start_time = time.time()

    @torch.no_grad()
    def _shore_matrix_update(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mask = batch["augmented_bvecs"]

        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return batch

        bval = batch["bval"].squeeze(-1).index_select(0, idx)
        bvec = batch["bvec"].index_select(0, idx)
        old_phi = batch["shore_phi_matrix"].index_select(0, idx)
        coeff = batch["shore_coeff"].index_select(0, idx)

        rotated_phi = shore_matrix_torch(bvals=bval, bvecs=bvec)
        signal = torch.bmm(old_phi, coeff.unsqueeze(-1)).squeeze(-1)
        At = rotated_phi.transpose(-1, -2)
        AtA = torch.bmm(At, rotated_phi)
        AtB = torch.bmm(At, signal.unsqueeze(-1))
        # coeff_rotated = torch.linalg.solve(AtA, AtB).squeeze(-1)
        L, info = torch.linalg.cholesky_ex(AtA, check_errors=False)
        coeff_rotated = torch.cholesky_solve(AtB, L).squeeze(-1)

        # coeff_rotated = torch.empty_like(coeff)
        # valid = info == 0
        # if valid.any():
        #     coeff_rotated[valid] = torch.cholesky_solve(
        #         AtB[valid], L[valid]
        #     ).squeeze(-1)
        # if (~valid).any():
        #     logging.warning(
        #         "Cholesky solve failed for %d rotated samples; using least-squares fallback.",
        #         int((~valid).sum().item()),
        #     )
        #     coeff_rotated[~valid] = torch.linalg.lstsq(
        #         rotated_phi[~valid], signal[~valid].unsqueeze(-1)
        #     ).solution.squeeze(-1)

        coeff_norm_rotated = (coeff_rotated - self.shore_mu) / self.shore_std

        batch["shore_phi_matrix"].index_copy_(0, idx, rotated_phi)
        batch["shore_coeff_norm"].index_copy_(0, idx, coeff_norm_rotated)
        return batch

    def start_training(self):
        self.begin_initialization()
        self.begin_task()

        if self.args.step_training:
            logging.info("Starting step-based training.")
            self.step_training_loop()
        else:
            logging.info("Starting epoch-based training.")
            self._epoch_training_loop()

        self.end_task()
        self.end_training()

    def _epoch_training_loop(self):
        """Execute epoch-based training loop."""
        while self.epoch_counter < self.args.n_epochs:
            start_time = time.time()
            loss_stats = self.train_single_epoch()
            self.epoch_counter += 1

            epoch_time = time.time() - start_time
            logging.info(
                f"Epoch {self.epoch_counter} completed in {epoch_time:.2f} seconds")

            should_save = (
                self.epoch_counter % self.args.save_interval == 0
                or self.epoch_counter == self.args.n_epochs
            )

            if not self.args.show_progress:
                logging.info(f"Finished epoch {self.epoch_counter}")

            validation_metric = self.validate(save_best=False)
            self._step_scheduler(validation_metric)
            self._save_best_checkpoint(validation_metric)
            self._log_loss_stats(loss_stats)
            if should_save:
                self.save_checkpoint()

    def end_task(self):
        """This method is called at the end of the task.
        It can be used to clean up the dataloaders, etc.
        """
        del self.train_dataloader
        self.train_dataloader = None
        self.pbar.close()
        logging.info(
            f"Finished training for all epochs."
        )
        # Save final checkpoint at the end of training and delete old ones to save space.
        self.save_checkpoint(delete_old=True)

    def end_training(self):
        """
        Docstring for end_training

        :param self: Description
        """
        # we do one testing pass and save the results as json at the end of training
        self.validate(mode="test")

        # load the best model and do another testing pass to report the best model performance on the test set
        try:
            best_checkpoint_path = sorted(glob(os.path.join(
                self.args.checkpoint_path,
                self.experiment_name,
                "checkpoints",
                "best_checkpoint_epoch_*",
            )))[-1]
            self.load_checkpoint(best_checkpoint_path)
            self.net = self.net.to(self.device)
            self.validate(mode="test", best=True)
        except Exception as e:
            logging.warning(
                f"Could not load best checkpoint for final evaluation: {e}")

    def _get_network(self):
        """Build the spatial masked-set SHORE predictor over a 3x3x3 neighborhood."""
        if self.args.network != "spatial_invariant_att_set_lite_strong":
            raise ValueError(f"Unknown network type: {self.args.network}")

        if self.args.dataset_type not in {
            "base_final_mmap_neighbor",
            "base_final_mmap_compact_neighbor",
            "base_final_ram_compact_neighbor",
        }:
            raise ValueError(
                "The spatial masked-set model requires a neighbor dataset type."
            )
        if self.args.center_only:
            raise ValueError(
                "The spatial masked-set model requires --center_only=0."
            )

        return StrongLiteSpatialInvariantAttentionSet3D(
            D=5 if self.args.use_bval_as_input else 4,
            C=50,
            use_spatial_context=bool(
                getattr(self.args, "use_spatial_context", 1)
            ),
        )

    def _log_model_summary(self):
        n_gradients = 271
        n_features = 5 if self.args.use_bval_as_input else 4
        if self.spatial_dim == 3:
            input_data = (1, 3, 3, 3, n_gradients, n_features)
        elif self.spatial_dim is None:
            input_data = (1, n_gradients, n_features)
        else:
            raise ValueError(f"Unknown spatial dimension: {self.spatial_dim}")

        was_training = self.net.training
        self.net.eval()
        try:
            with torch.no_grad():
                try:
                    model_summary = summary(
                        self.net,
                        input_size=input_data,
                        depth=6,
                        col_names=("input_size", "output_size", "num_params"),
                        verbose=0,
                    )
                    logging.info(model_summary)
                except Exception as exc:
                    logging.warning("Could not create model summary: %s", exc)
        finally:
            self.net.train(was_training)

        n_parameters = sum(
            p.numel() for p in self.net.parameters() if p.requires_grad
        )
        self.model_metadata["trainable_parameters"] = n_parameters
        model_input = torch.ones(()).new_empty(
            input_data,
            dtype=next(self.net.parameters()).dtype,
            device=next(self.net.parameters()).device,
        )
        logging.info(
            f"Total trainable parameters: {round(n_parameters * 1e-6, 3)} M"
        )
        try:
            with redirect_stderr(io.StringIO()):
                model_flops = FlopCountAnalysis(self.net, model_input).total()
            self.model_metadata["madds"] = model_flops
            logging.info(f"MAdds: {round(model_flops * 1e-9, 3)} G")
        except Exception as exc:
            logging.warning("Could not calculate model FLOPs: %s", exc)

    def _get_optimizer(self):
        if self.args.optimizer == "adam":
            return torch.optim.Adam(
                self.net.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        elif self.args.optimizer == "adamw":
            return torch.optim.AdamW(
                self.net.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        elif self.args.optimizer == "sgd":
            return torch.optim.SGD(
                self.net.parameters(),
                lr=self.args.lr,
                momentum=0.99,
                weight_decay=self.args.weight_decay,
                nesterov=True,
            )
        else:
            raise ValueError(f"Unknown optimizer type: {self.args.optimizer}")

    def _get_scheduler(self):
        if self.args.scheduler == "cosine":
            total_epochs = (
                (self.args.n_steps + self.args.epoch_step_interval - 1)
                // self.args.epoch_step_interval
                if self.args.step_training else self.args.n_epochs
            )
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=total_epochs, eta_min=1e-6
            )
        elif self.args.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.opt, step_size=self.args.step_size, gamma=self.args.gamma
            )
        elif self.args.scheduler == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.opt, mode="min", factor=self.args.gamma, patience=self.args.patience, min_lr=1e-6
            )
        elif self.args.scheduler == "decay":
            if self.args.step_training:
                total_iters = (
                    self.args.n_steps + self.args.epoch_step_interval - 1
                ) // self.args.epoch_step_interval
            else:
                total_iters = self.args.n_epochs
            return torch.optim.lr_scheduler.PolynomialLR(
                self.opt, total_iters=total_iters, power=0.9, last_epoch=-1
            )
        elif self.args.scheduler == "none" or self.args.scheduler is None:
            return None
        else:
            raise ValueError(f"Unknown scheduler type: {self.args.scheduler}")

    def _get_loss_function(self):
        if self.args.loss_function == "combined":
            return CombinedLossFinal(
                shore_loss_weight=self.args.shore_loss_weight,
                signal_loss_weight=self.args.signal_loss_weight,
                shore_mu=self.shore_mu,
                shore_std=self.shore_std,
                device=self.device,
                dim=self.spatial_dim,
                shore_coeff_loss=self.args.shore_coeff_loss,
                shore_huber_delta=self.args.shore_huber_delta,
            )
        elif self.args.loss_function == "combined_coeff_recon":
            return CombinedCoeffReconstructionLossFinal(
                shore_loss_weight=self.args.shore_loss_weight,
                signal_loss_weight=self.args.signal_loss_weight,
                shore_mu=self.shore_mu,
                shore_std=self.shore_std,
                device=self.device,
                query_based=self.args.query_based_loss,
                all_signals_masked=self.args.all_signals_masked,
                shore_coeff_loss=self.args.shore_coeff_loss,
                shore_huber_delta=self.args.shore_huber_delta,
                reconstructed_signal_loss=self.args.reconstructed_signal_loss,
                signal_huber_delta=self.args.signal_huber_delta,
            )
        elif self.args.loss_function == "shore_mse":
            return ShoreMSELoss(device=self.device)
        elif self.args.loss_function == "shore_huber":
            return ShoreHuberLoss(device=self.device, delta=self.args.shore_huber_delta)
        elif self.args.loss_function == "signal_mse":
            return SignalMSELossFinal(
                shore_mu=self.shore_mu,
                shore_std=self.shore_std,
                device=self.device,
                dim=self.spatial_dim,
            )
        else:
            raise ValueError(
                f"Unknown loss function type: {self.args.loss_function}")

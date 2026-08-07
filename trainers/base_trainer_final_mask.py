import torch

from evaluation import evaluate_model_final_mask
from losses import (
    CombinedLossFinalWithMask,
    CombinedCoeffReconstructionLossFinalWithMask,
    ShoreHuberLoss,
    ShoreMSELoss,
    SignalMSELossFinalWithMask,
)
from .base_trainer_final import BaseTrainerFinal


class BaseTrainerFinalMask(BaseTrainerFinal):
    NAME = "BaseTrainerFinalMask"

    def _inside_amp_context(self, inputs, batch):
        with torch.autocast(self.device.type, enabled=bool(self.args.amp)):
            output = self.net(inputs, batch["mask"])
            loss, loss_weights = self.loss_func(output, batch)
        return loss, loss_weights, output

    def _evaluate(self, mode):
        return evaluate_model_final_mask(
            dataset=self.val_dataset if mode == "val" else self.test_dataset,
            model=self.net,
            device=self.device,
            verbose=self.args.show_progress,
            amp=self.args.amp,
            batch_size=self.args.val_batch_size,
            mode=mode,
            use_bval_as_input=self.args.use_bval_as_input,
            with_mask=True,
            dim=self.spatial_dim,
            num_workers=getattr(self.args, "eval_num_workers", 8),
        )

    def _validation_metric(self, results):
        metric = getattr(self.args, "selection_metric", "MSE_signal_patient_macro")
        return results["15_1000_2000_3000"][metric]

    def _log_validation_results(self, results, mode):
        step = self.epoch_counter if mode == "val" else 1
        for n_keep, result in results.items():
            for key, value in result.items():
                if key == "patient_metrics":
                    continue
                self.writer.add_scalar(
                    f"{mode}_metrics_keep_{n_keep}/{key}",
                    value,
                    step,
                )
            for subject_name, patient_result in result.get(
                "patient_metrics", {}
            ).items():
                for key, value in patient_result.items():
                    self.writer.add_scalar(
                        f"{mode}_patient_metrics_keep_{n_keep}/"
                        f"{subject_name}/{key}",
                        value,
                        step,
                    )

    def _get_loss_function(self):
        if self.args.loss_function == "combined":
            return CombinedLossFinalWithMask(
                shore_loss_weight=self.args.shore_loss_weight,
                signal_loss_weight=self.args.signal_loss_weight,
                shore_mu=self.shore_mu,
                shore_std=self.shore_std,
                device=self.device,
                query_based=self.args.query_based_loss,
                all_signals_masked=self.args.all_signals_masked,
                dim=self.spatial_dim,
                shore_coeff_loss=self.args.shore_coeff_loss,
                shore_huber_delta=self.args.shore_huber_delta,
            )
        elif self.args.loss_function == "combined_coeff_recon":
            return CombinedCoeffReconstructionLossFinalWithMask(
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
            return SignalMSELossFinalWithMask(
                shore_mu=self.shore_mu,
                shore_std=self.shore_std,
                device=self.device,
                query_based=self.args.query_based_loss,
                all_signals_masked=self.args.all_signals_masked,
                dim=self.spatial_dim,
            )
        else:
            raise ValueError(f"Unknown loss function type: {self.args.loss_function}")
